"""Registration, port, placement and routing tests for the v10 test chips."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import gdsfactory as gf
import pytest
import yaml

from qpdk import LAYER, PATH
from qpdk.samples.filled_test_chip import (
    filled_flipmon_test_chip,
    filled_gatemon_test_chip,
    filled_qubit_test_chip,
)
from qpdk.samples.flipmon_test_chip import flipmon_test_chip
from qpdk.samples.qubit_test_chip import qubit_test_chip
from qpdk.samples.resonator_test_chip_yaml import resonator_test_chip_yaml

_CHIP_TAGS = {
    "qubit_test_chip": {"samples", "qubits"},
    "flipmon_test_chip": {"samples", "qubits", "flip-chip"},
    "resonator_test_chip_yaml": {"samples", "resonators"},
}

_FACTORIES: dict[str, Callable[..., gf.Component]] = {
    "qubit_test_chip": qubit_test_chip,
    "flipmon_test_chip": flipmon_test_chip,
    "resonator_test_chip_yaml": resonator_test_chip_yaml,
}

_FILLED_FACTORIES = (
    filled_qubit_test_chip,
    filled_flipmon_test_chip,
    filled_gatemon_test_chip,
)

_EXPECTED_PORTS: dict[str, dict[str, tuple[tuple[float, float], float]]] = {
    "qubit_test_chip": {
        "o1": ((0.0, 400.0), 180.0),
        "o2": ((0.0, -400.0), 180.0),
    },
    "flipmon_test_chip": {
        "o1": ((0.0, 400.0), 180.0),
        "o2": ((0.0, -400.0), 180.0),
    },
    "resonator_test_chip_yaml": {
        "o1": ((0.0, 1000.0), 180.0),
        "o2": ((9000.0, 1000.0), 0.0),
        "o3": ((0.0, 0.0), 180.0),
        "o4": ((9000.0, 0.0), 0.0),
    },
}


def _factory(name: str) -> Callable[..., gf.Component]:
    """Return a public test chip factory by name."""
    return _FACTORIES[name]


def _document(name: str) -> dict[str, Any]:
    """Load the sample .pic.yml document for a test chip."""
    return yaml.safe_load((PATH.samples / f"{name}.pic.yml").read_text())


def _split_terminal(terminal: str) -> tuple[str, str]:
    """Split an ``instance,port`` terminal into its two names."""
    instance, port = terminal.split(",", 1)
    return instance.strip(), port.strip()


def _is_absolute_placement(placement: dict[str, Any] | None) -> bool:
    """Return whether a YAML placement pins an instance in absolute coordinates."""
    if not placement:
        return False
    return any(
        key in placement for key in ("x", "y", "xmin", "xmax", "ymin", "ymax", "port")
    )


def _instance(component: gf.Component, name: str) -> gf.Instance:
    """Return a named instance from a composed test chip."""
    instance = component.instance(name)
    assert instance is not None, name
    return instance


def _resolved_port_name(ports: Any, port_name: str) -> str:
    """Return the actual port name, mapping legacy oN and native eN names."""
    if port_name in ports:
        return port_name
    if len(port_name) >= 2 and port_name[0] in "oe" and port_name[1:].isdigit():
        prefix = "e" if port_name[0] == "o" else "o"
        alias = f"{prefix}{port_name[1:]}"
        if alias in ports:
            return alias
    return port_name


def _world_port(
    component: gf.Component, terminal: str
) -> tuple[tuple[float, float], float, float, tuple[int, int]]:
    """Return center, orientation, width and layer of a netlist terminal port."""
    instance_name, port_name = _split_terminal(terminal)
    reference = _instance(component, instance_name)
    port_name = _resolved_port_name(reference.cell.ports, port_name)
    local = reference.cell.ports[port_name]
    transform = reference.dtrans
    x, y = local.center
    if transform.mirror:
        y = -y
    angle = math.radians(transform.angle)
    center = (
        x * math.cos(angle) - y * math.sin(angle) + transform.disp.x,
        x * math.sin(angle) + y * math.cos(angle) + transform.disp.y,
    )
    orientation = (
        transform.angle - local.angle
        if transform.mirror
        else transform.angle + local.angle
    ) % 360
    return center, orientation, local.width, tuple(local.layer)


def test_public_names_and_tags() -> None:
    """Check the chip factories are importable and the YAML chips carry tags."""
    for name, tags in _CHIP_TAGS.items():
        factory = _factory(name)
        assert factory.__name__ == name
        assert factory.cell_name == f"qpdk.samples.{name}.{name}"
        assert set(factory.tags) == tags
    for factory in _FILLED_FACTORIES:
        assert callable(factory)
        assert factory.__name__.startswith("filled_")


@pytest.mark.parametrize("name", list(_FACTORIES))
def test_ports_and_placements(name: str) -> None:
    """Check top-level ports, explicit placements and every netlist instance."""
    component = _factory(name)()
    document = _document(name)

    assert set(component.ports.names()) == set(_EXPECTED_PORTS[name])
    assert set(component.ports.names()) == set(document["ports"])
    for port_name, (expected_center, expected_orientation) in _EXPECTED_PORTS[
        name
    ].items():
        port = component.ports[port_name]
        assert port.center == pytest.approx(expected_center, abs=1e-3)
        assert port.orientation % 360 == pytest.approx(expected_orientation % 360)
        local_center, local_orientation, local_width, local_layer = _world_port(
            component, document["ports"][port_name]
        )
        assert port.center == pytest.approx(local_center, abs=1e-3)
        assert port.orientation % 360 == pytest.approx(local_orientation)
        assert port.width == pytest.approx(local_width)
        assert tuple(port.layer) == tuple(local_layer)

    instances = document["instances"]
    for instance_name in instances:
        _instance(component, instance_name)

    placements = document.get("placements") or {}
    for instance_name, placement in placements.items():
        if not _is_absolute_placement(placement):
            continue
        instance = _instance(component, instance_name)
        expected_x = float(placement.get("x", 0.0)) + float(placement.get("dx", 0.0))
        expected_y = float(placement.get("y", 0.0)) + float(placement.get("dy", 0.0))
        assert instance.origin == pytest.approx((expected_x, expected_y), abs=1e-3)
        assert instance.angle % 360 == pytest.approx(
            float(placement.get("rotation", 0.0)) % 360
        )
        assert instance.mirrored is bool(placement.get("mirror", False))


@pytest.mark.parametrize("name", list(_FACTORIES))
def test_connections_join(name: str) -> None:
    """Check every declared connection meets at matching facing ports."""
    component = _factory(name)()
    document = _document(name)
    connections = document.get("connections") or {}
    for source, destination in connections.items():
        first_center, first_orientation, _, _ = _world_port(component, source)
        second_center, second_orientation, _, _ = _world_port(component, destination)
        assert first_center == pytest.approx(second_center, abs=1e-2)
        assert (first_orientation - second_orientation) % 360 == pytest.approx(180.0)


@pytest.mark.parametrize("name", list(_FACTORIES))
def test_routes_created(name: str) -> None:
    """Check each route bundle in the sample netlist yields its routes."""
    component = _factory(name)()
    document = _document(name)
    expected = sum(
        len(bundle.get("links") or {})
        for bundle in (document.get("routes") or {}).values()
    )
    routes = getattr(component, "routes", None) or {}
    if routes:
        assert len(routes) == expected
    extra_instances = len(list(component.insts)) - len(document["instances"])
    if expected:
        assert extra_instances >= expected
    else:
        assert extra_instances == 0


@pytest.mark.parametrize("factory", _FILLED_FACTORIES)
def test_filled_chip_factories(factory: Callable[[], gf.Component]) -> None:
    """Check each filled factory materializes its chip with the filled masks."""
    component = factory()
    assert isinstance(component, gf.Component)
    assert component.area(LAYER.M1_ETCH) > 0


def test_filled_qubit_test_chip_accepts_string_path() -> None:
    """Check the filled qubit factory accepts an explicit string netlist path."""
    yaml_path = str(PATH.samples / "qubit_test_chip.pic.yml")
    component = filled_qubit_test_chip(yaml_path=yaml_path)
    assert isinstance(component, gf.Component)
    assert component.area(LAYER.M1_ETCH) > 0
