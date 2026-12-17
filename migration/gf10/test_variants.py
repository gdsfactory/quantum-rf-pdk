"""Registration, geometry, netlist, and roundtrip tests for resonator bend variants."""

from __future__ import annotations

import inspect

import gdsfactory as gf
import pytest

import qpdk
from qpdk import PDK, cells
from qpdk._v10.circuit import get_circuit_netlist

M1_DRAW = (1, 0)
M1_ETCH = (1, 1)
PARAMETERS = {
    "length",
    "meanders",
    "bend_spec",
    "cross_section",
    "start_with_bend",
    "end_with_bend",
    "open_start",
    "open_end",
}

VARIANTS = (
    ("resonator_quarter_wave_bend_start", "quarter_wave", True, False),
    ("resonator_half_wave_bend_start", "half_wave", True, False),
    ("resonator_quarter_wave_bend_end", "quarter_wave", False, True),
    ("resonator_half_wave_bend_end", "half_wave", False, True),
    ("resonator_quarter_wave_bend_both", "quarter_wave", True, True),
    ("resonator_half_wave_bend_both", "half_wave", True, True),
)


def _open_flags(wave_type: str) -> tuple[bool, bool]:
    """Return the default open_start and open_end flags for a wave type."""
    if wave_type == "half_wave":
        return True, True
    return False, True


def _base_factory(wave_type: str):
    """Return the base resonator factory for a wave type."""
    if wave_type == "half_wave":
        return cells.resonator_half_wave
    return cells.resonator_quarter_wave


def _check_same_ports(component: gf.Component, reference: gf.Component) -> None:
    """Check that two components expose identical ports."""
    assert set(component.ports.names()) == set(reference.ports.names())
    assert len(component.ports) == len(reference.ports)
    for name in reference.ports.names():
        actual = component.ports[name]
        expected = reference.ports[name]
        assert actual.center == pytest.approx(expected.center)
        assert actual.orientation % 360 == pytest.approx(expected.orientation % 360)
        assert actual.width == pytest.approx(expected.width)
        assert tuple(actual.layer) == tuple(expected.layer)
        assert actual.port_type == expected.port_type
        assert actual.domain == expected.domain


def _instance_keys(netlist: dict, leaf: str) -> list[str]:
    """Return netlist instance keys whose component leaf matches."""
    return sorted(
        name
        for name, instance in netlist["instances"].items()
        if instance["component"].rsplit(".", 1)[-1] == leaf
    )


def test_variants_registered() -> None:
    """Check all six variants are named cells on qpdk.cells and in the PDK."""
    assert qpdk.cells is cells
    for name, _, _, _ in VARIANTS:
        factory = getattr(cells, name)
        assert factory.__name__ == name
        assert factory.cell_name == f"qpdk._v10.resonators.{name}"
        assert "resonators" in factory.tags
        assert set(inspect.signature(factory).parameters) == PARAMETERS
        assert PDK.cells[name] is factory


@pytest.mark.parametrize(
    ("name", "wave_type", "start_with_bend", "end_with_bend"), VARIANTS
)
def test_variant_defaults(
    name: str,
    wave_type: str,
    start_with_bend: bool,
    end_with_bend: bool,
) -> None:
    """Check default metadata, full settings, and named children."""
    component = getattr(cells, name)()
    open_start, open_end = _open_flags(wave_type)

    assert set(component.ports.names()) == {"o1", "o2"}
    assert not component.has_bare_children
    assert component.info["length"] == pytest.approx(4000.0)
    assert component.info["resonator_type"] == wave_type
    assert component.info["cross_section_name"] == "coplanar_waveguide"
    assert set(component.settings) == PARAMETERS
    assert component.settings["length"] == pytest.approx(4000.0)
    assert component.settings["meanders"] == 6
    assert component.settings["start_with_bend"] is start_with_bend
    assert component.settings["end_with_bend"] is end_with_bend
    assert component.settings["open_start"] is open_start
    assert component.settings["open_end"] is open_end
    assert component.reference is not None
    assert component.reference["kind"] == "cell"
    assert component.reference["definition"] == f"qpdk._v10.resonators.{name}"


@pytest.mark.parametrize(
    ("name", "wave_type", "start_with_bend", "end_with_bend"), VARIANTS
)
def test_variant_custom_length_ports(
    name: str,
    wave_type: str,
    start_with_bend: bool,
    end_with_bend: bool,
) -> None:
    """Check a custom length, meanders, and cross-section match the base cell."""
    xs = cells.coplanar_waveguide(width=8.0, gap=5.0)
    length = 3000.0
    meanders = 4
    component = getattr(cells, name)(
        length=length,
        meanders=meanders,
        cross_section=xs,
    )
    reference = _base_factory(wave_type)(
        length=length,
        meanders=meanders,
        cross_section=xs,
        start_with_bend=start_with_bend,
        end_with_bend=end_with_bend,
    )
    open_start, open_end = _open_flags(wave_type)

    assert component.info["length"] == pytest.approx(length)
    assert component.info["resonator_type"] == wave_type
    assert component.settings["length"] == pytest.approx(length)
    assert component.settings["meanders"] == meanders
    assert component.settings["open_start"] is open_start
    assert component.settings["open_end"] is open_end
    _check_same_ports(component, reference)
    for port in component.ports:
        assert port.domain == "electrical"
        assert port.port_type == "electrical"
        assert port.width == pytest.approx(
            8.0 if port.name == "o1" and wave_type == "quarter_wave" else 18.0
        )
        expected_layer = (
            M1_DRAW if port.name == "o1" and wave_type == "quarter_wave" else M1_ETCH
        )
        assert tuple(port.layer) == expected_layer


@pytest.mark.parametrize(
    ("name", "wave_type", "start_with_bend", "end_with_bend"), VARIANTS
)
def test_variant_user_overrides(
    name: str,
    wave_type: str,
    start_with_bend: bool,
    end_with_bend: bool,
) -> None:
    """Check callers can override every variant flag like the v9 partials."""
    open_start, open_end = _open_flags(wave_type)
    overrides = {
        "start_with_bend": not start_with_bend,
        "end_with_bend": not end_with_bend,
        "open_start": not open_start,
        "open_end": not open_end,
    }
    component = getattr(cells, name)(
        length=3000.0,
        meanders=4,
        **overrides,
    )
    reference = _base_factory(wave_type)(
        length=3000.0,
        meanders=4,
        **overrides,
    )

    for parameter, value in overrides.items():
        assert component.settings[parameter] is value
    expected_type = (
        "half_wave"
        if all(overrides[key] for key in ("open_start", "open_end"))
        else "quarter_wave"
    )
    assert component.info["resonator_type"] == expected_type
    _check_same_ports(component, reference)


@pytest.mark.parametrize(
    ("name", "wave_type", "start_with_bend", "end_with_bend"), VARIANTS
)
def test_variant_netlists(
    name: str,
    wave_type: str,
    start_with_bend: bool,
    end_with_bend: bool,
) -> None:
    """Check netlist instances, ports, and connectivity for each variant."""
    meanders = 4
    component = getattr(cells, name)(length=3000.0, meanders=meanders)
    netlist = component.get_netlist()
    open_start, open_end = _open_flags(wave_type)
    straight_count = meanders + 1 - int(start_with_bend) - int(end_with_bend)
    etch_count = int(open_start) + int(open_end)

    assert len(_instance_keys(netlist, "straight")) == straight_count
    assert len(_instance_keys(netlist, "bend_circular")) == meanders
    assert len(_instance_keys(netlist, "rectangle")) == etch_count
    assert len(netlist["instances"]) == straight_count + meanders + etch_count
    assert set(netlist["ports"]) == {"o1", "o2"}
    assert len(netlist["nets"]) == straight_count + meanders - 1 + etch_count
    instance_names = set(netlist["instances"])
    for endpoint in netlist["ports"].values():
        instance_name, _ = endpoint.rsplit(",", 1)
        assert instance_name in instance_names
    circuit_netlist = get_circuit_netlist(component)
    assert all(
        instance_name.isidentifier() for instance_name in circuit_netlist["instances"]
    )


@pytest.mark.parametrize(
    ("name", "wave_type", "start_with_bend", "end_with_bend"), VARIANTS
)
def test_variant_reference_roundtrip(
    name: str,
    wave_type: str,
    start_with_bend: bool,
    end_with_bend: bool,
) -> None:
    """Check each variant rebuilds from its recorded reference and settings."""
    component = getattr(cells, name)(length=3000.0, meanders=4)
    reference = component.reference
    assert reference is not None
    assert reference["definition"] == f"qpdk._v10.resonators.{name}"

    rebuilt = gf.get_component(reference)
    assert rebuilt.reference == reference
    assert set(rebuilt.settings) == PARAMETERS
    assert rebuilt.settings["length"] == pytest.approx(3000.0)
    assert rebuilt.settings["meanders"] == 4
    assert rebuilt.settings["start_with_bend"] is start_with_bend
    assert rebuilt.settings["end_with_bend"] is end_with_bend
    assert rebuilt.info["resonator_type"] == wave_type
    _check_same_ports(rebuilt, component)
    assert rebuilt.get_netlist() == component.get_netlist()
