"""Geometry, port, parameter, and hierarchy tests for the v10 readout cells."""

from __future__ import annotations

import math
from collections.abc import Callable

import gdsfactory as gf
import pytest

import qpdk
from qpdk import LAYER, PDK, cells

double_pad_transmon_with_resonator = cells.double_pad_transmon_with_resonator
double_pad_transmon_with_resonator_and_probeline = (
    cells.double_pad_transmon_with_resonator_and_probeline
)
flipmon_with_resonator = cells.flipmon_with_resonator
flipmon_with_resonator_and_probeline = cells.flipmon_with_resonator_and_probeline
transmon_with_resonator = cells.transmon_with_resonator
transmon_with_resonator_and_probeline = cells.transmon_with_resonator_and_probeline

M1_DRAW = (1, 0)
JJ_AREA = (20, 0)
SQUID_HEIGHT = 23.65
SQUID_LONG_HEIGHT = 31.05

_BASE_PARAMETERS = {
    "qubit",
    "resonator",
    "resonator_meander_start",
    "resonator_length",
    "resonator_meanders",
    "resonator_bend_spec",
    "resonator_cross_section",
    "resonator_open_start",
    "resonator_open_end",
    "coupler",
    "qubit_rotation",
    "coupler_port",
    "coupler_offset",
}
_PROBELINE_PARAMETERS = {
    "probeline_coupler",
    "probeline_coupling_gap",
    "probeline_coupling_length",
}


def _junction_width(bbox_height: float) -> float:
    """Return the snapped width of a rotated square junction port."""
    return gf.snap.snap_to_grid(bbox_height * math.sqrt(2), grid_factor=2)


def _check_port(
    component: gf.Component,
    name: str,
    *,
    center: tuple[float, float],
    orientation: float,
    width: float,
    layer: tuple[int, int],
    port_type: str,
    abs_tol: float = 1e-6,
) -> None:
    """Check a port's placement, width, layer, and type."""
    port = component.ports[name]
    assert port.center == pytest.approx(center, abs=abs_tol)
    assert port.orientation % 360 == pytest.approx(orientation % 360, abs=1e-6)
    assert port.width == pytest.approx(width, abs=1e-3)
    assert tuple(port.layer) == layer
    assert port.port_type == port_type


def _instance_keys(netlist: dict, leaf: str) -> list[str]:
    """Return netlist instance keys whose component leaf matches."""
    return sorted(
        name
        for name, instance in netlist["instances"].items()
        if instance["component"].rsplit(".", 1)[-1] == leaf
    )


def test_public_names_and_tags() -> None:
    """Check all six readout factories are exported through qpdk and PDK."""
    assert qpdk.cells is cells
    for name, factory in (
        ("double_pad_transmon_with_resonator", double_pad_transmon_with_resonator),
        (
            "double_pad_transmon_with_resonator_and_probeline",
            double_pad_transmon_with_resonator_and_probeline,
        ),
        ("flipmon_with_resonator", flipmon_with_resonator),
        (
            "flipmon_with_resonator_and_probeline",
            flipmon_with_resonator_and_probeline,
        ),
        ("transmon_with_resonator", transmon_with_resonator),
        (
            "transmon_with_resonator_and_probeline",
            transmon_with_resonator_and_probeline,
        ),
    ):
        assert getattr(cells, name) is factory
        assert PDK.cells[name] is factory
    for factory in (
        transmon_with_resonator_and_probeline,
        double_pad_transmon_with_resonator_and_probeline,
        flipmon_with_resonator_and_probeline,
    ):
        assert set(factory.tags) == {"qubits", "transmons", "resonators", "couplers"}
    for factory in (
        transmon_with_resonator,
        double_pad_transmon_with_resonator,
        flipmon_with_resonator,
    ):
        assert set(factory.tags) == {"qubits", "transmons", "resonators"}


_VARIANT_CASES = [
    (
        transmon_with_resonator_and_probeline,
        "double_pad_transmon_with_bbox",
        True,
        (0.0, 0.0),
        180.0,
        SQUID_HEIGHT,
        "transmon",
    ),
    (
        transmon_with_resonator,
        "double_pad_transmon_with_bbox",
        False,
        (0.0, 0.0),
        180.0,
        SQUID_HEIGHT,
        "transmon-resonator",
    ),
    (
        double_pad_transmon_with_resonator_and_probeline,
        "double_pad_transmon_with_bbox",
        True,
        (0.0, 0.0),
        180.0,
        SQUID_HEIGHT,
        "double-pad",
    ),
    (
        double_pad_transmon_with_resonator,
        "double_pad_transmon_with_bbox",
        False,
        (0.0, 0.0),
        180.0,
        SQUID_HEIGHT,
        "double-pad-resonator",
    ),
    (
        flipmon_with_resonator_and_probeline,
        "flipmon_with_bbox",
        True,
        (0.0, 67.416),
        180.0,
        SQUID_LONG_HEIGHT,
        "flipmon",
    ),
    (
        flipmon_with_resonator,
        "flipmon_with_bbox",
        False,
        (0.0, -67.416),
        0.0,
        SQUID_LONG_HEIGHT,
        "flipmon-resonator",
    ),
]

_DEFAULT_READOUT_CASES = [
    pytest.param(*case[:6], id=case[6]) for case in _VARIANT_CASES
]
_DEFAULT_HIERARCHY_CASES = [
    pytest.param(*case[:3], id=case[6]) for case in _VARIANT_CASES
]


@pytest.mark.parametrize(
    (
        "factory",
        "qubit_leaf",
        "with_probeline",
        "junction_center",
        "junction_orientation",
        "junction_height",
    ),
    _DEFAULT_READOUT_CASES,
)
def test_default_readout_ports_info_settings(
    factory: Callable[..., gf.Component],
    qubit_leaf: str,
    with_probeline: bool,
    junction_center: tuple[float, float],
    junction_orientation: float,
    junction_height: float,
) -> None:
    """Check default ports, metadata, and parameters for each readout variant."""
    component = factory()
    expected_ports = {"junction", "o1"}
    if qubit_leaf == "flipmon_with_bbox":
        expected_ports |= {"inner_ring_near_junction", "outer_ring_near_junction"}
    if with_probeline:
        expected_ports |= {"coupling_o1", "coupling_o2"}
    assert set(component.ports.names()) == expected_ports

    _check_port(
        component,
        "o1",
        center=(-900.0, -1200.0),
        orientation=0.0,
        width=10.0,
        layer=M1_DRAW,
        port_type="placement",
    )
    _check_port(
        component,
        "junction",
        center=junction_center,
        orientation=junction_orientation,
        width=_junction_width(junction_height),
        layer=JJ_AREA,
        port_type="placement",
        abs_tol=1e-2,
    )
    if with_probeline:
        _check_port(
            component,
            "coupling_o1",
            center=(-900.0, -1226.0),
            orientation=180.0,
            width=10.0,
            layer=M1_DRAW,
            port_type="electrical",
        )
        _check_port(
            component,
            "coupling_o2",
            center=(-100.0, -1226.0),
            orientation=0.0,
            width=10.0,
            layer=M1_DRAW,
            port_type="electrical",
        )

    assert component.info["resonator_type"] == "quarter_wave"
    assert component.info["length"] == pytest.approx(5000.0, abs=0.05)
    assert "qubit_type" in component.info
    assert "coupler_type" in component.info

    expected_settings = set(_BASE_PARAMETERS)
    if with_probeline:
        expected_settings |= _PROBELINE_PARAMETERS
    assert set(component.settings) == expected_settings
    assert component.settings["resonator_length"] == pytest.approx(5000.0)
    assert component.settings["resonator_meanders"] == 5
    assert tuple(component.settings["resonator_meander_start"]) == pytest.approx((
        -900.0,
        -1200.0,
    ))
    assert component.settings["resonator_open_start"] is False
    assert component.settings["resonator_open_end"] is True
    assert component.settings["qubit_rotation"] == pytest.approx(
        -90.0 if qubit_leaf == "flipmon_with_bbox" else 90.0
    )
    assert component.settings["coupler_port"] == (
        "outer_ring_outside" if qubit_leaf == "flipmon_with_bbox" else "left_pad"
    )
    assert tuple(component.settings["coupler_offset"]) == pytest.approx(
        (-10.0, 0.0) if qubit_leaf == "flipmon_with_bbox" else (-45.0, 0.0)
    )
    if with_probeline:
        assert component.settings["probeline_coupling_gap"] == pytest.approx(16.0)
        assert component.settings["probeline_coupling_length"] is None

    qubit_setting = component.settings["qubit"]
    if qubit_leaf == "flipmon_with_bbox" and with_probeline:
        assert qubit_setting["definition"].endswith(".flipmon_with_bbox")
        assert qubit_setting["params"]["junction_position_rotation"] == pytest.approx(
            180.0
        )
    else:
        assert qubit_setting == qubit_leaf
    coupler_width, coupler_length = (
        (10.0, 58.0) if qubit_leaf == "flipmon_with_bbox" else (20.0, 394.0)
    )
    coupler_setting = component.settings["coupler"]
    assert coupler_setting["definition"].endswith(".plate_capacitor_single")
    assert coupler_setting["params"]["width"] == pytest.approx(coupler_width)
    assert coupler_setting["params"]["length"] == pytest.approx(coupler_length)


@pytest.mark.parametrize(
    ("factory", "qubit_leaf", "with_probeline"),
    _DEFAULT_HIERARCHY_CASES,
)
def test_default_hierarchy(
    factory: Callable[..., gf.Component], qubit_leaf: str, with_probeline: bool
) -> None:
    """Check the direct child hierarchy and route connectivity of each variant."""
    netlist = factory().get_netlist(on_dangling_port="ignore")
    assert len(_instance_keys(netlist, qubit_leaf)) == 1
    assert len(_instance_keys(netlist, "plate_capacitor_single")) == 1
    assert len(_instance_keys(netlist, "resonator_quarter_wave")) == 1
    assert len(_instance_keys(netlist, "bend_circular")) == 1
    assert len(_instance_keys(netlist, "straight")) == (1 if with_probeline else 2)
    assert len(_instance_keys(netlist, "coupler_straight")) == (
        1 if with_probeline else 0
    )
    assert len(netlist["instances"]) == 6
    assert len(netlist["nets"]) == 4


def test_custom_readout_parameters() -> None:
    """Check custom resonator and probeline settings affect ports and metadata."""
    component = double_pad_transmon_with_resonator_and_probeline(
        resonator_length=4000.0,
        resonator_meanders=4,
        probeline_coupling_length=600.0,
        probeline_coupling_gap=20.0,
    )
    assert component.settings["resonator_length"] == pytest.approx(4000.0)
    assert component.settings["resonator_meanders"] == 4
    assert component.settings["probeline_coupling_length"] == pytest.approx(600.0)
    assert component.settings["probeline_coupling_gap"] == pytest.approx(20.0)
    assert component.info["length"] == pytest.approx(4000.0, abs=0.05)
    _check_port(
        component,
        "coupling_o1",
        center=(-900.0, -1230.0),
        orientation=180.0,
        width=10.0,
        layer=M1_DRAW,
        port_type="electrical",
    )
    _check_port(
        component,
        "coupling_o2",
        center=(-300.0, -1230.0),
        orientation=0.0,
        width=10.0,
        layer=M1_DRAW,
        port_type="electrical",
    )


def _m2_cross_section() -> gf.CrossSection:
    """Return an M2 coplanar waveguide cross-section."""
    return cells.coplanar_waveguide(
        waveguide_layer=LAYER.M2_DRAW,
        etch_layer=LAYER.M2_ETCH,
    )


@pytest.mark.parametrize(
    "factory",
    [transmon_with_resonator, transmon_with_resonator_and_probeline],
)
def test_rejects_resonator_cross_section_layer_mismatch(
    factory: Callable[..., gf.Component],
) -> None:
    """Reject an M2 resonator joined to the M1 coupler port."""
    with pytest.raises(ValueError, match="layer"):
        factory(resonator_cross_section=_m2_cross_section())


@gf.cell
def _m2_coupler() -> gf.Component:
    """Return a named M2 coupler fixture at the default plate port position."""
    coupler = gf.Component()
    coupler.add_port(
        "o1",
        center=(-12.0, 0.0),
        orientation=180.0,
        width=10.0,
        layer=LAYER.M2_DRAW,
        port_type="electrical",
    )
    return coupler


def test_routes_with_resonator_cross_section_layers() -> None:
    """Route the readout on the resonator layers when the coupler port matches."""
    component = transmon_with_resonator(
        resonator_cross_section=_m2_cross_section(),
        coupler=_m2_coupler(),
    )
    route_instances = [
        instance
        for instance in component.insts
        if "straight" in instance.cell.name or "bend_circular" in instance.cell.name
    ]
    assert route_instances
    for instance in route_instances:
        geometry = instance.to_component().copy()
        geometry.flatten()
        layers = set(geometry.get_polygons(by="tuple"))
        assert (2, 0) in layers
        assert M1_DRAW not in layers
        assert (1, 1) not in layers
