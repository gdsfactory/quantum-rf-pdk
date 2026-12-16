"""Geometry, port, and connectivity tests for the QPDK v10 coupler cells."""

import math

import gdsfactory as gf
import pytest

import qpdk
from qpdk import LAYER, PDK, cells
from qpdk._v10.circuit import get_circuit_netlist

coplanar_waveguide = cells.coplanar_waveguide
coupler_ring = cells.coupler_ring
coupler_straight = cells.coupler_straight
half_circle_coupler = cells.half_circle_coupler


def _flattened(component: gf.Component) -> gf.Component:
    """Return a flattened copy of a component for geometry checks."""
    geometry = component.copy()
    geometry.flatten()
    return geometry


def _bounds(
    geometry: gf.Component,
    layer: gf.typings.LayerSpec,
) -> tuple[float, float, float, float]:
    """Return xmin, ymin, xmax and ymax of geometry on a layer."""
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(layer)
    return xmin, ymin, xmax, ymax


def _polygon_bounds(
    polygon: list[tuple[float, float]],
) -> tuple[float, float, float, float]:
    """Return xmin, ymin, xmax and ymax of one polygon."""
    xs = [x for x, _ in polygon]
    ys = [y for _, y in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def _check_ports(
    component: gf.Component,
    ports: dict[str, tuple[tuple[float, float], float, float]],
    *,
    port_layer: tuple[int, int] = (1, 0),
) -> None:
    """Check electrical port names, locations, orientations, widths, and types."""
    electrical_ports = [
        port for port in component.ports if port.port_type == "electrical"
    ]
    assert {port.name for port in electrical_ports} == set(ports)
    assert len(electrical_ports) == len(ports)
    for name, (center, orientation, width) in ports.items():
        port = component.ports[name]
        assert port.center == pytest.approx(center)
        assert port.orientation == pytest.approx(orientation)
        assert port.width == pytest.approx(width)
        assert tuple(port.layer) == port_layer
        assert port.domain == "electrical"
        assert port.port_type == "electrical"


def _check_anchor(
    component: gf.Component,
    *,
    center: tuple[float, float],
    width: float,
    port_layer: tuple[int, int] = (1, 0),
) -> None:
    """Check the placement anchor port of the half-circle coupler."""
    anchor = component.ports["anchor"]
    assert anchor.center == pytest.approx(center)
    assert anchor.orientation == pytest.approx(90.0)
    assert anchor.width == pytest.approx(width)
    assert tuple(anchor.layer) == port_layer
    assert anchor.domain == "unspecified"
    assert anchor.port_type == "placement"


def _net_port_pairs(netlist: dict) -> set[tuple[str, str]]:
    """Return each netlist net as a sorted pair of endpoint port names."""
    pairs = set()
    for net in netlist["nets"]:
        endpoints = sorted(
            endpoint.rsplit(",", 1)[-1] for endpoint in (net["p1"], net["p2"])
        )
        pairs.add(tuple(endpoints))
    return pairs


def test_public_names() -> None:
    """Check the coupler factories through qpdk.cells and PDK.cells."""
    assert qpdk.cells is cells
    for name, factory in (
        ("coupler_ring", coupler_ring),
        ("coupler_straight", coupler_straight),
        ("half_circle_coupler", half_circle_coupler),
    ):
        assert getattr(cells, name) is factory
        assert PDK.cells[name] is factory


def test_coupler_straight_defaults() -> None:
    """Check default coupler_straight geometry, markers, ports, and settings."""
    component = coupler_straight()
    geometry = _flattened(component)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(200.0)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(240.0)
    assert geometry.area(LAYER.WG) == pytest.approx(200.0)
    assert geometry.area(LAYER.COUPLING) == pytest.approx(160.0)
    assert _bounds(geometry, LAYER.M1_DRAW) == pytest.approx((0.0, -5.0, 10.0, 31.0))
    assert _bounds(geometry, LAYER.M1_ETCH) == pytest.approx((0.0, -11.0, 10.0, 37.0))
    assert _bounds(geometry, LAYER.WG) == pytest.approx((0.0, -5.0, 10.0, 31.0))
    assert _bounds(geometry, LAYER.COUPLING) == pytest.approx((0.0, 5.0, 10.0, 21.0))

    _check_ports(
        component,
        {
            "o1": ((0.0, 0.0), 180.0, 10.0),
            "o2": ((0.0, 26.0), 180.0, 10.0),
            "o3": ((10.0, 26.0), 0.0, 10.0),
            "o4": ((10.0, 0.0), 0.0, 10.0),
        },
    )
    assert set(component.settings) == {
        "length",
        "gap",
        "cross_section",
        "cross_section_non_resonator",
        "resonator_offset",
    }
    assert component.settings["length"] == pytest.approx(10.0)
    assert component.settings["gap"] == pytest.approx(16.0)
    assert component.settings["cross_section"] == "cpw"
    assert component.settings["cross_section_non_resonator"] is None
    assert component.settings["resonator_offset"] == pytest.approx(0.0)
    assert component.info.keys() == []

    netlist = get_circuit_netlist(component)
    assert set(netlist["ports"]) == {"o1", "o2", "o3", "o4"}
    assert len(netlist["instances"]) == 2
    assert list(netlist["nets"]) == []


def test_coupler_straight_custom() -> None:
    """Check custom coupler_straight geometry, offset ports, and marker."""
    xs = coplanar_waveguide(width=8.0, gap=5.0)
    component = coupler_straight(
        length=30.0,
        gap=10.0,
        cross_section=xs,
        resonator_offset=5.0,
    )
    geometry = _flattened(component)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(480.0)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(600.0)
    assert geometry.area(LAYER.WG) == pytest.approx(480.0)
    assert geometry.area(LAYER.COUPLING) == pytest.approx(350.0)
    assert _bounds(geometry, LAYER.M1_DRAW) == pytest.approx((0.0, -4.0, 35.0, 22.0))
    assert _bounds(geometry, LAYER.M1_ETCH) == pytest.approx((0.0, -9.0, 35.0, 27.0))
    assert _bounds(geometry, LAYER.WG) == pytest.approx((0.0, -4.0, 35.0, 22.0))
    assert _bounds(geometry, LAYER.COUPLING) == pytest.approx((0.0, 4.0, 35.0, 14.0))

    _check_ports(
        component,
        {
            "o1": ((5.0, 0.0), 180.0, 8.0),
            "o2": ((0.0, 18.0), 180.0, 8.0),
            "o3": ((30.0, 18.0), 0.0, 8.0),
            "o4": ((35.0, 0.0), 0.0, 8.0),
        },
    )
    assert component.settings["length"] == pytest.approx(30.0)
    assert component.settings["gap"] == pytest.approx(10.0)
    assert component.settings["resonator_offset"] == pytest.approx(5.0)


def test_coupler_straight_custom_bus_cross_section() -> None:
    """Check unequal widths keep the v9 upper-width displacement."""
    xs = coplanar_waveguide(width=8.0, gap=5.0)
    bus_xs = coplanar_waveguide(width=6.0, gap=4.0)
    component = coupler_straight(
        length=20.0,
        gap=10.0,
        cross_section=xs,
        cross_section_non_resonator=bus_xs,
    )
    geometry = _flattened(component)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(280.0)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(360.0)
    assert geometry.area(LAYER.WG) == pytest.approx(280.0)
    assert geometry.area(LAYER.COUPLING) == pytest.approx(180.0)
    assert _bounds(geometry, LAYER.M1_DRAW) == pytest.approx((0.0, -4.0, 20.0, 19.0))
    assert _bounds(geometry, LAYER.M1_ETCH) == pytest.approx((0.0, -9.0, 20.0, 23.0))
    assert _bounds(geometry, LAYER.COUPLING) == pytest.approx((0.0, 4.0, 20.0, 13.0))

    _check_ports(
        component,
        {
            "o1": ((0.0, 0.0), 180.0, 8.0),
            "o2": ((0.0, 16.0), 180.0, 6.0),
            "o3": ((20.0, 16.0), 0.0, 6.0),
            "o4": ((20.0, 0.0), 0.0, 8.0),
        },
    )
    assert component.settings["cross_section_non_resonator"] is not None


def test_coupler_straight_m2_markers() -> None:
    """Check coupling markers read the cross-section's actual draw layer."""
    xs = cells.cpw(
        width=8.0,
        gap=5.0,
        waveguide_layer=LAYER.M2_DRAW,
        etch_layer=LAYER.M2_ETCH,
    )
    component = coupler_straight(length=20.0, gap=10.0, cross_section=xs)
    geometry = _flattened(component)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(0.0)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(0.0)
    assert geometry.area(LAYER.M2_DRAW) == pytest.approx(320.0)
    assert geometry.area(LAYER.M2_ETCH) == pytest.approx(400.0)
    assert geometry.area(LAYER.COUPLING) == pytest.approx(200.0)
    assert _bounds(geometry, LAYER.COUPLING) == pytest.approx((0.0, 4.0, 20.0, 14.0))
    _check_ports(
        component,
        {
            "o1": ((0.0, 0.0), 180.0, 8.0),
            "o2": ((0.0, 18.0), 180.0, 8.0),
            "o3": ((20.0, 18.0), 0.0, 8.0),
            "o4": ((20.0, 0.0), 0.0, 8.0),
        },
        port_layer=(2, 0),
    )


def test_coupler_ring_defaults() -> None:
    """Check default coupler_ring geometry, flattened hierarchy, and ports."""
    component = coupler_ring()
    geometry = _flattened(component)
    total_length = 246.0 + 100.0 * math.pi
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(10.0 * total_length, rel=1e-4)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(12.0 * total_length, rel=1e-4)
    assert geometry.area(LAYER.WG) == pytest.approx(10.0 * total_length, rel=1e-4)
    assert geometry.area(LAYER.COUPLING) == pytest.approx(0.0)
    assert _bounds(geometry, LAYER.M1_DRAW) == pytest.approx((
        -125.0,
        -5.0,
        105.0,
        126.0,
    ))
    assert _bounds(geometry, LAYER.M1_ETCH) == pytest.approx((
        -131.0,
        -11.0,
        111.0,
        126.0,
    ))
    assert _bounds(geometry, LAYER.WG) == pytest.approx((-125.0, -5.0, 105.0, 126.0))

    _check_ports(
        component,
        {
            "o1": ((-123.0, 0.0), 180.0, 10.0),
            "o2": ((-120.0, 126.0), 90.0, 10.0),
            "o3": ((100.0, 126.0), 90.0, 10.0),
            "o4": ((103.0, 0.0), 0.0, 10.0),
        },
    )
    assert set(component.info.keys()) == {"radius"}
    assert component.info["radius"] == pytest.approx(100.0)
    assert set(component.settings) == {"length_x", "gap", "cross_section", "bend"}
    assert component.settings["length_x"] == pytest.approx(20.0)
    assert component.settings["gap"] == pytest.approx(16.0)
    assert component.settings["cross_section"] == "cpw"
    assert len(component.insts) == 0


def test_coupler_ring_custom() -> None:
    """Check a custom coupler_ring with a narrow CPW cross-section."""
    xs = coplanar_waveguide(width=8.0, gap=5.0)
    component = coupler_ring(length_x=30.0, gap=12.0, cross_section=xs)
    geometry = _flattened(component)
    total_length = 266.0 + 100.0 * math.pi
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(8.0 * total_length, rel=1e-4)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(10.0 * total_length, rel=1e-4)
    assert geometry.area(LAYER.WG) == pytest.approx(8.0 * total_length, rel=1e-4)
    assert _bounds(geometry, LAYER.M1_DRAW) == pytest.approx((
        -134.0,
        -4.0,
        104.0,
        120.0,
    ))
    assert _bounds(geometry, LAYER.M1_ETCH) == pytest.approx((
        -139.0,
        -9.0,
        109.0,
        120.0,
    ))

    _check_ports(
        component,
        {
            "o1": ((-133.0, 0.0), 180.0, 8.0),
            "o2": ((-130.0, 120.0), 90.0, 8.0),
            "o3": ((100.0, 120.0), 90.0, 8.0),
            "o4": ((103.0, 0.0), 0.0, 8.0),
        },
    )
    assert component.info["radius"] == pytest.approx(100.0)
    assert component.settings["length_x"] == pytest.approx(30.0)
    assert component.settings["gap"] == pytest.approx(12.0)
    assert len(component.insts) == 0


def test_half_circle_coupler_defaults() -> None:
    """Check default half_circle_coupler geometry, ports, anchor, and nets."""
    component = half_circle_coupler()
    geometry = _flattened(component)
    assert _bounds(geometry, LAYER.M1_DRAW) == pytest.approx((-55.0, -50.5, 55.0, 40.5))
    assert _bounds(geometry, LAYER.M1_ETCH) == pytest.approx((-61.0, -50.5, 61.0, 46.5))
    assert _bounds(geometry, LAYER.WG) == pytest.approx((-55.0, -50.5, 55.0, 40.5))
    assert geometry.area(LAYER.M1_DRAW) > 0.0
    assert geometry.area(LAYER.M1_ETCH) > 0.0

    _check_ports(component, {"o3": ((0.0, -50.5), 270.0, 10.0)})
    _check_anchor(component, center=(0.0, 30.5), width=10.0)
    assert set(component.settings) == {
        "radius",
        "angle",
        "extension_length",
        "cross_section",
        "extra_straight_length",
        "open_end",
    }
    assert component.settings["radius"] == pytest.approx(50.0)
    assert component.settings["angle"] == pytest.approx(180.0)
    assert component.settings["extension_length"] == pytest.approx(10.0)
    assert component.settings["cross_section"] == "cpw"
    assert component.settings["extra_straight_length"] == pytest.approx(20.0)
    assert component.settings["open_end"] is True
    assert component.info.keys() == []

    raw = component.get_netlist()
    assert set(raw["ports"]) == {"o3"}
    netlist = get_circuit_netlist(component)
    assert set(netlist["ports"]) == {"o3"}
    assert netlist["ports"]["o3"].endswith(",o2")
    assert _net_port_pairs(netlist) == {("o1", "o1"), ("o1", "o2")}


def test_half_circle_coupler_custom() -> None:
    """Check a custom half_circle_coupler without end gaps."""
    xs = coplanar_waveguide(width=8.0, gap=5.0)
    component = half_circle_coupler(
        radius=40.0,
        angle=180.0,
        extension_length=5.0,
        cross_section=xs,
        extra_straight_length=15.0,
        open_end=False,
    )
    geometry = _flattened(component)
    assert _bounds(geometry, LAYER.M1_DRAW) == pytest.approx((-44.0, -39.5, 44.0, 29.5))
    assert _bounds(geometry, LAYER.M1_ETCH) == pytest.approx((-49.0, -39.5, 49.0, 29.5))
    assert _bounds(geometry, LAYER.WG) == pytest.approx((-44.0, -39.5, 44.0, 29.5))

    _check_ports(component, {"o3": ((0.0, -39.5), 270.0, 8.0)})
    _check_anchor(component, center=(0.0, 24.5), width=8.0)
    assert component.settings["radius"] == pytest.approx(40.0)
    assert component.settings["extension_length"] == pytest.approx(5.0)
    assert component.settings["extra_straight_length"] == pytest.approx(15.0)
    assert component.settings["open_end"] is False

    netlist = get_circuit_netlist(component)
    assert set(netlist["ports"]) == {"o3"}
    assert _net_port_pairs(netlist) == {("o1", "o1"), ("o1", "o2")}


def test_half_circle_coupler_m2_cross_section() -> None:
    """Check M2 draw, bridge, ports, and stem connectivity without M1 geometry."""
    xs = cells.cpw(
        width=8.0,
        gap=5.0,
        waveguide_layer=LAYER.M2_DRAW,
        etch_layer=LAYER.M2_ETCH,
    )
    component = half_circle_coupler(
        radius=40.0,
        angle=180.0,
        extension_length=5.0,
        cross_section=xs,
        extra_straight_length=15.0,
        open_end=True,
    )
    geometry = _flattened(component)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(0.0)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(0.0)
    assert geometry.area(LAYER.M2_DRAW) > 0.0
    assert geometry.area(LAYER.M2_ETCH) > 0.0
    assert _bounds(geometry, LAYER.M2_DRAW) == pytest.approx((-44.0, -39.5, 44.0, 29.5))
    assert _bounds(geometry, LAYER.M2_ETCH) == pytest.approx((-49.0, -39.5, 49.0, 34.5))
    assert _bounds(geometry, LAYER.WG) == pytest.approx((-44.0, -39.5, 44.0, 29.5))

    _check_ports(
        component,
        {"o3": ((0.0, -39.5), 270.0, 8.0)},
        port_layer=(2, 0),
    )
    _check_anchor(
        component,
        center=(0.0, 24.5),
        width=8.0,
        port_layer=(2, 0),
    )

    draw_polygons = geometry.polygons(tuple(LAYER.M2_DRAW))
    stem_polygon = min(draw_polygons, key=lambda polygon: _polygon_bounds(polygon)[1])
    stem_bounds = _polygon_bounds(stem_polygon)
    assert stem_bounds == pytest.approx((-4.0, -39.5, 4.0, -24.5))
    assert any(
        abs(_polygon_bounds(polygon)[1] - stem_bounds[3]) < 1e-9
        and min(_polygon_bounds(polygon)[2], stem_bounds[2])
        > max(_polygon_bounds(polygon)[0], stem_bounds[0])
        for polygon in draw_polygons
        if polygon is not stem_polygon
    )
