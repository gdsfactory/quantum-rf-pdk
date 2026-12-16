"""Geometry, mask, hierarchy, port, info and validation tests for the v10 ESR cell."""

from __future__ import annotations

import gdsfactory as gf
import pytest

import qpdk
from qpdk import LAYER, PDK, cells

coplanar_waveguide = cells.coplanar_waveguide
esr_lc_resonator = cells.esr_lc_resonator
interdigital_capacitor = cells.interdigital_capacitor
straight = cells.straight

M1_DRAW = (1, 0)
M1_ETCH = (1, 1)
M2_DRAW = (2, 0)
M2_ETCH = (2, 1)
WG = (102, 0)


def _flattened(component: gf.Component) -> gf.Component:
    """Return a flattened copy of a component for geometry checks."""
    geometry = component.copy()
    geometry.flatten()
    return geometry


def _bounds(
    geometry: gf.Component, layer: tuple[int, int]
) -> tuple[float, float, float, float]:
    """Return xmin, ymin, xmax and ymax of geometry on a layer."""
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(layer)
    return xmin, ymin, xmax, ymax


def _point_in_polygon(
    point: tuple[float, float], polygon: list[tuple[float, float]]
) -> bool:
    """Return whether a point lies inside a polygon by ray casting."""
    x, y = point
    inside = False
    previous = polygon[-1]
    for current in polygon:
        x0, y0 = previous
        x1, y1 = current
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            inside = not inside
        previous = current
    return inside


def _contains(
    geometry: gf.Component, layer: tuple[int, int], point: tuple[float, float]
) -> bool:
    """Return whether a flattened component covers a point on a layer."""
    polygons = geometry.get_polygons(merge=True, by="tuple").get(layer, [])
    return any(_point_in_polygon(point, polygon) for polygon in polygons)


def _check_signal_port(
    port: gf.Port,
    *,
    center: tuple[float, float],
    orientation: float,
    width: float,
    layer: tuple[int, int],
) -> None:
    """Check a signal port's geometry, layer and electrical domain."""
    assert port.center == pytest.approx(center)
    assert port.orientation % 360 == pytest.approx(orientation % 360)
    assert port.width == pytest.approx(width)
    assert tuple(port.layer) == layer
    assert port.domain == "electrical"
    assert port.port_type == "electrical"


def _instance_factory_names(component: gf.Component) -> list[str]:
    """Return the sorted qualified factory names of a component's instances."""
    return sorted(inst.cell.factory_name for inst in component.insts)


def test_public_names_and_tags() -> None:
    """Check the ESR cell is exposed through qpdk.cells, PDK.cells and tags."""
    assert qpdk.cells is cells
    assert cells.esr_lc_resonator is esr_lc_resonator
    assert PDK.cells["esr_lc_resonator"] is esr_lc_resonator
    assert set(esr_lc_resonator.tags) == {"resonators", "inductors", "capacitors"}


def test_esr_lc_resonator_defaults() -> None:
    """Check default masks, bounds, hierarchy, ports, info and settings."""
    component = esr_lc_resonator()
    geometry = _flattened(component)

    assert set(geometry.get_polygons(by="tuple")) == {M1_DRAW, M1_ETCH, WG}
    assert _bounds(geometry, M1_DRAW) == pytest.approx((-1000.0, -1105.0, 1000.0, 5.0))
    assert _bounds(geometry, M1_ETCH) == pytest.approx((-1000.0, -1155.0, 1000.0, 11.0))
    assert _bounds(geometry, WG) == pytest.approx((-1000.0, -5.0, 1000.0, 5.0))

    assert _contains(geometry, M1_DRAW, (0.0, 0.0))
    assert _contains(geometry, WG, (0.0, 0.0))
    assert not _contains(geometry, M1_ETCH, (0.0, 0.0))
    assert _contains(geometry, M1_DRAW, (600.0, -580.0))
    assert not _contains(geometry, M1_DRAW, (610.0, -580.0))
    assert _contains(geometry, M1_ETCH, (0.0, -1130.0))
    assert not _contains(geometry, M1_DRAW, (0.0, -1130.0))
    assert not _contains(geometry, M1_ETCH, (700.0, -580.0))

    assert _instance_factory_names(component) == sorted([
        interdigital_capacitor.cell_name,
        straight.cell_name,
    ])
    assert len(component.insts) == 2
    feed = next(
        inst for inst in component.insts if inst.cell.factory_name == straight.cell_name
    )
    assert feed.ports["o1"].center == pytest.approx((-1000.0, 0.0))
    assert feed.ports["o2"].center == pytest.approx((1000.0, 0.0))

    assert set(component.ports.names()) == {"o1", "o2"}
    assert len(component.ports) == 2
    _check_signal_port(
        component.ports["o1"],
        center=(-1000.0, 0.0),
        orientation=180.0,
        width=10.0,
        layer=M1_DRAW,
    )
    _check_signal_port(
        component.ports["o2"],
        center=(1000.0, 0.0),
        orientation=0.0,
        width=10.0,
        layer=M1_DRAW,
    )

    assert set(component.info) == {"mode_volume", "wire_squares"}
    assert component.info["wire_squares"] == pytest.approx(146.0)
    assert component.info["mode_volume"] == pytest.approx(71674.630737, rel=1e-8)
    assert set(component.settings) == {
        "wire_width",
        "wire_length",
        "fingers",
        "finger_length",
        "finger_gap",
        "finger_thickness",
        "coupling_gap",
        "ground_gap",
        "feedline_length",
        "cross_section",
    }
    assert component.settings["wire_width"] == pytest.approx(5.0)
    assert component.settings["wire_length"] == pytest.approx(730.0)
    assert component.settings["fingers"] == 12
    assert component.settings["finger_length"] == pytest.approx(800.0)
    assert component.settings["finger_gap"] == pytest.approx(50.0)
    assert component.settings["finger_thickness"] == pytest.approx(50.0)
    assert component.settings["coupling_gap"] == pytest.approx(50.0)
    assert component.settings["ground_gap"] == pytest.approx(50.0)
    assert component.settings["feedline_length"] == pytest.approx(2000.0)
    assert component.settings["cross_section"] == "cpw"


def test_esr_lc_resonator_custom() -> None:
    """Check a small resonator with a custom feedline cross-section."""
    xs = coplanar_waveguide(width=4.0, gap=2.0)
    component = esr_lc_resonator(
        wire_width=1.0,
        wire_length=200.0,
        fingers=4,
        finger_length=300.0,
        finger_gap=10.0,
        finger_thickness=20.0,
        coupling_gap=15.0,
        ground_gap=10.0,
        feedline_length=600.0,
        cross_section=xs,
    )
    geometry = _flattened(component)

    assert set(geometry.get_polygons(by="tuple")) == {M1_DRAW, M1_ETCH, WG}
    assert _bounds(geometry, M1_DRAW) == pytest.approx((-300.0, -407.0, 300.0, 2.0))
    assert _bounds(geometry, M1_ETCH) == pytest.approx((-300.0, -417.0, 300.0, 4.0))
    assert _bounds(geometry, WG) == pytest.approx((-300.0, -2.0, 300.0, 2.0))
    assert _contains(geometry, M1_DRAW, (60.0, -212.0))
    assert not _contains(geometry, M1_DRAW, (70.0, -212.0))
    assert _contains(geometry, M1_ETCH, (0.0, -412.0))
    assert not _contains(geometry, M1_ETCH, (100.0, -212.0))

    assert _instance_factory_names(component) == sorted([
        interdigital_capacitor.cell_name,
        straight.cell_name,
    ])

    assert set(component.ports.names()) == {"o1", "o2"}
    _check_signal_port(
        component.ports["o1"],
        center=(-300.0, 0.0),
        orientation=180.0,
        width=4.0,
        layer=M1_DRAW,
    )
    _check_signal_port(
        component.ports["o2"],
        center=(300.0, 0.0),
        orientation=0.0,
        width=4.0,
        layer=M1_DRAW,
    )

    assert component.info["wire_squares"] == pytest.approx(200.0)
    assert component.info["mode_volume"] == pytest.approx(820.5295967, rel=1e-8)
    assert component.settings["wire_width"] == pytest.approx(1.0)
    assert component.settings["wire_length"] == pytest.approx(200.0)
    assert component.settings["fingers"] == 4
    assert component.settings["feedline_length"] == pytest.approx(600.0)


def test_esr_lc_resonator_m2_cross_section() -> None:
    """Check the resonator masks and ports follow an M2 feedline cross-section."""
    xs = coplanar_waveguide(
        width=4.0,
        gap=2.0,
        waveguide_layer=LAYER.M2_DRAW,
        etch_layer=LAYER.M2_ETCH,
    )
    component = esr_lc_resonator(
        wire_width=1.0,
        wire_length=200.0,
        fingers=4,
        finger_length=300.0,
        finger_gap=10.0,
        finger_thickness=20.0,
        coupling_gap=15.0,
        ground_gap=10.0,
        feedline_length=600.0,
        cross_section=xs,
    )
    geometry = _flattened(component)

    assert set(geometry.get_polygons(by="tuple")) == {M2_DRAW, M2_ETCH, WG}
    assert _bounds(geometry, M2_DRAW) == pytest.approx((-300.0, -407.0, 300.0, 2.0))
    assert _bounds(geometry, M2_ETCH) == pytest.approx((-300.0, -417.0, 300.0, 4.0))
    assert geometry.area(M1_DRAW) == pytest.approx(0.0)
    assert geometry.area(M1_ETCH) == pytest.approx(0.0)
    assert _contains(geometry, M2_DRAW, (60.0, -212.0))
    assert _contains(geometry, M2_ETCH, (0.0, -412.0))

    _check_signal_port(
        component.ports["o1"],
        center=(-300.0, 0.0),
        orientation=180.0,
        width=4.0,
        layer=M2_DRAW,
    )
    _check_signal_port(
        component.ports["o2"],
        center=(300.0, 0.0),
        orientation=0.0,
        width=4.0,
        layer=M2_DRAW,
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"wire_width": 0.05}, "wire_width"),
        ({"wire_width": 6.0}, "wire_width"),
        ({"fingers": 1}, "fingers"),
        ({"coupling_gap": 0.0}, "coupling_gap"),
        ({"wire_width": 5.0, "finger_length": 4.0}, "finger_length"),
        ({"wire_width": 5.0, "finger_thickness": 4.0}, "finger_thickness"),
        ({"wire_length": 851.0}, "span"),
        ({"feedline_length": 100.0}, "feedline_length"),
        ({"fingers": 7, "finger_gap": 50.001, "finger_thickness": 49.999}, "0.002"),
    ],
)
def test_esr_lc_resonator_rejects_invalid_geometry(kwargs: dict, match: str) -> None:
    """Check the cell raises on out-of-range geometry."""
    with pytest.raises(ValueError, match=match):
        esr_lc_resonator(**kwargs)
