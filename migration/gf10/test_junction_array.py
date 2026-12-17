"""Geometry, port, info, and validation tests for the v10 junction array cells."""

from __future__ import annotations

import math
from typing import Any

import gdsfactory as gf
import pytest

from qpdk import cells

josephson_junction_array = cells.josephson_junction_array
josephson_junction_array_compact = cells.josephson_junction_array_compact

JJ_AREA = (20, 0)
JJ_PATCH = (20, 1)
M1_ETCH = (1, 1)

MANHATTAN: dict[str, Any] = {
    "n_junctions": 10,
    "junction_area": 0.04,
    "island_width": 0.5,
    "island_length": 1.0,
    "pitch": 1.2,
    "layout_style": "manhattan",
}


def _flattened(component: gf.Component) -> gf.Component:
    """Return a flattened copy of a component for geometry checks."""
    geometry = component.copy()
    geometry.flatten()
    return geometry


def _check_port(
    port: gf.Port,
    *,
    center: tuple[float, float],
    orientation: float,
    width: float,
    layer: tuple[int, int] = JJ_AREA,
) -> None:
    """Check a junction array port's center, orientation, width, and layer."""
    assert port.center == pytest.approx(center)
    assert port.orientation % 360 == pytest.approx(orientation % 360)
    assert port.width == pytest.approx(width)
    assert tuple(port.layer) == layer
    assert port.domain == "electrical"
    assert port.port_type == "electrical"


def test_josephson_junction_array_defaults() -> None:
    """Check the default Dolan chain geometry, ports, and info."""
    component = josephson_junction_array()
    geometry = _flattened(component)

    assert geometry.area(JJ_AREA) == pytest.approx(30.4)
    assert geometry.area(JJ_PATCH) == pytest.approx(6.25)
    assert len(geometry.polygons(JJ_AREA)) == 44
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(JJ_AREA)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((-1.15, -1.0, 21.145, 1.0))
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(JJ_PATCH)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((-1.4, -1.25, 21.395, 1.25))

    assert set(component.ports.names()) == {"o1", "o2"}
    _check_port(
        component.ports["o1"],
        center=(-1.15, 0.0),
        orientation=180.0,
        width=2.0,
    )
    _check_port(
        component.ports["o2"],
        center=(21.145, 0.0),
        orientation=0.0,
        width=2.0,
    )

    info = component.info
    assert info["n_junctions"] == 43
    assert info["layout_style"] == "dolan"
    assert info["junction_area"] == pytest.approx(0.5)
    assert info["total_junction_area"] == pytest.approx(21.5)
    assert info["island_area"] == pytest.approx(0.6)
    assert info["island_perimeter"] == pytest.approx(4.6)
    assert info["chain_length"] == pytest.approx(19.995)
    assert info["critical_current_nA"] == pytest.approx(45.0)
    assert info["junction_inductance_nH"] == pytest.approx(7.31382, rel=1e-4)
    assert info["array_inductance_nH"] == pytest.approx(
        43 * info["junction_inductance_nH"], rel=1e-6
    )


def test_josephson_junction_array_compact_defaults() -> None:
    """Check the default compact cell matches the folded reference."""
    component = josephson_junction_array_compact()
    reference = josephson_junction_array(n_folds=2)
    geometry = _flattened(component)
    reference_geometry = _flattened(reference)

    for layer in (JJ_AREA, JJ_PATCH):
        (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(layer)
        (rxmin, rymin), (rxmax, rymax) = reference_geometry.dbbox_bounds(layer)
        assert (xmin, ymin, xmax, ymax) == pytest.approx((rxmin, rymin, rxmax, rymax))
        assert geometry.area(layer) == pytest.approx(reference_geometry.area(layer))
    assert component.info.copy() == reference.info.copy()

    assert set(component.ports.names()) == {"o1", "o2"}
    _check_port(
        component.ports["o1"],
        center=(-1.15, 0.0),
        orientation=180.0,
        width=2.0,
    )
    _check_port(
        component.ports["o2"],
        center=(8.125, -8.0),
        orientation=0.0,
        width=2.0,
    )


def test_josephson_junction_array_custom() -> None:
    """Check a custom folded Dolan chain with ground-plane clearance."""
    component = josephson_junction_array(
        n_junctions=5,
        junction_area=0.25,
        island_length=0.5,
        island_width=1.5,
        pitch=1.0,
        n_folds=1,
        fold_spacing=3.0,
        lead_length=0.5,
        ground_plane_distance=2.0,
        critical_current_density=0.2,
    )
    geometry = _flattened(component)

    assert geometry.area(JJ_AREA) == pytest.approx(7.5)
    assert len(geometry.polygons(JJ_AREA)) == 6
    assert set(component.ports.names()) == {"o1", "o2"}
    _check_port(
        component.ports["o1"],
        center=(-0.75, 0.0),
        orientation=180.0,
        width=1.5,
    )
    _check_port(
        component.ports["o2"],
        center=(0.25, -3.0),
        orientation=180.0,
        width=1.5,
    )

    (jxmin, jymin), (jxmax, jymax) = geometry.dbbox_bounds(JJ_AREA)
    (pxmin, pymin), (pxmax, pymax) = geometry.dbbox_bounds(JJ_PATCH)
    xmin = min(jxmin, pxmin)
    ymin = min(jymin, pymin)
    xmax = max(jxmax, pxmax)
    ymax = max(jymax, pymax)
    (exmin, eymin), (exmax, eymax) = geometry.dbbox_bounds(M1_ETCH)
    assert (exmin, eymin, exmax, eymax) == pytest.approx((
        xmin - 2.0,
        ymin - 2.0,
        xmax + 2.0,
        ymax + 2.0,
    ))
    assert geometry.area(M1_ETCH) == pytest.approx(
        (xmax - xmin + 4.0) * (ymax - ymin + 4.0)
    )

    info = component.info
    assert info["n_junctions"] == 5
    assert info["total_junction_area"] == pytest.approx(1.25)
    assert info["island_area"] == pytest.approx(0.75)
    assert info["island_perimeter"] == pytest.approx(4.0)
    assert info["chain_length"] == pytest.approx(5.0)
    assert info["critical_current_nA"] == pytest.approx(50.0)


def test_josephson_junction_array_manhattan() -> None:
    """Check a custom Manhattan chain is welded and reports island info."""
    component = josephson_junction_array(**MANHATTAN)
    geometry = _flattened(component)

    assert len(geometry.polygons(JJ_AREA)) == 1
    assert geometry.area(JJ_PATCH) == pytest.approx(2.5)
    assert set(component.ports.names()) == {"o1", "o2"}
    o1 = component.ports["o1"]
    o2 = component.ports["o2"]
    assert o1.orientation % 360 == pytest.approx(180.0)
    assert o2.orientation % 360 == pytest.approx(0.0)
    assert o1.center[1] == pytest.approx(0.0)
    assert o2.center[1] == pytest.approx(0.0)
    assert o1.width == pytest.approx(0.5)
    assert o2.width == pytest.approx(0.5)
    assert tuple(o1.layer) == JJ_AREA
    assert tuple(o2.layer) == JJ_AREA
    assert o1.domain == "electrical"
    assert o2.domain == "electrical"
    assert o1.port_type == "electrical"
    assert o2.port_type == "electrical"

    tip = math.sqrt(MANHATTAN["junction_area"])
    body = MANHATTAN["island_length"] * MANHATTAN["island_width"]
    info = component.info
    assert info["layout_style"] == "manhattan"
    assert info["total_junction_area"] == pytest.approx(0.4)
    assert info["chain_length"] == pytest.approx(12.0)
    assert body < info["island_area"] < body + 2 * tip * MANHATTAN["pitch"]


def test_josephson_junction_array_rejects_grid_closed_fold_gap() -> None:
    """Reject non-neighbour contact when grid rounding closes the fold gap."""
    with pytest.raises(ValueError, match="not neighbours"):
        josephson_junction_array(
            n_junctions=4,
            n_folds=1,
            fold_spacing=2.0001,
        )


def test_josephson_junction_array_accepts_rounded_fold_clearance() -> None:
    """Accept a fold spacing that keeps clearance after grid rounding."""
    component = josephson_junction_array(
        n_junctions=4,
        n_folds=1,
        fold_spacing=2.001,
    )
    assert set(component.ports.names()) == {"o1", "o2"}


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_junctions": 0}, "at least 1"),
        ({"n_folds": -1}, "non-negative"),
        ({"n_junctions": 2, "n_folds": 2}, "smaller than the number of rows"),
        ({"pitch": 0}, "must be positive"),
        ({"island_length": 0.5}, "bridge gap"),
        ({"junction_area": 1.0}, "exceeds island_length"),
        (MANHATTAN | {"pitch": 0.8}, "Manhattan geometry overlaps"),
        ({"layout_style": "bridge-free"}, "Unknown layout_style"),
        ({"n_folds": 2, "fold_spacing": 1.0}, "fold_spacing"),
        ({"ground_plane_distance": 0}, "ground_plane_distance"),
    ],
)
def test_josephson_junction_array_validation(
    kwargs: dict[str, Any], match: str
) -> None:
    """Check invalid junction array settings raise the v9 errors."""
    with pytest.raises(ValueError, match=match):
        josephson_junction_array(**kwargs)
