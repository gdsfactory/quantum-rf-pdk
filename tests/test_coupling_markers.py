"""Tests for the COUPLING intent layer and the helper that draws it."""

from __future__ import annotations

from typing import Any

import gdsfactory as gf
import pytest
from hypothesis import given, settings, strategies as st

from qpdk.cells._coupling import mark_coupling_regions, reference_region
from qpdk.cells.capacitor import plate_capacitor
from qpdk.cells.waveguides import coupler_straight, straight
from qpdk.tech import LAYER, cpw
from qpdk.utils import remove_metadata_layers

SETTINGS = settings(max_examples=20, deadline=None)
_WORK = (0, 0)


def _region(component: gf.Component, layer: gf.typings.LayerSpec) -> gf.Component:
    """Return flattened geometry on a layer as a work-layer component."""
    layer_tuple = gf.get_layer_tuple(layer)
    region = gf.Component()
    polygons = component.get_polygons(merge=True, by="tuple", layers=[layer_tuple]).get(
        layer_tuple, []
    )
    for polygon in polygons:
        region.add_polygon(polygon, layer=_WORK)
    return gf.merge(region, layer=_WORK)


def _is_empty(region: gf.Component) -> bool:
    """Return whether a work-layer region holds no geometry."""
    return not region.get_polygons(merge=True, layer=_WORK)


def _boolean(a: gf.Component, b: gf.Component, operation: str) -> gf.Component:
    """Return a native boolean operation between two work-layer regions."""
    return gf.boolean(
        a, b, operation=operation, layer=_WORK, layer1=_WORK, layer2=_WORK
    )


def _bbox_um(region: Any) -> tuple[float, float, float, float]:
    """Return left, bottom, right and top in micrometres for a region value."""
    box = region.bbox()
    if isinstance(region, gf.Component):
        return float(box.left), float(box.bottom), float(box.right), float(box.top)
    dbu = float(gf.kcl.dbu)
    return (
        float(box.left) * dbu,
        float(box.bottom) * dbu,
        float(box.right) * dbu,
        float(box.top) * dbu,
    )


def _area_um2(region: Any) -> float:
    """Return the area in square micrometres for a region value."""
    if isinstance(region, gf.Component):
        return float(region.area())
    dbu = float(gf.kcl.dbu)
    return float(region.area()) * dbu * dbu


def _parallel_pair(
    separation: float, length: float = 20.0
) -> tuple[gf.Component, gf.Instance, gf.Instance]:
    """Return a component with two parallel CPW straights and their references."""
    component = gf.Component()
    cross_section = cpw()
    lower = component << straight(length=length, cross_section=cross_section)
    upper = component << straight(length=length, cross_section=cross_section)
    upper.dmovey(10 + separation)
    return component, lower, upper


def test_coupler_straight_marks_its_gap() -> None:
    """Check the coupler straight marks its coupling gap on the COUPLING layer."""
    component = coupler_straight(gap=16)
    markers = _region(component, LAYER.COUPLING)

    assert not _is_empty(markers)
    # The marker covers the gap, not the conductors.
    assert _is_empty(_boolean(markers, _region(component, LAYER.M1_DRAW), "and"))


def test_plate_capacitor_marks_its_gap() -> None:
    """Check the plate capacitor marks its gap on the COUPLING layer."""
    component = plate_capacitor(gap=7)
    assert not _is_empty(_region(component, LAYER.COUPLING))


def test_marker_is_geometry_that_tapeout_strips() -> None:
    """Check metadata removal strips the COUPLING marker geometry."""
    component = coupler_straight()
    cleaned = remove_metadata_layers(component)
    assert _is_empty(_region(cleaned, LAYER.COUPLING))


def test_reference_region_returns_parent_frame_polygons() -> None:
    """Check reference_region returns the placed geometry in parent coordinates."""
    component, lower, upper = _parallel_pair(separation=26)

    lower_region = reference_region(lower)
    upper_region = reference_region(upper)
    assert _bbox_um(lower_region)[3] < _bbox_um(upper_region)[1]

    mark_coupling_regions(component, lower, upper, gap=16)
    marker = _region(component, LAYER.COUPLING)
    assert _bbox_um(lower_region)[3] <= _bbox_um(marker)[1]
    assert _bbox_um(marker)[3] <= _bbox_um(upper_region)[1]


@SETTINGS
@given(
    separation=st.integers(min_value=2, max_value=40),
    marker_gap=st.integers(min_value=2, max_value=40),
)
def test_marker_covers_the_corridor_between_the_lines(
    separation: int, marker_gap: int
) -> None:
    """The marker spans the gap, or narrows symmetrically when the parts are far apart."""
    component, lower, upper = _parallel_pair(separation)
    mark_coupling_regions(component, lower, upper, gap=marker_gap)
    marker = _region(component, LAYER.COUPLING)

    expected = max(0, min(separation, 2 * marker_gap - separation))
    if expected == 0:
        assert _is_empty(marker)
        return
    _left, bottom, _right, top = _bbox_um(marker)
    measured = top - bottom
    assert abs(measured - expected) < 1e-9


@SETTINGS
@given(
    separation=st.integers(min_value=-20, max_value=20),
    marker_gap=st.integers(min_value=2, max_value=24),
)
def test_marker_never_touches_the_conductors(separation: int, marker_gap: int) -> None:
    """The coupling marker never overlaps the conductor metal."""
    component, lower, upper = _parallel_pair(separation, length=30.0)
    mark_coupling_regions(component, lower, upper, gap=marker_gap)

    marker = _region(component, LAYER.COUPLING)
    metal = _region(component, LAYER.M1_DRAW)
    assert _is_empty(_boolean(marker, metal, "and"))


@SETTINGS
@given(
    separation=st.integers(min_value=2, max_value=40),
    narrow=st.integers(min_value=2, max_value=20),
    delta=st.integers(min_value=1, max_value=20),
)
def test_a_wider_marker_covers_a_narrower_one(
    separation: int, narrow: int, delta: int
) -> None:
    """A larger marker_gap produces a coupling region that covers a smaller gap's."""
    narrow_component, narrow_lower, narrow_upper = _parallel_pair(separation)
    wide_component, wide_lower, wide_upper = _parallel_pair(separation)
    mark_coupling_regions(narrow_component, narrow_lower, narrow_upper, gap=narrow)
    mark_coupling_regions(wide_component, wide_lower, wide_upper, gap=narrow + delta)

    narrow_marker = _region(narrow_component, LAYER.COUPLING)
    wide_marker = _region(wide_component, LAYER.COUPLING)
    assert _is_empty(_boolean(narrow_marker, wide_marker, "not"))


@SETTINGS
@given(
    dx=st.integers(min_value=-20, max_value=20),
    dy=st.integers(min_value=-20, max_value=20),
)
def test_reference_region_follows_the_reference(dx: int, dy: int) -> None:
    """The reference region tracks the placed reference's offset and area."""
    component = gf.Component()
    ref = component << straight(length=12, cross_section=cpw())
    ref.dmove((dx, dy))

    region = reference_region(ref)
    left, bottom, _right, _top = _bbox_um(region)
    assert left == pytest.approx(dx, abs=1e-9)
    assert bottom == pytest.approx(dy - 5.0, abs=1e-9)
    assert _area_um2(region) == pytest.approx(10 * 12, rel=1e-9)
