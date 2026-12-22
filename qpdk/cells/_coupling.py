"""Declare intended near-field coupling in a layout.

Coupled cells mark the corridor where the coupling is intended on
``LAYER.COUPLING``. The marker is geometry, so it travels with the GDS to the
hosted DRC and is stripped before tapeout.
"""

from __future__ import annotations

from typing import Any

import gdsfactory as gf
from gdsfactory.typings import LayerSpec

from qpdk.tech import LAYER, _resolve_layer


def _layer_polygons(
    component: gf.Component, layer: LayerSpec, *, merge: bool = False
) -> list:
    """Return a component's polygons on one layer, including references."""
    return component.get_polygons(merge=merge, by="tuple").get(
        _resolve_layer(layer), []
    )


def _polygon_bounds(polygons: list) -> tuple[float, float, float, float]:
    """Return xmin, ymin, xmax and ymax over polygons."""
    xs = [float(x) for polygon in polygons for x, _ in polygon]
    ys = [float(y) for polygon in polygons for _, y in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def _rectangle(
    bounds: tuple[float, float, float, float], layer: tuple[int, int]
) -> gf.Component:
    """Create a flat component holding one rectangle."""
    x0, y0, x1, y1 = bounds
    component = gf.Component()
    component.add_polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], layer=layer)
    return component


def _copy_layer(source: gf.Component, layer: tuple[int, int]) -> gf.Component:
    """Copy one layer of a component into a new flat component."""
    result = gf.Component()
    for polygon in _layer_polygons(source, layer):
        result.add_polygon(polygon, layer=layer)
    return result


def reference_region(ref: Any, layer: LayerSpec = LAYER.M1_DRAW) -> Any:
    """Return the polygons of a reference on ``layer`` in the parent frame.

    Args:
        ref: Component reference placed in the parent cell.
        layer: GDS layer to read.

    Returns:
        A KLayout region holding the reference's shapes on that layer.
    """
    import klayout.db as kdb  # ruff: ignore[import-outside-top-level]

    layer_tuple = _resolve_layer(layer)
    component = ref.to_component()
    dbu = float(component.kcl.dbu)
    region = kdb.Region()
    for polygon in _layer_polygons(component, layer_tuple):
        points = [
            kdb.Point(round(float(x) / dbu), round(float(y) / dbu)) for x, y in polygon
        ]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        if len(points) >= 3:
            region.insert(kdb.Polygon(points))
    return region.merged()


def mark_coupling_regions(
    component: gf.Component,
    ref_a: gf.Instance,
    ref_b: gf.Instance,
    *,
    gap: float,
    layer: LayerSpec = LAYER.M1_DRAW,
) -> None:
    """Draw a COUPLING marker in the corridor between two references."""
    layer_tuple = _resolve_layer(layer)
    coupling_layer = _resolve_layer(LAYER.COUPLING)
    reach = round(gap / component.kcl.dbu)
    if reach <= 0:
        raise ValueError(f"gap must be positive, got {gap}")

    region_a = _copy_layer(ref_a.to_component(), layer_tuple)
    region_b = _copy_layer(ref_b.to_component(), layer_tuple)
    pair = gf.boolean(
        region_a,
        region_b,
        operation="or",
        layer=layer_tuple,
        layer1=layer_tuple,
        layer2=layer_tuple,
    )
    pair_polygons = _layer_polygons(pair, layer_tuple)
    if not pair_polygons:
        return

    grown_a = region_a.copy()
    grown_a.offset(layer=layer_tuple, distance=reach * component.kcl.dbu)
    grown_b = region_b.copy()
    grown_b.offset(layer=layer_tuple, distance=reach * component.kcl.dbu)
    overlap = gf.boolean(
        grown_a,
        grown_b,
        operation="and",
        layer=layer_tuple,
        layer1=layer_tuple,
        layer2=layer_tuple,
    )
    corridor = gf.boolean(
        overlap,
        pair,
        operation="not",
        layer=layer_tuple,
        layer1=layer_tuple,
        layer2=layer_tuple,
    )
    if not _layer_polygons(corridor, layer_tuple):
        return

    xmin, ymin, xmax, ymax = _polygon_bounds(pair_polygons)
    clip = _rectangle((xmin, ymin, xmax, ymax), layer_tuple)
    clipped = gf.boolean(
        corridor,
        clip,
        operation="and",
        layer=coupling_layer,
        layer1=layer_tuple,
        layer2=layer_tuple,
    )
    for polygon in _layer_polygons(clipped, coupling_layer):
        component.add_polygon(polygon, layer=coupling_layer)


__all__ = ["mark_coupling_regions", "reference_region"]
