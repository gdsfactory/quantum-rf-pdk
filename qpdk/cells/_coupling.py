"""Declare intended near-field coupling in a layout.

The design-profile DRC rules warn when two signal nets run closer than the
crosstalk distance. Coupled cells are supposed to be close, so they declare the
region where the coupling is intended on ``LAYER.COUPLING``. The marker is
geometry, so it travels with the GDS to the hosted DRC, and
:func:`qpdk.utils.remove_metadata_layers` strips it before tapeout.

Only mark the corridor between the two parts a cell couples on purpose. Marking
everything below the threshold would also hide unintended proximity.
"""

from __future__ import annotations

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


def reference_region(
    ref: gf.Instance, layer: LayerSpec = LAYER.M1_DRAW
) -> gf.Component:
    """Return the polygons of a reference on ``layer`` in the parent frame.

    Args:
        ref: Component reference placed in the parent cell.
        layer: GDS layer to read.

    Returns:
        The reference's shapes on that layer, transformed to the parent.
    """
    layer_tuple = _resolve_layer(layer)
    return gf.merge(_copy_layer(ref.to_component(), layer_tuple), layer=layer_tuple)


def mark_coupling_regions(
    component: gf.Component,
    ref_a: gf.Instance,
    ref_b: gf.Instance,
    *,
    gap: float,
    layer: LayerSpec = LAYER.M1_DRAW,
) -> None:
    """Draw a ``COUPLING`` marker between two references ``gap`` apart.

    The marker covers every point within ``gap`` of both references, minus the
    conductors themselves and anything outside their common bounding box. For a
    pair drawn ``gap`` apart that is the whole space between them.

    Args:
        component: Parent component that receives the marker.
        ref_a: First coupled reference.
        ref_b: Second coupled reference.
        gap: Edge-to-edge separation of the two references, in µm.
        layer: Metal layer the two references couple on.

    Raises:
        ValueError: If ``gap`` is not positive.
    """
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
