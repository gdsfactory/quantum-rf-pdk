"""Neutral geometry preparation shared by the AEDT and COMSOL exporters.

This module is pure gdsfactory geometry: it turns a QPDK mask into the physical
metal a field solver actually sees. It has no PyAEDT, MPh, or COMSOL imports so
both exporters can depend on it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import gdsfactory as gf
from gdsfactory.typings import LayerSpec

from qpdk.tech import LAYER, _resolve_layer


def _layer_tuple(layer: LayerSpec) -> tuple[int, int]:
    """Resolve a QPDK layer specification to a (layer, datatype) pair."""
    return _resolve_layer(layer)


_METAL_LAYER_PAIRS: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = tuple(
    (_layer_tuple(draw), _layer_tuple(etch))
    for draw, etch in (
        (LAYER.M1_DRAW, LAYER.M1_ETCH),
        (LAYER.MB_DRAW, LAYER.MB_ETCH),
        (LAYER.M2_DRAW, LAYER.M2_ETCH),
        (LAYER.MB2_DRAW, LAYER.MB2_ETCH),
    )
)

_ETCH_LAYERS: frozenset[tuple[int, int]] = frozenset(
    etch for _, etch in _METAL_LAYER_PAIRS
)

_NON_METADATA_LAYERS: frozenset[tuple[int, int]] = frozenset(
    _layer_tuple(layer)
    for layer in (
        LAYER.M1_DRAW,
        LAYER.M1_ETCH,
        LAYER.M2_DRAW,
        LAYER.M2_ETCH,
        LAYER.MB_DRAW,
        LAYER.MB_ETCH,
        LAYER.MB2_DRAW,
        LAYER.MB2_ETCH,
        LAYER.AB_DRAW,
        LAYER.AB_VIA,
        LAYER.VG_TOP,
        LAYER.VG_SAC,
        LAYER.JJ_AREA,
        LAYER.JJ_PATCH,
        LAYER.CNT_CONTACT,
        LAYER.TOP_GATE,
        LAYER.HBN,
        LAYER.CNT,
        LAYER.GRAPHENE,
        LAYER.GRAPHENE_CONTACT,
        LAYER.IND,
        LAYER.TSV,
        LAYER.TSV2,
        LAYER.DICE,
        LAYER.ALN_TOP,
        LAYER.ALN_BOT,
        LAYER.NbTiN,
    )
)

PolygonsByLayer = Mapping[tuple[int, int], Sequence[Sequence[tuple[float, float]]]]


def _polygons_by_layer(
    component: gf.Component,
) -> dict[tuple[int, int], list[Sequence[tuple[float, float]]]]:
    """Return a flattened snapshot of a component's non-empty polygons by layer."""
    return {
        layer: list(polygons)
        for layer, polygons in component.get_polygons(by="tuple").items()
        if polygons
    }


def _component_from_polygons(
    polygons_by_layer: PolygonsByLayer,
    *,
    layers: frozenset[tuple[int, int]] | None = None,
    name: str | None = None,
) -> gf.Component:
    """Build a flat component from polygons grouped by layer."""
    result = gf.Component() if name is None else gf.Component(name)
    for layer, polygons in polygons_by_layer.items():
        if layers is not None and layer not in layers:
            continue
        for polygon in polygons:
            result.add_polygon(polygon, layer=layer)
    return result


def _add_margin_to_layer(
    component: gf.Component,
    layer_margins: Sequence[tuple[tuple[int, int], float]],
) -> gf.Component:
    """Add a frame around the component bbox on each present margined layer."""
    polygons = _polygons_by_layer(component)
    ((x0, y0), (x1, y1)) = component.bbox
    dbu = component.kcl.dbu
    result = _component_from_polygons(polygons)
    for layer, margin in dict(layer_margins).items():
        if layer not in polygons:
            continue
        margin_dbu = int(margin / dbu)
        if margin_dbu <= 0:
            continue
        margin_um = margin_dbu * dbu
        left = x0 - margin_um
        right = x1 + margin_um
        bottom = y0 - margin_um
        top = y1 + margin_um
        result.add_polygon(
            [(left, bottom), (x0, bottom), (x0, top), (left, top)],
            layer=layer,
        )
        result.add_polygon(
            [(x1, bottom), (right, bottom), (right, top), (x1, top)],
            layer=layer,
        )
        result.add_polygon(
            [(x0, bottom), (x1, bottom), (x1, y0), (x0, y0)],
            layer=layer,
        )
        result.add_polygon(
            [(x0, y1), (x1, y1), (x1, top), (x0, top)],
            layer=layer,
        )
    return result


def _apply_additive_metals(component: gf.Component) -> gf.Component:
    """Replace each etch layer with etch minus draw and drop the draw layer."""
    polygons = _polygons_by_layer(component)
    for additive, etch in _METAL_LAYER_PAIRS:
        if additive not in polygons and etch not in polygons:
            continue
        etch_source = _component_from_polygons({etch: polygons.get(etch, [])})
        additive_source = _component_from_polygons({
            additive: polygons.get(additive, [])
        })
        etch_only = gf.boolean(
            etch_source,
            additive_source,
            operation="not",
            layer=etch,
            layer1=etch,
            layer2=additive,
        )
        polygons.pop(additive, None)
        replacements = etch_only.get_polygons(by="tuple").get(etch, [])
        if replacements:
            polygons[etch] = list(replacements)
        else:
            polygons.pop(etch, None)
    return _component_from_polygons(polygons)


def _invert_mask_polarity(component: gf.Component) -> gf.Component:
    """Complement draw and etch masks within the component bounding box."""
    polygons = _polygons_by_layer(component)
    ((x0, y0), (x1, y1)) = component.bbox
    bbox_points = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    affected = {layer for pair in _METAL_LAYER_PAIRS for layer in pair}
    result: dict[tuple[int, int], list[Sequence[tuple[float, float]]]] = {}
    for additive, etch in _METAL_LAYER_PAIRS:
        additive_polygons = polygons.get(additive, [])
        etch_polygons = polygons.get(etch, [])
        if not additive_polygons and not etch_polygons:
            continue
        bbox_for_draw = _component_from_polygons({etch: [bbox_points]})
        etch_source = _component_from_polygons({etch: etch_polygons})
        new_draw = gf.boolean(
            bbox_for_draw,
            etch_source,
            operation="not",
            layer=additive,
            layer1=etch,
            layer2=etch,
        )
        bbox_for_etch = _component_from_polygons({additive: [bbox_points]})
        additive_source = _component_from_polygons({additive: additive_polygons})
        new_etch = gf.boolean(
            bbox_for_etch,
            additive_source,
            operation="not",
            layer=etch,
            layer1=additive,
            layer2=additive,
        )
        for layer, output in ((additive, new_draw), (etch, new_etch)):
            replacements = output.get_polygons(by="tuple").get(layer, [])
            if replacements:
                result[layer] = list(replacements)
    for layer, layer_polygons in polygons.items():
        if layer not in affected and layer_polygons:
            result[layer] = list(layer_polygons)
    return _component_from_polygons(result)


def _remove_metadata_layers(
    component: gf.Component, *, name: str | None = None
) -> gf.Component:
    """Keep only geometry on the QPDK physical non-metadata layers."""
    polygons = _polygons_by_layer(component)
    kept = {
        layer: layer_polygons
        for layer, layer_polygons in polygons.items()
        if layer in _NON_METADATA_LAYERS and layer not in _ETCH_LAYERS
    }
    return _component_from_polygons(kept, name=name)


def prepare_metal_layout(
    component: gf.Component,
    margin_draw: float = 0.0,
    margin_etch: float = 0.0,
    *,
    name: str | None = None,
) -> gf.Component:
    """Fold a QPDK mask into positive metal geometry for a field solver.

    Applies the additive metals to the etch layer, inverts the mask polarity
    around the component bounding box, grows the ground by ``margin_draw``,
    drops the etch layers, and re-adds the original ports.

    Args:
        component: The component to prepare.
        margin_draw: Margin in µm added to the M1/M2 draw layers.
        margin_etch: Margin in µm added to the M1/M2 etch layers before
            inversion.
        name: Name for the initial preparation cell. Defaults to
            ``f"{component.name}_metal"``.

    Returns:
        A copy of the component prepared for simulation.
    """
    prepared_name = name or f"{component.name}_metal"
    c = _component_from_polygons(_polygons_by_layer(component))
    if margin_etch > 0.0:
        c = _add_margin_to_layer(
            c,
            [
                (_layer_tuple(LAYER.M1_ETCH), margin_etch),
                (_layer_tuple(LAYER.M2_ETCH), margin_etch),
            ],
        )
    c = _apply_additive_metals(c)
    c = _invert_mask_polarity(c)
    if margin_draw > 0.0:
        c = _add_margin_to_layer(
            c,
            [
                (_layer_tuple(LAYER.M1_DRAW), margin_draw),
                (_layer_tuple(LAYER.M2_DRAW), margin_draw),
            ],
        )
    c.remove_layers(list(_ETCH_LAYERS))
    c = _remove_metadata_layers(c, name=prepared_name)
    c.add_ports(component.ports)
    return c
