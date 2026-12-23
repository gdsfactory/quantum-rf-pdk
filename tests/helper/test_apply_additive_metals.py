"""Additive metal tests."""

import pytest
from gdsfactory import Component
from gdsfactory._gdsf import kernel
from gdsfactory.typings import Layer

from qpdk import PDK
from qpdk.cells.transmon import flipmon_with_bbox
from qpdk.cells.tsv import tsv_transition_double_sided
from qpdk.helper import layerenum_to_tuple
from qpdk.tech import CHIP_LAYERS, LAYER, Chip
from qpdk.utils import apply_additive_metals, invert_mask_polarity

ADDITIVE_LAYERS = {
    layerenum_to_tuple(layer_enum) for layer_enum in (LAYER.M1_DRAW, LAYER.M2_DRAW)
}
TARGET_LAYERS = {
    layerenum_to_tuple(layer_enum) for layer_enum in (LAYER.M1_ETCH, LAYER.M2_ETCH)
}


def test_apply_additive_metals_m1_m2():
    """Check M1/M2 draw layers fold into their etch layers."""
    PDK.activate()

    c = Component()
    c << flipmon_with_bbox()

    polygons_before = c.get_polygons(by="tuple")
    assert ADDITIVE_LAYERS.issubset(polygons_before)
    additive_polygons_before = sum(
        len(polygons_before.get(layer, [])) for layer in ADDITIVE_LAYERS
    )
    assert additive_polygons_before > 0

    c = apply_additive_metals(c)

    polygons_after = c.get_polygons(by="tuple")
    assert not ADDITIVE_LAYERS.issubset(polygons_after)
    additive_polygons_after = sum(
        len(polygons_after.get(layer, [])) for layer in ADDITIVE_LAYERS
    )
    assert additive_polygons_after == 0

    assert TARGET_LAYERS.issubset(polygons_after)
    assert sum(len(polygons_after.get(layer, [])) for layer in TARGET_LAYERS) > 0


@pytest.mark.parametrize("chip", ["bottom", "top"])
def test_apply_additive_metals_backside(chip: Chip) -> None:
    """Backside draw shapes fold into the backside etch layer of each chip."""
    PDK.activate()
    layers = CHIP_LAYERS[chip]
    draw, etch = (
        layerenum_to_tuple(layers.back_draw),
        layerenum_to_tuple(layers.back_etch),
    )

    c = Component()
    c << tsv_transition_double_sided(chip=chip)
    assert {draw, etch} <= set(c.get_polygons(by="tuple"))

    polygons = apply_additive_metals(c).get_polygons(by="tuple")
    assert not polygons.get(draw)
    assert polygons.get(etch)


@pytest.mark.parametrize("chip", ["bottom", "top"])
def test_invert_mask_polarity_backside(chip: Chip) -> None:
    """Inversion swaps the backside draw and etch layers of each chip."""
    PDK.activate()
    layers = CHIP_LAYERS[chip]
    c = Component()
    c << tsv_transition_double_sided(chip=chip)
    dbu = c.kcl.dbu
    bounds = c.bbox()
    x0, y0 = (round(bounds.left / dbu), round(bounds.bottom / dbu))
    x1, y1 = (round(bounds.right / dbu), round(bounds.top / dbu))
    bbox = kernel.Region([kernel.Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])])

    def region(component: Component, layer: Layer) -> kernel.Region:
        """Return a flattened layer's geometry as a merged kernel region."""
        result = kernel.Region()
        for polygon in component.get_polygons(by="tuple").get(layer, []):
            points = [
                (round(float(x) / dbu), round(float(y) / dbu)) for x, y in polygon
            ]
            if len(points) > 1 and points[0] == points[-1]:
                points.pop()
            if len(points) >= 3:
                result.insert(kernel.Polygon(points))
        return result.merged()

    inverted = invert_mask_polarity(c)
    for draw, etch in (
        (layers.front_draw, layers.front_etch),
        (layers.back_draw, layers.back_etch),
    ):
        assert (region(inverted, draw) ^ (bbox - region(c, etch))).is_empty()
        assert (region(inverted, etch) ^ (bbox - region(c, draw))).is_empty()
    assert (region(inverted, layers.tsv) ^ region(c, layers.tsv)).is_empty()
