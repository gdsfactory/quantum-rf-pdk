"""Flip-chip and TSV FEM region extraction tests for gdsfactory 10."""

from __future__ import annotations

import math
from typing import Literal

import gdsfactory as gf
import klayout.db as kdb
import pytest

from qpdk import LAYER
from qpdk.simulation import (
    FLIP_CHIP_FEM_LAYERS,
    TSV_FEM_LAYERS,
    to_flip_chip_regions,
    to_tsv_regions,
)

Chip = Literal["bottom", "top"]


def _layer(layer: gf.typings.LayerSpec) -> tuple[int, int]:
    """Resolve a QPDK layer specification to a GDS layer and datatype pair."""
    return LAYER.get_layer_tuple(layer)


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    """Return counter-clockwise corners of an axis-aligned rectangle."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _circle(
    cx: float, cy: float, radius: float, points: int = 64
) -> list[tuple[float, float]]:
    """Return a regular polygon approximating a centred circle."""
    return [
        (
            cx + radius * math.cos(2 * math.pi * i / points),
            cy + radius * math.sin(2 * math.pi * i / points),
        )
        for i in range(points)
    ]


def _layer_region(component: gf.Component, layer: tuple[int, int]) -> kdb.Region:
    """Return a layer's flattened geometry as a merged KLayout region."""
    dbu = float(component.kcl.dbu)
    region = kdb.Region()
    polygons = component.get_polygons(merge=False, by="tuple", layers=[layer]).get(
        layer, []
    )
    for polygon in polygons:
        points = [
            kdb.Point(round(float(x) / dbu), round(float(y) / dbu)) for x, y in polygon
        ]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        region.insert(kdb.Polygon(points))
    return region.merged()


def _box_region(
    component: gf.Component, x0: float, y0: float, x1: float, y1: float
) -> kdb.Region:
    """Return a box in micrometres as a KLayout region in component units."""
    return kdb.Region(kdb.DBox(x0, y0, x1, y1).to_itype(float(component.kcl.dbu)))


def _assert_same_region(actual: kdb.Region, expected: kdb.Region) -> None:
    """Check that two KLayout regions cover the same geometry."""
    assert (actual - expected).is_empty()
    assert (expected - actual).is_empty()


def _flip_chip_layout(
    bump_centers: tuple[tuple[float, float], ...] = ((25.0, 25.0), (75.0, 75.0)),
) -> gf.Component:
    """Return a two-chip layout with split M1 and M2 pads and bumps."""
    component = gf.Component()
    component.add_polygon(_rect(0.0, 0.0, 100.0, 100.0), layer=_layer(LAYER.SIM_AREA))
    component.add_polygon(_rect(48.0, 0.0, 52.0, 100.0), layer=_layer(LAYER.M1_ETCH))
    component.add_polygon(_rect(0.0, 48.0, 100.0, 52.0), layer=_layer(LAYER.M2_ETCH))
    component.add_polygon(_rect(45.0, 10.0, 55.0, 20.0), layer=_layer(LAYER.M1_DRAW))
    component.add_polygon(_rect(10.0, 45.0, 20.0, 55.0), layer=_layer(LAYER.M2_DRAW))
    for x, y in bump_centers:
        component.add_polygon(_circle(x, y, 5.0), layer=_layer(LAYER.IND))
    component.add_port(
        name="o1",
        center=(0.0, 25.0),
        width=10.0,
        orientation=0.0,
        layer=_layer(LAYER.M1_DRAW),
        port_type="electrical",
    )
    component.add_port(
        name="o2",
        center=(100.0, 75.0),
        width=10.0,
        orientation=180.0,
        layer=_layer(LAYER.M2_DRAW),
        port_type="electrical",
    )
    return component


_CHIP_MASKS: dict[str, dict[str, tuple[int, int]]] = {
    "bottom": {
        "front_draw": _layer(LAYER.M1_DRAW),
        "front_etch": _layer(LAYER.M1_ETCH),
        "back_draw": _layer(LAYER.MB_DRAW),
        "back_etch": _layer(LAYER.MB_ETCH),
        "tsv": _layer(LAYER.TSV),
    },
    "top": {
        "front_draw": _layer(LAYER.M2_DRAW),
        "front_etch": _layer(LAYER.M2_ETCH),
        "back_draw": _layer(LAYER.MB2_DRAW),
        "back_etch": _layer(LAYER.MB2_ETCH),
        "tsv": _layer(LAYER.TSV2),
    },
}


def _tsv_layout(
    chip: Chip,
    *,
    via_rects: tuple[tuple[float, float, float, float], ...] | None = None,
) -> gf.Component:
    """Return a double-sided layout with separated front and back pads."""
    masks = _CHIP_MASKS[chip]
    if via_rects is None:
        via_rects = ((20.0, 20.0, 30.0, 30.0), (70.0, 70.0, 80.0, 80.0))
    component = gf.Component()
    component.add_polygon(_rect(0.0, 0.0, 100.0, 100.0), layer=_layer(LAYER.SIM_AREA))
    component.add_polygon(_rect(48.0, 0.0, 52.0, 100.0), layer=masks["front_etch"])
    component.add_polygon(_rect(0.0, 48.0, 100.0, 52.0), layer=masks["back_etch"])
    component.add_polygon(_rect(45.0, 10.0, 55.0, 20.0), layer=masks["front_draw"])
    component.add_polygon(_rect(10.0, 45.0, 20.0, 55.0), layer=masks["back_draw"])
    for x0, y0, x1, y1 in via_rects:
        component.add_polygon(_rect(x0, y0, x1, y1), layer=masks["tsv"])
    component.add_port(
        name="o1",
        center=(0.0, 25.0),
        width=10.0,
        orientation=0.0,
        layer=masks["front_draw"],
        port_type="electrical",
    )
    component.add_port(
        name="o2",
        center=(100.0, 75.0),
        width=10.0,
        orientation=180.0,
        layer=masks["back_draw"],
        port_type="electrical",
    )
    return component


def test_fem_vertical_layers_do_not_collide_with_mask_layers() -> None:
    """Check that vertical FEM region layers avoid all mask layers."""
    mask_layers = {tuple(layer) for layer in dict(LAYER.items()).values()}
    assert mask_layers
    for fem_layers in (FLIP_CHIP_FEM_LAYERS, TSV_FEM_LAYERS):
        for name, layer in fem_layers.items():
            assert tuple(layer) not in mask_layers, f"{name} collides with a mask layer"


def test_to_flip_chip_regions_extracts_both_chips_and_ports() -> None:
    """Check both flip-chip metal levels, substrates, bumps, and ports."""
    component = _flip_chip_layout()
    regions = to_flip_chip_regions(component)

    assert len(regions.insts) == 0
    assert set(regions.ports.names()) == {"o1", "o2"}
    for name in ("o1", "o2"):
        source = component.ports[name]
        port = regions.ports[name]
        assert port.center == pytest.approx(source.center)
        assert port.orientation == pytest.approx(source.orientation)
        assert port.width == pytest.approx(source.width)
        assert tuple(port.layer) == tuple(source.layer)

    dbu = float(regions.kcl.dbu)
    sim = _box_region(regions, 0.0, 0.0, 100.0, 100.0)
    for name in ("SUBSTRATE", "VACUUM", "SUBSTRATE_TOP"):
        _assert_same_region(_layer_region(regions, FLIP_CHIP_FEM_LAYERS[name]), sim)

    m1 = _layer_region(regions, FLIP_CHIP_FEM_LAYERS["M1"])
    m2 = _layer_region(regions, FLIP_CHIP_FEM_LAYERS["M2"])
    assert m1.area() * dbu**2 == pytest.approx(9640.0)
    assert m2.area() * dbu**2 == pytest.approx(9640.0)
    assert m1.interacting(_box_region(regions, 49.5, 49.5, 50.5, 50.5)).is_empty()
    assert not m1.interacting(_box_region(regions, 49.5, 14.5, 50.5, 15.5)).is_empty()
    assert not m1.interacting(_box_region(regions, 24.5, 24.5, 25.5, 25.5)).is_empty()
    assert m2.interacting(_box_region(regions, 74.5, 49.5, 75.5, 50.5)).is_empty()
    assert not m2.interacting(_box_region(regions, 14.5, 49.5, 15.5, 50.5)).is_empty()
    assert not m2.interacting(_box_region(regions, 74.5, 74.5, 75.5, 75.5)).is_empty()

    bumps = _layer_region(regions, FLIP_CHIP_FEM_LAYERS["BUMP"])
    assert bumps.count() == 2
    expected_bump_area = 2 * 0.5 * 64 * 5.0**2 * math.sin(2 * math.pi / 64)
    assert bumps.area() * dbu**2 == pytest.approx(expected_bump_area, rel=1e-3)
    assert (bumps - m1).is_empty()
    assert (bumps - m2).is_empty()


def test_to_flip_chip_regions_detects_off_metal_bump() -> None:
    """Check a bump in an M1 etched gap is visibly outside its conductor."""
    component = _flip_chip_layout(
        bump_centers=((25.0, 25.0), (50.0, 35.0)),
    )
    regions = to_flip_chip_regions(component)
    bumps = _layer_region(regions, FLIP_CHIP_FEM_LAYERS["BUMP"])
    m1 = _layer_region(regions, FLIP_CHIP_FEM_LAYERS["M1"])
    m2 = _layer_region(regions, FLIP_CHIP_FEM_LAYERS["M2"])

    assert not (bumps - m1).is_empty()
    assert (bumps - m2).is_empty()


def test_to_flip_chip_regions_clips_bumps_to_sim_area() -> None:
    """Check that indium bumps are clipped to the simulation area."""
    component = gf.Component()
    component.add_polygon(_rect(0.0, 0.0, 100.0, 100.0), layer=_layer(LAYER.SIM_AREA))
    component.add_polygon(_rect(10.0, 10.0, 20.0, 20.0), layer=_layer(LAYER.M1_DRAW))
    component.add_polygon(_rect(10.0, 10.0, 20.0, 20.0), layer=_layer(LAYER.M2_DRAW))
    component.add_polygon(_rect(90.0, 40.0, 110.0, 60.0), layer=_layer(LAYER.IND))
    regions = to_flip_chip_regions(component)
    bumps = _layer_region(regions, FLIP_CHIP_FEM_LAYERS["BUMP"])
    _assert_same_region(bumps, _box_region(regions, 90.0, 40.0, 100.0, 60.0))


def test_to_flip_chip_regions_rejects_unsupported_layer() -> None:
    """Check that an unsupported fabrication mask is rejected by name."""
    component = gf.Component()
    component.add_polygon(_rect(0.0, 0.0, 100.0, 100.0), layer=_layer(LAYER.AB_DRAW))
    with pytest.raises(ValueError, match="AB_DRAW"):
        to_flip_chip_regions(component)


def test_to_flip_chip_regions_requires_sim_area() -> None:
    """Check that a layout without SIM_AREA fails instead of being empty."""
    component = gf.Component()
    component.add_polygon(_rect(0.0, 0.0, 10.0, 10.0), layer=_layer(LAYER.M1_DRAW))
    with pytest.raises(ValueError, match="no SIM_AREA"):
        to_flip_chip_regions(component)


@pytest.mark.parametrize(
    ("present_etch", "missing_name"),
    [(LAYER.M1_ETCH, "M2"), (LAYER.M2_ETCH, "M1")],
)
def test_to_flip_chip_regions_requires_both_metal_levels(
    present_etch: gf.typings.LayerSpec, missing_name: str
) -> None:
    """Check that a metal level with no etch or draw shapes is rejected."""
    component = gf.Component()
    component.add_polygon(_rect(0.0, 0.0, 100.0, 100.0), layer=_layer(LAYER.SIM_AREA))
    component.add_polygon(_rect(40.0, 40.0, 60.0, 60.0), layer=_layer(present_etch))
    with pytest.raises(ValueError, match=f"metal level {missing_name}"):
        to_flip_chip_regions(component)


@pytest.mark.parametrize("level", ["M1", "M2"])
def test_to_flip_chip_regions_rejects_fully_etched_metal(level: str) -> None:
    """Check that a fully etched metal level fails loudly."""
    component = gf.Component()
    target_etch = LAYER.M1_ETCH if level == "M1" else LAYER.M2_ETCH
    other_etch = LAYER.M2_ETCH if level == "M1" else LAYER.M1_ETCH
    component.add_polygon(_rect(0.0, 0.0, 100.0, 100.0), layer=_layer(LAYER.SIM_AREA))
    component.add_polygon(_rect(0.0, 0.0, 100.0, 100.0), layer=_layer(target_etch))
    component.add_polygon(_rect(40.0, 40.0, 60.0, 60.0), layer=_layer(other_etch))
    component.add_polygon(_rect(40.0, 40.0, 60.0, 60.0), layer=_layer(LAYER.IND))
    with pytest.raises(ValueError, match=f"metal level {level} is fully etched away"):
        to_flip_chip_regions(component)


@pytest.mark.parametrize(
    "bumps",
    [(), ((110.0, 110.0, 120.0, 120.0),)],
    ids=["none", "outside_sim_area"],
)
def test_to_flip_chip_regions_requires_bumps(
    bumps: tuple[tuple[float, float, float, float], ...],
) -> None:
    """Check that missing or out-of-area indium bumps are rejected."""
    component = gf.Component()
    component.add_polygon(_rect(0.0, 0.0, 100.0, 100.0), layer=_layer(LAYER.SIM_AREA))
    component.add_polygon(_rect(40.0, 40.0, 60.0, 60.0), layer=_layer(LAYER.M1_ETCH))
    component.add_polygon(_rect(40.0, 40.0, 60.0, 60.0), layer=_layer(LAYER.M2_ETCH))
    for x0, y0, x1, y1 in bumps:
        component.add_polygon(_rect(x0, y0, x1, y1), layer=_layer(LAYER.IND))
    with pytest.raises(ValueError, match="no indium bumps"):
        to_flip_chip_regions(component)


@pytest.mark.parametrize("chip", ["bottom", "top"])
def test_to_tsv_regions_extracts_both_faces_and_ports(chip: Chip) -> None:
    """Check both chips' front/back metal, substrate, TSVs, and ports."""
    component = _tsv_layout(chip)
    regions = to_tsv_regions(component, chip=chip)

    assert len(regions.insts) == 0
    assert set(regions.ports.names()) == {"o1", "o2"}
    for name in ("o1", "o2"):
        source = component.ports[name]
        port = regions.ports[name]
        assert port.center == pytest.approx(source.center)
        assert port.orientation == pytest.approx(source.orientation)
        assert port.width == pytest.approx(source.width)
        assert tuple(port.layer) == tuple(source.layer)

    dbu = float(regions.kcl.dbu)
    sim = _box_region(regions, 0.0, 0.0, 100.0, 100.0)
    for name in ("VACUUM_BOTTOM", "SUBSTRATE", "VACUUM"):
        _assert_same_region(_layer_region(regions, TSV_FEM_LAYERS[name]), sim)

    m1 = _layer_region(regions, TSV_FEM_LAYERS["M1"])
    mb = _layer_region(regions, TSV_FEM_LAYERS["MB"])
    assert m1.area() * dbu**2 == pytest.approx(9640.0)
    assert mb.area() * dbu**2 == pytest.approx(9640.0)
    assert m1.interacting(_box_region(regions, 49.5, 49.5, 50.5, 50.5)).is_empty()
    assert not m1.interacting(_box_region(regions, 49.5, 14.5, 50.5, 15.5)).is_empty()
    assert mb.interacting(_box_region(regions, 74.5, 49.5, 75.5, 50.5)).is_empty()
    assert not mb.interacting(_box_region(regions, 14.5, 49.5, 15.5, 50.5)).is_empty()

    tsv = _layer_region(regions, TSV_FEM_LAYERS["TSV"])
    assert tsv.count() == 2
    assert tsv.area() * dbu**2 == pytest.approx(200.0)
    assert (tsv - m1).is_empty()
    assert (tsv - mb).is_empty()


@pytest.mark.parametrize("chip", ["bottom", "top"])
def test_to_tsv_regions_detects_off_pad_via(chip: Chip) -> None:
    """Check a via in the front etched slot is visibly off the front metal."""
    component = _tsv_layout(
        chip,
        via_rects=((20.0, 20.0, 30.0, 30.0), (49.0, 60.0, 51.0, 70.0)),
    )
    regions = to_tsv_regions(component, chip=chip)
    tsv = _layer_region(regions, TSV_FEM_LAYERS["TSV"])
    m1 = _layer_region(regions, TSV_FEM_LAYERS["M1"])
    mb = _layer_region(regions, TSV_FEM_LAYERS["MB"])

    assert not (tsv - m1).is_empty()
    assert (tsv - mb).is_empty()


@pytest.mark.parametrize("chip", ["bottom", "top"])
def test_to_tsv_regions_clips_vias_to_sim_area(chip: Chip) -> None:
    """Check that TSVs are clipped to the simulation area."""
    component = _tsv_layout(
        chip,
        via_rects=((90.0, 90.0, 110.0, 110.0),),
    )
    regions = to_tsv_regions(component, chip=chip)
    tsv = _layer_region(regions, TSV_FEM_LAYERS["TSV"])
    _assert_same_region(tsv, _box_region(regions, 90.0, 90.0, 100.0, 100.0))


@pytest.mark.parametrize("chip", ["bottom", "top"])
def test_to_tsv_regions_requires_sim_area(chip: Chip) -> None:
    """Check that a layout without SIM_AREA fails instead of being empty."""
    component = gf.Component()
    component.add_polygon(
        _rect(0.0, 0.0, 10.0, 10.0),
        layer=_CHIP_MASKS[chip]["front_etch"],
    )
    with pytest.raises(ValueError, match="no SIM_AREA"):
        to_tsv_regions(component, chip=chip)


@pytest.mark.parametrize(
    ("chip", "front_etch", "missing_name"),
    [
        ("bottom", LAYER.M1_ETCH, "MB"),
        ("top", LAYER.M2_ETCH, "MB2"),
    ],
)
def test_to_tsv_regions_requires_backside_metal(
    chip: Chip, front_etch: gf.typings.LayerSpec, missing_name: str
) -> None:
    """Check that a missing backside metal level is rejected by name."""
    component = gf.Component()
    component.add_polygon(_rect(0.0, 0.0, 100.0, 100.0), layer=_layer(LAYER.SIM_AREA))
    component.add_polygon(_rect(40.0, 40.0, 60.0, 60.0), layer=_layer(front_etch))
    with pytest.raises(ValueError, match=f"metal level {missing_name}"):
        to_tsv_regions(component, chip=chip)


@pytest.mark.parametrize(
    ("layout_chip", "convert_chip", "missing_name"),
    [("top", "bottom", "M1"), ("bottom", "top", "M2")],
)
def test_to_tsv_regions_reads_only_its_chip(
    layout_chip: Chip, convert_chip: Chip, missing_name: str
) -> None:
    """Check that converting the wrong chip fails instead of returning planes."""
    component = _tsv_layout(layout_chip)
    with pytest.raises(ValueError, match=f"metal level {missing_name}"):
        to_tsv_regions(component, chip=convert_chip)


@pytest.mark.parametrize("chip", ["bottom", "top"])
def test_to_tsv_regions_requires_tsvs(chip: Chip) -> None:
    """Check that layouts without TSVs inside SIM_AREA are rejected."""
    component = _tsv_layout(chip, via_rects=())
    with pytest.raises(ValueError, match="no TSVs"):
        to_tsv_regions(component, chip=chip)


@pytest.mark.parametrize("chip", ["bottom", "top"])
def test_to_tsv_regions_requires_tsvs_in_sim_area(chip: Chip) -> None:
    """Check that TSVs outside SIM_AREA do not count as connecting vias."""
    component = _tsv_layout(chip, via_rects=((110.0, 110.0, 120.0, 120.0),))
    with pytest.raises(ValueError, match="no TSVs in the simulation area"):
        to_tsv_regions(component, chip=chip)
