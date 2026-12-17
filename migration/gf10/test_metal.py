"""Tests for positive metal layout preparation on gdsfactory 10.

These check the public :func:`qpdk.simulation.layout.prepare_metal_layout`
against the gdsfactory 9 mask-to-metal semantics through independent KLayout
GDS readback. They do not run a field solver.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import gdsfactory as gf
import klayout.db as kdb
import pytest

import qpdk
from qpdk.simulation.layout import prepare_metal_layout

M1_DRAW = (1, 0)
M1_ETCH = (1, 1)
M2_DRAW = (2, 0)
M2_ETCH = (2, 1)
MB_DRAW = (3, 0)
MB_ETCH = (3, 1)
MB2_DRAW = (4, 0)
MB2_ETCH = (4, 1)
AB_DRAW = (10, 0)
JJ_AREA = (20, 0)
WG = (102, 0)
SIM_AREA = (98, 0)

METAL_PAIRS = (
    (M1_DRAW, M1_ETCH),
    (MB_DRAW, MB_ETCH),
    (M2_DRAW, M2_ETCH),
    (MB2_DRAW, MB2_ETCH),
)
ETCH_LAYERS = {M1_ETCH, M2_ETCH, MB_ETCH, MB2_ETCH}
NON_METADATA_LAYERS = {
    M1_DRAW,
    M1_ETCH,
    M2_DRAW,
    M2_ETCH,
    MB_DRAW,
    MB_ETCH,
    MB2_DRAW,
    MB2_ETCH,
    AB_DRAW,
    (10, 1),
    (40, 0),
    (40, 1),
    JJ_AREA,
    (20, 1),
    (21, 0),
    (22, 0),
    (23, 0),
    (24, 0),
    (26, 0),
    (27, 0),
    (30, 0),
    (31, 0),
    (32, 0),
    (70, 0),
    (80, 0),
    (81, 0),
    (25, 0),
}


@pytest.fixture
def gds_store(tmp_path: Path) -> Iterator[Path]:
    """Open a temporary v10 store for GDS export and restore the previous one."""
    previous = gf.store_path()
    gf.open_store(tmp_path / "store.gdsf")
    try:
        yield tmp_path
    finally:
        gf.open_store(previous)


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    """Return the corner points of an axis-aligned rectangle."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _write_gds(component: gf.Component, path: Path) -> Path:
    """Write geometry-only GDS for independent KLayout readback."""
    return Path(component.write_gds(path, with_metadata=False))


def _read_layers(
    path: Path,
) -> tuple[float, dict[tuple[int, int], kdb.Region]]:
    """Return the DBU and flattened KLayout regions per layer of a GDS file."""
    layout = kdb.Layout()
    layout.read(str(path))
    tops = layout.top_cells()
    assert len(tops) == 1, f"{path}: expected one top cell, found {len(tops)}"
    top = tops[0]
    regions: dict[tuple[int, int], kdb.Region] = {}
    for layer_index in layout.layer_indexes():
        info = layout.get_info(layer_index)
        regions[info.layer, info.datatype] = kdb.Region(
            top.begin_shapes_rec(layer_index)
        ).flatten()
    return layout.dbu, regions


def _nonempty(
    regions: dict[tuple[int, int], kdb.Region],
) -> dict[tuple[int, int], kdb.Region]:
    """Drop empty layers from a readback region mapping."""
    return {layer: region for layer, region in regions.items() if not region.is_empty()}


def _area_um2(region: kdb.Region, dbu: float) -> float:
    """Return a KLayout region area in square microns."""
    return region.area() * dbu * dbu


def _bounds_um(region: kdb.Region, dbu: float) -> tuple[float, float, float, float]:
    """Return a KLayout region bounding box in microns."""
    box = region.bbox()
    return (
        box.left * dbu,
        box.bottom * dbu,
        box.right * dbu,
        box.top * dbu,
    )


def _probe(region: kdb.Region, x: float, y: float, dbu: float) -> bool:
    """Return whether a micron point falls inside a KLayout region."""
    ix = round(x / dbu)
    iy = round(y / dbu)
    return not (region & kdb.Region(kdb.Box(ix, iy, ix + 1, iy + 1))).is_empty()


def _assert_same_ports(source: gf.Component, prepared: gf.Component) -> None:
    """Check every source port survives preparation unchanged."""
    assert set(prepared.ports.names()) == set(source.ports.names())
    for name in source.ports.names():
        src = source.ports[name]
        got = prepared.ports[name]
        assert got.center == pytest.approx(src.center)
        assert got.width == pytest.approx(src.width)
        assert got.orientation == pytest.approx(src.orientation)
        assert tuple(got.layer) == tuple(src.layer)
        assert got.port_type == src.port_type
        assert got.domain == src.domain


def _reference_prepare(
    regions: dict[tuple[int, int], kdb.Region],
    dbu: float,
    *,
    margin_draw: float = 0.0,
    margin_etch: float = 0.0,
) -> dict[tuple[int, int], kdb.Region]:
    """Compute the v9 metal preparation semantics with KLayout regions."""
    current = {
        layer: region.dup()
        for layer, region in regions.items()
        if not region.is_empty()
    }

    def overall_bbox() -> kdb.Box:
        """Return the bounding box of every shape in the current layers."""
        combined = kdb.Region()
        for region in current.values():
            combined.insert(region)
        return combined.bbox()

    def add_margin(margins: dict[tuple[int, int], float]) -> None:
        """Add a bbox frame on each present margined layer."""
        nonlocal current
        bbox = overall_bbox()
        updated = {layer: region.dup() for layer, region in current.items()}
        for layer, margin in margins.items():
            if layer not in updated or updated[layer].is_empty():
                continue
            margin_dbu = int(margin / dbu)
            if margin_dbu <= 0:
                continue
            outer = kdb.Region(
                kdb.Box(
                    bbox.left - margin_dbu,
                    bbox.bottom - margin_dbu,
                    bbox.right + margin_dbu,
                    bbox.top + margin_dbu,
                )
            )
            frame = outer - kdb.Region(bbox)
            updated[layer] = (updated[layer] + frame).merged()
        current = updated

    if margin_etch > 0.0:
        add_margin({M1_ETCH: margin_etch, M2_ETCH: margin_etch})

    for additive, etch in METAL_PAIRS:
        additive_region = current.get(additive, kdb.Region())
        etch_region = current.get(etch, kdb.Region())
        if additive_region.is_empty() and etch_region.is_empty():
            continue
        etch_only = (etch_region - additive_region).merged()
        current.pop(additive, None)
        if etch_only.is_empty():
            current.pop(etch, None)
        else:
            current[etch] = etch_only

    bbox = overall_bbox()
    bbox_region = kdb.Region(bbox)
    affected = {layer for pair in METAL_PAIRS for layer in pair}
    inverted: dict[tuple[int, int], kdb.Region] = {}
    for additive, etch in METAL_PAIRS:
        additive_region = current.get(additive, kdb.Region())
        etch_region = current.get(etch, kdb.Region())
        if additive_region.is_empty() and etch_region.is_empty():
            continue
        new_draw = (bbox_region - etch_region).merged()
        new_etch = (bbox_region - additive_region).merged()
        if not new_draw.is_empty():
            inverted[additive] = new_draw
        if not new_etch.is_empty():
            inverted[etch] = new_etch
    for layer, region in current.items():
        if layer not in affected and not region.is_empty():
            inverted[layer] = region.dup()
    current = inverted

    if margin_draw > 0.0:
        add_margin({M1_DRAW: margin_draw, M2_DRAW: margin_draw})

    return {
        layer: region
        for layer, region in current.items()
        if layer in NON_METADATA_LAYERS
        and layer not in ETCH_LAYERS
        and not region.is_empty()
    }


def test_straight_cpw_trace_gaps_and_ground(gds_store: Path) -> None:
    """A straight CPW keeps its trace, removes gaps, and adds ground by margin."""
    source = qpdk.cells.straight(length=200.0)
    plain = prepare_metal_layout(source, name="cpw_plain")
    grounded = prepare_metal_layout(source, margin_draw=50.0, name="cpw_grounded")

    plain_dbu, plain_regions = _read_layers(
        _write_gds(plain, gds_store / "cpw_plain.gds")
    )
    plain_layers = _nonempty(plain_regions)
    assert set(plain_layers) == {M1_DRAW}
    assert _area_um2(plain_layers[M1_DRAW], plain_dbu) == pytest.approx(200.0 * 10.0)
    assert _bounds_um(plain_layers[M1_DRAW], plain_dbu) == pytest.approx((
        0.0,
        -5.0,
        200.0,
        5.0,
    ))
    assert _probe(plain_layers[M1_DRAW], 100.0, 0.0, plain_dbu)
    assert not _probe(plain_layers[M1_DRAW], 100.0, 8.0, plain_dbu)

    grounded_dbu, grounded_regions = _read_layers(
        _write_gds(grounded, gds_store / "cpw_grounded.gds")
    )
    grounded_layers = _nonempty(grounded_regions)
    assert set(grounded_layers) == {M1_DRAW}
    metal = grounded_layers[M1_DRAW]
    assert _area_um2(metal, grounded_dbu) == pytest.approx(300.0 * 122.0 - 2400.0)
    assert _bounds_um(metal, grounded_dbu) == pytest.approx((-50.0, -61.0, 250.0, 61.0))
    for point in (
        (100.0, 0.0),
        (100.0, 40.0),
        (100.0, -40.0),
        (-40.0, 0.0),
        (240.0, 0.0),
    ):
        assert _probe(metal, *point, grounded_dbu), point
    for point in (
        (100.0, 8.0),
        (100.0, -8.0),
        (-60.0, 0.0),
        (260.0, 0.0),
        (100.0, 65.0),
    ):
        assert not _probe(metal, *point, grounded_dbu), point

    _assert_same_ports(source, plain)
    _assert_same_ports(source, grounded)
    assert grounded.name == "cpw_grounded"
    assert source.area(M1_DRAW) == pytest.approx(2000.0)
    assert source.area(M1_ETCH) == pytest.approx(2400.0)
    assert source.area(WG) == pytest.approx(2000.0)


def test_margin_etch_widens_gap_and_grows_bounds(gds_store: Path) -> None:
    """An etch margin widens the CPW gap and the draw margin grows those bounds."""
    source = qpdk.cells.straight(length=200.0)
    plain = prepare_metal_layout(source, margin_draw=50.0, name="plain_etch_margin")
    widened = prepare_metal_layout(
        source, margin_draw=50.0, margin_etch=2.0, name="widened_etch_margin"
    )

    plain_dbu, plain_regions = _read_layers(
        _write_gds(plain, gds_store / "plain_etch_margin.gds")
    )
    widened_dbu, widened_regions = _read_layers(
        _write_gds(widened, gds_store / "widened_etch_margin.gds")
    )
    plain_metal = _nonempty(plain_regions)[M1_DRAW]
    widened_metal = _nonempty(widened_regions)[M1_DRAW]

    assert _area_um2(plain_metal, plain_dbu) == pytest.approx(300.0 * 122.0 - 2400.0)
    assert _bounds_um(plain_metal, plain_dbu) == pytest.approx((
        -50.0,
        -61.0,
        250.0,
        61.0,
    ))
    assert _area_um2(widened_metal, widened_dbu) == pytest.approx(35000.0)
    assert _bounds_um(widened_metal, widened_dbu) == pytest.approx((
        -52.0,
        -63.0,
        252.0,
        63.0,
    ))

    assert _probe(plain_metal, 100.0, 12.0, plain_dbu)
    assert not _probe(widened_metal, 100.0, 12.0, widened_dbu)
    assert _probe(plain_metal, 100.0, -12.0, plain_dbu)
    assert not _probe(widened_metal, 100.0, -12.0, widened_dbu)
    assert _probe(widened_metal, 100.0, 0.0, widened_dbu)
    assert _probe(widened_metal, 100.0, 20.0, widened_dbu)
    assert not _probe(widened_metal, 100.0, 8.0, widened_dbu)


def test_launcher_prepared_geometry_and_ports(gds_store: Path) -> None:
    """The launcher taper converts to positive metal with its ports preserved."""
    source = qpdk.cells.launcher()
    margin = 25.0
    prepared = prepare_metal_layout(source, margin_draw=margin, name="launcher_metal")

    _assert_same_ports(source, prepared)
    assert set(prepared.ports.names()) == {"o1", "waveport"}
    assert prepared.name == "launcher_metal"

    dbu, regions = _read_layers(_write_gds(prepared, gds_store / "launcher_metal.gds"))
    layers = _nonempty(regions)
    assert set(layers) == {M1_DRAW}
    metal = layers[M1_DRAW]

    etch_area = 2.0 * 110.0 * 200.0 + 100.0 * (110.0 + 6.0)
    expanded_area = (300.0 + 2.0 * margin) * (420.0 + 2.0 * margin)
    assert _area_um2(metal, dbu) == pytest.approx(expanded_area - etch_area)
    assert _bounds_um(metal, dbu) == pytest.approx((-25.0, -235.0, 325.0, 235.0))

    source_dbu, source_regions = _read_layers(
        _write_gds(source, gds_store / "launcher_source.gds")
    )
    expected = _reference_prepare(source_regions, source_dbu, margin_draw=margin)
    assert set(expected) == {M1_DRAW}
    assert _area_um2(metal, dbu) == pytest.approx(
        _area_um2(expected[M1_DRAW], source_dbu)
    )
    assert _bounds_um(metal, dbu) == pytest.approx(
        _bounds_um(expected[M1_DRAW], source_dbu)
    )

    for point in (
        (100.0, 0.0),
        (250.0, 0.0),
        (285.0, 0.0),
        (100.0, 220.0),
        (-10.0, 0.0),
        (310.0, 0.0),
    ):
        assert _probe(metal, *point, dbu), point
    for point in (
        (100.0, 150.0),
        (100.0, -150.0),
        (250.0, 80.0),
        (285.0, 30.0),
        (100.0, 240.0),
        (-30.0, 0.0),
        (330.0, 0.0),
    ):
        assert not _probe(metal, *point, dbu), point


def test_custom_bounds_stack_and_metadata_layers(gds_store: Path) -> None:
    """Custom bounds, all metal pairs and metadata filtering match v9."""
    source = gf.Component("custom_stack")
    source.add_polygon(_rect(-30.0, -25.0, 50.0, 45.0), layer=WG)
    source.add_polygon(_rect(-10.0, -10.0, 10.0, 10.0), layer=SIM_AREA)
    source.add_polygon(_rect(-25.0, -20.0, -15.0, -10.0), layer=AB_DRAW)
    source.add_polygon(_rect(40.0, 30.0, 48.0, 40.0), layer=JJ_AREA)
    source.add_polygon(_rect(-20.0, -15.0, 20.0, 25.0), layer=M1_ETCH)
    source.add_polygon(_rect(-5.0, -5.0, 5.0, 5.0), layer=M1_DRAW)
    source.add_polygon(_rect(25.0, 10.0, 45.0, 35.0), layer=M2_ETCH)
    source.add_polygon(_rect(-25.0, -20.0, -15.0, -10.0), layer=MB_ETCH)
    source.add_polygon(_rect(35.0, -20.0, 45.0, -10.0), layer=MB2_ETCH)
    source.add_port(
        "feed",
        center=(-30.0, 0.0),
        width=10.0,
        orientation=180.0,
        layer=M1_DRAW,
        port_type="electrical",
    )

    source_dbu, source_regions = _read_layers(
        _write_gds(source, gds_store / "custom_stack_source.gds")
    )
    expected = _reference_prepare(
        source_regions,
        source_dbu,
        margin_draw=7.0,
        margin_etch=3.0,
    )
    prepared = prepare_metal_layout(
        source, margin_draw=7.0, margin_etch=3.0, name="custom_stack_metal"
    )
    _assert_same_ports(source, prepared)
    assert prepared.name == "custom_stack_metal"

    dbu, regions = _read_layers(
        _write_gds(prepared, gds_store / "custom_stack_metal.gds")
    )
    got = _nonempty(regions)
    assert (
        set(got)
        == set(expected)
        == {
            M1_DRAW,
            M2_DRAW,
            MB_DRAW,
            MB2_DRAW,
            AB_DRAW,
            JJ_AREA,
        }
    )
    for layer in sorted(expected):
        assert _area_um2(got[layer], dbu) == pytest.approx(
            _area_um2(expected[layer], dbu)
        )
        assert _bounds_um(got[layer], dbu) == pytest.approx(
            _bounds_um(expected[layer], dbu)
        )
        assert (got[layer] ^ expected[layer]).area() == 0

    m1 = got[M1_DRAW]
    assert _probe(m1, 0.0, 0.0, dbu)
    assert not _probe(m1, 10.0, 10.0, dbu)
    assert _probe(m1, -25.0, 0.0, dbu)
    assert not _probe(m1, -32.0, 0.0, dbu)
    assert _probe(m1, -36.0, 0.0, dbu)
    assert not _probe(m1, 0.0, -26.5, dbu)
    assert _probe(m1, 0.0, -30.0, dbu)

    m2 = got[M2_DRAW]
    assert not _probe(m2, 35.0, 20.0, dbu)
    assert _probe(m2, 0.0, 20.0, dbu)
    assert not _probe(m2, -32.0, 0.0, dbu)
    assert _probe(m2, -36.0, 0.0, dbu)

    for backside, hole in ((MB_DRAW, (-20.0, -15.0)), (MB2_DRAW, (40.0, -15.0))):
        assert not _probe(got[backside], *hole, dbu)
        assert _probe(got[backside], -32.0, 0.0, dbu)
        assert not _probe(got[backside], -36.0, 0.0, dbu)

    assert _area_um2(got[AB_DRAW], dbu) == pytest.approx(100.0)
    assert _bounds_um(got[AB_DRAW], dbu) == pytest.approx((-25.0, -20.0, -15.0, -10.0))
    assert _area_um2(got[JJ_AREA], dbu) == pytest.approx(80.0)
    assert _bounds_um(got[JJ_AREA], dbu) == pytest.approx((40.0, 30.0, 48.0, 40.0))


def test_draw_only_pair_is_dropped(gds_store: Path) -> None:
    """A metal pair with draw but no etch contributes no prepared metal."""
    source = gf.Component("draw_only_pair")
    source.add_polygon(_rect(0.0, 0.0, 20.0, 10.0), layer=M2_DRAW)

    prepared = prepare_metal_layout(source, name="draw_only_metal")
    assert prepared.name == "draw_only_metal"
    assert not prepared.get_polygons(by="tuple")
    dbu, regions = _read_layers(_write_gds(prepared, gds_store / "draw_only_metal.gds"))
    assert _nonempty(regions) == {}
    assert dbu == pytest.approx(source.kcl.dbu)


def test_flipmon_with_bbox_ring_triangle_is_physical(gds_store: Path) -> None:
    """The v10 flipmon ring's 357 nm² source triangle is real prepared metal."""
    source = qpdk.cells.flipmon_with_bbox()
    source_dbu, source_regions = _read_layers(
        _write_gds(source, gds_store / "flipmon_source.gds")
    )
    source_layers = _nonempty(source_regions)
    triangle = kdb.Region(
        kdb.Polygon([
            kdb.Point(-118075, 75222),
            kdb.Point(-114681, 80301),
            kdb.Point(-114882, 80000),
        ])
    )
    assert (source_layers[M1_DRAW] & triangle).area() == 357
    assert (source_layers[M1_ETCH] & triangle).is_empty()

    prepared = prepare_metal_layout(source, name="flipmon_metal")
    dbu, prepared_regions = _read_layers(
        _write_gds(prepared, gds_store / "flipmon_metal.gds")
    )
    got = _nonempty(prepared_regions)
    expected = _reference_prepare(source_regions, source_dbu)
    assert set(got) == set(expected)
    for layer in sorted(expected):
        assert (got[layer] ^ expected[layer]).is_empty()
    assert (got[M1_DRAW] & triangle).area() == 357
    assert dbu == source_dbu
