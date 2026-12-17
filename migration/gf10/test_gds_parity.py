"""Compare v10 default GDS exports with the committed v9 reference layouts."""

from __future__ import annotations

import math
from pathlib import Path

import gdsfactory as gf
import klayout.db as kdb
import pytest

import qpdk

REF_DIR = Path(__file__).resolve().parents[2] / "tests" / "gds_ref"


def _circle_region(radius: float) -> kdb.Region:
    """Return the 144-gon region of a circle on the 1 nm grid."""
    points = [
        kdb.Point(
            round(radius * 1000 * math.cos(index * math.pi / 72)),
            round(radius * 1000 * math.sin(index * math.pi / 72)),
        )
        for index in range(144)
    ]
    return kdb.Region(kdb.Polygon(points))


def _layer_regions(path: Path) -> tuple[float, dict[tuple[int, int], kdb.Region]]:
    """Read one GDS file's dbu and flattened recursive region per layer."""
    layout = kdb.Layout()
    layout.read(str(path))
    tops = layout.top_cells()
    assert len(tops) == 1, f"{path}: expected one top cell, found {len(tops)}"
    top = tops[0]
    regions = {}
    for li in layout.layer_indexes():
        info = layout.get_info(li)
        # Recursive regions are lazy views over the layout; flatten before it dies.
        regions[info.layer, info.datatype] = kdb.Region(
            top.begin_shapes_rec(li)
        ).flatten()
    return layout.dbu, regions


@pytest.mark.parametrize("fqn", sorted(qpdk.PDK.cells))
def test_gds_parity(fqn: str, tmp_path: Path) -> None:
    """Compare a v10 cell's geometry layer by layer with its v9 reference."""
    name = fqn.rsplit(".", 1)[-1]
    exported = tmp_path / f"{name}.gds"
    previous = gf.store_path()
    gf.open_store(tmp_path / "store.gdsf")
    try:
        gf.get_cell(fqn)().write_gds(exported, with_metadata=False)
    finally:
        gf.open_store(previous)
    new_dbu, new_layers = _layer_regions(exported)
    if name in {"open", "short"}:
        for layer, region in new_layers.items():
            assert region.is_empty(), (
                f"{name} layer {layer}: area {region.area()} dbu^2"
            )
        return
    reference = REF_DIR / f"{name}.gds"
    assert reference.is_file(), f"missing v9 reference {reference}"
    ref_dbu, ref_layers = _layer_regions(reference)
    assert new_dbu == ref_dbu, f"{name}: dbu {new_dbu} != {ref_dbu}"
    for layer in sorted(ref_layers.keys() | new_layers.keys()):
        diff = ref_layers.get(layer, kdb.Region()) ^ new_layers.get(layer, kdb.Region())
        if name == "flipmon_with_bbox" and layer == (2, 1):
            # v9's horizontal hole cut intersects the outer polygon at y=110 um,
            # leaving a spurious triangle.
            new_region = new_layers.get(layer, kdb.Region())
            annulus = _circle_region(150.0) - _circle_region(110.0)
            assert (new_region ^ annulus).is_empty(), (
                f"{name} layer {layer}: v10 differs from the ideal annulus"
            )
            spurious_triangle = kdb.Region(
                kdb.Polygon([
                    kdb.Point(-106066, 106066),
                    kdb.Point(-101339, 110592),
                    kdb.Point(-101957, 110000),
                ])
            )
            assert (diff ^ spurious_triangle).is_empty(), (
                f"{name} layer {layer}: diff is not the v9 artifact"
            )
            continue
        assert diff.is_empty(), f"{name} layer {layer}: diff area {diff.area()} dbu^2"


def test_layer_regions_detect_difference() -> None:
    """Check _layer_regions retains geometry and detects the open patch."""
    ref_dbu, ref_layers = _layer_regions(REF_DIR / "straight.gds")
    new_dbu, new_layers = _layer_regions(REF_DIR / "straight_open.gds")
    assert ref_dbu == new_dbu
    diff = ref_layers[1, 1] ^ new_layers[1, 1]
    assert diff.area() * ref_dbu**2 == pytest.approx(132.0)
