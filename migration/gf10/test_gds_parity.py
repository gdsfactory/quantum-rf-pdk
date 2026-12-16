"""Compare v10 default GDS exports with the committed v9 reference layouts."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import gdsfactory as gf
import klayout.db as kdb
import pytest

import qpdk

REF_DIR = Path(__file__).resolve().parents[2] / "tests" / "gds_ref"

# Reviewed default-mask differences from exact local-boundary baking and offset rounding.
REVIEWED_DIFF_DIGESTS = {
    (
        "unimon",
        (20, 0),
    ): "a32ab8d4fb8dabf1fe645b201cf07a3f8671f342dc12b279a9d67d5bc82b77f7",
    (
        "unimon_coupled",
        (20, 0),
    ): "a32ab8d4fb8dabf1fe645b201cf07a3f8671f342dc12b279a9d67d5bc82b77f7",
    (
        "unimon_coupled",
        (103, 0),
    ): "6b693c3f2d9e133be234c9751658a960ed42991041e872c269478d79f60c2d01",
}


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


def _canonical_polygons(
    region: kdb.Region,
) -> list[
    tuple[
        tuple[tuple[int, int], ...],
        tuple[tuple[tuple[int, int], ...], ...],
    ]
]:
    """Return a KLayout region's normalized polygons and holes sorted."""
    polygons = []
    for polygon in region.merged().each():
        hull = tuple((point.x, point.y) for point in polygon.each_point_hull())
        holes = tuple(
            tuple((point.x, point.y) for point in polygon.each_point_hole(index))
            for index in range(polygon.holes())
        )
        polygons.append((hull, holes))
    return sorted(polygons)


def _region_digest(region: kdb.Region) -> str:
    """Return a deterministic SHA256 digest of sorted normalized polygons."""
    payload = json.dumps(_canonical_polygons(region), separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _component_layer_region(
    component: gf.Component, layer: tuple[int, int]
) -> kdb.Region:
    """Return a v10 component's flattened geometry on a layer in database units."""
    geometry = component.copy()
    geometry.flatten()
    dbu = component.kcl.dbu
    region = kdb.Region()
    for polygon in geometry.polygons(layer):
        points = []
        for x, y in polygon:
            point = kdb.Point(round(x / dbu), round(y / dbu))
            if not points or point != points[-1]:
                points.append(point)
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        region.insert(kdb.Polygon(points))
    return region


def _instance_transform(inst: gf.ComponentReference, dbu: float) -> kdb.ICplxTrans:
    """Return an instance placement as a KLayout transform in database units."""
    return kdb.ICplxTrans(
        1.0,
        float(inst.angle),
        bool(inst.mirrored),
        round(float(inst.origin[0]) / dbu),
        round(float(inst.origin[1]) / dbu),
    )


def _junction_transform(component: gf.Component, dbu: float) -> kdb.ICplxTrans | None:
    """Return the accumulated junction placement through parent instances."""
    for inst in component.insts:
        if inst.cell.name.startswith("squid_junction"):
            return _instance_transform(inst, dbu)
        child = _junction_transform(inst.cell, dbu)
        if child is not None:
            return _instance_transform(inst, dbu) * child
    return None


def _coupled_conductor_regions(
    component: gf.Component,
) -> tuple[kdb.Region, kdb.Region, float]:
    """Return the v10 unimon and coupler M1 conductor regions and coupling gap."""
    unimon_inst = next(inst for inst in component.insts if "unimon" in inst.cell.name)
    coupler_inst = next(
        inst for inst in component.insts if "half_circle_coupler" in inst.cell.name
    )
    layer = tuple(qpdk.LAYER.M1_DRAW)
    return (
        _component_layer_region(unimon_inst.to_component(), layer),
        _component_layer_region(coupler_inst.to_component(), layer),
        float(component.info["coupling_gap"]),
    )


def _source_junction_region(
    reference: Path,
    transform: kdb.ICplxTrans,
    layer: tuple[int, int],
) -> kdb.Region:
    """Reconstruct the reference junction from source polygons under its transform."""
    layout = kdb.Layout()
    layout.read(str(reference))
    source = next(
        cell for cell in layout.each_cell() if cell.name.startswith("squid_junction")
    )
    local = kdb.Region(source.begin_shapes_rec(layout.layer(*layer)))
    return local.transformed(transform)


def _expected_marker_regions(
    region_a: kdb.Region,
    region_b: kdb.Region,
    gap: float,
    dbu: float,
) -> tuple[kdb.Region, kdb.Region]:
    """Reconstruct the coupling marker and its affected grown polygons."""
    reach = round(gap / dbu)
    assert reach > 0
    pair = region_a | region_b
    grown_a = region_a.sized(reach)
    grown_b = region_b.sized(reach)
    clip = kdb.Region(pair.bbox())
    expected = ((grown_a & grown_b) - pair) & clip
    affected = (grown_a | grown_b) & clip
    return expected, affected


def _check_junction_contact(layers: dict[tuple[int, int], kdb.Region]) -> None:
    """Check JJ_PATCH contacts the junction area and M1 conductors."""
    patch = layers.get((20, 1), kdb.Region())
    junction = layers.get((20, 0), kdb.Region())
    conductor = layers.get((1, 0), kdb.Region())
    junction_contact = (patch & junction).merged()
    arm_contact = (patch & conductor).merged()
    assert junction_contact.count() == 4
    assert arm_contact.count() == 4
    assert junction_contact.area() > 0
    assert arm_contact.area() > 0


def _check_coupling_corridor(
    marker: kdb.Region,
    expected: kdb.Region,
    affected: kdb.Region,
    region_a: kdb.Region,
    region_b: kdb.Region,
) -> None:
    """Check the marker is a connected corridor between both conductors."""
    assert not expected.is_empty()
    assert (expected - affected).is_empty()
    merged = marker.merged()
    assert merged.count() == 1
    assert merged.area() > 0
    assert (merged - affected).is_empty()
    assert (merged.sized(1) & region_a).area() > 0
    assert (merged.sized(1) & region_b).area() > 0


@pytest.mark.parametrize("fqn", sorted(qpdk.PDK.cells))
def test_gds_parity(fqn: str, tmp_path: Path) -> None:
    """Compare a v10 cell's geometry layer by layer with its v9 reference."""
    name = fqn.rsplit(".", 1)[-1]
    exported = tmp_path / f"{name}.gds"
    junction_transform = None
    coupling_geometry = None
    previous = gf.store_path()
    gf.open_store(tmp_path / "store.gdsf")
    try:
        component = gf.get_cell(fqn)()
        component.write_gds(exported, with_metadata=False)
        if name in {"unimon", "unimon_coupled"}:
            junction_transform = _junction_transform(component, component.kcl.dbu)
        if name == "unimon_coupled":
            coupling_geometry = _coupled_conductor_regions(component)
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
        ref_region = ref_layers.get(layer, kdb.Region())
        new_region = new_layers.get(layer, kdb.Region())
        diff = ref_region ^ new_region
        if (name, layer) in REVIEWED_DIFF_DIGESTS:
            assert _region_digest(diff) == REVIEWED_DIFF_DIGESTS[name, layer], (
                f"{name} layer {layer}: diff area {diff.area()} dbu^2"
            )
            if layer == (20, 0):
                assert junction_transform is not None
                expected = _source_junction_region(reference, junction_transform, layer)
                assert (ref_region ^ expected).is_empty(), (
                    f"{name} layer {layer}: source reconstruction differs from reference"
                )
            else:
                assert coupling_geometry is not None
                region_a, region_b, gap = coupling_geometry
                expected, affected = _expected_marker_regions(
                    region_a, region_b, gap, ref_dbu
                )
                assert (ref_region ^ expected).is_empty(), (
                    f"{name} layer {layer}: marker reconstruction differs from reference"
                )
                _check_coupling_corridor(
                    new_region, expected, affected, region_a, region_b
                )
            continue
        if name in {"unimon", "unimon_coupled"} and layer == (20, 1):
            assert diff.is_empty(), (
                f"{name} layer {layer}: diff area {diff.area()} dbu^2"
            )
            _check_junction_contact(new_layers)
            continue
        if name == "flipmon_with_bbox" and layer == (2, 1):
            # v9's horizontal hole cut intersects the outer polygon at y=110 um,
            # leaving a spurious triangle.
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
