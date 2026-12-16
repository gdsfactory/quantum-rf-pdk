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

# Reviewed default-mask differences from flattening junction references,
# exact local-boundary baking and offset rounding.
REVIEWED_DIFF_DIGESTS = {
    (
        "double_pad_transmon",
        (20, 0),
    ): "611438b32f47f667c24d8c5a4ef7fdb7760874a438b8df8ce58d244bf741d912",
    (
        "double_pad_transmon_with_bbox",
        (20, 0),
    ): "611438b32f47f667c24d8c5a4ef7fdb7760874a438b8df8ce58d244bf741d912",
    (
        "double_pad_transmon_with_resonator",
        (20, 0),
    ): "7cddee5844c0fdef6cb5b63d24aa586bb266a2e7c1d6ce3ff8d1eb086969764b",
    (
        "double_pad_transmon_with_resonator_and_probeline",
        (20, 0),
    ): "7cddee5844c0fdef6cb5b63d24aa586bb266a2e7c1d6ce3ff8d1eb086969764b",
    (
        "flipmon",
        (20, 0),
    ): "360811ce651f980d8eb6d13d90935a8890208aa1d410bddbe6fddb12099c6268",
    (
        "flipmon_with_bbox",
        (20, 0),
    ): "360811ce651f980d8eb6d13d90935a8890208aa1d410bddbe6fddb12099c6268",
    (
        "flipmon_with_resonator",
        (20, 0),
    ): "e9c8ca3bfc6e45451d6a447027e6529b1361e387bc0c8652956b0fd170a48937",
    (
        "flipmon_with_resonator_and_probeline",
        (20, 0),
    ): "32e6e5f8bd471801b6d7504a26ec3d26bdcaa5be1ab6011ba952d3798c83e14b",
    (
        "fluxonium",
        (20, 0),
    ): "41fd1301504e15e4af26baf73ab61a6c1417af4c510eeafdeac53f1638c5e5f3",
    (
        "fluxonium_with_bbox",
        (20, 0),
    ): "41fd1301504e15e4af26baf73ab61a6c1417af4c510eeafdeac53f1638c5e5f3",
    (
        "cpw_jpa",
        (20, 0),
    ): "64fdaa614458d62d1033482a7d24c57eee8df5f7ff477e33e9319ae37172dc69",
    (
        "squid_termination",
        (20, 0),
    ): "dfbc33a934c99ce3c991eaa5dafb57ff89fa4d659c9aa8885d0d53cca4b8b641",
    (
        "transmon_with_resonator",
        (20, 0),
    ): "7cddee5844c0fdef6cb5b63d24aa586bb266a2e7c1d6ce3ff8d1eb086969764b",
    (
        "transmon_with_resonator_and_probeline",
        (20, 0),
    ): "7cddee5844c0fdef6cb5b63d24aa586bb266a2e7c1d6ce3ff8d1eb086969764b",
    (
        "xmon_transmon",
        (20, 0),
    ): "b46e5739844b369f1bdef3f49cd91588e74e8b96ce657c6ded592f00e80be689",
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

JUNCTION_CELL_PREFIXES = ("squid_junction", "josephson_junction")
_SAMPLE_CELL_PREFIX = "qpdk.samples."


def _parity_cell_fqns() -> list[str]:
    """Return native QPDK cell FQNs for the v9 GDS reference comparison."""
    return sorted(
        fqn for fqn in qpdk.PDK.cells if not fqn.startswith(_SAMPLE_CELL_PREFIX)
    )


PARITY_CELL_FQNS = _parity_cell_fqns()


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


def _instance_transform(inst: gf.Instance, dbu: float) -> kdb.ICplxTrans:
    """Return an instance placement as a KLayout transform in database units."""
    return kdb.ICplxTrans(
        1.0,
        float(inst.angle),
        bool(inst.mirrored),
        round(float(inst.origin[0]) / dbu),
        round(float(inst.origin[1]) / dbu),
    )


def _junction_prefix(cell_name: str) -> str:
    """Return the reference cell name prefix for a v10 junction cell."""
    for prefix in JUNCTION_CELL_PREFIXES:
        if cell_name.startswith(prefix):
            return prefix
    raise AssertionError(f"unexpected junction cell name {cell_name}")


def _junction_hierarchy(
    component: gf.Component, dbu: float
) -> tuple[gf.Instance, kdb.ICplxTrans] | None:
    """Return the first junction reference and its accumulated transform."""
    for inst in component.insts:
        if inst.cell.name.startswith(JUNCTION_CELL_PREFIXES):
            return inst, _instance_transform(inst, dbu)
        child = _junction_hierarchy(inst.cell, dbu)
        if child is not None:
            return child[0], _instance_transform(inst, dbu) * child[1]
    return None


def _reference_junction_cell(layout: kdb.Layout, prefix: str) -> kdb.Cell:
    """Return the unique reference junction cell with the given name prefix."""
    cells = [cell for cell in layout.each_cell() if cell.name.startswith(prefix)]
    assert len(cells) == 1, f"expected one {prefix} cell, found {len(cells)}"
    return cells[0]


def _reference_junction_transform(cell: kdb.Cell, prefix: str) -> kdb.ICplxTrans | None:
    """Return the accumulated reference transform to a junction cell."""
    for inst in cell.each_inst():
        if inst.cell.name.startswith(prefix):
            return inst.cplx_trans
        child = _reference_junction_transform(inst.cell, prefix)
        if child is not None:
            return inst.cplx_trans * child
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
    prefix: str = "squid_junction",
) -> kdb.Region:
    """Reconstruct the reference junction from source polygons under its transform."""
    layout = kdb.Layout()
    layout.read(str(reference))
    source = _reference_junction_cell(layout, prefix)
    local = kdb.Region(source.begin_shapes_rec(layout.layer(*layer)))
    return local.transformed(transform)


def _check_junction_child_parity(
    reference: Path,
    junction_cell: gf.Component,
    prefix: str,
) -> None:
    """Check the v10 junction child matches the reference junction cell."""
    layout = kdb.Layout()
    layout.read(str(reference))
    source = _reference_junction_cell(layout, prefix)
    for layer in ((20, 0), (20, 1)):
        layer_index = layout.find_layer(*layer)
        ref_local = (
            kdb.Region(source.begin_shapes_rec(layer_index)).flatten()
            if layer_index is not None
            else kdb.Region()
        )
        new_local = _component_layer_region(junction_cell, layer)
        diff = ref_local ^ new_local
        assert diff.is_empty(), (
            f"junction child layer {layer}: diff area {diff.area()} dbu^2"
        )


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
    """Check JJ_PATCH contacts the junction area and conductor with positive area."""
    patch = layers.get((20, 1), kdb.Region()).merged()
    junction = layers.get((20, 0), kdb.Region())
    conductor = layers.get((1, 0), kdb.Region())
    junction_contact = (patch & junction).merged()
    arm_contact = (patch & conductor).merged()
    assert patch.count() > 0
    assert junction_contact.count() == patch.count()
    assert junction_contact.area() > 0
    assert arm_contact.count() > 0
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


@pytest.mark.parametrize("fqn", PARITY_CELL_FQNS)
def test_gds_parity(fqn: str, temporary_store: Path) -> None:
    """Compare a v10 cell's geometry layer by layer with its v9 reference."""
    name = fqn.rsplit(".", 1)[-1]
    exported = temporary_store / f"{name}.gds"
    coupling_geometry = None
    component = gf.get_cell(fqn)()
    junction_hierarchy = None
    if (name, (20, 0)) in REVIEWED_DIFF_DIGESTS:
        junction_hierarchy = _junction_hierarchy(component, component.kcl.dbu)
        assert junction_hierarchy is not None, (
            f"{name}: expected a junction reference in the component hierarchy"
        )
    component.write_gds(exported, with_metadata=False)
    if name == "unimon_coupled":
        coupling_geometry = _coupled_conductor_regions(component)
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
                assert junction_hierarchy is not None
                junction_inst, junction_transform = junction_hierarchy
                prefix = _junction_prefix(junction_inst.cell.name)
                expected = _source_junction_region(
                    reference, junction_transform, layer, prefix
                )
                assert (ref_region ^ expected).is_empty(), (
                    f"{name} layer {layer}: source reconstruction differs from reference"
                )
                reference_layout = kdb.Layout()
                reference_layout.read(str(reference))
                reference_transform = _reference_junction_transform(
                    reference_layout.top_cells()[0], prefix
                )
                assert reference_transform == junction_transform, (
                    f"{name} layer {layer}: reference junction placement differs"
                )
                _check_junction_child_parity(reference, junction_inst.cell, prefix)
                _check_junction_contact(ref_layers)
                _check_junction_contact(new_layers)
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
            continue
        if name in {
            "flipmon_with_bbox",
            "flipmon_with_resonator",
            "flipmon_with_resonator_and_probeline",
        } and layer == (2, 1):
            # v9's horizontal hole cut intersects the outer polygon at y=110 um,
            # leaving a spurious triangle. Readout variants rotate it by -90 degrees.
            annulus = _circle_region(150.0) - _circle_region(110.0)
            assert (new_region ^ annulus).is_empty(), (
                f"{name} layer {layer}: v10 differs from the ideal annulus"
            )
            if name == "flipmon_with_bbox":
                spurious_triangle = kdb.Region(
                    kdb.Polygon([
                        kdb.Point(-106066, 106066),
                        kdb.Point(-101339, 110592),
                        kdb.Point(-101957, 110000),
                    ])
                )
            else:
                spurious_triangle = kdb.Region(
                    kdb.Polygon([
                        kdb.Point(110592, 101339),
                        kdb.Point(110000, 101957),
                        kdb.Point(106066, 106066),
                    ])
                )
            assert (diff ^ spurious_triangle).is_empty(), (
                f"{name} layer {layer}: diff is not the v9 artifact"
            )
            continue
        assert diff.is_empty(), f"{name} layer {layer}: diff area {diff.area()} dbu^2"


def test_cell_parity_scope_keeps_native_cells() -> None:
    """Native cells stay in GDS parity while registered samples are excluded."""
    assert "qpdk.cells.waveguides.straight" in PARITY_CELL_FQNS
    assert not any(fqn.startswith(_SAMPLE_CELL_PREFIX) for fqn in PARITY_CELL_FQNS)


def test_layer_regions_detect_difference() -> None:
    """Check _layer_regions retains geometry and detects the open patch."""
    ref_dbu, ref_layers = _layer_regions(REF_DIR / "straight.gds")
    new_dbu, new_layers = _layer_regions(REF_DIR / "straight_open.gds")
    assert ref_dbu == new_dbu
    diff = ref_layers[1, 1] ^ new_layers[1, 1]
    assert diff.area() * ref_dbu**2 == pytest.approx(132.0)
