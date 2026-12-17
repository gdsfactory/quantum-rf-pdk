"""Tests for the hyperbolic lattice layout cells."""

from __future__ import annotations

import itertools
import math

import gdsfactory as gf
import numpy as np
import pytest

from qpdk.cells.hyperbolic import (
    hyperbolic_edge_resonator,
    hyperbolic_lattice,
    hyperbolic_vertex_coupler,
)
from qpdk.hyperbolic import hyperbolic_tiling
from qpdk.tech import LAYER

_LAYERS = (LAYER.M1_DRAW, LAYER.M1_ETCH)
_WORK = (0, 0)


def _region(cell: gf.Component) -> gf.Component:
    """Return a flat component holding the merged metal and etch polygons."""
    region = gf.Component()
    for layer in _LAYERS:
        layer_tuple = gf.get_layer_tuple(layer)
        polygons = cell.get_polygons(merge=True, by="tuple", layers=[layer_tuple]).get(
            layer_tuple, []
        )
        for polygon in polygons:
            region.add_polygon(polygon, layer=_WORK)
    return gf.merge(region, layer=_WORK)


def _boolean(a: gf.Component, b: gf.Component, operation: str) -> gf.Component:
    """Return a native boolean operation between two work-layer components."""
    return gf.boolean(
        a, b, operation=operation, layer=_WORK, layer1=_WORK, layer2=_WORK
    )


def _is_empty(region: gf.Component) -> bool:
    """Return whether a work-layer component holds no geometry."""
    return not region.get_polygons(merge=True, layer=_WORK)


def _offset(region: gf.Component, distance: float) -> gf.Component:
    """Return a copy of a work-layer region offset by distance in micrometres."""
    out = region.copy()
    out.offset(layer=_WORK, distance=distance)
    return out


def _bounds(region: gf.Component) -> tuple[float, float, float, float]:
    """Return xmin, ymin, xmax and ymax of a work-layer component."""
    (xmin, ymin), (xmax, ymax) = region.dbbox_bounds(_WORK)
    return xmin, ymin, xmax, ymax


def _bboxes_overlap(a: gf.Component, b: gf.Component) -> bool:
    """Return whether the bounding boxes of two components overlap."""
    ax0, ay0, ax1, ay1 = _bounds(a)
    bx0, by0, bx1, by1 = _bounds(b)
    return ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1


def _disk(center: tuple[float, float], radius: float) -> gf.Component:
    """Return a work-layer polygonal disk approximating a circular keepout."""
    angles = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)
    points = [
        (
            center[0] + radius * float(np.cos(angle)),
            center[1] + radius * float(np.sin(angle)),
        )
        for angle in angles
    ]
    disk = gf.Component()
    disk.add_polygon(points, layer=_WORK)
    return gf.merge(disk, layer=_WORK)


def _has_polygons(component: gf.Component, layer: gf.typings.LayerSpec) -> bool:
    """Return whether a component has any polygon on the given layer."""
    layer_tuple = gf.get_layer_tuple(layer)
    return bool(
        component.get_polygons(merge=True, by="tuple", layers=[layer_tuple]).get(
            layer_tuple, []
        )
    )


@pytest.mark.parametrize("q", [3, 4, 5])
def test_vertex_coupler_ports(q: int) -> None:
    """Pins sit on a circle and point radially at ``rotation + 360 k / q``."""
    c = hyperbolic_vertex_coupler(q=q, rotation=17.0)
    assert len(c.ports) == q
    for k in range(q):
        port = c.ports[f"o{k + 1}"]
        x, y = port.center
        assert math.hypot(x, y) == pytest.approx(60.0, abs=2e-3)
        expected = (17.0 + 360 * k / q) % 360
        assert port.orientation % 360 == pytest.approx(expected, abs=1e-2)


def test_vertex_coupler_rejects_narrow_pins() -> None:
    """Leads wider than the pins are an error."""
    with pytest.raises(ValueError, match="narrower"):
        hyperbolic_vertex_coupler(q=12, pin_radius=15.0)
    with pytest.raises(ValueError, match="at least 2"):
        hyperbolic_vertex_coupler(q=1)
    with pytest.raises(ValueError, match="narrower"):
        # Wide enough at the rim, but the leads would meet near the centre.
        hyperbolic_vertex_coupler(q=3, pin_radius=10.0)


def test_vertex_coupler_uses_cross_section_layers() -> None:
    """Metal goes on the cross-section's conductor layer, not a fixed one."""
    c = hyperbolic_vertex_coupler(
        pin_radius=5.0, pin_gap=0.5, cross_section="superinductor_cross_section"
    )
    assert _has_polygons(c, LAYER.NbTiN)
    assert not _has_polygons(c, LAYER.M1_DRAW)


@pytest.mark.parametrize(
    ("length", "end", "start_angle", "end_angle"),
    [
        (4000.0, (1000.0, 0.0), 0.0, 0.0),
        (3000.0, (700.0, 300.0), 10.0, 40.0),
        (5000.0, (-400.0, 900.0), 95.0, 130.0),
        (1400.0, (1200.0, 0.0), 0.0, 0.0),
    ],
)
def test_edge_resonator_length(
    length: float,
    end: tuple[float, float],
    start_angle: float,
    end_angle: float,
) -> None:
    """The extruded centreline has the requested length and ends on its ports."""
    c = hyperbolic_edge_resonator(
        length=length, end=end, start_angle=start_angle, end_angle=end_angle
    )
    assert c.info["length"] == pytest.approx(length, abs=0.05)
    assert c.ports["o1"].center == pytest.approx((0.0, 0.0))
    assert c.ports["o2"].center == pytest.approx(end)
    assert c.ports["o1"].orientation % 360 == pytest.approx(
        (start_angle + 180) % 360, abs=1e-6
    )
    assert c.ports["o2"].orientation == pytest.approx(end_angle, abs=1e-6)


def test_edge_resonator_stays_in_region() -> None:
    """Metal and gaps stay inside the region shrunk by ``margin - half width``."""
    region = ((0.0, 0.0), (500.0, 600.0), (1000.0, 0.0), (500.0, -400.0))
    c = hyperbolic_edge_resonator(length=6000.0, region=region, margin=25.0)
    allowed = gf.Component()
    allowed.add_polygon(list(region), layer=_WORK)
    allowed = gf.merge(allowed, layer=_WORK)
    allowed.offset(layer=_WORK, distance=-(25.0 - 11.0 - 0.01))
    # The end straights leave the region at its tips, so ignore 70 µm there.
    tips = gf.Component()
    for x, y in ((0.0, 0.0), (1000.0, 0.0)):
        tips.add_rectangle(_WORK, x - 70, y - 70, x + 70, y + 70)
    outside = _boolean(_boolean(_region(c), allowed, "not"), tips, "not")
    assert _is_empty(outside)


def test_edge_resonator_outside_region_raises() -> None:
    """A path that would run outside ``region`` is rejected, even when straight."""
    with pytest.raises(ValueError, match="leaves region"):
        hyperbolic_edge_resonator(
            length=1000.0,
            end=(1000.0, 0.0),
            region=((0.0, 100.0), (1000.0, 100.0), (1000.0, 500.0), (0.0, 500.0)),
        )


def test_edge_resonator_too_long_raises() -> None:
    """A resonator that does not fit its region is an error."""
    with pytest.raises(ValueError, match="Region holds at most"):
        hyperbolic_edge_resonator(length=50_000.0)
    with pytest.raises(ValueError, match="cannot fit"):
        hyperbolic_edge_resonator(length=500.0)
    with pytest.raises(ValueError, match="too close"):
        hyperbolic_edge_resonator(length=200.0, end=(140.0, 0.0))


def test_edge_resonator_rejects_concave_region() -> None:
    """A non-convex region is an error rather than a silently different region."""
    region = ((0.0, 0.0), (500.0, 300.0), (1000.0, 0.0), (500.0, 600.0))
    with pytest.raises(ValueError, match="convex"):
        hyperbolic_edge_resonator(length=3000.0, region=region)


@pytest.fixture(scope="module")
def lattice() -> gf.Component:
    """Build the default hyperbolic lattice once for the read-only tests."""
    return hyperbolic_lattice()


def test_lattice_instances(lattice) -> None:
    """One coupler per vertex, one resonator per edge, one launcher per probe."""
    tiling = hyperbolic_tiling(7, 3, 1)
    names = [inst.name for inst in lattice.insts]
    assert sum(n.startswith("c") for n in names) == tiling.num_vertices
    assert sum(n.startswith("r") for n in names) == tiling.num_edges
    assert sum(n.startswith("launcher") for n in names) == 2
    assert sorted(p.name for p in lattice.ports) == ["o1", "o2"]
    for inst in lattice.insts:
        if inst.name.startswith("r"):
            assert inst.cell.info["length"] == pytest.approx(7460.0, abs=0.05)
    n_stubs = len(tiling.free_pins) - 2
    assert sum(n.startswith("stub") for n in names) == n_stubs
    assert sum(n.startswith("feed") for n in names) == 2


def test_lattice_stubs_and_feeds_are_connected(lattice) -> None:
    """Stubs and probe feeds are instances whose ports meet the free pins."""
    tiling = hyperbolic_tiling(7, 3, 1)
    insts = {inst.name: inst for inst in lattice.insts}
    free = tiling.free_pins
    feeds = {free[11]: insts["feed1"], free[0]: insts["feed2"]}
    for v, k in free:
        pin = insts[f"c{v}"].ports[f"o{k + 1}"]
        ref = feeds.get((v, k), insts.get(f"stub{v}_{k}"))
        assert ref is not None
        assert np.allclose(ref.ports["o1"].center, pin.center, atol=1e-3)
    for n in (1, 2):
        launcher = insts[f"launcher{n}"].ports["o1"]
        assert np.allclose(
            insts[f"feed{n}"].ports["o2"].center, launcher.center, atol=1e-3
        )


def test_lattice_wiring_matches_tiling(lattice) -> None:
    """Every resonator end meets the coupler pin the tiling assigns to it."""
    tiling = hyperbolic_tiling(7, 3, 1)
    insts = {inst.name: inst for inst in lattice.insts}
    for e, (i, j) in enumerate(tiling.edges.tolist()):
        r = insts[f"r{e}"]
        for end, v in (("o1", i), ("o2", j)):
            k = tiling.pins[v][1].index(e)
            pin = insts[f"c{v}"].ports[f"o{k + 1}"]
            assert np.allclose(r.ports[end].center, pin.center, atol=1e-3)
            assert (r.ports[end].orientation - pin.orientation) % 360 == (
                pytest.approx(180.0, abs=1e-3)
            )


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"p": 5, "q": 4},
        {"shells": 2, "disk_radius": 12000.0},
    ],
    ids=["7-3", "5-4", "7-3-two-shells"],
)
def test_lattice_has_no_overlaps(kwargs: dict) -> None:
    """Resonators keep at least 20 µm of ground between them away from couplers."""
    lattice = hyperbolic_lattice(**kwargs)
    tiling = hyperbolic_tiling(
        kwargs.get("p", 7), kwargs.get("q", 3), kwargs.get("shells", 1)
    )
    regions = {inst.name: _region(inst.to_component()) for inst in lattice.insts}
    centres = {v: lattice.insts[f"c{v}"].origin for v in range(tiling.num_vertices)}
    vertices = {f"r{e}": {i, j} for e, (i, j) in enumerate(tiling.edges.tolist())}
    vertices |= {f"c{v}": {v} for v in range(tiling.num_vertices)}
    grow = 10.0
    grown = {name: _offset(region, grow) for name, region in regions.items()}
    for a, b in itertools.combinations(sorted(vertices), 2):
        if not _bboxes_overlap(grown[a], grown[b]):
            continue
        shared = vertices[a] & vertices[b]
        if shared and not (a.startswith("r") and b.startswith("r")):
            continue  # a resonator and its own coupler
        overlap = _boolean(grown[a], grown[b], "and")
        for v in shared:
            # Resonators on one coupler meet at its pins; spare a disk there.
            overlap = _boolean(overlap, _disk(centres[v], 100.0), "not")
        assert _is_empty(overlap), (a, b)

    # Boundary stubs and probe feeds are drawn flat in the top cell.
    flat = gf.Component()
    for layer in _LAYERS:
        layer_tuple = gf.get_layer_tuple(layer)
        for polygon in lattice.polygons(layer_tuple):
            flat.add_polygon(polygon, layer=_WORK)
    flat = _offset(gf.merge(flat, layer=_WORK), grow)
    for name, region in grown.items():
        if name.startswith("r"):
            assert _is_empty(_boolean(flat, region, "and")), name


def test_lattice_probe_pins_validated() -> None:
    """Out-of-range or repeated probe pins are an error."""
    with pytest.raises(ValueError, match="probe_pins"):
        hyperbolic_lattice(probe_pins=(0, 0))
    with pytest.raises(ValueError, match="probe_pins"):
        hyperbolic_lattice(probe_pins=(99,))


def test_lattice_too_small_raises() -> None:
    """Shrinking the disk until resonators no longer fit is an error."""
    with pytest.raises(ValueError, match="disk_radius"):
        hyperbolic_lattice(disk_radius=3000.0)


def test_edge_resonator_gap_below_one_meander_raises() -> None:
    """A length between the straight path and the shortest meander is an error."""
    with pytest.raises(ValueError, match="Cannot shorten"):
        hyperbolic_edge_resonator(length=1250.0, end=(1200.0, 0.0))
