"""Reference checks for the proposed graphene JoFET design rules.

The hosted QPDK deck does not run these rules yet. This module is their
reference implementation and the synthetic cases from
``docs/design_rules.md``: every rule has a layout at its limit that passes and
one a grid step past it that fails. All layouts are generated from the JoFET
cells, with no stored GDS.
"""

from __future__ import annotations

import itertools
import math

import pytest
from gdsfactory._gdsf import kernel
from gdsfactory.component import Component

from qpdk._geometry import box_region as _box_region
from qpdk.cells.jofet import jofet, jofet_dc_witness, jofet_gate_access
from qpdk.tech import LAYER

STEP = 0.002  # µm, the JoFET grid

# Rule limits in µm, as listed in docs/design_rules.md.
GR_O_1 = 0.5  # graphene runs under each contact
GR_E_1 = 0.25  # contact extends past the graphene edge
TG_O_1 = 0.05  # gate overlaps each contact
TG_E_1 = 0.5  # gate extends past the channel edge
GRC_S_1 = 1.0  # contact spacing, except across a channel
CHANNEL_MAX = 2.0  # longest source-drain spacing that forms a channel

AT_LIMIT = {
    "contact_overlap": GR_O_1,
    "contact_enclosure": GR_E_1,
    "gate_overlap": TG_O_1,
    "gate_extension": TG_E_1 - GR_E_1,
}


def _dbu(value: float) -> int:
    """Return ``value`` in micrometres as an integer count of 1 nm database units."""
    return round(value * 1000)


def _region(c: Component, layer: tuple[int, int]) -> kernel.Region:
    """Merged region of ``layer`` in ``c``, hierarchy flattened."""
    dbu = c.kcl.dbu
    region = kernel.Region()
    for polygons in c.get_polygons(merge=True, by="tuple", layers=[layer]).values():
        for polygon in polygons:
            points: list[tuple[int, int]] = []
            for x, y in polygon:
                point = (round(float(x) / dbu), round(float(y) / dbu))
                if not points or points[-1] != point:
                    points.append(point)
            if len(points) > 1 and points[0] == points[-1]:
                points.pop()
            if len(points) >= 3:
                region.insert(kernel.Polygon(points))
    return region.merged()


def _pair_polygon(
    first: kernel.Edge, second: kernel.Edge, enlarge: int = 1
) -> list[tuple[int, int]]:
    """Return the convex quad connecting two edges for a DRC marker."""

    def endpoint_ext(
        edge: kernel.Edge, other_mid: tuple[float, float]
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Shift one edge away from the other and extend its endpoints."""
        ax, ay = edge.p1
        bx, by = edge.p2
        dx, dy = bx - ax, by - ay
        length = math.hypot(dx, dy)
        if length == 0:
            ux = uy = 0.0
        else:
            ux, uy = dx / length, dy / length
        nx, ny = -uy, ux
        midx, midy = (ax + bx) / 2, (ay + by) / 2
        dot = (midx - other_mid[0]) * nx + (midy - other_mid[1]) * ny
        sign = 1 if dot >= 0 else -1
        sx, sy = sign * nx * enlarge, sign * ny * enlarge
        return (
            (ax - ux * enlarge + sx, ay - uy * enlarge + sy),
            (bx + ux * enlarge + sx, by + uy * enlarge + sy),
        )

    mid_first = ((first.p1[0] + first.p2[0]) / 2, (first.p1[1] + first.p2[1]) / 2)
    mid_second = ((second.p1[0] + second.p2[0]) / 2, (second.p1[1] + second.p2[1]) / 2)
    first_pts = endpoint_ext(first, mid_second)
    second_pts = endpoint_ext(second, mid_first)
    points = [(round(x), round(y)) for x, y in (*first_pts, *second_pts)]
    cx = sum(x for x, _ in points) / 4
    cy = sum(y for _, y in points) / 4
    points.sort(key=lambda point: math.atan2(point[1] - cy, point[0] - cx))
    return points


def _edge_pairs_region(pairs: kernel.EdgePairs, enlarge: int = 1) -> kernel.Region:
    """Convert edge pairs to marker polygons with an optional enlargement."""
    region = kernel.Region()
    if pairs.is_empty():
        return region
    for pair in pairs.each():
        region.insert(kernel.Polygon(_pair_polygon(pair.first, pair.second, enlarge)))
    return region


def _overlap(first: kernel.Edge, second: kernel.Edge) -> kernel.Edge | None:
    """Return the collinear overlap of two axis-aligned edges, if any."""
    a1, a2 = first.p1, first.p2
    b1, b2 = second.p1, second.p2
    if a1[1] == a2[1] and b1[1] == b2[1] and a1[1] == b1[1]:
        y = a1[1]
        lo = max(min(a1[0], a2[0]), min(b1[0], b2[0]))
        hi = min(max(a1[0], a2[0]), max(b1[0], b2[0]))
        return kernel.Edge((lo, y), (hi, y)) if hi > lo else None
    if a1[0] == a2[0] and b1[0] == b2[0] and a1[0] == b1[0]:
        x = a1[0]
        lo = max(min(a1[1], a2[1]), min(b1[1], b2[1]))
        hi = min(max(a1[1], a2[1]), max(b1[1], b2[1]))
        return kernel.Edge((x, lo), (x, hi)) if hi > lo else None
    return None


def _edges_intersection(
    edges_a: list[kernel.Edge], edges_b: list[kernel.Edge]
) -> list[kernel.Edge]:
    """Return the collinear overlap of two rectilinear edge collections."""
    overlaps = []
    for edge_a in edges_a:
        for edge_b in edges_b:
            overlap = _overlap(edge_a, edge_b)
            if overlap is not None:
                overlaps.append(overlap)
    return overlaps


def _edges_difference(
    edges_a: list[kernel.Edge], edges_b: list[kernel.Edge]
) -> list[kernel.Edge]:
    """Return parts of rectilinear edges in ``edges_a`` not covered by ``edges_b``."""
    result = []
    for edge in edges_a:
        ax1, ay1 = edge.p1
        ax2, ay2 = edge.p2
        horizontal = ay1 == ay2
        vertical = ax1 == ax2
        if not horizontal and not vertical:
            result.append(edge)
            continue
        lo, hi = sorted((ax1, ax2)) if horizontal else sorted((ay1, ay2))
        intervals = []
        for other in edges_b:
            bx1, by1 = other.p1
            bx2, by2 = other.p2
            if horizontal and by1 == by2 == ay1:
                blo, bhi = sorted((bx1, bx2))
            elif vertical and bx1 == bx2 == ax1:
                blo, bhi = sorted((by1, by2))
            else:
                continue
            low, high = max(lo, blo), min(hi, bhi)
            if high > low:
                intervals.append((low, high))
        intervals.sort()
        pieces = []
        cursor = lo
        for low, high in intervals:
            if low > cursor:
                pieces.append((cursor, low))
            cursor = max(cursor, high)
        if cursor < hi:
            pieces.append((cursor, hi))
        for start, end in pieces:
            if horizontal:
                result.append(kernel.Edge((start, ay1), (end, ay1)))
            else:
                result.append(kernel.Edge((ax1, start), (ax1, end)))
    return result


def _point_in_ring(x: float, y: float, ring: list[tuple[int, int]]) -> str:
    """Classify a point as inside, outside or on the boundary of a ring."""
    inside = False
    count = len(ring)
    for index in range(count):
        x1, y1 = ring[index]
        x2, y2 = ring[(index + 1) % count]
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if (
            abs(cross) < 1e-9
            and min(x1, x2) - 1e-9 <= x <= max(x1, x2) + 1e-9
            and min(y1, y2) - 1e-9 <= y <= max(y1, y2) + 1e-9
        ):
            return "boundary"
        if (y1 > y) != (y2 > y):
            x_intersect = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < x_intersect:
                inside = not inside
    return "inside" if inside else "outside"


def _point_location(region: kernel.Region, x: float, y: float) -> str:
    """Classify a point against a merged region, respecting holes."""
    for polygon in region.each():
        status = _point_in_ring(x, y, polygon.outer.points())
        if status == "outside":
            continue
        if status == "boundary":
            return "boundary"
        hole_statuses = [_point_in_ring(x, y, hole.points()) for hole in polygon.holes]
        if "boundary" in hole_statuses:
            return "boundary"
        if "inside" not in hole_statuses:
            return "inside"
    return "outside"


def _split_edge(
    edge: kernel.Edge, boundary_edges: list[kernel.Edge]
) -> list[kernel.Edge]:
    """Split a rectilinear edge at its intersections with other edges."""
    x1, y1 = edge.p1
    x2, y2 = edge.p2
    horizontal = y1 == y2
    vertical = x1 == x2
    if not horizontal and not vertical:
        return [edge]
    lo, hi = sorted((x1, x2)) if horizontal else sorted((y1, y2))
    breaks = {lo, hi}
    for boundary in boundary_edges:
        bx1, by1 = boundary.p1
        bx2, by2 = boundary.p2
        if horizontal:
            if by1 == by2 == y1:
                blo, bhi = sorted((bx1, bx2))
                if min(hi, bhi) >= max(lo, blo):
                    breaks.update(v for v in (blo, bhi) if lo <= v <= hi)
            elif (
                bx1 == bx2 and lo <= bx1 <= hi and min(by1, by2) <= y1 <= max(by1, by2)
            ):
                breaks.add(bx1)
        elif bx1 == bx2 == x1:
            blo, bhi = sorted((by1, by2))
            if min(hi, bhi) >= max(lo, blo):
                breaks.update(v for v in (blo, bhi) if lo <= v <= hi)
        elif by1 == by2 and lo <= by1 <= hi and min(bx1, bx2) <= x1 <= max(bx1, bx2):
            breaks.add(by1)
    points = sorted(breaks)
    pieces = []
    for start, end in itertools.pairwise(points):
        if end > start:
            if horizontal:
                pieces.append(kernel.Edge((start, y1), (end, y1)))
            else:
                pieces.append(kernel.Edge((x1, start), (x1, end)))
    return pieces


def _edge_inside_parts(
    edges: list[kernel.Edge], region: kernel.Region
) -> list[kernel.Edge]:
    """Return parts of edges lying strictly inside a region."""
    merged = region.merged()
    boundary = list(merged.edges().each())
    inside = []
    for edge in edges:
        for piece in _split_edge(edge, boundary):
            mid_x = (piece.p1[0] + piece.p2[0]) / 2
            mid_y = (piece.p1[1] + piece.p2[1]) / 2
            if _point_location(merged, mid_x, mid_y) == "inside":
                inside.append(piece)
    return inside


def _edge_strips(edges: list[kernel.Edge], margin: int = 1) -> kernel.Region:
    """Return rectangles around rectilinear edges with a perpendicular margin."""
    region = kernel.Region()
    for edge in edges:
        x1, y1 = edge.p1
        x2, y2 = edge.p2
        if y1 == y2:
            lo, hi = sorted((x1, x2))
            region.insert(
                kernel.Polygon([
                    (lo, y1 - margin),
                    (hi, y1 - margin),
                    (hi, y1 + margin),
                    (lo, y1 + margin),
                ])
            )
        elif x1 == x2:
            lo, hi = sorted((y1, y2))
            region.insert(
                kernel.Polygon([
                    (x1 - margin, lo),
                    (x1 - margin, hi),
                    (x1 + margin, hi),
                    (x1 + margin, lo),
                ])
            )
    return region


def _enclosed_markers(
    sides: list[kernel.Edge], driven: kernel.Region, distance: int
) -> kernel.Region:
    """Mark channel sides lying within ``distance`` of parallel gate edges."""
    region = kernel.Region()
    merged = driven.merged()
    boundary = list(merged.edges().each())
    for side in sides:
        x1, y1 = side.p1
        x2, y2 = side.p2
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        if _point_location(merged, mid_x, mid_y) != "inside":
            continue
        horizontal = y1 == y2
        vertical = x1 == x2
        if not horizontal and not vertical:
            continue
        lo, hi = sorted((x1, x2)) if horizontal else sorted((y1, y2))
        for edge in boundary:
            bx1, by1 = edge.p1
            bx2, by2 = edge.p2
            if horizontal:
                if by1 != by2 or abs(by1 - y1) >= distance:
                    continue
                blo, bhi = sorted((bx1, bx2))
                low, high = max(lo, blo), min(hi, bhi)
                if high <= low:
                    continue
                first = kernel.Edge((low, y1), (high, y1))
                second = kernel.Edge((low, by1), (high, by1))
            else:
                if bx1 != bx2 or abs(bx1 - x1) >= distance:
                    continue
                blo, bhi = sorted((by1, by2))
                low, high = max(lo, blo), min(hi, bhi)
                if high <= low:
                    continue
                first = kernel.Edge((x1, low), (x1, high))
                second = kernel.Edge((bx1, low), (bx1, high))
            region.insert(kernel.Polygon(_pair_polygon(first, second, 1)))
    return region


def jofet_drc(
    graphene: kernel.Region, contact: kernel.Region, gate: kernel.Region
) -> dict[str, kernel.Region]:
    """Run the graphene JoFET rules and return the non-empty markers by rule.

    The gate oxide is a blanket ALD film and there is no channel marker. The
    channel is the graphene not under a contact, and it must lie in a gap
    between the facing edges of two contacts at most ``CHANNEL_MAX`` apart.

    Returns:
        Marker region for each rule that fails, keyed by rule ID.

    Raises:
        ValueError: If any input region is not rectilinear.
    """
    graphene, contact, gate = graphene.merged(), contact.merged(), gate.merged()
    for name, region in (("graphene", graphene), ("contact", contact), ("gate", gate)):
        if not region.non_rectilinear().is_empty():
            raise ValueError(f"{name} geometry must be rectilinear for JoFET DRC")
    channel = graphene - contact
    gap = _edge_pairs_region(
        contact.isolated_check(_dbu(CHANNEL_MAX) + 1, False, kernel.Region.Projection),
        0,
    )
    # Waive a spacing pair only when both edges border the channel, so that
    # foreign metal near the channel is still checked.
    contact_edges = list(contact.edges().each())
    channel_edges = _edges_intersection(contact_edges, list(channel.edges().each()))
    spacing_pairs = []
    for pair in contact.space_check(_dbu(GRC_S_1)).each():
        first = _edges_intersection([pair.first], channel_edges)
        second = _edges_intersection([pair.second], channel_edges)
        if (
            not first
            or not second
            or channel
            .interacting(kernel.Edges(first))
            .interacting(kernel.Edges(second))
            .is_empty()
        ):
            spacing_pairs.append(pair)
    bypass = kernel.Region()
    for mesa in graphene.each():
        if contact.overlapping(kernel.Region([mesa])).count() != 2:
            bypass.insert(mesa)
    # A width check sees only overlap that exists, so a contact that touches
    # the graphene, or borders the channel, without overlap is flagged too.
    no_graphene = contact.interacting(graphene).not_overlapping(graphene)
    gate_overlap = kernel.Region()
    gate_enclosure = kernel.Region()
    for polygon in channel.each_merged():
        active_channel = kernel.Region([polygon])
        adjacent = contact.interacting(active_channel)
        driven = gate.overlapping(active_channel)
        gate_overlap += _edge_pairs_region(
            (driven & adjacent).width_check(_dbu(TG_O_1)), 1
        )
        gate_overlap += adjacent.not_overlapping(driven)
        sides = _edges_difference(
            list(active_channel.edges().each()), list(contact.edges().each())
        )
        gate_enclosure += _enclosed_markers(sides, driven, _dbu(TG_E_1))
        outside = _edges_difference(sides, _edge_inside_parts(sides, driven))
        gate_enclosure += _edge_strips(outside)
    markers = {
        "GR.O.1": _edge_pairs_region((graphene & contact).width_check(_dbu(GR_O_1)), 1)
        + no_graphene,
        "GR.E.1": _edge_pairs_region(contact.enclosing_check(graphene, _dbu(GR_E_1)), 1)
        + (channel - gap),
        "GR.C.1": bypass,
        "GRC.S.1": _edge_pairs_region(kernel.EdgePairs(spacing_pairs), 1),
        "TG.O.1": gate_overlap,
        "TG.E.1": gate_enclosure,
        "TG.C.1": channel - gate,
    }
    return {rule: region for rule, region in markers.items() if not region.is_empty()}


def _layers(c: Component) -> tuple[kernel.Region, kernel.Region, kernel.Region]:
    """Return the graphene, contact and top-gate regions of ``c``."""
    return (
        _region(c, LAYER.GRAPHENE),
        _region(c, LAYER.GRAPHENE_CONTACT),
        _region(c, LAYER.TOP_GATE),
    )


def _box(x0: float, y0: float, x1: float, y1: float) -> kernel.Region:
    """Return a rectangular region in database units from micrometre bounds."""
    return _box_region(_dbu(x0), _dbu(y0), _dbu(x1), _dbu(y1))


@pytest.mark.parametrize("cell", [jofet, jofet_gate_access, jofet_dc_witness])
def test_cells_are_clean(cell) -> None:
    """The cells at their defaults pass every rule."""
    assert jofet_drc(*_layers(cell())) == {}


def test_all_limits_at_once_are_clean() -> None:
    """A device drawn at every limit together still passes."""
    assert jofet_drc(*_layers(jofet(**AT_LIMIT))) == {}


def test_channel_length_limit() -> None:
    """Contacts up to ``CHANNEL_MAX`` apart form a channel, wider ones do not."""
    assert jofet_drc(*_layers(jofet(channel_length=CHANNEL_MAX))) == {}

    markers = jofet_drc(*_layers(jofet(channel_length=CHANNEL_MAX + STEP)))
    assert set(markers) == {"GR.E.1"}


@pytest.mark.parametrize(
    ("rule", "kwargs", "count"),
    [
        ("GR.O.1", {"contact_overlap": GR_O_1}, 2),  # one per contact
        ("GR.E.1", {"contact_enclosure": GR_E_1}, 4),  # both ends of each contact
        ("TG.O.1", {"gate_overlap": TG_O_1}, 2),  # one per contact
        (
            "TG.E.1",
            {"contact_enclosure": GR_E_1, "gate_extension": TG_E_1 - GR_E_1},
            2,  # both ends of the gate
        ),
    ],
)
def test_dimension_rule_flips_one_step_past_limit(
    rule: str, kwargs: dict, count: int
) -> None:
    """Each dimension passes at its limit and fails 2 nm short of it."""
    assert jofet_drc(*_layers(jofet(**kwargs))) == {}

    last = next(reversed(kwargs))
    short = {**kwargs, last: round(kwargs[last] - STEP, 3)}
    markers = jofet_drc(*_layers(jofet(**short)))

    assert set(markers) == {rule}
    assert markers[rule].count() == count


def test_tg_c_1_flags_an_uncovered_channel() -> None:
    """A gate that leaves part of the channel bare fails, at the gap."""
    graphene, contact, gate = _layers(jofet())
    notch = _box(-0.2, -2.0, 0.2, 2.0)
    markers = jofet_drc(graphene, contact, gate - notch)

    assert set(markers) == {"TG.C.1"}
    assert markers["TG.C.1"].bbox() == (notch & graphene - contact).bbox()


def test_gr_c_1_flags_a_strap_across_the_channel() -> None:
    """Contact metal bridging the channel shorts source to drain."""
    graphene, contact, gate = _layers(jofet())
    strap = _box(-1.0, 10.5, 1.0, 11.5)

    assert set(jofet_drc(graphene, contact + strap, gate)) == {"GR.C.1", "GR.E.1"}


def test_gr_c_1_flags_a_missing_contact() -> None:
    """A mesa with only one contact has no channel to gate."""
    graphene, contact, gate = _layers(jofet())
    drain = contact.interacting(_box(1.0, -1.0, 2.0, 1.0))

    # The drain-side graphene is then neither enclosed nor gated either.
    assert set(jofet_drc(graphene, contact - drain, gate)) == {
        "GR.C.1",
        "GR.E.1",
        "TG.C.1",
        "TG.E.1",
    }


def test_gr_e_1_flags_graphene_past_the_contact() -> None:
    """Graphene that runs out past a contact edge fails."""
    graphene, contact, gate = _layers(jofet())
    cut = _box(0.0, 9.9, 4.0, 10.5)  # the drain now stops 0.1 µm short of its edge
    markers = jofet_drc(graphene, contact - cut, gate)

    # The exposed strip is also graphene outside the gate.
    assert set(markers) == {"GR.E.1", "TG.C.1", "TG.E.1"}
    assert markers["GR.E.1"].bbox().top == _dbu(10.0)


def test_overlap_rules_flag_missing_overlap() -> None:
    """Graphene or a gate that only touches a contact fails."""
    graphene, contact, gate = _layers(jofet())
    x = jofet().info["channel_length"] / 2

    channel_only = _box(-x, -10.0, x, 10.0)
    assert set(jofet_drc(channel_only, contact, gate)) == {"GR.O.1", "GR.C.1"}

    gate_to_edge = gate - _box(x, -12.0, 1.0, 12.0)
    assert set(jofet_drc(graphene, contact, gate_to_edge)) == {"TG.O.1"}


def test_tg_o_1_ignores_a_floating_gate_island() -> None:
    """Gate metal not connected to the channel gate gives no overlap.

    The gate is trimmed back off the drain, which fails on its own, and a
    separate gate rectangle sits on the drain instead.
    """
    graphene, contact, gate = _layers(jofet())
    trimmed = gate - _box(0.175, -12.0, 1.0, 12.0)
    island = _box(0.8, -2.0, 1.1, 2.0)

    assert set(jofet_drc(graphene, contact, trimmed)) == {"TG.O.1"}
    markers = jofet_drc(graphene, contact, trimmed + island)
    assert set(markers) == {"TG.O.1"}
    assert markers["TG.O.1"].bbox().left == _dbu(0.175)


def test_grc_s_1_checks_metal_next_to_the_channel() -> None:
    """Contact metal beside the channel is not covered by its waiver."""
    graphene, contact, gate = _layers(jofet())
    stub = _box(-0.05, 10.6, 0.05, 10.8)

    assert set(jofet_drc(graphene, contact + stub, gate)) == {"GRC.S.1"}


def test_tg_o_1_checks_gate_overlap_per_channel() -> None:
    """One gate cannot supply overlap for another gate on a shared contact."""
    graphene, contact, gate = _layers(jofet())
    shift = (_dbu(3.35), 0)
    trimmed = gate - _box(0.175, -12.0, 1.0, 12.0)
    markers = jofet_drc(
        graphene + graphene.moved(shift),
        contact + contact.moved(shift),
        trimmed + gate.moved(shift),
    )
    assert set(markers) == {"TG.O.1"}


@pytest.mark.parametrize(("gap", "flagged"), [(GRC_S_1, False), (GRC_S_1 - STEP, True)])
def test_grc_s_1_spacing_between_devices(gap: float, flagged: bool) -> None:
    """Two devices side by side need 1 µm between their contacts.

    The two contacts of one device sit a channel length apart, well under the
    limit, and are waived because the channel lies between them.
    """
    graphene, contact, gate = _layers(jofet())
    shift = (_dbu(contact.bbox().width() / 1000 + gap), 0)
    markers = jofet_drc(
        graphene + graphene.moved(shift),
        contact + contact.moved(shift),
        gate + gate.moved(shift),
    )

    assert set(markers) == ({"GRC.S.1"} if flagged else set())


@pytest.mark.parametrize(("gap", "flagged"), [(GRC_S_1, False), (GRC_S_1 - STEP, True)])
def test_grc_s_1_spacing_to_a_lead_above_the_channel(gap: float, flagged: bool) -> None:
    """A contact-metal lead passing above the device is not waived.

    Its spacing marker reaches across both contacts and touches the waived
    markers across the channel, so it must be judged on its own.
    """
    graphene, contact, gate = _layers(jofet(gate_extension=0.5))  # clear the lead
    top = contact.bbox().top / 1000
    lead = _box(-5.0, top + gap, 5.0, top + gap + 2.0)
    markers = jofet_drc(graphene, contact + lead, gate)

    assert set(markers) == ({"GRC.S.1"} if flagged else set())
    if flagged:
        assert markers["GRC.S.1"].bbox().top == _dbu(top + gap) + 1


@pytest.mark.parametrize("gate_half_width", [0, 9])
def test_gate_enclosure_detects_uncovered_channel_sides(gate_half_width: int) -> None:
    """A missing gate or a gate ending inside the channel fails enclosure."""
    graphene, contact, _ = _layers(jofet())
    gate = _box(-0.275, -gate_half_width, 0.275, gate_half_width)
    assert {"TG.E.1", "TG.C.1"} <= jofet_drc(graphene, contact, gate).keys()


def test_one_contact_cannot_define_a_channel_gap() -> None:
    """A notch between two arms of one conductor is not a channel."""
    graphene, contact, gate = _layers(jofet())
    contact += _box(-3.175, 10.25, 3.175, 11.5)
    assert {"GR.E.1", "GR.C.1"} <= jofet_drc(graphene, contact, gate).keys()


def test_enclosed_markers_follow_the_overlapping_edge() -> None:
    """A short gate edge marks only the channel side it runs along."""
    side = kernel.Edge((0, 0), (1000, 0))
    driven = _box_region(-100, -1000, 1100, 1000) - _box_region(400, 200, 1100, 1000)
    markers = _enclosed_markers([side], driven, 500)
    assert markers.count() == 1
    bounds = markers.bbox()
    assert bounds.left == 399
    assert bounds.right == 1001


def test_jofet_drc_rejects_non_rectilinear_geometry() -> None:
    """Non-rectilinear geometry fails loudly instead of passing with no markers."""
    graphene = kernel.Region([
        kernel.Polygon([(0, 0), (10, 0), (10, 10), (5, 12), (0, 10)])
    ])
    empty = kernel.Region()
    with pytest.raises(ValueError, match="graphene geometry must be rectilinear"):
        jofet_drc(graphene, empty, empty)
