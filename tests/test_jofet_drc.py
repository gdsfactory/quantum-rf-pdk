"""Reference checks for the proposed graphene JoFET design rules.

The hosted QPDK deck does not run these rules yet. This module is their
reference implementation and the synthetic cases from
``docs/design_rules.md``: every rule has a layout at its limit that passes and
one a grid step past it that fails. All layouts are generated from the JoFET
cells, with no stored GDS.
"""

from __future__ import annotations

import klayout.db as kdb
import pytest
from gdsfactory.component import Component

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


def _region(c: Component, layer: tuple[int, int]) -> kdb.Region:
    """Merged region of ``layer`` in ``c``, hierarchy flattened."""
    dbu = c.kcl.dbu
    region = kdb.Region()
    for polygons in c.get_polygons(merge=True, by="tuple", layers=[layer]).values():
        for polygon in polygons:
            points = []
            for x, y in polygon:
                point = kdb.Point(round(float(x) / dbu), round(float(y) / dbu))
                if not points or points[-1] != point:
                    points.append(point)
            if len(points) > 1 and points[0] == points[-1]:
                points.pop()
            if len(points) >= 3:
                region.insert(kdb.Polygon(points))
    return region.merged()


def jofet_drc(
    graphene: kdb.Region, contact: kdb.Region, gate: kdb.Region
) -> dict[str, kdb.Region]:
    """Run the graphene JoFET rules and return the non-empty markers by rule.

    The gate oxide is a blanket ALD film and there is no channel marker. The
    channel is the graphene not under a contact, and it must lie in a gap
    between the facing edges of two contacts at most ``CHANNEL_MAX`` apart.

    Returns:
        Marker region for each rule that fails, keyed by rule ID.
    """
    graphene, contact, gate = graphene.merged(), contact.merged(), gate.merged()
    channel = graphene - contact
    gap = contact.isolated_check(
        _dbu(CHANNEL_MAX) + 1, False, kdb.Metrics.Projection
    ).polygons(0)
    # Waive a spacing pair only when both edges border the channel, so that
    # foreign metal near the channel is still checked.
    channel_edges = contact.edges() & channel.edges()
    spacing = kdb.EdgePairs()
    for pair in contact.space_check(_dbu(GRC_S_1)).each():
        first = kdb.Edges(pair.first) & channel_edges
        second = kdb.Edges(pair.second) & channel_edges
        if channel.interacting(first).interacting(second).is_empty():
            spacing.insert(pair)
    bypass = kdb.Region()
    for mesa in graphene.each():
        if contact.overlapping(kdb.Region(mesa)).count() != 2:
            bypass.insert(mesa)
    # A width check sees only overlap that exists, so a contact that touches
    # the graphene, or borders the channel, without overlap is flagged too.
    no_graphene = contact.interacting(graphene).not_overlapping(graphene)
    gate_overlap = kdb.Region()
    gate_enclosure = kdb.Region()
    for polygon in channel.each_merged():
        active_channel = kdb.Region(polygon)
        adjacent = contact.interacting(active_channel)
        driven = gate.overlapping(active_channel)
        gate_overlap += (driven & adjacent).width_check(_dbu(TG_O_1)).polygons(1)
        gate_overlap += adjacent.not_overlapping(driven)
        sides = active_channel.edges() - contact.edges()
        gate_enclosure += sides.enclosed_check(driven.edges(), _dbu(TG_E_1)).polygons(1)
        gate_enclosure += (sides - sides.inside_part(driven)).extended(
            0, 0, 1, 1, False
        )
    markers = {
        "GR.O.1": (graphene & contact).width_check(_dbu(GR_O_1)).polygons(1)
        + no_graphene,
        "GR.E.1": contact.enclosing_check(graphene, _dbu(GR_E_1)).polygons(1)
        + (channel - gap),
        "GR.C.1": bypass,
        "GRC.S.1": spacing.polygons(1),
        "TG.O.1": gate_overlap,
        "TG.E.1": gate_enclosure,
        "TG.C.1": channel - gate,
    }
    return {rule: region for rule, region in markers.items() if not region.is_empty()}


def _layers(c: Component) -> tuple[kdb.Region, kdb.Region, kdb.Region]:
    """Return the graphene, contact and top-gate regions of ``c``."""
    return (
        _region(c, LAYER.GRAPHENE),
        _region(c, LAYER.GRAPHENE_CONTACT),
        _region(c, LAYER.TOP_GATE),
    )


def _box(x0: float, y0: float, x1: float, y1: float) -> kdb.Region:
    """Return a rectangular KLayout region in micrometres."""
    return kdb.Region(kdb.Box(_dbu(x0), _dbu(y0), _dbu(x1), _dbu(y1)))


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
    shift = kdb.Vector(_dbu(3.35), 0)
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
    shift = kdb.Vector(_dbu(contact.bbox().width() / 1000 + gap), 0)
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
