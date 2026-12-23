r"""Suspended vacuum-gap (drum) capacitor and drum LC resonator cells.

The drum is a parallel-plate capacitor whose top electrode is an aluminium
membrane suspended a vacuum gap above a circular bottom electrode in ``M1``
:cite:`cicakLowlossSuperconductingResonant2010,mercierdelepinayRealizationDirectionalAmplification2019`.
The default 15 µm drum and the resonator layout follow the Aalto University
device of :cite:`pirkkalainenSqueezingQuantumNoise2015`.
The membrane is drawn on ``VG_TOP`` and the sacrificial layer that holds it up
during fabrication on ``VG_SAC``. Wherever ``VG_TOP`` lies outside ``VG_SAC``
the membrane lands on ``M1`` and is clamped there.

The gap is not a cell parameter. It is set by the layer stack, see
:func:`qpdk.tech.get_vacuum_gap`.
"""

from __future__ import annotations

import math
from typing import Literal

import gdsfactory as gf
from gdsfactory.typings import CrossSectionSpec, LayerSpec

from qpdk.cells.inductor import meander_inductor
from qpdk.cells.waveguides import straight
from qpdk.tech import (
    LAYER,
    _resolve_cross_section,
    _resolve_layer,
    get_etch_section,
    get_vacuum_gap,
    meander_inductor_cross_section,
)

__all__ = ["drum_lc_resonator", "vacuum_gap_capacitor"]

_WORK_LAYER = (0, 0)
_CIRCLE_POINTS = 128


def _disc(radius: float, center: tuple[float, float] = (0.0, 0.0)) -> gf.Component:
    """Return a polygonal disc of ``radius`` centred on ``center``."""
    cx, cy = center
    points = [
        (
            cx + radius * math.cos(2 * math.pi * index / _CIRCLE_POINTS),
            cy + radius * math.sin(2 * math.pi * index / _CIRCLE_POINTS),
        )
        for index in range(_CIRCLE_POINTS)
    ]
    component = gf.Component()
    component.add_polygon(points, layer=_WORK_LAYER)
    return component


def _box(x0: float, y0: float, x1: float, y1: float) -> gf.Component:
    """Return the axis-aligned box spanned by two corners."""
    component = gf.Component()
    component.add_polygon(
        [(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
        layer=_WORK_LAYER,
    )
    return component


def _rotated_box(
    x0: float, y0: float, x1: float, y1: float, angle: float
) -> gf.Component:
    """Return an axis-aligned box rotated counterclockwise by angle in degrees."""
    radians = math.radians(angle)
    cos, sin = math.cos(radians), math.sin(radians)
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    component = gf.Component()
    component.add_polygon(
        [(x * cos - y * sin, x * sin + y * cos) for x, y in corners],
        layer=_WORK_LAYER,
    )
    return component


def _union(*components: gf.Component) -> gf.Component:
    """Return the merged union of work-layer components."""
    combined = gf.Component()
    for component in components:
        for polygon in component.polygons(_WORK_LAYER):
            combined.add_polygon(polygon, layer=_WORK_LAYER)
    return gf.merge(combined, layer=_WORK_LAYER)


def _subtract(a: gf.Component, b: gf.Component) -> gf.Component:
    """Return the work-layer difference of two components."""
    return gf.boolean(
        a,
        b,
        operation="not",
        layer=_WORK_LAYER,
        layer1=_WORK_LAYER,
        layer2=_WORK_LAYER,
    )


def _intersect(a: gf.Component, b: gf.Component) -> gf.Component:
    """Return the work-layer intersection of two components."""
    return gf.boolean(
        a,
        b,
        operation="and",
        layer=_WORK_LAYER,
        layer1=_WORK_LAYER,
        layer2=_WORK_LAYER,
    )


def _subtract_pieces(metal: gf.Component, *pieces: gf.Component) -> gf.Component:
    """Subtract metal from pieces in input order, keeping each piece's cuts.

    Overlapping pieces are subtracted without merging first, so metal boundaries
    keep cuts from every piece edge. gdsfactory merges overlapping boolean
    operands, so subtract each piece separately and recombine.

    Returns:
        Work-layer component containing the pieces minus metal.
    """
    result = _subtract(pieces[0], metal)
    for piece in pieces[1:]:
        result = _union(_subtract(result, piece), _subtract(piece, metal))
    return result


def _is_empty(component: gf.Component) -> bool:
    """Return whether a work-layer component holds no polygons."""
    return not component.polygons(_WORK_LAYER)


def _layer_component(component: gf.Component, layer: LayerSpec) -> gf.Component:
    """Return one flattened merged layer of a component on the working layer."""
    layer_tuple = _resolve_layer(layer)
    polygons = component.get_polygons(merge=True, by="tuple").get(layer_tuple, [])
    result = gf.Component()
    for polygon in polygons:
        result.add_polygon(polygon, layer=_WORK_LAYER)
    return result


def _add_polygons(
    component: gf.Component, source: gf.Component, layer: LayerSpec
) -> None:
    """Add the work-layer polygons of source to component on layer."""
    target = _resolve_layer(layer)
    for polygon in source.polygons(_WORK_LAYER):
        component.add_polygon(polygon, layer=target)


@gf.cell(symbol="symbols/vacuum_gap_capacitor.svg", tags=["capacitors"])
def vacuum_gap_capacitor(
    radius: float = 7.5,
    support: Literal["rim", "legs"] = "rim",
    etch_gap: float = 2.0,
    rim_width: float = 3.0,
    n_legs: int = 4,
    leg_width: float = 2.0,
    cross_section: CrossSectionSpec = meander_inductor_cross_section,
) -> gf.Component:
    r"""Creates a suspended vacuum-gap parallel-plate (drum) capacitor.

    A circular bottom electrode of radius :math:`a` in ``M1`` sits under an
    aluminium membrane on ``VG_TOP``, separated by the vacuum gap :math:`d` of
    the layer stack, after
    :cite:`cicakLowlossSuperconductingResonant2010,pirkkalainenSqueezingQuantumNoise2015`.
    The membrane is clamped onto an ``M1`` ring around the electrode, either
    along its whole edge (``support="rim"``) or through ``n_legs`` radial legs
    (``support="legs"``). ``VG_SAC`` marks the sacrificial layer under the
    suspended part.

    In the Aalto process the membrane is evaporated on a sacrificial
    amorphous-silicon layer that is etched away to release it
    :cite:`mercierdelepinayRealizationDirectionalAmplification2019`. Here the
    membrane lands on ``M1``, since the layer stack measures the gap from the
    top of ``M1``.

    The suspended part spans the electrode plus the etched gap to the ring,
    a diameter of :math:`2(a + \text{etch\_gap})`. With the defaults that is
    19 µm over a 15 µm electrode, so the mechanics of the drawn membrane are
    not those of the 15 µm drum of
    :cite:`pirkkalainenSqueezingQuantumNoise2015`.
    Port ``o1`` connects to the bottom electrode through a lead that passes
    under the membrane in a slot of the ring. Port ``o2`` connects to the ring
    and through it to the membrane. The plate overlap is set by the bottom
    electrode, so the parallel-plate capacitance is
    :math:`C = \varepsilon_0 \pi a^2 / d`, see
    :func:`qpdk.models.drum.vacuum_gap_capacitance_analytical`.

    Args:
        radius: Bottom-electrode radius :math:`a` in µm.
        support: How the membrane is held, ``"rim"`` or ``"legs"``.
        etch_gap: Etched gap in µm between electrode and ring, and between ring
            and ground.
        rim_width: Width of the ``M1`` ring the membrane lands on, in µm.
        n_legs: Number of radial legs for ``support="legs"``.
        leg_width: Width of each leg in µm for ``support="legs"``.
        cross_section: Cross-section of the two leads and ports.

    Returns:
        Component: The drum capacitor with ports ``o1`` (bottom electrode) and
            ``o2`` (membrane).

    Raises:
        ValueError: If a dimension is not positive, ``support`` is unknown,
            ``n_legs`` < 1, or a leg would land on the lead slot.
    """
    for name, value in (
        ("radius", radius),
        ("etch_gap", etch_gap),
        ("rim_width", rim_width),
        ("leg_width", leg_width),
    ):
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    if support not in {"rim", "legs"}:
        raise ValueError(f"support must be 'rim' or 'legs', got {support!r}")
    if support == "legs" and n_legs < 1:
        raise ValueError(f"n_legs must be at least 1, got {n_legs}")

    xs = _resolve_cross_section(cross_section)
    if xs.layer is None:
        msg = f"Cross-section '{xs.name}' has no core layer."
        raise ValueError(msg)
    wire_layer = _resolve_layer(xs.layer)
    wire_width = xs.width
    etch_section = get_etch_section(xs)
    etch_layer = _resolve_layer(etch_section.layer)
    etch_width = etch_section.width
    slot_half_width = wire_width / 2 + etch_width

    r_ring_in = radius + etch_gap
    r_ring_out = r_ring_in + rim_width
    r_land = (r_ring_in + r_ring_out) / 2
    r_etch = r_ring_out + etch_gap

    slot = _box(-r_etch, -slot_half_width, 0, slot_half_width)
    slot_full = _box(-r_etch, -slot_half_width, r_etch, slot_half_width)
    inner = _disc(r_ring_in)
    ring = _subtract(_subtract(_disc(r_ring_out), inner), slot)
    metal = _union(
        _disc(radius),
        _box(-r_etch, -wire_width / 2, 0, wire_width / 2),
        ring,
        _box(r_land, -wire_width / 2, r_etch, wire_width / 2),
    )
    etch = _subtract_pieces(metal, _disc(r_etch), slot_full)
    sacrificial = _union(
        inner,
        _box(-r_land, -slot_half_width, 0, slot_half_width),
    )

    if support == "rim":
        membrane = _disc(r_land)
    else:
        membrane = _disc(radius + etch_gap / 2)
        offset = 0.5 if n_legs % 2 == 0 else 0.0
        legs = []
        for k in range(n_legs):
            angle = 360 * (k + offset) / n_legs
            leg = _rotated_box(0, -leg_width / 2, r_land, leg_width / 2, angle)
            if not _is_empty(_intersect(_subtract(leg, inner), slot)):
                raise ValueError(
                    f"Leg at {angle:.1f}° lands on the o1 lead slot; "
                    "change n_legs or leg_width"
                )
            legs.append(leg)
        membrane = _union(membrane, *legs)

    c = gf.Component()
    _add_polygons(c, metal, wire_layer)
    _add_polygons(c, etch, etch_layer)
    _add_polygons(c, membrane, LAYER.VG_TOP)
    _add_polygons(c, sacrificial, LAYER.VG_SAC)

    for name, x, orientation in (("o1", -r_etch, 180), ("o2", r_etch, 0)):
        c.add_port(
            name=name,
            center=(x, 0),
            width=wire_width,
            orientation=orientation,
            layer=wire_layer,
            port_type="electrical",
            cross_section=xs,
        )

    c.info["vacuum_gap"] = get_vacuum_gap()
    c.info["overlap_area"] = math.pi * radius**2
    return c


@gf.cell(
    symbol="symbols/drum_lc_resonator.svg",
    tags=["resonators", "capacitors", "inductors", "couplers"],
)
def drum_lc_resonator(
    radius: float = 7.5,
    support: Literal["rim", "legs"] = "rim",
    n_turns: int = 75,
    turn_length: float = 300.0,
    inductor_cross_section: CrossSectionSpec = "meander_inductor_cross_section",
    coupling_gap: float = 6.0,
    coupling_pad_size: float = 20.0,
    margin: float = 10.0,
    cross_section: CrossSectionSpec = "cpw",
) -> gf.Component:
    r"""Creates a drum LC resonator side-coupled to a CPW feedline.

    A meander inductor is shunted to ground by a
    :func:`vacuum_gap_capacitor` at its open end, forming the mechanically
    compliant LC circuit of :cite:`pirkkalainenSqueezingQuantumNoise2015`. The
    resonator couples capacitively to the feedline through a pad at
    ``coupling_gap`` from the centre conductor, after the capacitively coupled
    drum cavities of :cite:`ockeloenkorppiLowNoiseAmplificationFrequency2016`.
    The bottom electrode is the hot node and the membrane is grounded through
    the drum ring.
    The etched window sits below the feedline's lower ground plane, which is
    kept intact except for a notch around the pad. The notch leaves
    ``coupling_gap`` of clearance to the ground on the sides of the pad.

    The resonance is :math:`\omega_\text{r} = 1/\sqrt{L (C_\text{d} + C_\text{p} + C_\text{c})}`
    in the lumped model, see :func:`qpdk.models.drum.drum_lc_resonator`, which
    also lists what that model leaves out. The default meander is about 23 mm
    of wire, a substantial fraction of a guided wavelength near 7 GHz on
    silicon, so this layout is not a lumped inductor there and its real
    resonances differ from that model. Simulate the layout before relying on
    its frequency.

    Args:
        radius: Drum bottom-electrode radius in µm.
        support: How the drum membrane is held, ``"rim"`` or ``"legs"``.
        n_turns: Number of meander inductor runs. Must be odd. The default
            gives about 14 nH, the inductance of
            :cite:`pirkkalainenSqueezingQuantumNoise2015`.
        turn_length: Length of each meander run in µm.
        inductor_cross_section: Cross-section of the meander wire, the drum
            leads and the internal wiring.
        coupling_gap: Gap between the coupling pad and the feedline centre
            conductor in µm.
        coupling_pad_size: Side length of the square coupling pad in µm.
        margin: Spacing in µm between the pad, inductor, drum and the edge of
            the etched window.
        cross_section: Cross-section of the feedline.

    Returns:
        Component: The resonator with feedline ports ``o1`` and ``o2``.

    Raises:
        ValueError: If ``n_turns`` is even or a spacing is not positive.
    """
    if n_turns % 2 == 0:
        raise ValueError(
            "n_turns must be odd so that the inductor ends on the drum side"
        )
    for name, value in (
        ("coupling_gap", coupling_gap),
        ("coupling_pad_size", coupling_pad_size),
        ("margin", margin),
    ):
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")

    feed_xs = _resolve_cross_section(cross_section)
    if feed_xs.layer is None:
        msg = f"Cross-section '{feed_xs.name}' has no core layer."
        raise ValueError(msg)
    feed_layer = _resolve_layer(feed_xs.layer)
    feed_etch_width = get_etch_section(feed_xs).width
    wire_xs = _resolve_cross_section(inductor_cross_section)
    if wire_xs.layer is None:
        msg = f"Cross-section '{wire_xs.name}' has no core layer."
        raise ValueError(msg)
    wire_layer = _resolve_layer(wire_xs.layer)
    if wire_layer != feed_layer:
        raise ValueError(
            "cross_section and inductor_cross_section must use the same "
            f"conductor layer, got {feed_layer} and {wire_layer}"
        )
    etch_layer = _resolve_layer(get_etch_section(wire_xs).layer)
    wire_width = wire_xs.width

    tmp = gf.Component()
    inductor = meander_inductor(
        n_turns=n_turns,
        turn_length=turn_length,
        cross_section=wire_xs,
        add_etch=False,
    )
    ind = tmp << inductor
    drum_component = vacuum_gap_capacitor(
        radius=radius, support=support, cross_section=wire_xs
    )
    drum = tmp << drum_component

    pad_top = -feed_xs.width / 2 - coupling_gap
    pad_bottom = pad_top - coupling_pad_size
    ind.dmove((
        0,
        pad_bottom - margin - wire_width / 2 - ind.ports["o2"].center[1],
    ))
    node_x, node_y = ind.ports["o2"].center
    drum.dmove((node_x + margin - drum.ports["o1"].center[0], node_y))

    x_left = ind.ports["o1"].center[0] - margin
    x_right = drum.ports["o2"].center[0]
    y_bottom = ind.bbox.bottom - margin
    feed_gap_edge = -feed_xs.width / 2 - feed_etch_width
    window_top = pad_bottom
    notch = _box(
        node_x - coupling_pad_size - coupling_gap,
        pad_bottom,
        node_x + coupling_gap,
        max(feed_gap_edge, pad_top),
    )

    feed = tmp << straight(length=x_right - x_left + 2 * margin, cross_section=feed_xs)
    feed.dmove((x_left - margin, 0))

    metal = _union(
        _layer_component(tmp, wire_layer),
        _box(node_x - coupling_pad_size, pad_bottom, node_x, pad_top),
        _box(node_x - wire_width, node_y, node_x, pad_bottom),
        _box(
            node_x,
            node_y - wire_width / 2,
            node_x + margin,
            node_y + wire_width / 2,
        ),
        _box(
            x_left,
            ind.ports["o1"].center[1] - wire_width / 2,
            ind.ports["o1"].center[0],
            ind.ports["o1"].center[1] + wire_width / 2,
        ),
    )
    etch = _subtract_pieces(
        metal,
        _layer_component(tmp, etch_layer),
        _box(x_left, y_bottom, x_right, window_top),
        notch,
    )

    c = gf.Component()
    _add_polygons(c, metal, wire_layer)
    _add_polygons(c, etch, etch_layer)
    _add_polygons(c, _layer_component(tmp, LAYER.VG_TOP), LAYER.VG_TOP)
    _add_polygons(c, _layer_component(tmp, LAYER.VG_SAC), LAYER.VG_SAC)
    _add_polygons(c, _layer_component(tmp, LAYER.WG), LAYER.WG)
    c.add_ports(feed.ports)

    c.info["vacuum_gap"] = get_vacuum_gap()
    c.info["total_wire_length"] = inductor.info["total_wire_length"]
    c.info["n_squares"] = inductor.info["n_squares"]
    return c
