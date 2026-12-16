"""Suspended membrane cells: vacuum-gap capacitors, drum resonators and nanowires."""

from __future__ import annotations

import math
import sys
from typing import Literal

import gdsfactory as gf
from gdsfactory.typings import CrossSectionSpec, LayerSpec

from qpdk._v10 import LAYER, get_vacuum_gap, straight
from qpdk._v10.devices import (
    _resolve_cross_section as _resolve_device_cross_section,
    _resolve_layer,
)
from qpdk._v10.inductors import (
    MeanderCornerStyle,
    get_etch_section,
    meander_inductor,
    meander_inductor_cross_section,
)

__all__ = [
    "NANOWIRE_WIDTH_RANGE",
    "drum_lc_resonator",
    "nanowire_resonator",
    "vacuum_gap_capacitor",
    "validate_nanowire_layout",
]

_WORK_LAYER = (0, 0)
_CIRCLE_POINTS = 128
NANOWIRE_WIDTH_RANGE = (0.05, 1.0)
"""Allowed nanowire width range in µm."""


def _resolve_cross_section(cross_section: CrossSectionSpec) -> gf.CrossSection:
    """Resolve a cross-section spec, including the meander profile name."""
    if isinstance(cross_section, str) and (
        cross_section == "meander_inductor_cross_section"
    ):
        return meander_inductor_cross_section()
    return _resolve_device_cross_section(cross_section)


def _disc(radius: float, center: tuple[float, float] = (0.0, 0.0)) -> gf.Component:
    """Return a polygonal disc of radius centred on center on the working layer."""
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
    """Return an axis-aligned box on the working layer."""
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
    """Subtract metal from pieces added in v9 order, keeping each piece's cuts.

    v9 adds overlapping Region pieces without merging before subtracting metal,
    so metal boundaries keep cuts from every piece edge. gdsfactory 10 merges
    overlapping boolean operands, so subtract each piece separately and recombine.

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


def _add_rect(
    component: gf.Component,
    layer: LayerSpec,
    *,
    x_center: float,
    width: float,
    y0: float,
    y1: float,
) -> None:
    """Add a rectangle centred at x_center spanning y0 to y1."""
    x_lo = x_center - width / 2
    x_hi = x_center + width / 2
    y_lo, y_hi = sorted((y0, y1))
    component.add_polygon(
        [(x_lo, y_lo), (x_hi, y_lo), (x_hi, y_hi), (x_lo, y_hi)],
        layer=_resolve_layer(layer),
    )


def _is_concrete(*values: object) -> bool:
    """Return whether all values are concrete scalars rather than JAX tracers."""
    jax = sys.modules.get("jax")
    return all(
        isinstance(value, int | float)
        or (
            getattr(value, "shape", None) == ()
            and not (jax is not None and isinstance(value, jax.core.Tracer))
        )
        for value in values
    )


@gf.cell(tags=["capacitors"])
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

    The suspended part spans the electrode plus the etched gap to the ring,
    a diameter of :math:`2(a + \text{etch\_gap})`. With the defaults that is
    19 µm over a 15 µm electrode, so the mechanics of the drawn membrane are
    not those of the 15 µm drum of
    :cite:`pirkkalainenSqueezingQuantumNoise2015`.

    Port ``o1`` connects to the bottom electrode through a lead that passes
    under the membrane in a slot of the ring. Port ``o2`` connects to the ring
    and through it to the membrane. The plate overlap is set by the bottom
    electrode, so the parallel-plate capacitance is
    :math:`C = \varepsilon_0 \pi a^2 / d`.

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
    _add_polygons(c, metal, xs.layer)
    _add_polygons(c, etch, etch_layer)
    _add_polygons(c, membrane, LAYER.VG_TOP)
    _add_polygons(c, sacrificial, LAYER.VG_SAC)

    for name, x, orientation in (("o1", -r_etch, 180), ("o2", r_etch, 0)):
        c.add_port(
            name=name,
            center=(x, 0),
            width=wire_width,
            orientation=orientation,
            layer=_resolve_layer(xs.layer),
            port_type="electrical",
            cross_section=xs,
        )

    c.info["vacuum_gap"] = get_vacuum_gap()
    c.info["overlap_area"] = math.pi * radius**2
    return c


@gf.cell(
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

    The resonance is
    :math:`\omega_\text{r} = 1/\sqrt{L (C_\text{d} + C_\text{p} + C_\text{c})}`
    in the lumped model. The default meander is about 23 mm of wire, a
    substantial fraction of a guided wavelength near 7 GHz on silicon, so this
    layout is not a lumped inductor there and its real resonances differ from
    the lumped model. Simulate the layout before relying on its frequency.

    Args:
        radius: Drum bottom-electrode radius in µm.
        support: How the drum membrane is held, ``"rim"`` or ``"legs"``.
        n_turns: Number of meander inductor runs. Must be odd. The default
            gives about 14 nH, the inductance of
            :cite:`pirkkalainenSqueezingQuantumNoise2015`.
        turn_length: Length of each meander run in µm.
        inductor_cross_section: Cross-section of the meander wire, the drum
            leads and the internal wiring. Must use the same conductor layer
            as ``cross_section``.
        coupling_gap: Gap between the coupling pad and the feedline centre
            conductor in µm.
        coupling_pad_size: Side length of the square coupling pad in µm.
        margin: Spacing in µm between the pad, inductor, drum and the edge of
            the etched window.
        cross_section: Cross-section of the feedline. Must use the same
            conductor layer as ``inductor_cross_section``.

    Returns:
        Component: The resonator with feedline ports ``o1`` and ``o2``.

    Raises:
        ValueError: If ``n_turns`` is even, a spacing is not positive, or the
            two cross-sections use different conductor layers.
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
    feed_layer = _resolve_layer(feed_xs.layer)
    feed_etch_width = get_etch_section(feed_xs).width
    wire_xs = _resolve_cross_section(inductor_cross_section)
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


def validate_nanowire_layout(
    *,
    wire_width: float,
    n_turns: int,
    wire_gap: float,
    wire_length: float,
    lead_length: float,
    pad_width: float,
    pad_height: float,
    pad_ground_gap: float,
    coupling_gap: float,
    feedline_length: float | None = None,
) -> None:
    """Check that a nanowire resonator layout can be drawn.

    Traced values are skipped, as they cannot be compared under JIT.

    Args:
        wire_width: Nanowire width in µm.
        n_turns: Number of nanowire runs.
        wire_gap: Gap between runs in µm.
        wire_length: Length of each nanowire run in µm.
        lead_length: Length of each lead between the meander and a pad in µm.
        pad_width: Pad size along the feedline in µm.
        pad_height: Pad size across the feedline in µm.
        pad_ground_gap: Gap between the pads and the side grounds in µm.
        coupling_gap: Gap between the upper pad and the feedline in µm.
        feedline_length: Length of the feedline in µm. ``None`` skips the
            feedline check.

    Raises:
        ValueError: If the wire width is out of range, ``n_turns`` is even or
            not positive, a length or gap is not positive, the meander is wider
            than the pads, or the feedline is shorter than the ground window.
    """
    w_min, w_max = NANOWIRE_WIDTH_RANGE
    if _is_concrete(wire_width) and not w_min <= wire_width <= w_max:
        raise ValueError(
            f"wire_width must be between {w_min} and {w_max} µm, got {wire_width}"
        )
    if n_turns < 1 or n_turns % 2 == 0:
        raise ValueError(
            f"n_turns must be a positive odd number so the wire ends on the "
            f"opposite pad, got {n_turns}"
        )
    for name, value in {
        "wire_gap": wire_gap,
        "wire_length": wire_length,
        "lead_length": lead_length,
        "pad_width": pad_width,
        "pad_height": pad_height,
        "pad_ground_gap": pad_ground_gap,
        "coupling_gap": coupling_gap,
        "feedline_length": feedline_length,
    }.items():
        if value is not None and _is_concrete(value) and value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    wire_extent = n_turns * wire_width + (n_turns - 1) * wire_gap
    if _is_concrete(wire_extent, pad_width) and wire_extent > pad_width:
        raise ValueError(
            f"The meander is {wire_extent} µm wide, more than pad_width={pad_width}"
        )
    if feedline_length is None:
        return
    window_width = pad_width + 2 * pad_ground_gap
    if _is_concrete(feedline_length, window_width) and feedline_length < window_width:
        raise ValueError(
            f"feedline_length={feedline_length} must be at least "
            f"pad_width + 2 * pad_ground_gap = {window_width}"
        )


@gf.cell(
    tags=["resonators", "inductors"],
)
def nanowire_resonator(
    wire_width: float = 0.1,
    wire_length: float = 40.0,
    n_turns: int = 1,
    wire_gap: float | None = None,
    lead_length: float | None = None,
    corner_style: MeanderCornerStyle = "sharp",
    radius: float | None = None,
    pad_width: float = 300.0,
    pad_height: float = 150.0,
    pad_ground_gap: float = 50.0,
    coupling_gap: float = 4.0,
    contact_overlap: float = 2.0,
    feedline_length: float = 500.0,
    cross_section: CrossSectionSpec = "cpw",
    wire_layer: LayerSpec = LAYER.NbTiN,
) -> gf.Component:
    r"""Creates a lumped resonator from a high-kinetic-inductance nanowire.

    A nanowire on ``wire_layer`` joins two capacitor pads. The upper pad sits
    ``coupling_gap`` below the centre conductor of a CPW feedline and couples to
    it capacitively. The lower pad is tied to the ground plane along its bottom
    edge, so the resonator is a parallel LC to ground, shunt-coupled to the
    feedline. The wire is straight for ``n_turns=1``, or a
    :func:`meander_inductor` with vertical runs of length ``wire_length``
    otherwise, so ``n_turns`` must be odd for the wire to end on the opposite
    pad. The meander sits ``lead_length`` away from both pads and joins each pad
    through one straight lead from its end run, so the wire contacts each pad
    once and the U-turns stay clear of the metal. ``info["n_squares"]`` is the
    drawn square count between the pad edges: the meander's
    ``n_squares_drawn`` plus ``lead_length / wire_width`` for each lead. The
    ``contact_overlap`` stubs under the pads are not counted.

    Design references for the nanowire geometry and its kinetic inductance are
    :cite:`joshiStrongKineticinductanceKerr2022,maleevaCircuitQuantumElectrodynamics2018`.

    Args:
        wire_width: Nanowire width in µm, between 0.05 and 1.
        wire_length: Length of each nanowire run in µm. The gap between the
            pads is ``wire_length + 2 * lead_length``.
        n_turns: Number of nanowire runs (odd). 1 gives a straight wire.
        wire_gap: Gap between adjacent runs in µm. Defaults to ``wire_width``.
        lead_length: Length of the straight leads between the meander and each
            pad in µm, which is also the clearance between the U-turns and the
            pads. Defaults to ``wire_gap``.
        corner_style: Corner style of a meandered wire, see
            :func:`meander_inductor`.
        radius: Centreline radius for ``"round"`` corners in µm.
        pad_width: Pad size along the feedline in µm.
        pad_height: Pad size across the feedline in µm.
        pad_ground_gap: Gap between the pads and the ground plane at the sides
            in µm.
        coupling_gap: Gap between the feedline centre conductor and the upper pad
            in µm.
        contact_overlap: Length of the nanowire stubs that overlap the pads in µm.
        feedline_length: Length of the feedline in µm.
        cross_section: Cross-section of the feedline.
        wire_layer: Layer of the nanowire.

    Returns:
        Component with feedline ports ``o1`` and ``o2``.

    Raises:
        ValueError: If the wire width is out of range, ``n_turns`` is even or
            not positive, a length is not positive, or the wire does not fit
            between the pads or the feedline is too short.
    """
    if contact_overlap <= 0:
        raise ValueError(f"contact_overlap must be positive, got {contact_overlap}")
    if contact_overlap > pad_height:
        raise ValueError(
            f"contact_overlap={contact_overlap} must not exceed pad_height={pad_height}"
        )

    xs = _resolve_cross_section(cross_section)
    metal_layer = xs.layer
    etch_layer = _resolve_layer(get_etch_section(xs).layer)
    centre_width = xs.width

    window_width = pad_width + 2 * pad_ground_gap
    wire_layer_tuple = _resolve_layer(wire_layer)
    wire_xs = gf.cross_section.cross_section(
        width=wire_width, layer=wire_layer_tuple, domain="electrical"
    )
    wire_gap = wire_width if wire_gap is None else wire_gap
    lead_length = wire_gap if lead_length is None else lead_length
    validate_nanowire_layout(
        wire_width=wire_width,
        n_turns=n_turns,
        wire_gap=wire_gap,
        wire_length=wire_length,
        lead_length=lead_length,
        pad_width=pad_width,
        pad_height=pad_height,
        pad_ground_gap=pad_ground_gap,
        coupling_gap=coupling_gap,
        feedline_length=feedline_length,
    )
    wire = meander_inductor(
        n_turns=n_turns,
        turn_length=wire_length,
        cross_section=wire_xs,
        wire_gap=wire_gap,
        add_etch=False,
        corner_style=corner_style,
        radius=radius,
    )
    c = gf.Component()

    feed = c << straight(length=feedline_length, cross_section=xs)
    feed.center = (0, 0)

    pad_top = -centre_width / 2 - coupling_gap
    pad_bottom = pad_top - pad_height
    pad_separation = wire_length + 2 * lead_length
    ground_pad_top = pad_bottom - pad_separation
    ground_pad_bottom = ground_pad_top - pad_height

    _add_rect(
        c,
        etch_layer,
        x_center=0,
        width=window_width,
        y0=ground_pad_bottom,
        y1=-centre_width / 2,
    )
    for y0 in (pad_bottom, ground_pad_bottom):
        _add_rect(
            c,
            metal_layer,
            x_center=0,
            width=pad_width,
            y0=y0,
            y1=y0 + pad_height,
        )

    wire_ref = c << wire
    wire_ref.rotate(90)
    y_mid = pad_bottom - pad_separation / 2
    wire_ref.center = (0, y_mid)
    for port in wire_ref.ports:
        x, y = port.center
        outward = 1 if y > y_mid else -1
        y_end = y + outward * (lead_length + contact_overlap)
        _add_rect(
            c,
            wire_layer_tuple,
            x_center=x,
            width=wire_width,
            y0=min(y, y_end),
            y1=max(y, y_end),
        )

    c.add_ports(feed.ports)
    c.info["n_squares"] = wire.info["n_squares_drawn"] + 2 * lead_length / wire_width
    c.info["n_squares_convention"] = wire.info["n_squares_convention"]
    c.info["wire_gap"] = wire_gap
    c.info["lead_length"] = lead_length
    return c
