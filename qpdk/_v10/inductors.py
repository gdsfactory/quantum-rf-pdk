"""Inductor and lumped-element resonator components for gdsfactory 10."""

from __future__ import annotations

import math
import sys
from collections.abc import Iterator
from math import ceil, floor, sqrt
from typing import Any, Literal

import gdsfactory as gf
from gdsfactory.typings import CrossSectionSpec, LayerSpec

from qpdk._v10 import LAYER, coplanar_waveguide, straight
from qpdk._v10.devices import (
    _merge_layers_with_etch,
    _resolve_cross_section as _resolve_device_cross_section,
    _resolve_layer,
)


def _resolve_cross_section(cross_section: CrossSectionSpec) -> gf.CrossSection:
    """Resolve a cross-section spec, including the meander profile name."""
    if isinstance(cross_section, str) and cross_section in {
        "meander_inductor_cross_section",
        "qpdk._v10.inductors.meander_inductor_cross_section",
    }:
        return meander_inductor_cross_section()
    return _resolve_device_cross_section(cross_section)


def _is_etch_layer(layer: LayerSpec) -> bool:
    """Return whether a band layer is named as an etch layer in the layer map."""
    return "etch" in LAYER.get_layer_name(layer).lower()


def get_etch_sections(cross_section: CrossSectionSpec) -> Iterator[gf.Section]:
    """Yield the etch bands of a cross-section.

    Args:
        cross_section: The cross-section to search for etch bands.

    Yields:
        Non-core bands on a layer named as an etch layer.
    """
    xs = _resolve_cross_section(cross_section)
    bands = xs.bands()
    if not bands:
        return
    core_index = xs.core_bands[0] if xs.core_bands else 0
    for index, (layer, low, high) in enumerate(bands):
        if index == core_index:
            continue
        if _is_etch_layer(layer):
            yield gf.Section(
                width=high - low,
                offset=(low + high) / 2,
                layer=layer,
                name="etch",
            )


def get_etch_section(cross_section: CrossSectionSpec) -> gf.Section:
    """Return the first etch section of a cross-section.

    Args:
        cross_section: The cross-section to search for an etch section.

    Returns:
        The first etch section with its layer, width, and offset.

    Raises:
        ValueError: If no etch section is found.
    """
    try:
        return next(get_etch_sections(cross_section))
    except StopIteration as e:
        xs = _resolve_cross_section(cross_section)
        msg = (
            f"Cross-section '{xs.name}' does not have a section with 'etch' "
            f"in the name. Found bands: {xs.bands()}"
        )
        raise ValueError(msg) from e


def get_meander_wire_gap(
    cross_section: gf.CrossSection,
    wire_gap: float | None = None,
) -> float:
    """Resolve the run-to-run gap of a meander inductor.

    An explicit gap wins. Otherwise the gap is twice the etch section width,
    so the etched regions of adjacent runs do not overlap, falling back to
    the wire width for cross-sections without an etch section.

    Args:
        cross_section: Resolved cross-section of the meander wire.
        wire_gap: Explicit gap between adjacent meander runs in µm, if given.

    Returns:
        Gap between adjacent meander runs in µm.

    Raises:
        ValueError: If an explicit wire_gap is not positive.
    """
    if wire_gap is not None:
        if _is_concrete(wire_gap) and not wire_gap > 0:
            raise ValueError(f"wire_gap must be positive, got {wire_gap}")
        return wire_gap
    try:
        return 2 * get_etch_section(cross_section).width
    except ValueError:
        return cross_section.width


MeanderCornerStyle = Literal["sharp", "chamfer", "round", "optimal"]
"""Corner treatment of the meander inductor's U-turns."""

SHARP_CORNER_SQUARES = 0.559
"""Squares of a sharp 90° corner square :cite:`hagedornRightAngleBendsThin1963`."""

CHAMFER_CORNER_SQUARES = 0.577
"""Squares of a 90° corner with a constant-width 45° mitre."""

MEANDER_SQUARES_CONVENTIONS: dict[str, str] = {
    "sharp": "Hagedorn-Hall: a w x w sharp 90 deg corner counts 0.559 squares",
    "chamfer": (
        "constant-width 45 deg mitre: a w x w mitred corner counts 0.577 squares"
    ),
    "round": "annular sector: (pi/2)/ln((2R+w)/(2R-w)) per quarter arc",
    "optimal": "Clem-Berggren hairpin: 2d/w + 2(p+w)ln(2)/(pi w) per hairpin",
}
"""Short description of the corner rule behind ``n_squares_drawn`` per style."""


def _math_for(*values: Any) -> Any:
    """Return ``jax.numpy`` if any value is a JAX array or tracer, else ``math``."""
    if any(type(v).__module__.startswith("jax") for v in values):
        import jax.numpy as jnp  # ruff: ignore[import-outside-top-level]

        return jnp
    return math


def _is_concrete(*values: Any) -> bool:
    """Whether all values are concrete scalars, so they can be validated.

    Args:
        *values: Values to check.

    Returns:
        ``False`` if any value is a JAX tracer or has more than one element.
    """
    jax = sys.modules.get("jax")
    return all(
        isinstance(v, int | float)
        or (
            getattr(v, "shape", None) == ()
            and not (jax is not None and isinstance(v, jax.core.Tracer))
        )
        for v in values
    )


def meander_round_radius(
    wire_width: float, wire_gap: float, radius: float | None = None
) -> float:
    """Resolve and validate the centreline radius of rounded meander corners.

    Args:
        wire_width: Wire width in µm.
        wire_gap: Gap between adjacent runs in µm.
        radius: Centreline radius in µm. ``None`` gives half the pitch, which
            makes each U-turn a semicircle.

    Returns:
        Centreline radius in µm.

    Raises:
        ValueError: If the radius is not in ``(wire_width / 2, pitch / 2]``.
    """
    pitch = wire_width + wire_gap
    if radius is None:
        return pitch / 2
    if _is_concrete(wire_width, wire_gap, radius) and not (
        wire_width / 2 < radius <= pitch / 2
    ):
        raise ValueError(
            f"radius must satisfy wire_width/2 < radius <= pitch/2 "
            f"({wire_width / 2} < radius <= {pitch / 2}), got {radius}"
        )
    return radius


def optimal_hairpin_tip_x(wire_width: float, pitch: float) -> float:
    r"""Position of the Clem-Berggren hairpin contour on its symmetry axis.

    Args:
        wire_width: Wire width :math:`w` in µm.
        pitch: Centre-to-centre pitch :math:`p` of the hairpin arms in µm.

    Returns:
        :math:`x_\text{tip}` in µm, measured from the slit tip.
    """
    m = _math_for(wire_width, pitch)
    a = (pitch + wire_width) / 2
    return -2 * a / math.pi * m.log(m.sin(math.pi * wire_width / (2 * a)))


def meander_n_squares_drawn(
    n_turns: int,
    turn_length: float,
    wire_width: float,
    wire_gap: float,
    corner_style: MeanderCornerStyle = "sharp",
    radius: float | None = None,
) -> float:
    r"""Number of squares of the drawn meander inductor polygon.

    Args:
        n_turns: Number of horizontal runs :math:`N`.
        turn_length: Length of each run :math:`\ell` in µm.
        wire_width: Wire width :math:`w` in µm.
        wire_gap: Gap between adjacent runs :math:`g` in µm.
        corner_style: Corner treatment of the U-turns.
        radius: Centreline radius for ``"round"`` corners in µm.

    Returns:
        Number of squares between the two ports.

    Raises:
        ValueError: If ``corner_style`` is unknown, or the geometry does not fit.
    """
    m = _math_for(turn_length, wire_width, wire_gap, radius)
    n_bends = max(0, n_turns - 1)
    pitch = wire_width + wire_gap
    centreline = n_turns * turn_length + n_bends * wire_gap
    match corner_style:
        case "sharp":
            return centreline / wire_width - 2 * n_bends * (1 - SHARP_CORNER_SQUARES)
        case "chamfer":
            return centreline / wire_width - 2 * n_bends * (1 - CHAMFER_CORNER_SQUARES)
        case "round":
            r = meander_round_radius(wire_width, wire_gap, radius)
            straight = n_turns * turn_length + n_bends * (wire_gap - 4 * r)
            arc = (math.pi / 2) / m.log((2 * r + wire_width) / (2 * r - wire_width))
            return straight / wire_width + 2 * n_bends * arc
        case "optimal":
            if n_bends == 0:
                return turn_length / wire_width
            arm = optimal_hairpin_arm_length(turn_length, wire_width, pitch)
            hairpin = 2 * arm / wire_width + 2 * (pitch + wire_width) * math.log(2) / (
                math.pi * wire_width
            )
            return n_bends * hairpin + turn_length / wire_width
        case _:
            raise ValueError(f"Unknown corner_style {corner_style!r}")


def optimal_hairpin_arm_length(
    turn_length: float, wire_width: float, pitch: float
) -> float:
    r"""Distance from a meander hairpin's ports to the slit tip of its contour.

    Args:
        turn_length: Length of each meander run in µm.
        wire_width: Wire width in µm.
        pitch: Centre-to-centre pitch in µm.

    Returns:
        Arm length :math:`d` in µm.

    Raises:
        ValueError: If the hairpin does not fit in half a run.
    """
    tip = optimal_hairpin_tip_x(wire_width, pitch)
    arm = turn_length / 2 - tip - (pitch + wire_width)
    if _is_concrete(arm) and arm < pitch + wire_width:
        min_length = 2 * (tip + 2 * (pitch + wire_width))
        raise ValueError(
            f"turn_length={turn_length} is too short for optimal corners; "
            f"need at least {min_length:.4g} µm"
        )
    return arm


@gf.xsection
def meander_inductor_cross_section() -> gf.CrossSection:
    """Return a narrow coplanar waveguide cross-section for meander inductors.

    The default dimensions are width=2.0 µm and gap=2.0 µm.
    """
    return coplanar_waveguide(width=2.0, gap=2.0)


def _draw_sharp_meander(
    c: gf.Component,
    n_turns: int,
    turn_length: float,
    wire_width: float,
    pitch: float,
    layer: LayerSpec,
) -> None:
    """Draw Manhattan runs and vertical connectors, run 0 at y = 0."""
    for i in range(n_turns):
        y0 = i * pitch
        c.add_polygon(
            [
                (0, y0),
                (turn_length, y0),
                (turn_length, y0 + wire_width),
                (0, y0 + wire_width),
            ],
            layer=layer,
        )

    for i in range(n_turns - 1):
        y0 = i * pitch + wire_width
        y1 = (i + 1) * pitch
        if i % 2 == 0:
            c.add_polygon(
                [
                    (turn_length - wire_width, y0),
                    (turn_length, y0),
                    (turn_length, y1),
                    (turn_length - wire_width, y1),
                ],
                layer=layer,
            )
        else:
            c.add_polygon(
                [(0, y0), (wire_width, y0), (wire_width, y1), (0, y1)],
                layer=layer,
            )


def _draw_chamfer_meander(
    c: gf.Component,
    n_turns: int,
    turn_length: float,
    wire_width: float,
    pitch: float,
    layer: LayerSpec,
) -> None:
    r"""Draw the sharp meander with each outer bend corner cut at 45°.

    The cut triangle has legs :math:`(2 - \sqrt{2})\,w`, so the wire width
    across the diagonal stays :math:`w`.
    """
    cut = (2 - sqrt(2)) * wire_width
    length, w = turn_length, wire_width
    for i in range(n_turns):
        y0 = i * pitch
        y1 = y0 + w
        bend_right_below = i % 2 == 0 and i < n_turns - 1
        bend_right_above = i % 2 == 1
        bend_left_below = i % 2 == 1 and i < n_turns - 1
        bend_left_above = i % 2 == 0 and i >= 2
        pts = [(0.0, y0)] if not bend_left_below else [(cut, y0)]
        if bend_right_below:
            pts += [(length - cut, y0), (length, y0 + cut)]
        else:
            pts += [(length, y0)]
        if bend_right_above:
            pts += [(length, y1 - cut), (length - cut, y1)]
        else:
            pts += [(length, y1)]
        if bend_left_above:
            pts += [(cut, y1), (0.0, y1 - cut)]
        else:
            pts += [(0.0, y1)]
        if bend_left_below:
            pts += [(0.0, y0 + cut)]
        c.add_polygon(pts, layer=layer)

    for i in range(n_turns - 1):
        y0 = i * pitch + w
        y1 = (i + 1) * pitch
        x0 = length - w if i % 2 == 0 else 0.0
        c.add_polygon([(x0, y0), (x0 + w, y0), (x0 + w, y1), (x0, y1)], layer=layer)


def _draw_round_meander(
    c: gf.Component,
    n_turns: int,
    turn_length: float,
    wire_width: float,
    pitch: float,
    radius: float,
    layer: LayerSpec,
) -> None:
    """Draw the meander as one extruded path with circular U-turns.

    The arcs are placed so that the outer wire edges stay on the bounding box of
    the sharp meander.

    Raises:
        ValueError: If the runs are too short for the radius.
    """
    w, r = wire_width, radius
    first_last = turn_length - w / 2 - r
    middle = turn_length - w - 2 * r
    vertical = pitch - 2 * r
    if n_turns > 1 and (first_last < 0 or (n_turns > 2 and middle < 0)):
        minimum = w + 2 * r if n_turns > 2 else w / 2 + r
        raise ValueError(
            f"turn_length={turn_length} is too short for round corners of "
            f"radius {r}; need at least {minimum}"
        )

    path = gf.Path([(0, 0)])
    if n_turns == 1:
        if turn_length > 0:
            path = path + gf.path.straight(length=turn_length)
    else:
        for i in range(n_turns):
            run = first_last if i in {0, n_turns - 1} else middle
            if run > 0:
                path = path + gf.path.straight(length=run)
            if i == n_turns - 1:
                break
            angle = 90 if i % 2 == 0 else -90
            path += gf.path.arc(radius=r, angle=angle)
            if vertical > 0:
                path = path + gf.path.straight(length=vertical)
            path += gf.path.arc(radius=r, angle=angle)
    wire_xs = gf.CrossSection(
        "meander_round_wire",
        [(layer, -w / 2, w / 2)],
        domain="unspecified",
    )
    wire = gf.path.extrude(path, cross_section=wire_xs)
    layer_tuple = _resolve_layer(layer)
    for polygon in wire.polygons(layer_tuple):
        c.add_polygon(
            [(x, y + w / 2) for x, y in polygon],
            layer=layer_tuple,
        )


def _draw_optimal_meander(
    c: gf.Component,
    n_turns: int,
    turn_length: float,
    wire_width: float,
    pitch: float,
    layer: LayerSpec,
) -> None:
    """Draw the meander from chained Clem-Berggren hairpins.

    Each U-turn is one :func:`gdsfactory.components.optimal_hairpin` spanning
    half a run. Adjacent hairpins meet at the middle of the shared run.
    """
    w = wire_width
    if n_turns == 1:
        c.add_polygon([(0, 0), (turn_length, 0), (turn_length, w), (0, w)], layer=layer)
        return

    optimal_hairpin_arm_length(turn_length, w, pitch)
    hairpin = gf.c.optimal_hairpin(
        width=w,
        pitch=pitch,
        length=turn_length / 2,
        turn_ratio=(pitch + w) / w,
        layer=layer,
    )
    refs = []
    for i in range(n_turns - 1):
        ref = c << hairpin
        if i == 0:
            ref.move(ref.ports["e2"].center, (turn_length / 2, w / 2))
        elif i % 2 == 1:
            ref.connect("e1", refs[-1].ports["e1"])
        else:
            ref.connect("e2", refs[-1].ports["e2"])
        refs.append(ref)

    half = turn_length / 2
    c.add_polygon([(0, 0), (half, 0), (half, w), (0, w)], layer=layer)
    y0 = (n_turns - 1) * pitch
    x0 = 0.0 if n_turns % 2 == 0 else half
    c.add_polygon(
        [(x0, y0), (x0 + half, y0), (x0 + half, y0 + w), (x0, y0 + w)], layer=layer
    )


def _shift_component(component: gf.Component, dx: float, dy: float) -> gf.Component:
    """Return a flat copy of a component translated by (dx, dy) in µm."""
    shifted = gf.Component()
    for layer, polygons in component.get_polygons(by="tuple").items():
        for polygon in polygons:
            shifted.add_polygon(
                [(x + dx, y + dy) for x, y in polygon],
                layer=layer,
            )
    return shifted


@gf.cell(tags=["inductors"])
def meander_inductor(
    n_turns: int = 5,
    turn_length: float = 200.0,
    cross_section: CrossSectionSpec = meander_inductor_cross_section,
    wire_gap: float | None = None,
    etch_bbox_margin: float = 2.0,
    add_etch: bool = True,
    corner_style: MeanderCornerStyle = "sharp",
    radius: float | None = None,
) -> gf.Component:
    r"""Creates a meander inductor with Manhattan routing using a narrow wire.

    The inductor consists of multiple horizontal runs connected by short
    vertical segments at alternating ends, forming a serpentine (meander)
    path.  The total inductance is dominated by kinetic inductance for
    superconducting thin films.

    Args:
        n_turns: Number of horizontal meander runs (must be >= 1).
        turn_length: Length of each horizontal run in µm.
        cross_section: Cross-section specification for the meander wire.
        wire_gap: Optional explicit gap between adjacent inductor runs in µm.
            If None (default), it is inferred from the cross-section etch
            width or falls back to the wire width.
        etch_bbox_margin: Extra margin around the inductor for the etch
            bounding box in µm.
        add_etch: Whether to add the etch bounding box. Defaults to True.
        corner_style: Shape of the U-turn corners: ``"sharp"``, ``"chamfer"``,
            ``"round"`` or ``"optimal"``.
        radius: Centreline radius of ``"round"`` corners in µm. Defaults to
            half the pitch.

    Returns:
        Component with two electrical ports ``o1`` and ``o2``.

    Raises:
        ValueError: If parameters are invalid or the runs are too short for
            the chosen corners.
    """
    if n_turns < 1:
        raise ValueError("Must have at least 1 turn")
    if turn_length <= 0:
        raise ValueError(f"turn_length must be positive, got {turn_length}")

    xs = _resolve_cross_section(cross_section)
    wire_width = xs.width
    layer = _resolve_layer(xs.layer)

    try:
        etch_section = get_etch_section(xs)
    except ValueError:
        etch_section = None
    etch_layer = (
        _resolve_layer(etch_section.layer) if etch_section is not None else None
    )

    wire_gap = get_meander_wire_gap(xs, wire_gap)

    c = gf.Component()
    pitch = wire_width + wire_gap
    total_height = n_turns * wire_width + max(0, n_turns - 1) * wire_gap

    match corner_style:
        case "sharp":
            _draw_sharp_meander(c, n_turns, turn_length, wire_width, pitch, layer)
        case "chamfer":
            cut = (2 - sqrt(2)) * wire_width
            if n_turns > 1 and turn_length < cut:
                raise ValueError(
                    f"turn_length={turn_length} is too short for chamfered corners; "
                    f"need at least {cut:.4g}"
                )
            _draw_chamfer_meander(c, n_turns, turn_length, wire_width, pitch, layer)
        case "round":
            r = meander_round_radius(wire_width, wire_gap, radius)
            _draw_round_meander(c, n_turns, turn_length, wire_width, pitch, r, layer)
        case "optimal":
            _draw_optimal_meander(c, n_turns, turn_length, wire_width, pitch, layer)
        case _:
            raise ValueError(f"Unknown corner_style {corner_style!r}")
    if corner_style != "sharp":
        c.flatten()

    if add_etch and etch_section is not None:
        margin = etch_section.width + etch_bbox_margin
        c.add_polygon(
            [
                (-margin, -margin),
                (turn_length + margin, -margin),
                (turn_length + margin, total_height + margin),
                (-margin, total_height + margin),
            ],
            layer=etch_layer,
        )
        c.flatten()
        c = _merge_layers_with_etch(
            component=c,
            draw_layer=layer,
            wg_layer=layer,
            etch_layer=etch_layer,
        )

    shift_x = -turn_length / 2
    shift_y = -total_height / 2
    c = _shift_component(c, shift_x, shift_y)

    c.add_port(
        name="o1",
        center=(shift_x, wire_width / 2 + shift_y),
        width=wire_width,
        orientation=180,
        layer=layer,
        port_type="electrical",
        cross_section=xs,
    )

    last_run_center_y = (n_turns - 1) * pitch + wire_width / 2 + shift_y
    if n_turns % 2 == 1:
        c.add_port(
            name="o2",
            center=(turn_length + shift_x, last_run_center_y),
            width=wire_width,
            orientation=0,
            layer=layer,
            port_type="electrical",
            cross_section=xs,
        )
    else:
        c.add_port(
            name="o2",
            center=(shift_x, last_run_center_y),
            width=wire_width,
            orientation=180,
            layer=layer,
            port_type="electrical",
            cross_section=xs,
        )

    total_wire_length = n_turns * turn_length + max(0, n_turns - 1) * wire_gap
    c.info["total_wire_length"] = total_wire_length
    c.info["n_squares"] = total_wire_length / wire_width
    c.info["n_squares_drawn"] = meander_n_squares_drawn(
        n_turns, turn_length, wire_width, wire_gap, corner_style, radius
    )
    c.info["n_squares_convention"] = MEANDER_SQUARES_CONVENTIONS[corner_style]
    c.info["cross_section_name"] = xs.name.rsplit(".", 1)[-1]

    return c


def _draw_interdigital_fingers_left(
    c: gf.Component,
    layer: LayerSpec,
    x_inner: float,
    y_offset: float,
    fingers: int,
    finger_length: float,
    finger_gap: float,
    thickness: float,
) -> None:
    """Draw left-side interdigital capacitor fingers (even-indexed, extending right)."""
    for i in range(ceil(fingers / 2)):
        finger_idx = 2 * i
        y0 = y_offset + finger_idx * (thickness + finger_gap)
        c.add_polygon(
            [
                (x_inner, y0),
                (x_inner + finger_length, y0),
                (x_inner + finger_length, y0 + thickness),
                (x_inner, y0 + thickness),
            ],
            layer=layer,
        )


def _draw_interdigital_fingers_right(
    c: gf.Component,
    layer: LayerSpec,
    x_inner: float,
    y_offset: float,
    fingers: int,
    finger_length: float,
    finger_gap: float,
    thickness: float,
) -> None:
    """Draw right-side interdigital capacitor fingers (odd-indexed, extending left)."""
    for i in range(floor(fingers / 2)):
        finger_idx = 1 + 2 * i
        y0 = y_offset + finger_idx * (thickness + finger_gap)
        c.add_polygon(
            [
                (x_inner - finger_length, y0),
                (x_inner, y0),
                (x_inner, y0 + thickness),
                (x_inner - finger_length, y0 + thickness),
            ],
            layer=layer,
        )


@gf.cell(tags=["resonators", "inductors", "capacitors"])
def lumped_element_resonator(
    fingers: int = 20,
    finger_length: float = 20.0,
    finger_gap: float = 2.0,
    finger_thickness: float = 5.0,
    n_turns: int = 15,
    bus_bar_spacing: float = 4.0,
    cross_section: CrossSectionSpec = meander_inductor_cross_section,
    etch_bbox_margin: float = 2.0,
) -> gf.Component:
    r"""Create a lumped-element resonator with an interdigital capacitor.

    The capacitor is connected in parallel with a meander inductor via shared
    bus bars.

    Args:
        fingers: Number of interdigital capacitor fingers.
        finger_length: Length of each capacitor finger in µm.
        finger_gap: Gap between adjacent capacitor fingers in µm.
        finger_thickness: Width of each capacitor finger and bus bar in µm.
        n_turns: Number of horizontal meander inductor runs.
        bus_bar_spacing: Vertical spacing between the capacitor and inductor
            sections in µm.
        cross_section: Cross-section specification for the inductor and ports.
        etch_bbox_margin: Margin around the structure for the etch region in µm.

    Returns:
        Component with two electrical ports ``o1`` and ``o2``.

    Raises:
        ValueError: If ``n_turns`` is even, ``bus_bar_spacing`` is not
            positive, the cross-section has no etch section, or the meander
            run length is non-positive.
    """
    if n_turns % 2 == 0:
        raise ValueError(
            "n_turns must be odd so that the meander path spans from the "
            "left bus bar to the right bus bar"
        )
    if bus_bar_spacing <= 0:
        raise ValueError(
            "bus_bar_spacing must be positive to electrically isolate the "
            "last inductor run from the full-width bus bar sections"
        )

    xs = _resolve_cross_section(cross_section)
    wire_width = xs.width
    etch_section = get_etch_section(xs)
    wire_gap = 2 * etch_section.width
    layer = _resolve_layer(xs.layer)
    etch_layer = _resolve_layer(etch_section.layer)
    etch_width = etch_section.width

    cap_width = 2 * finger_thickness + finger_length + finger_gap
    short_length = cap_width - 4 * wire_width
    if short_length <= 0:
        raise ValueError(
            f"Meander run length would be non-positive ({short_length} µm). "
            "Increase finger_length/finger_gap/finger_thickness or decrease wire_width."
        )

    c = gf.Component()

    ind = c << meander_inductor(
        n_turns=n_turns,
        turn_length=short_length,
        cross_section=cross_section,
        etch_bbox_margin=0,
    )

    cap_height = fingers * finger_thickness + (fingers - 1) * finger_gap
    ind_height = ind.size_info.height
    total_internal_height = cap_height + bus_bar_spacing + ind_height

    ind.center = (0, -total_internal_height / 2 + ind_height / 2)

    cap_y0 = -total_internal_height / 2 + ind_height + bus_bar_spacing

    x_left_inner = -cap_width / 2 + finger_thickness
    x_right_inner = cap_width / 2 - finger_thickness

    _draw_interdigital_fingers_left(
        c,
        layer,
        x_inner=x_left_inner,
        y_offset=cap_y0,
        fingers=fingers,
        finger_length=finger_length,
        finger_gap=finger_gap,
        thickness=finger_thickness,
    )
    _draw_interdigital_fingers_right(
        c,
        layer,
        x_inner=x_right_inner,
        y_offset=cap_y0,
        fingers=fingers,
        finger_length=finger_length,
        finger_gap=finger_gap,
        thickness=finger_thickness,
    )

    overlap = 0.1

    left_bb_ymin = ind.ports["o1"].center[1] - wire_width / 2
    c.add_polygon(
        [
            (-cap_width / 2, left_bb_ymin),
            (-cap_width / 2 + wire_width, left_bb_ymin),
            (-cap_width / 2 + wire_width, cap_y0 + overlap),
            (-cap_width / 2, cap_y0 + overlap),
        ],
        layer=layer,
    )
    c.add_polygon(
        [
            (-cap_width / 2, cap_y0),
            (-cap_width / 2 + finger_thickness, cap_y0),
            (-cap_width / 2 + finger_thickness, total_internal_height / 2),
            (-cap_width / 2, total_internal_height / 2),
        ],
        layer=layer,
    )

    right_bb_ymin = ind.ports["o2"].center[1] - wire_width / 2
    c.add_polygon(
        [
            (cap_width / 2 - wire_width, right_bb_ymin),
            (cap_width / 2, right_bb_ymin),
            (cap_width / 2, cap_y0 + overlap),
            (cap_width / 2 - wire_width, cap_y0 + overlap),
        ],
        layer=layer,
    )
    c.add_polygon(
        [
            (cap_width / 2 - finger_thickness, cap_y0),
            (cap_width / 2, cap_y0),
            (cap_width / 2, total_internal_height / 2),
            (cap_width / 2 - finger_thickness, total_internal_height / 2),
        ],
        layer=layer,
    )

    c.add_polygon(
        [
            (
                -cap_width / 2 + wire_width - overlap,
                ind.ports["o1"].center[1] - wire_width / 2,
            ),
            (
                ind.ports["o1"].center[0] + overlap,
                ind.ports["o1"].center[1] - wire_width / 2,
            ),
            (
                ind.ports["o1"].center[0] + overlap,
                ind.ports["o1"].center[1] + wire_width / 2,
            ),
            (
                -cap_width / 2 + wire_width - overlap,
                ind.ports["o1"].center[1] + wire_width / 2,
            ),
        ],
        layer=layer,
    )
    c.add_polygon(
        [
            (
                ind.ports["o2"].center[0] - overlap,
                ind.ports["o2"].center[1] - wire_width / 2,
            ),
            (
                cap_width / 2 - wire_width + overlap,
                ind.ports["o2"].center[1] - wire_width / 2,
            ),
            (
                cap_width / 2 - wire_width + overlap,
                ind.ports["o2"].center[1] + wire_width / 2,
            ),
            (
                ind.ports["o2"].center[0] - overlap,
                ind.ports["o2"].center[1] + wire_width / 2,
            ),
        ],
        layer=layer,
    )

    margin = etch_width + etch_bbox_margin
    c.add_polygon(
        [
            (-cap_width / 2 - margin, -total_internal_height / 2 - margin),
            (cap_width / 2 + margin, -total_internal_height / 2 - margin),
            (cap_width / 2 + margin, total_internal_height / 2 + margin),
            (-cap_width / 2 - margin, total_internal_height / 2 + margin),
        ],
        layer=etch_layer,
    )

    straight_out = straight(length=margin, cross_section=xs)
    center_y = 0
    straight_left = c.add_ref(straight_out).move((-cap_width / 2 - margin, center_y))
    straight_right = c.add_ref(straight_out).move((cap_width / 2, center_y))
    left_port = straight_left.ports["o1"]
    left_center = left_port.center
    left_width = left_port.width
    left_orientation = left_port.orientation
    right_port = straight_right.ports["o2"]
    right_center = right_port.center
    right_width = right_port.width
    right_orientation = right_port.orientation

    c.flatten()
    c = _merge_layers_with_etch(
        component=c,
        draw_layer=layer,
        wg_layer=xs.layer,
        etch_layer=etch_layer,
    )

    c.add_port(
        name="o1",
        center=left_center,
        width=left_width,
        orientation=left_orientation,
        layer=layer,
        port_type="electrical",
        cross_section=xs,
    )
    c.add_port(
        name="o2",
        center=right_center,
        width=right_width,
        orientation=right_orientation,
        layer=layer,
        port_type="electrical",
        cross_section=xs,
    )

    total_wire_length = (
        2 * wire_width + n_turns * short_length + max(0, n_turns - 1) * wire_gap
    )
    c.info["total_wire_length"] = total_wire_length
    c.info["inductor_n_squares"] = total_wire_length / wire_width
    c.info["capacitor_fingers"] = fingers
    c.info["capacitor_finger_length"] = finger_length

    return c
