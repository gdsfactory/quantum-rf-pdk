r"""Through-silicon via (TSV) component library for gdsfactory.

The geometry follows the superconducting TSVs of
:cite:`mallekFabricationSuperconductingThroughsilicon2021`: slot-shaped vias
(:math:`10 \times 20\,\text{µm}`) lined with superconducting TiN, connecting
the front-side metal (side A, ``M1``) to the backside metal (side B, ``MB``).
Backside geometry is drawn in the same (front-side, top-down) coordinate frame
as ``M1``, so the backside mask is the mirror image of the drawn ``MB`` layers.

Every cell takes a ``chip`` argument. ``"bottom"`` (default) is the base chip
above; ``"top"`` puts the via through the flip-chip top chip instead, joining
``M2`` to its backside metal ``MB2`` through ``TSV2``. The layers of each chip
come from :data:`~qpdk.tech.CHIP_LAYERS`.
"""

from __future__ import annotations

import gdsfactory as gf
import numpy as np
from gdsfactory.typings import CrossSectionSpec

from qpdk.cells.waveguides import _validate_count, taper_cross_section
from qpdk.tech import (
    _LAYER_MAP,
    CHIP_LAYERS,
    LAYER,
    Chip,
    _etch_layer_and_width,
    _resolve_cross_section,
    _resolve_layer,
)

__all__ = ["tsv", "tsv_transition", "tsv_transition_double_sided"]

_CHIP_LAYERS: dict[
    Chip,
    tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
] = {
    "bottom": (
        _resolve_layer(LAYER.TSV),
        _resolve_layer(LAYER.M1_DRAW),
        _resolve_layer(LAYER.MB_DRAW),
    ),
    "top": (
        _resolve_layer(LAYER.TSV2),
        _resolve_layer(LAYER.M2_DRAW),
        _resolve_layer(LAYER.MB2_DRAW),
    ),
}


def _stadium_points(width: float, length: float, n: int = 32) -> np.ndarray:
    """Points of a stadium (slot) of total ``length`` along x, centred at the origin."""
    r = width / 2
    dx = max(length - width, 0.0) / 2
    t = np.linspace(-np.pi / 2, np.pi / 2, n)
    right = np.column_stack([dx + r * np.cos(t), r * np.sin(t)])
    left = np.column_stack([-dx - r * np.cos(t), -r * np.sin(t)])
    return np.vstack([right, left])


@gf.cell(symbol="symbols/tsv.svg", tags=["interconnects", "3d-integration"])
def tsv(
    width: float = 10.0,
    length: float = 20.0,
    pad_margin: float = 2.0,
    chip: Chip = "bottom",
) -> gf.Component:
    r"""Creates a slot-shaped superconducting through-silicon via (TSV).

    The default :math:`10 \times 20\,\text{µm}` slot is the TSV of
    :cite:`mallekFabricationSuperconductingThroughsilicon2021`, see also
    :cite:`yostSolidstateQubitsIntegrated2020`. Use ``width == length`` for a
    round via.

    Landing pads on the front- and backside metal enclose the via by
    ``pad_margin``, so the via stays covered by metal even when placed next to
    an etched gap.

    With ``chip="top"`` the via runs through the flip-chip top chip, on
    ``TSV2`` with pads on ``M2`` and ``MB2``, see
    :data:`~qpdk.tech.LAYER_STACK_FLIP_CHIP_BACKSIDE`.

    Args:
        width: Via width (short axis, along y) in µm.
        length: Via length (long axis, along x) in µm.
        pad_margin: Landing-pad enclosure of the via on each metal layer in µm.
            ``0`` omits the pads.
        chip: Chip the via goes through, ``"bottom"`` or ``"top"``.

    Returns:
        A gdsfactory Component representing the TSV.

    Raises:
        ValueError: If ``length`` is smaller than ``width``.
    """
    if length < width:
        msg = f"TSV length ({length}) must be at least its width ({width})."
        raise ValueError(msg)
    tsv_layer, front_draw, back_draw = _CHIP_LAYERS[chip]
    c = gf.Component()
    c.add_polygon(_stadium_points(width, length), layer=tsv_layer)
    if pad_margin > 0:
        for pad_layer in (front_draw, back_draw):
            c.add_polygon(
                _stadium_points(width + 2 * pad_margin, length + 2 * pad_margin),
                layer=pad_layer,
            )
    c.add_port(
        name="center",
        center=(0, 0),
        orientation=0,
        layer=tsv_layer,
        width=width,
        port_type="placement",
    )
    return c


def _validate_profile_layers(
    cross_section: CrossSectionSpec,
    *,
    draw_layer: tuple[int, int],
    etch_layer: tuple[int, int],
    parameter: str,
    face: str,
) -> None:
    """Validate a CPW profile's draw and etch masks against a chip face."""
    xs = _resolve_cross_section(cross_section)
    if xs.layer is None:
        msg = f"{parameter} profile '{xs.name}' has no core layer."
        raise ValueError(msg)
    resolved_etch, _ = _etch_layer_and_width(xs)
    actual_draw = tuple(xs.layer)
    actual_etch = tuple(resolved_etch)
    if actual_draw != draw_layer or actual_etch != etch_layer:
        expected_draw_name = _LAYER_MAP.get_layer_name(draw_layer) or str(draw_layer)
        expected_etch_name = _LAYER_MAP.get_layer_name(etch_layer) or str(etch_layer)
        actual_draw_name = _LAYER_MAP.get_layer_name(actual_draw) or str(actual_draw)
        actual_etch_name = _LAYER_MAP.get_layer_name(actual_etch) or str(actual_etch)
        msg = (
            f"{parameter} must use draw/etch layers "
            f"{expected_draw_name}/{expected_etch_name} for the {face}, "
            f"got {actual_draw_name}/{actual_etch_name}."
        )
        raise ValueError(msg)


def _cpw_pad_cross_section(
    cross_section: CrossSectionSpec, width: float, gap: float
) -> dict[str, object]:
    """CPW cross-section with the layers of ``cross_section`` and a new width and gap.

    Returns:
        A spec of the registered ``coplanar_waveguide`` rather than a
        ``CrossSection`` object, so that netlists record it by name and settings
        and circuit models (e.g. ``taper_cross_section``) can resolve it after
        serialization.

    Raises:
        ValueError: If the cross-section has no core layer.
    """
    xs = _resolve_cross_section(cross_section)
    etch_layer, _ = _etch_layer_and_width(xs)
    if xs.layer is None:
        raise ValueError(f"Cross-section '{xs.name}' has no core layer")
    waveguide_name = _LAYER_MAP.get_layer_name(xs.layer) or xs.layer
    etch_name = _LAYER_MAP.get_layer_name(etch_layer) or etch_layer
    return {
        "cross_section": "coplanar_waveguide",
        "settings": {
            "width": width,
            "gap": gap,
            "waveguide_layer": waveguide_name,
            "etch_layer": etch_name,
        },
    }


def _add_pad_waveguide(
    component: gf.Component,
    cross_section: gf.CrossSection,
    length: float,
) -> None:
    """Draw a straight CPW pad of the given length centred at the origin."""
    gf.extrude(
        component,
        cross_section,
        [(-length / 2, 0.0), (length / 2, 0.0)],
        ports=None,
    )


def _add_etch_gap(
    component: gf.Component,
    cross_section: gf.CrossSection,
    *,
    center: tuple[float, float],
    orientation: float,
) -> None:
    """Draw an etch rectangle closing a pad at ``center`` and ``orientation``."""
    etch_layer, etch_width = _etch_layer_and_width(cross_section)
    gap_height = cross_section.width + 2 * etch_width
    snapped_width = float(gf.snap.snap_to_grid(etch_width, grid_factor=2))
    snapped_height = float(gf.snap.snap_to_grid(gap_height, grid_factor=2))
    corners = (
        (0.0, -snapped_height / 2),
        (snapped_width, -snapped_height / 2),
        (snapped_width, snapped_height / 2),
        (0.0, snapped_height / 2),
    )
    angle = np.radians(orientation)
    cos_angle = float(np.cos(angle))
    sin_angle = float(np.sin(angle))
    points = [
        (
            center[0] + x * cos_angle - y * sin_angle,
            center[1] + x * sin_angle + y * cos_angle,
        )
        for x, y in corners
    ]
    component.add_polygon(points, layer=etch_layer)


def _add_tapered_pad(
    component: gf.Component,
    cross_section: CrossSectionSpec,
    pad_width: float,
    pad_gap: float,
    pad_length: float,
    taper_length: float,
    mirror: bool,
) -> gf.Port:
    """Add a CPW taper into a closed pad centred at the origin.

    The taper enters from ``-x`` (``+x`` when ``mirror``) and the pad is closed by
    an etch gap on the far side.

    Returns:
        The CPW port at the narrow end of the taper.
    """
    pad_xs_spec = _cpw_pad_cross_section(cross_section, pad_width, pad_gap)
    pad_xs = _resolve_cross_section(pad_xs_spec)
    _add_pad_waveguide(component, pad_xs, pad_length)
    taper = component << taper_cross_section(
        length=taper_length,
        cross_section1=cross_section,
        cross_section2=pad_xs_spec,
        linear=True,
    )
    if mirror:
        taper.rotate(180)
        taper.move((pad_length / 2 + taper_length, 0))
        gap_center = (-pad_length / 2, 0.0)
        gap_orientation = 180.0
    else:
        taper.move((-pad_length / 2 - taper_length, 0))
        gap_center = (pad_length / 2, 0.0)
        gap_orientation = 0.0
    _add_etch_gap(
        component,
        pad_xs,
        center=gap_center,
        orientation=gap_orientation,
    )
    return taper.ports["o1"]


def _add_transition_vias(
    component: gf.Component,
    pad_width: float,
    pad_gap: float,
    pad_length: float,
    via_width: float,
    via_length: float,
    via_pad_margin: float,
    n_signal_vias: int,
    signal_via_pitch: float,
    n_ground_vias_per_side: int,
    ground_via_pitch: float,
    ground_via_distance: float,
    chip: Chip,
) -> None:
    """Add the signal TSVs inside the pad and the ground-stitching TSVs around it."""
    n_signal_vias = _validate_count("n_signal_vias", n_signal_vias, minimum=1)
    n_ground_vias_per_side = _validate_count(
        "n_ground_vias_per_side", n_ground_vias_per_side, minimum=0
    )
    if n_signal_vias > 1 and signal_via_pitch <= 0:
        msg = (
            "signal_via_pitch must be positive when n_signal_vias > 1, "
            f"got {signal_via_pitch}."
        )
        raise ValueError(msg)
    if n_ground_vias_per_side > 1 and ground_via_pitch <= 0:
        msg = (
            "ground_via_pitch must be positive when n_ground_vias_per_side > 1, "
            f"got {ground_via_pitch}."
        )
        raise ValueError(msg)
    signal_span = (n_signal_vias - 1) * signal_via_pitch + via_width
    if (
        signal_span + 2 * via_pad_margin > pad_width
        or via_length + 2 * via_pad_margin > pad_length
    ):
        msg = (
            f"{n_signal_vias} signal TSV(s) of {via_width}x{via_length} µm at pitch "
            f"{signal_via_pitch} µm do not fit in a {pad_length}x{pad_width} µm pad."
        )
        raise ValueError(msg)
    if ground_via_distance < via_width / 2 + via_pad_margin:
        msg = (
            f"ground_via_distance={ground_via_distance} µm puts the ground TSV "
            "landing pads into the CPW gap."
        )
        raise ValueError(msg)

    via = tsv(width=via_width, length=via_length, pad_margin=via_pad_margin, chip=chip)
    for y in (np.arange(n_signal_vias) - (n_signal_vias - 1) / 2) * signal_via_pitch:
        (component << via).move((0, float(y)))

    y_ground = pad_width / 2 + pad_gap + ground_via_distance
    xs = (
        np.arange(n_ground_vias_per_side) - (n_ground_vias_per_side - 1) / 2
    ) * ground_via_pitch
    for x in xs:
        for y in (y_ground, -y_ground):
            (component << via).move((float(x), y))


@gf.cell(
    tags=["interconnects", "3d-integration", "waveguides"],
)
def tsv_transition(
    cross_section: CrossSectionSpec | None = None,
    taper_length: float = 100.0,
    pad_width: float = 40.0,
    pad_gap: float = 24.0,
    pad_length: float = 30.0,
    via_width: float = 10.0,
    via_length: float = 20.0,
    via_pad_margin: float = 2.0,
    n_signal_vias: int = 2,
    signal_via_pitch: float = 20.0,
    n_ground_vias_per_side: int = 4,
    ground_via_pitch: float = 30.0,
    ground_via_distance: float = 15.0,
    chip: Chip = "bottom",
) -> gf.Component:
    r"""Front-side CPW tapered into a TSV landing pad.

    The CPW widens linearly over ``taper_length`` into a pad carrying
    ``n_signal_vias`` parallel signal TSVs, surrounded by
    ``2 * n_ground_vias_per_side`` TSVs stitching the front and back ground
    planes. On the backside, the signal TSVs land on an isolated ``MB`` pad of
    the same size, clear of the backside ground by ``pad_gap``. Connect other
    backside structures at the ``backside`` placement port. With
    ``chip="top"`` the same transition is built on the flip-chip top chip,
    from ``M2`` to ``MB2``.

    The defaults follow the transition of
    :cite:`mallekFabricationSuperconductingThroughsilicon2021`, Fig. 6: two
    signal TSVs in parallel (a single TSV gives a large impedance mismatch) and
    eight ground TSVs. The pad gap keeps the pad close to the aspect ratio
    :math:`w / (w + 2s)` of the default :math:`50\,\Omega` CPW; the taper and
    pad dimensions are the knobs to optimise the transition impedance, see the
    ``palace_tsv_transition`` notebook.

    Args:
        cross_section: Front-side CPW cross-section at the ``o1`` port.
            ``None`` uses the front cross-section of ``chip``.
        taper_length: Length of the linear taper from the CPW to the pad in µm.
        pad_width: Centre-conductor width of the pad in µm.
        pad_gap: Gap between the pad and ground in µm.
        pad_length: Length of the pad along the propagation direction in µm.
        via_width: TSV width in µm.
        via_length: TSV length in µm.
        via_pad_margin: TSV landing-pad enclosure in µm.
        n_signal_vias: Number of parallel signal TSVs in the pad.
        signal_via_pitch: Centre-to-centre pitch of the signal TSVs (along y) in µm.
        n_ground_vias_per_side: Number of ground TSVs on each side of the pad.
        ground_via_pitch: Centre-to-centre pitch of the ground TSVs (along x) in µm.
        ground_via_distance: Distance from the ground-plane edge to the ground
            TSV centres in µm.
        chip: Chip the TSVs go through, ``"bottom"`` or ``"top"``.

    Returns:
        Component with the CPW port ``o1`` and the ``backside`` placement port
        at the signal TSVs.
    """
    layers = CHIP_LAYERS[chip]
    front_xs_spec = cross_section or layers.front_cross_section
    _validate_profile_layers(
        front_xs_spec,
        draw_layer=layers.front_draw,
        etch_layer=layers.front_etch,
        parameter="cross_section",
        face=f"{chip} chip front face",
    )
    component = gf.Component()
    port = _add_tapered_pad(
        component,
        front_xs_spec,
        pad_width,
        pad_gap,
        pad_length,
        taper_length,
        mirror=False,
    )
    backside_pad_xs = _resolve_cross_section(
        _cpw_pad_cross_section(layers.back_cross_section, pad_width, pad_gap)
    )
    _add_pad_waveguide(component, backside_pad_xs, pad_length)
    _add_etch_gap(
        component,
        backside_pad_xs,
        center=(-pad_length / 2, 0.0),
        orientation=180.0,
    )
    _add_etch_gap(
        component,
        backside_pad_xs,
        center=(pad_length / 2, 0.0),
        orientation=0.0,
    )
    _add_transition_vias(
        component,
        pad_width,
        pad_gap,
        pad_length,
        via_width,
        via_length,
        via_pad_margin,
        n_signal_vias,
        signal_via_pitch,
        n_ground_vias_per_side,
        ground_via_pitch,
        ground_via_distance,
        chip,
    )
    component.add_port(name="o1", port=port, port_type="electrical")
    component.add_port(
        name="backside",
        center=(0, 0),
        orientation=0,
        layer=layers.back_draw,
        width=pad_width,
        port_type="placement",
    )
    return component


@gf.cell(
    symbol="symbols/tsv_transition_double_sided.svg",
    tags=["interconnects", "3d-integration", "waveguides"],
)
def tsv_transition_double_sided(
    cross_section: CrossSectionSpec | None = None,
    cross_section_backside: CrossSectionSpec | None = None,
    taper_length: float = 100.0,
    taper_length_backside: float = 100.0,
    pad_width: float = 40.0,
    pad_gap: float = 24.0,
    pad_length: float = 30.0,
    via_width: float = 10.0,
    via_length: float = 20.0,
    via_pad_margin: float = 2.0,
    n_signal_vias: int = 2,
    signal_via_pitch: float = 20.0,
    n_ground_vias_per_side: int = 4,
    ground_via_pitch: float = 30.0,
    ground_via_distance: float = 15.0,
    chip: Chip = "bottom",
) -> gf.Component:
    r"""CPW transition from the front side to the backside through TSVs.

    A front-side CPW (``o1``, on ``M1``) tapers into a pad, the signal passes
    through ``n_signal_vias`` parallel TSVs, and a backside CPW (``o2``, on
    ``MB``) tapers out of an identical pad in the opposite direction.
    ``2 * n_ground_vias_per_side`` TSVs stitch the front and back ground planes
    around the pad. This is the side A to side B transition of
    :cite:`mallekFabricationSuperconductingThroughsilicon2021`, Fig. 6.

    Simulate it with :data:`~qpdk.tech.LAYER_STACK_BACKSIDE`; the backside
    metal also turns every CPW on the chip into a conductor-backed CPW, see
    the ``conductor_backed`` option of :func:`~qpdk.models.cpw_parameters`.
    With ``chip="top"`` it runs from ``M2`` to ``MB2`` through the flip-chip
    top chip instead, see :data:`~qpdk.tech.LAYER_STACK_FLIP_CHIP_BACKSIDE`.

    Args:
        cross_section: Front-side CPW cross-section at ``o1``. ``None`` uses
            the front cross-section of ``chip``.
        cross_section_backside: Backside CPW cross-section at ``o2``. ``None``
            uses the back cross-section of ``chip``.
        taper_length: Length of the front-side taper in µm.
        taper_length_backside: Length of the backside taper in µm.
        pad_width: Centre-conductor width of both pads in µm.
        pad_gap: Gap between the pads and ground in µm.
        pad_length: Length of the pads along the propagation direction in µm.
        via_width: TSV width in µm.
        via_length: TSV length in µm.
        via_pad_margin: TSV landing-pad enclosure in µm.
        n_signal_vias: Number of parallel signal TSVs.
        signal_via_pitch: Centre-to-centre pitch of the signal TSVs (along y) in µm.
        n_ground_vias_per_side: Number of ground TSVs on each side of the pads.
        ground_via_pitch: Centre-to-centre pitch of the ground TSVs (along x) in µm.
        ground_via_distance: Distance from the ground-plane edge to the ground
            TSV centres in µm.
        chip: Chip the TSVs go through, ``"bottom"`` or ``"top"``.

    Returns:
        Component with the front-side port ``o1`` and the backside port ``o2``.
    """
    layers = CHIP_LAYERS[chip]
    front_xs_spec = cross_section or layers.front_cross_section
    back_xs_spec = cross_section_backside or layers.back_cross_section
    _validate_profile_layers(
        front_xs_spec,
        draw_layer=layers.front_draw,
        etch_layer=layers.front_etch,
        parameter="cross_section",
        face=f"{chip} chip front face",
    )
    _validate_profile_layers(
        back_xs_spec,
        draw_layer=layers.back_draw,
        etch_layer=layers.back_etch,
        parameter="cross_section_backside",
        face=f"{chip} chip backside face",
    )
    component = gf.Component()
    port_front = _add_tapered_pad(
        component,
        front_xs_spec,
        pad_width,
        pad_gap,
        pad_length,
        taper_length,
        mirror=False,
    )
    port_back = _add_tapered_pad(
        component,
        back_xs_spec,
        pad_width,
        pad_gap,
        pad_length,
        taper_length_backside,
        mirror=True,
    )
    _add_transition_vias(
        component,
        pad_width,
        pad_gap,
        pad_length,
        via_width,
        via_length,
        via_pad_margin,
        n_signal_vias,
        signal_via_pitch,
        n_ground_vias_per_side,
        ground_via_pitch,
        ground_via_distance,
        chip,
    )
    component.add_port(name="o1", port=port_front, port_type="electrical")
    component.add_port(name="o2", port=port_back, port_type="electrical")
    return component
