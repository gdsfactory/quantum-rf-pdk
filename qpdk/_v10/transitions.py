"""Chip, TSV, and bump CPW transition cells for gdsfactory 10."""

from __future__ import annotations

import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import gdsfactory as gf
import numpy as np
from gdsfactory.typings import CrossSectionSpec, LayerSpec

from qpdk._v10 import LAYER, coplanar_waveguide, cpw
from qpdk._v10.vertical import indium_bump, tsv

__all__ = [
    "CHIP_LAYERS",
    "Chip",
    "ChipLayers",
    "bump_transition",
    "coplanar_waveguide",
    "coplanar_waveguide_backside",
    "coplanar_waveguide_top",
    "coplanar_waveguide_top_backside",
    "cpw",
    "cpw_backside",
    "cpw_top",
    "cpw_top_backside",
    "taper_cross_section",
    "tsv_transition",
    "tsv_transition_double_sided",
]


def _layer_tuple(layer: LayerSpec) -> tuple[int, int]:
    """Resolve a layer specification with the QPDK layer map."""
    return LAYER.get_layer_tuple(layer)


@dataclass(frozen=True)
class ChipLayers:
    """Layers and named CPW profiles of one double-sided chip.

    The front face looks into the flip-chip gap (``M1`` on the bottom chip,
    ``M2`` on the top chip) and the back face is the outer face of the
    substrate. Backside geometry is drawn in the same top-down frame as the
    front face.
    """

    front_draw: tuple[int, int]
    front_etch: tuple[int, int]
    back_draw: tuple[int, int]
    back_etch: tuple[int, int]
    tsv: tuple[int, int]
    front_cross_section: CrossSectionSpec
    back_cross_section: CrossSectionSpec


Chip = Literal["bottom", "top"]

CHIP_LAYERS: dict[Chip, ChipLayers] = {
    "bottom": ChipLayers(
        front_draw=_layer_tuple(LAYER.M1_DRAW),
        front_etch=_layer_tuple(LAYER.M1_ETCH),
        back_draw=_layer_tuple(LAYER.MB_DRAW),
        back_etch=_layer_tuple(LAYER.MB_ETCH),
        tsv=_layer_tuple(LAYER.TSV),
        front_cross_section="cpw",
        back_cross_section="cpw_backside",
    ),
    "top": ChipLayers(
        front_draw=_layer_tuple(LAYER.M2_DRAW),
        front_etch=_layer_tuple(LAYER.M2_ETCH),
        back_draw=_layer_tuple(LAYER.MB2_DRAW),
        back_etch=_layer_tuple(LAYER.MB2_ETCH),
        tsv=_layer_tuple(LAYER.TSV2),
        front_cross_section="cpw_top",
        back_cross_section="cpw_top_backside",
    ),
}


@gf.xsection
def coplanar_waveguide_backside() -> gf.CrossSection:
    """Return the CPW profile on the base chip's backside metal."""
    return coplanar_waveguide(
        width=10.0,
        gap=6.0,
        waveguide_layer=LAYER.MB_DRAW,
        etch_layer=LAYER.MB_ETCH,
    )


cpw_backside = coplanar_waveguide_backside


@gf.xsection
def coplanar_waveguide_top() -> gf.CrossSection:
    """Return the CPW profile on the flip-chip top chip's front metal."""
    return coplanar_waveguide(
        width=10.0,
        gap=6.0,
        waveguide_layer=LAYER.M2_DRAW,
        etch_layer=LAYER.M2_ETCH,
    )


cpw_top = coplanar_waveguide_top


@gf.xsection
def coplanar_waveguide_top_backside() -> gf.CrossSection:
    """Return the CPW profile on the flip-chip top chip's backside metal."""
    return coplanar_waveguide(
        width=10.0,
        gap=6.0,
        waveguide_layer=LAYER.MB2_DRAW,
        etch_layer=LAYER.MB2_ETCH,
    )


cpw_top_backside = coplanar_waveguide_top_backside

_PROFILE_FACTORIES: dict[str, Callable[..., gf.CrossSection]] = {
    "cpw": coplanar_waveguide,
    "coplanar_waveguide": coplanar_waveguide,
    "cpw_backside": coplanar_waveguide_backside,
    "coplanar_waveguide_backside": coplanar_waveguide_backside,
    "cpw_top": coplanar_waveguide_top,
    "coplanar_waveguide_top": coplanar_waveguide_top,
    "cpw_top_backside": coplanar_waveguide_top_backside,
    "coplanar_waveguide_top_backside": coplanar_waveguide_top_backside,
}

MODEL_CHIP_LAYERS: dict[Chip, ChipLayers] = {
    chip: replace(
        layers,
        front_cross_section=_PROFILE_FACTORIES[str(layers.front_cross_section)],
        back_cross_section=_PROFILE_FACTORIES[str(layers.back_cross_section)],
    )
    for chip, layers in CHIP_LAYERS.items()
}


def _profile_factory(name: str) -> Callable[..., gf.CrossSection] | None:
    """Look up a named QPDK CPW profile by full or leaf name."""
    factory = _PROFILE_FACTORIES.get(name)
    if factory is None:
        factory = _PROFILE_FACTORIES.get(name.rsplit(".", 1)[-1])
    return factory


def _resolve_cross_section_dict(spec: dict[str, object]) -> gf.CrossSection:
    """Resolve a cross-section dict spec or stored profile reference."""
    if "kind" in spec or "definition" in spec:
        return gf.get_cross_section(spec)
    name = spec.get("cross_section")
    if not isinstance(name, str):
        msg = f"cross_section name must be a string: {spec!r}"
        raise TypeError(msg)
    raw_settings = spec.get("settings") or {}
    if not isinstance(raw_settings, dict):
        msg = f"cross_section settings must be a dictionary: {spec!r}"
        raise TypeError(msg)
    settings = dict(raw_settings)
    # gdsfactory 10 profiles carry radius_min only; the bend-radius key is inert here.
    settings.pop("radius", None)
    factory = _profile_factory(name)
    if factory is not None:
        return factory(**settings)
    return gf.get_cross_section({"cross_section": name, "settings": settings})


def _resolve_cross_section(cross_section: CrossSectionSpec) -> gf.CrossSection:
    """Resolve a named QPDK CPW profile, dict spec, factory, or profile."""
    if isinstance(cross_section, gf.CrossSection):
        return cross_section
    if isinstance(cross_section, str):
        factory = _profile_factory(cross_section)
        if factory is not None:
            return factory()
        return gf.get_cross_section(cross_section)
    if isinstance(cross_section, dict):
        return _resolve_cross_section_dict(cross_section)
    if callable(cross_section):
        return _resolve_cross_section(cross_section())
    raise TypeError(f"Unsupported cross-section specification: {cross_section!r}")


def _validate_matching_core_layers(
    cross_section1: gf.CrossSection,
    cross_section2: gf.CrossSection,
) -> None:
    """Validate that both taper cross-sections share one core layer."""
    layer1 = cross_section1.layer
    layer2 = cross_section2.layer
    if layer1 is None or layer2 is None:
        missing = cross_section1 if layer1 is None else cross_section2
        msg = (
            f"taper_cross_section requires a core layer, but '{missing.name}' has none."
        )
        raise ValueError(msg)
    if tuple(layer1) != tuple(layer2):
        name1 = LAYER.get_layer_name(tuple(layer1)) or str(tuple(layer1))
        name2 = LAYER.get_layer_name(tuple(layer2)) or str(tuple(layer2))
        msg = (
            "taper_cross_section requires both cross-sections on the same core "
            f"layer, got {name1} and {name2}."
        )
        raise ValueError(msg)


def _validate_count(name: str, value: int, *, minimum: int) -> int:
    """Validate that a count is an integer at least ``minimum``."""
    if isinstance(value, bool):
        msg = f"{name} must be an integer, got {value!r}."
        raise TypeError(msg)
    try:
        count = operator.index(value)
    except TypeError as error:
        msg = f"{name} must be an integer, got {value!r}."
        raise TypeError(msg) from error
    if count < minimum:
        if minimum == 0:
            requirement = "a non-negative integer"
        elif minimum == 1:
            requirement = "a positive integer"
        else:
            requirement = f"at least {minimum}"
        msg = f"{name} must be {requirement}, got {count}."
        raise ValueError(msg)
    return count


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
        expected_draw_name = LAYER.get_layer_name(draw_layer) or str(draw_layer)
        expected_etch_name = LAYER.get_layer_name(etch_layer) or str(etch_layer)
        actual_draw_name = LAYER.get_layer_name(actual_draw) or str(actual_draw)
        actual_etch_name = LAYER.get_layer_name(actual_etch) or str(actual_etch)
        msg = (
            f"{parameter} must use draw/etch layers "
            f"{expected_draw_name}/{expected_etch_name} for the {face}, "
            f"got {actual_draw_name}/{actual_etch_name}."
        )
        raise ValueError(msg)


def _etch_layer_and_width(
    cross_section: gf.CrossSection,
) -> tuple[tuple[int, int], float]:
    """Return the etch layer and slot width of a resolved CPW profile."""
    bands = cross_section.bands()
    if not bands:
        raise ValueError(f"Cross-section '{cross_section.name}' has no bands")
    core_layer, core_min, core_max = bands[0]
    for layer, low, high in bands[1:]:
        if layer == core_layer:
            continue
        if low >= core_max or high <= core_min:
            return layer, high - low
    raise ValueError(f"Cross-section '{cross_section.name}' has no etch section")


@gf.cell(tags=["waveguides"])
def taper_cross_section(
    cross_section1: CrossSectionSpec = "cpw",
    cross_section2: CrossSectionSpec = "cpw",
    length: float = 10.0,
    npoints: int = 100,
    linear: bool = False,
    width_type: str = "sine",
    exclude_layers: Sequence[LayerSpec] | None = None,
) -> gf.Component:
    r"""Return a taper transition between two cross-sections.

    Args:
        cross_section1: Start cross-section specification.
        cross_section2: End cross-section specification.
        length: Transition length in µm.
        npoints: Number of points along the transition.
        linear: Use a linear width and offset transition when True.
        width_type: Transition shape when ``linear`` is False.
        exclude_layers: Layers whose auxiliary bands are omitted from the
            transition.
    """
    npoints = _validate_count("npoints", npoints, minimum=2)
    resolved1 = _resolve_cross_section(cross_section1)
    resolved2 = _resolve_cross_section(cross_section2)
    _validate_matching_core_layers(resolved1, resolved2)
    return gf.c.taper_cross_section(
        cross_section1=resolved1,
        cross_section2=resolved2,
        length=length,
        npoints=npoints,
        linear=linear,
        width_type=width_type,
        exclude_layers=exclude_layers,
    )


def _cpw_pad_cross_section(
    cross_section: CrossSectionSpec, width: float, gap: float
) -> dict[str, object]:
    """Return a named CPW spec on the input profile's layers with a new width and gap."""
    xs = _resolve_cross_section(cross_section)
    etch_layer, _ = _etch_layer_and_width(xs)
    if xs.layer is None:
        raise ValueError(f"Cross-section '{xs.name}' has no core layer")
    waveguide_name = LAYER.get_layer_name(xs.layer) or xs.layer
    etch_name = LAYER.get_layer_name(etch_layer) or etch_layer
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

    The taper enters from ``-x`` or from ``+x`` when ``mirror`` is True. The
    pad is closed by an etch gap on its far side.

    Returns:
        The electrical port at the narrow end of the taper.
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
    :math:`w / (w + 2s)` of the default :math:`50\,\text{Ω}` CPW; the taper and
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


@gf.cell(
    tags=["interconnects", "flip-chip", "3d-integration", "waveguides"],
)
def bump_transition(
    cross_section: CrossSectionSpec = "cpw",
    cross_section_top: CrossSectionSpec = "cpw_top",
    taper_length: float = 10.0,
    taper_length_top: float = 10.0,
    pad_width: float = 30.0,
    pad_gap: float = 6.0,
    pad_length: float = 30.0,
    bump_diameter: float = 15.0,
    n_ground_bumps_per_side: int = 0,
    ground_bump_pitch: float = 30.0,
    ground_bump_distance: float = 15.0,
) -> gf.Component:
    r"""CPW transition between the two chips of a flip-chip stack through one indium bump.

    Follows the indium transition of :cite:`richardAccurateGapControl2026`
    (Fig. A5b) and the bump-interrupted resonators of
    :cite:`rosenberg3DIntegratedSuperconducting2017` (Fig. 4b): the CPW is
    routed from one chip to the other with the centre conductor kept
    galvanically continuous through a *single* indium bump. The bottom-chip CPW
    (``o1``, on ``M1``) widens over a short jog into a closed pad, and the
    top-chip CPW (``o2``, on ``M2``) leaves an identical pad in the opposite
    direction. The defaults use a 15 µm bump on 30 µm square pads, the landing
    pad size :cite:`foxenQubitCompatibleSuperconducting2017` found sufficient
    for 15 µm indium pillars at ±2 µm bonder alignment.

    In those works the ground planes are tied together by a field of bumps
    across the whole chip rather than by bumps dedicated to each transition, so
    place an :func:`indium_bump_array` alongside. ``n_ground_bumps_per_side``
    optionally adds ground bumps next to the pads.

    Both chips are drawn in the same (bottom-chip, top-down) coordinate frame,
    so the pads overlap and the bump lands on both.

    Args:
        cross_section: Bottom-chip CPW cross-section at ``o1``.
        cross_section_top: Top-chip CPW cross-section at ``o2``.
        taper_length: Length of the bottom-chip jog from the CPW into the pad in µm.
        taper_length_top: Length of the top-chip jog from the pad into the CPW in µm.
        pad_width: Centre-conductor width of both pads in µm.
        pad_gap: Gap between the pads and ground in µm.
        pad_length: Length of the pads along the propagation direction in µm.
        bump_diameter: Indium bump diameter in µm.
        n_ground_bumps_per_side: Number of optional ground bumps on each side of
            the pads.
        ground_bump_pitch: Centre-to-centre pitch of the ground bumps (along x)
            in µm.
        ground_bump_distance: Distance from the ground-plane edge to the ground
            bump centres in µm.

    Returns:
        Component with the bottom-chip port ``o1`` and the top-chip port ``o2``.

    Raises:
        ValueError: If the bump does not fit in the pad, the ground bumps
            reach into the CPW gap, a count is invalid, or a cross-section
            uses the wrong chip face.
    """
    n_ground_bumps_per_side = _validate_count(
        "n_ground_bumps_per_side", n_ground_bumps_per_side, minimum=0
    )
    bottom_layers = CHIP_LAYERS["bottom"]
    top_layers = CHIP_LAYERS["top"]
    _validate_profile_layers(
        cross_section,
        draw_layer=bottom_layers.front_draw,
        etch_layer=bottom_layers.front_etch,
        parameter="cross_section",
        face="bottom chip front face",
    )
    _validate_profile_layers(
        cross_section_top,
        draw_layer=top_layers.front_draw,
        etch_layer=top_layers.front_etch,
        parameter="cross_section_top",
        face="top chip front face",
    )
    if bump_diameter > min(pad_width, pad_length):
        msg = (
            f"A {bump_diameter} µm bump does not fit in a "
            f"{pad_length}x{pad_width} µm pad."
        )
        raise ValueError(msg)
    if n_ground_bumps_per_side and ground_bump_distance < bump_diameter / 2:
        msg = (
            f"ground_bump_distance={ground_bump_distance} µm puts the ground bumps "
            "into the CPW gap."
        )
        raise ValueError(msg)

    component = gf.Component()
    port_bottom = _add_tapered_pad(
        component,
        cross_section,
        pad_width,
        pad_gap,
        pad_length,
        taper_length,
        mirror=False,
    )
    port_top = _add_tapered_pad(
        component,
        cross_section_top,
        pad_width,
        pad_gap,
        pad_length,
        taper_length_top,
        mirror=True,
    )

    bump = indium_bump(diameter=bump_diameter)
    component << bump
    y_ground = pad_width / 2 + pad_gap + ground_bump_distance
    xs = (
        np.arange(n_ground_bumps_per_side) - (n_ground_bumps_per_side - 1) / 2
    ) * ground_bump_pitch
    for x in xs:
        for y in (y_ground, -y_ground):
            (component << bump).move((float(x), y))

    component.add_port(name="o1", port=port_bottom, port_type="electrical")
    component.add_port(name="o2", port=port_top, port_type="electrical")
    return component
