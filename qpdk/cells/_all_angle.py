"""All-angle waveguide cells for gdsfactory 10."""

from __future__ import annotations

import gdsfactory as gf
from gdsfactory.typings import CrossSectionSpec, LayerSpec

from qpdk.tech import _resolve_cross_section, _resolve_layer, cpw

__all__ = [
    "bend_circular_all_angle",
    "bend_euler_all_angle",
    "straight_all_angle",
]

_DEFAULT_BEND_RADIUS = 100.0
_SIGNAL_PORTS = ("o1", "o2")


def _map_signal_ports_to_electrical(component: gf.Component) -> gf.Component:
    """Return a copy with the signal ports mapped to the electrical domain."""
    if all(
        name not in component.ports or component.ports[name].domain == "electrical"
        for name in _SIGNAL_PORTS
    ):
        return component
    result = component.copy()
    for name in _SIGNAL_PORTS:
        if name in result.ports:
            result.set_port_domain(name, "electrical")
    return result


def _apply_profile_overrides(
    xs: gf.CrossSection,
    layer: LayerSpec | None,
    width: float | None,
) -> gf.CrossSection:
    """Return a cross-section with core layer and width overrides.

    A width override moves adjacent side bands with the core edge so their
    widths, and the gaps beside the core, stay unchanged.
    """
    if layer is None and width is None:
        return xs
    bands = list(xs.bands())
    if not bands:
        return xs
    band_layer, old_low, old_high = bands[0]
    old_width = old_high - old_low
    mid = (old_low + old_high) / 2
    new_width = width if width is not None else old_width
    new_layer = _resolve_layer(layer) if layer is not None else band_layer
    new_low = mid - new_width / 2
    new_high = mid + new_width / 2
    bands[0] = (new_layer, new_low, new_high)
    new_radius_min = xs.radius_min
    if width is not None:
        eps = 1e-9
        for index, (side_layer, low, high) in enumerate(bands[1:], start=1):
            side_width = high - low
            if abs(low - old_low) <= eps and abs(high - old_high) <= eps:
                bands[index] = (side_layer, new_low, new_high)
            elif abs(low - old_high) <= eps:
                bands[index] = (side_layer, new_high, new_high + side_width)
            elif abs(high - old_low) <= eps:
                bands[index] = (side_layer, new_low - side_width, new_low)
        if old_width > 0:
            gap = xs.radius_min - old_width / 2
            new_radius_min = max(0.0, new_width / 2 + gap)
    return gf.CrossSection(
        xs.name,
        bands,
        core_bands=list(xs.core_bands) or [0],
        radius_min=new_radius_min,
        domain=xs.domain,
        simplify=list(xs.simplify) or None,
    )


def _prepare_cross_section(
    cross_section: CrossSectionSpec,
    layer: LayerSpec | None,
) -> gf.CrossSection:
    """Return the resolved cross-section with an optional core layer override."""
    return _apply_profile_overrides(
        _resolve_cross_section(cross_section),
        layer=layer,
        width=None,
    )


def _resolved_bend_radius(radius: float | None) -> float:
    """Return the bend radius, falling back to the default radius."""
    return radius or _DEFAULT_BEND_RADIUS


@gf.cell(tags=["waveguides"])
def straight_all_angle(
    length: float = 10.0,
    npoints: int = 2,
    cross_section: CrossSectionSpec = cpw,
) -> gf.Component:
    """Return a straight waveguide with off-grid ports.

    Args:
        length: Length of the straight waveguide in um.
        npoints: Number of points for the waveguide.
        cross_section: Cross-section specification.

    .. code::

        o1  ──────────────── o2
                length
    """
    xs = _prepare_cross_section(cross_section, layer=None)
    component = gf.c.straight_all_angle(
        length=length,
        npoints=npoints,
        cross_section=xs,
    )
    component = _map_signal_ports_to_electrical(component)
    if component.key:
        component = component.copy()
    component.info["length"] = length
    component.info["width"] = xs.width
    return component


@gf.cell(tags=["waveguides", "bend", "euler"])
def bend_euler_all_angle(
    radius: float | None = None,
    angle: float = 90.0,
    p: float = 0.5,
    with_arc_floorplan: bool = True,
    npoints: int | None = None,
    layer: LayerSpec | None = None,
    cross_section: CrossSectionSpec = cpw,
    allow_min_radius_violation: bool = True,
) -> gf.Component:
    """Return a regular degree Euler bend with arbitrary angle.

    Args:
        radius: Radius of the bend in um.
        angle: Angle of the bend in degrees.
        p: Fraction of the bend that is curved (0-1).
        with_arc_floorplan: Include arc floorplan.
        npoints: Number of points for the bend.
        layer: Optional layer override for the core band.
        cross_section: Cross-section specification.
        allow_min_radius_violation: Allow radius smaller than cross-section radius.
    """
    xs = _prepare_cross_section(cross_section, layer)
    resolved_radius = _resolved_bend_radius(radius)
    component = gf.c.bend_euler_all_angle(
        radius=resolved_radius,
        angle=angle,
        p=p,
        with_arc_floorplan=with_arc_floorplan,
        npoints=npoints,
        cross_section=xs,
        allow_min_radius_violation=allow_min_radius_violation,
    )
    component = _map_signal_ports_to_electrical(component)
    if component.key:
        component = component.copy()
    layer_tuple = tuple(component.ports["o1"].layer)
    length = component.area(layer_tuple) / xs.width
    component.info["length"] = round(length, 3)
    component.info["dy"] = round(
        abs(component.ports["o1"].center[0] - component.ports["o2"].center[0]),
        3,
    )
    component.info["radius"] = resolved_radius
    component.info["width"] = xs.width
    return component


@gf.cell(tags=["waveguides", "bend", "circular"])
def bend_circular_all_angle(
    radius: float | None = 100.0,
    angle: float = 90.0,
    npoints: int | None = None,
    layer: LayerSpec | None = None,
    cross_section: CrossSectionSpec = cpw,
    allow_min_radius_violation: bool = True,
) -> gf.Component:
    """Return a circular bend with arbitrary angle.

    Args:
        radius: Radius of the bend in um.
        angle: Angle of the bend in degrees.
        npoints: Number of points for the bend.
        layer: Optional layer override for the core band.
        cross_section: Cross-section specification.
        allow_min_radius_violation: Allow radius smaller than cross-section radius.
    """
    xs = _prepare_cross_section(cross_section, layer)
    resolved_radius = _resolved_bend_radius(radius)
    component = gf.c.bend_circular_all_angle(
        radius=resolved_radius,
        angle=angle,
        npoints=npoints,
        cross_section=xs,
        allow_min_radius_violation=allow_min_radius_violation,
    )
    component = _map_signal_ports_to_electrical(component)
    if component.key:
        component = component.copy()
    layer_tuple = tuple(component.ports["o1"].layer)
    length = component.area(layer_tuple) / xs.width
    component.info["length"] = float(gf.snap.snap_to_grid(length))
    component.info["dy"] = abs(
        component.ports["o1"].center[0] - component.ports["o2"].center[0]
    )
    component.info["radius"] = resolved_radius
    component.info["width"] = xs.width
    return component
