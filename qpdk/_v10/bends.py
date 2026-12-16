"""Bend cells for gdsfactory 10."""

from __future__ import annotations

import gdsfactory as gf
from gdsfactory.typings import CrossSectionSpec, LayerSpec, Size

from qpdk._v10 import cpw, logger
from qpdk._v10.devices import _resolve_cross_section, _resolve_layer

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


@gf.cell(tags=["waveguides", "bend", "euler"])
def bend_euler(
    angle: float = 90.0,
    p: float = 0.5,
    with_arc_floorplan: bool = True,
    npoints: int = 720,
    cross_section: CrossSectionSpec = cpw,
    allow_min_radius_violation: bool = True,
    radius: float = _DEFAULT_BEND_RADIUS,
    angular_step: float | None = None,
    layer: LayerSpec | None = None,
    width: float | None = None,
) -> gf.Component:
    """Return a regular degree Euler bend.

    Args:
        angle: Angle of the bend in degrees.
        p: Fraction of the bend that is curved (0-1).
        with_arc_floorplan: Include arc floorplan.
        npoints: Number of points for the bend.
        cross_section: Cross-section specification.
        allow_min_radius_violation: Allow radius smaller than cross-section radius.
        radius: Radius of the bend in um.
        angular_step: Angular step in degrees; takes precedence over npoints.
        layer: Optional layer override for the core band.
        width: Optional width override for the core band.

    Returns:
        The Euler bend component.
    """
    xs = _apply_profile_overrides(
        _resolve_cross_section(cross_section),
        layer=layer,
        width=width,
    )
    component = gf.c.bend_euler(
        radius=radius,
        angle=angle,
        p=p,
        with_arc_floorplan=with_arc_floorplan,
        npoints=npoints,
        cross_section=xs,
        angular_step=angular_step,
        allow_min_radius_violation=allow_min_radius_violation,
    )
    return _map_signal_ports_to_electrical(component)


@gf.cell(tags=["waveguides", "bend", "circular"])
def bend_circular(
    angle: float = 90.0,
    radius: float = 100.0,
    npoints: int | None = None,
    cross_section: CrossSectionSpec = cpw,
    allow_min_radius_violation: bool = True,
    angular_step: float | None = None,
    layer: LayerSpec | None = None,
    width: float | None = None,
) -> gf.Component:
    """Return a circular bend.

    Cross-sections have a minimum allowed bend radius, half their total width.
    A smaller radius is raised to that minimum.

    Args:
        angle: Angle of the bend in degrees.
        radius: Radius of the bend in um.
        npoints: Number of points for the bend.
        cross_section: Cross-section specification.
        allow_min_radius_violation: Allow radius smaller than cross-section radius.
        angular_step: Angular step in degrees; takes precedence over npoints.
        layer: Optional layer override for the core band.
        width: Optional width override for the core band.
    """
    xs = _apply_profile_overrides(
        _resolve_cross_section(cross_section),
        layer=layer,
        width=width,
    )
    if xs.radius_min is not None and radius < xs.radius_min:
        radius = xs.radius_min
        logger.warning(
            (
                "Bend radius needs to be >= {} for this cross-section. "
                "Setting it to the minimum acceptable value."
            ),
            xs.radius_min,
        )
    component = gf.c.bend_circular(
        angle=angle,
        radius=radius,
        npoints=npoints,
        cross_section=xs,
        angular_step=angular_step,
        allow_min_radius_violation=allow_min_radius_violation,
    )
    return _map_signal_ports_to_electrical(component)


@gf.cell(tags=["waveguides", "bend", "s"])
def bend_s(
    size: Size = (20.0, 3.0),
    npoints: int = 99,
    cross_section: CrossSectionSpec = cpw,
    allow_min_radius_violation: bool = True,
    width: float | None = None,
) -> gf.Component:
    """Return an S bend with a Bezier curve.

    Args:
        size: Tuple of (length, offset) for the S bend in um.
        npoints: Number of points used to discretize the Bezier curve.
        cross_section: Cross-section specification.
        allow_min_radius_violation: Allow radius smaller than cross-section radius.
        width: Optional width override, defaults to the cross-section width.
    """
    xs = _apply_profile_overrides(
        _resolve_cross_section(cross_section),
        layer=None,
        width=width,
    )
    component = gf.c.bend_s(
        size=size,
        npoints=npoints,
        cross_section=xs,
        allow_min_radius_violation=allow_min_radius_violation,
    )
    return _map_signal_ports_to_electrical(component)
