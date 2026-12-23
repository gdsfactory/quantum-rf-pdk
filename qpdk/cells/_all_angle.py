"""All-angle waveguide cells."""

from __future__ import annotations

import gdsfactory as gf
from gdsfactory.typings import CrossSectionSpec, LayerSpec

from qpdk.tech import DEFAULT_BEND_RADIUS, _resolve_cross_section, cpw
from qpdk.utils import _apply_profile_overrides

__all__ = [
    "bend_circular_all_angle",
    "bend_euler_all_angle",
    "straight_all_angle",
]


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
    return radius or DEFAULT_BEND_RADIUS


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
    radius: float | None = DEFAULT_BEND_RADIUS,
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
