"""Coupler cells for gdsfactory 10."""

from __future__ import annotations

import math

import gdsfactory as gf
from gdsfactory.typings import ComponentSpec, CrossSectionSpec

from qpdk._v10 import straight
from qpdk._v10.bends import bend_circular
from qpdk._v10.caps import _mark_coupling_regions
from qpdk._v10.devices import _resolve_cross_section, _resolve_layer
from qpdk._v10.lines import rectangle

_DEFAULT_RADIUS = 100.0


def _snap_gap(gap: float) -> float:
    """Snap a coupler gap to the 2 nm grid."""
    return float(gf.snap.snap_to_grid(gap / 2.0) * 2.0)


def _etch_bands(
    cross_section: gf.CrossSection,
) -> list[tuple[tuple[int, int], float, float]]:
    """Return the etch bands of a cross-section with their bounds."""
    bands = cross_section.bands()
    core_layer, core_min, core_max = bands[0]
    return [
        (layer, low, high)
        for layer, low, high in bands[1:]
        if layer != core_layer and (low >= core_max or high <= core_min)
    ]


def _add_etch_gap(
    component: gf.Component,
    port: gf.Port,
    cross_section: gf.CrossSection,
) -> gf.Instance:
    """Add an etched gap rectangle beyond a port."""
    etch_bands = _etch_bands(cross_section)
    if not etch_bands:
        raise ValueError(
            f"Cross-section '{cross_section.name}' does not have an etch section"
        )
    etch_layer, low, high = etch_bands[0]
    etch_width = high - low
    gap = component << rectangle(
        size=(etch_width, cross_section.width + 2 * etch_width),
        layer=_resolve_layer(etch_layer),
        centered=True,
    )
    angle = math.radians(port.orientation)
    gap.rotate(port.orientation)
    gap.move((
        port.center[0] + etch_width / 2 * math.cos(angle),
        port.center[1] + etch_width / 2 * math.sin(angle),
    ))
    return gap


@gf.cell(tags=["waveguides", "couplers"])
def coupler_straight(
    length: float = 10,
    gap: float = 16,
    cross_section: CrossSectionSpec = "cpw",
    cross_section_non_resonator: CrossSectionSpec | None = None,
    resonator_offset: float = 0.0,
) -> gf.Component:
    """Return two parallel coupled waveguides.

    The upper trace centre sits the upper bus width plus ``gap`` above the
    lower trace, matching the v9 displacement. The edge-to-edge gap is
    therefore ``gap`` only when both cross-sections have the same width.

    Args:
        length: Coupling length in um.
        gap: Nominal edge-to-edge conductor gap in um for equal widths.
        cross_section: Cross-section specification.
        cross_section_non_resonator: Optional cross section for the upper bus.
        resonator_offset: Shift the lower trace to the right, in um.
    """
    xs = _resolve_cross_section(cross_section)
    bus_xs = (
        _resolve_cross_section(cross_section_non_resonator)
        if cross_section_non_resonator is not None
        else xs
    )
    component = gf.Component()
    lower = component << straight(length=length, cross_section=xs)
    lower.dmovex(resonator_offset)
    upper = component << straight(length=length, cross_section=bus_xs)
    upper.dmovey(bus_xs.width + gap)
    component.add_port("o1", port=lower.ports["o1"])
    component.add_port("o2", port=upper.ports["o1"])
    component.add_port("o3", port=upper.ports["o2"])
    component.add_port("o4", port=lower.ports["o2"])
    _mark_coupling_regions(
        component,
        lower,
        upper,
        gap=gap,
        layer=_resolve_layer(xs.layer),
    )
    return component


@gf.cell(tags=["waveguides", "couplers"])
def coupler_ring(
    length_x: float = 20,
    gap: float = 16,
    cross_section: CrossSectionSpec = "cpw",
    bend: ComponentSpec = bend_circular,
) -> gf.Component:
    """Return a ring coupler fed by a straight bus.

    Args:
        length_x: Straight coupling length in um.
        gap: Edge-to-edge conductor gap in um.
        cross_section: Cross-section specification.
        bend: Component used for the ring bends.
    """
    xs = _resolve_cross_section(cross_section)
    radius = float(getattr(xs, "radius", None) or _DEFAULT_RADIUS)
    length_extension = 3.0 + radius
    snapped_gap = _snap_gap(gap)
    width = xs.width
    bend_component = gf.get_component(bend, radius=radius, cross_section=xs)

    component = gf.Component()
    right_straight = component << straight(length=length_extension, cross_section=xs)
    right_bend = component << bend_component
    right_bend.movey(snapped_gap + width)
    middle_lower = component << straight(length=length_x, cross_section=xs)
    middle_lower.move((-length_x, 0.0))
    middle_upper = component << straight(length=length_x, cross_section=xs)
    middle_upper.move((-length_x, snapped_gap + width))
    left_straight = component << straight(length=length_extension, cross_section=xs)
    left_straight.mirror_x(0.0)
    left_straight.move((-length_x, 0.0))
    left_bend = component << bend_component
    left_bend.mirror_x(0.0)
    left_bend.movey(snapped_gap + width)
    left_bend.move((-length_x, 0.0))

    component.add_port("o1", port=left_straight.ports["o2"])
    component.add_port("o2", port=left_bend.ports["o2"])
    component.add_port("o3", port=right_bend.ports["o2"])
    component.add_port("o4", port=right_straight.ports["o2"])
    component.flatten()
    component.info["radius"] = radius
    return component


@gf.cell(tags=["capacitors", "couplers"])
def half_circle_coupler(
    radius: float = 50.0,
    angle: float = 180.0,
    extension_length: float = 10.0,
    cross_section: CrossSectionSpec = "cpw",
    extra_straight_length: float = 20.0,
    open_end: bool = True,
) -> gf.Component:
    """Create a half-circle coupler for readout.

    A circular bend wraps around a resonator arm for capacitive coupling.

    Args:
        radius: Inner radius of the half-circle in um.
        angle: Angle of the circular arc in degrees.
        extension_length: Length of the straight sections extending from the
            ends of the half-circle in um.
        cross_section: Cross-section specification for the coupler.
        extra_straight_length: Length of the straight section extending from the
            bottom of the half-circle in um.
        open_end: If True, adds an etched gap at the ends of the extensions.

    Returns:
        Component with the half-circle coupler geometry and ports.

    Raises:
        ValueError: If the cross-section has no etch section.
    """
    xs = _resolve_cross_section(cross_section)
    etch_sections = _etch_bands(xs)
    if not etch_sections:
        raise ValueError(f"Cross-section '{xs.name}' does not have an etch section")

    component = gf.Component()
    bend = component << bend_circular(radius=radius, angle=angle, cross_section=xs)
    bend.rotate(-angle / 2)
    center = bend.dcenter
    bend.move((-center[0], -center[1]))

    if extension_length > 0:
        ext1 = component << straight(length=extension_length, cross_section=xs)
        ext1.connect("o1", bend.ports["o1"])
        ext2 = component << straight(length=extension_length, cross_section=xs)
        ext2.connect("o1", bend.ports["o2"])
        gap_ports = [ext1.ports["o2"], ext2.ports["o2"]]
    else:
        gap_ports = [bend.ports["o1"], bend.ports["o2"]]

    if open_end:
        for port in gap_ports:
            _add_etch_gap(component, port, xs)

    etch_width = etch_sections[0][2] - etch_sections[0][1]
    overlap = xs.width / 2 + etch_width
    stem = component << straight(length=extra_straight_length, cross_section=xs)
    stem.rotate(-90)
    bridge_y_bottom = bend.bbox.bottom
    bridge_x = bend.dcenter[0]
    stem.movey(bridge_y_bottom)
    stem.movex(bridge_x)

    draw_layer = _resolve_layer(xs.layer)
    bridge_y_top = bridge_y_bottom + overlap
    component.add_polygon(
        [
            (bridge_x - xs.width / 2, bridge_y_bottom),
            (bridge_x + xs.width / 2, bridge_y_bottom),
            (bridge_x + xs.width / 2, bridge_y_top),
            (bridge_x - xs.width / 2, bridge_y_top),
        ],
        layer=draw_layer,
    )
    etch_height = overlap / 3
    for band_layer, low, high in etch_sections:
        etch_x_center = bridge_x + (low + high) / 2
        half_width = (high - low) / 2
        component.add_polygon(
            [
                (etch_x_center - half_width, bridge_y_bottom),
                (etch_x_center + half_width, bridge_y_bottom),
                (etch_x_center + half_width, bridge_y_bottom + etch_height),
                (etch_x_center - half_width, bridge_y_bottom + etch_height),
            ],
            layer=_resolve_layer(band_layer),
        )

    component.add_port("o3", port=stem.ports["o2"])
    arc_center_x = (bend.ports["o1"].center[0] + bend.ports["o2"].center[0]) / 2
    arc_center_y = (bend.ports["o1"].center[1] + bend.ports["o2"].center[1]) / 2
    component.add_port(
        name="anchor",
        center=(arc_center_x, arc_center_y),
        width=xs.width,
        orientation=90,
        layer=draw_layer,
        port_type="placement",
    )
    return component
