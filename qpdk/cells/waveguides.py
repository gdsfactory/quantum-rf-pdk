"""Waveguide cells, bends, terminations, couplers and shape helpers for gdsfactory 10."""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence

import gdsfactory as gf
from gdsfactory.typings import (
    ComponentSpec,
    CrossSectionSpec,
    Ints,
    LayerSpec,
    Size,
)

from qpdk.cells._all_angle import (
    bend_circular_all_angle as _bend_circular_all_angle,
    bend_euler_all_angle as _bend_euler_all_angle,
    straight_all_angle as _straight_all_angle,
)
from qpdk.cells._coupling import mark_coupling_regions
from qpdk.logger import logger
from qpdk.tech import (
    _LAYER_MAP,
    LAYER,
    _etch_band,
    _resolve_cross_section,
    _resolve_layer,
    cpw,
)

bend_circular_all_angle = _bend_circular_all_angle
bend_euler_all_angle = _bend_euler_all_angle
straight_all_angle = _straight_all_angle

_DEFAULT_CROSS_SECTION = cpw
_DEFAULT_RADIUS = 100.0
_SIGNAL_PORTS = ("o1", "o2")


@gf.cell(symbol="symbols/straight.svg", tags=["waveguides"])
def straight(
    length: float = 10.0,
    cross_section: CrossSectionSpec = _DEFAULT_CROSS_SECTION,
    npoints: int = 2,
) -> gf.Component:
    """Return a straight waveguide.

    Args:
        length: Length of the straight waveguide in µm.
        cross_section: Cross-section specification.
        npoints: Number of points for the waveguide.
    """
    return gf.c.straight(length=length, cross_section=cross_section, npoints=npoints)


@gf.cell(symbol="symbols/open_2_port.svg", tags=["terminations"])
def open_2_port(
    cross_section: CrossSectionSpec = _DEFAULT_CROSS_SECTION,
) -> gf.Component:
    """Return an etched open end with an isolated external model port.

    Args:
        cross_section: Cross section of the connected resonator trace.
    """
    component = gf.Component()
    xs = gf.get_cross_section(cross_section)
    etch_layer, etch_width = _etch_band(cross_section)
    etch_ref = component << gf.c.rectangle(
        size=(etch_width, xs.width + 2 * etch_width),
        layer=etch_layer,
        centered=True,
        port_type=None,
    )
    etch_ref.dmovex(-etch_width / 2)
    # Gives the internal port a conductor edge; it sits under the etch patch.
    stub = component << gf.c.rectangle(
        size=(1.0, xs.width),
        layer=xs.layer,
        centered=True,
        port_type=None,
    )
    stub.dmovex(-0.5)
    component.add_port(
        "o1",
        center=(0, 0),
        orientation=0,
        cross_section=cross_section,
    )
    component.add_port(
        "o2",
        center=(-etch_width, 0),
        orientation=180,
        width=xs.width + 2 * etch_width,
        layer=etch_layer,
        port_type="electrical",
    )
    return component


@gf.cell(
    symbol="symbols/straight_open.svg",
    tags=["waveguides", "resonators", "terminations"],
)
def straight_open(
    length: float = 10.0,
    cross_section: CrossSectionSpec = _DEFAULT_CROSS_SECTION,
    npoints: int = 2,
) -> gf.Component:
    """Return a straight waveguide with an etched gap at one end.

    Args:
        length: Length of the straight waveguide in µm.
        cross_section: Cross-section specification.
        npoints: Number of points for the waveguide.
    """
    c = gf.Component()
    straight_ref = c << straight(
        length=length, cross_section=cross_section, npoints=npoints
    )
    c.add_port(port=straight_ref.ports["o1"])
    c.add_port(port=straight_ref.ports["o2"], port_type="placement")
    xs = gf.get_cross_section(cross_section)
    etch_layer, etch_width = _etch_band(cross_section)
    etch_ref = c << gf.c.rectangle(
        size=(etch_width, xs.width + 2 * etch_width),
        layer=etch_layer,
        centered=True,
        port_type=None,
    )
    etch_ref.movex(length + etch_width / 2)
    return c


_DEFAULT_BEND_RADIUS = 100.0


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


@gf.cell(symbol="symbols/bend_circular.svg", tags=["waveguides", "bend", "circular"])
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


@gf.cell(symbol="symbols/bend_s.svg", tags=["waveguides", "bend", "s"])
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


def _side_positions(
    count: int, extent: float, margin: float, width: float
) -> list[float]:
    """Return evenly spaced port centres along one side."""
    if count == 1:
        return [extent / 2]
    start = margin + width / 2
    stop = extent - margin - width / 2
    return [start + (stop - start) * index / (count - 1) for index in range(count)]


@gf.cell(tags=["waveguides"])
def rectangle(
    size: Size = (4.0, 2.0),
    layer: LayerSpec = "M1_DRAW",
    centered: bool = False,
    port_type: str | None = "electrical",
    port_orientations: Ints | None = (180, 90, 0, -90),
) -> gf.Component:
    """Return a rectangle.

    Args:
        size: Width and height of the rectangle in um.
        layer: Layer to draw the rectangle on.
        centered: Center the rectangle on the origin when True.
        port_type: Port type, or None for no ports.
        port_orientations: Edge port orientations, or None for no ports.
    """
    c = gf.Component()
    ref = c << gf.c.compass(
        size=size,
        layer=_resolve_layer(layer),
        port_type=port_type,
        port_orientations=port_orientations,
    )
    if not centered:
        ref.move((size[0] / 2, size[1] / 2))
    if port_type:
        c.add_ports(ref.ports)
    c.flatten()
    return c


@gf.cell(symbol="symbols/open.svg", tags=["terminations"])
def open() -> gf.Component:  # ruff: ignore[builtin-variable-shadowing]
    """Return a layout-free ideal one-port open for schematic simulation."""
    c = gf.Component()
    c.add_port(
        "o1",
        center=(0, 0),
        orientation=180,
        cross_section=_resolve_cross_section("cpw"),
        port_type="electrical",
    )
    return c


@gf.cell(symbol="symbols/short.svg", tags=["terminations"])
def short() -> gf.Component:
    """Return a layout-free ideal one-port short for schematic simulation."""
    c = gf.Component()
    c.add_port(
        "o1",
        center=(0, 0),
        orientation=180,
        cross_section=_resolve_cross_section("cpw"),
        port_type="electrical",
    )
    return c


@gf.cell(tags=["waveguides"])
def nxn(
    xsize: float = 10.0,
    ysize: float = 10.0,
    wg_width: float = 10.0,
    layer: LayerSpec = LAYER.M1_DRAW,
    wg_margin: float = 0.0,
    north: int = 1,
    east: int = 1,
    south: int = 1,
    west: int = 1,
    cross_section: CrossSectionSpec = cpw,
) -> gf.Component:
    """Return an NxN junction with ports on each side.

    Args:
        xsize: Horizontal size of the junction in um.
        ysize: Vertical size of the junction in um.
        wg_width: Width of the waveguides in um.
        layer: Layer specification.
        wg_margin: Margin from edge to waveguide in um.
        north: Number of ports on the north side.
        east: Number of ports on the east side.
        south: Number of ports on the south side.
        west: Number of ports on the west side.
        cross_section: Cross-section specification.
    """
    xs = _resolve_cross_section(cross_section)
    resolved_layer = _resolve_layer(layer)
    c = gf.Component()
    _ = c << rectangle(size=(xsize, ysize), layer=resolved_layer, port_type=None)
    port_info = {"cross_section": xs.name}
    ports: list[tuple[str, float, float, float]] = []
    if west > 0:
        for index, y in enumerate(_side_positions(west, ysize, wg_margin, wg_width)):
            ports.append((f"o{index + 1}", 0.0, float(y), 180.0))
    if east > 0:
        for index, y in enumerate(_side_positions(east, ysize, wg_margin, wg_width)):
            ports.append((
                f"o{west + north + east - index}",
                float(xsize),
                float(y),
                0.0,
            ))
    if north > 0:
        for index, x in enumerate(_side_positions(north, xsize, wg_margin, wg_width)):
            ports.append((
                f"o{west + index + 1}",
                float(x),
                float(ysize),
                90.0,
            ))
    if south > 0:
        for index, x in enumerate(_side_positions(south, xsize, wg_margin, wg_width)):
            ports.append((
                f"o{west + north + east + south - index}",
                float(x),
                0.0,
                270.0,
            ))
    for name, x, y, orientation in ports:
        c.add_port(
            name=name,
            center=(x, y),
            orientation=orientation,
            width=wg_width,
            layer=resolved_layer,
            port_type="electrical",
            info=port_info,
        )
    return c


@gf.cell(tags=["waveguides"])
def tee(cross_section: CrossSectionSpec = "cpw") -> gf.Component:
    """Return a three-way tee waveguide.

    Args:
        cross_section: Cross-section specification.

    Raises:
        ValueError: If the cross-section has no core layer.
    """
    xs = _resolve_cross_section(cross_section)
    if xs.layer is None:
        msg = f"Cross-section '{xs.name}' has no core layer."
        raise ValueError(msg)
    core_layer = xs.layer
    etch_layer, etch_width = _etch_band(xs)
    width = xs.width
    c = gf.Component()
    nxn_ref = c << nxn(
        north=1,
        east=1,
        south=1,
        west=1,
        cross_section=xs,
        wg_width=width,
        xsize=width,
        ysize=width,
        layer=core_layer,
    )
    nxn_ref.move((-width / 2, -width / 2))
    for port in list(nxn_ref.ports)[:-1]:
        straight_ref = c << straight(cross_section=xs, length=etch_width)
        straight_ref.connect("o1", port)
        c.add_port(
            name=port.name,
            port=straight_ref.ports["o2"],
            port_type="electrical",
        )
    south_port = list(nxn_ref.ports)[-1]
    etch_ref = c << rectangle(
        size=(etch_width, width),
        layer=etch_layer,
        centered=True,
    )
    angle = math.radians(south_port.orientation)
    etch_ref.rotate(south_port.orientation).move((
        south_port.center[0] + etch_width / 2 * math.cos(angle),
        south_port.center[1] + etch_width / 2 * math.sin(angle),
    ))
    return c


def _merge_layers_with_etch(
    component: gf.Component,
    draw_layer: LayerSpec,
    wg_layer: LayerSpec,
    etch_layer: LayerSpec | None,
) -> gf.Component:
    """Union the draw and waveguide layers, then subtract them from etch."""
    draw = _resolve_layer(draw_layer)
    wg = _resolve_layer(wg_layer)
    etch = _resolve_layer(etch_layer) if etch_layer is not None else None

    additive_input = gf.Component()
    shapes = [draw] if wg == draw else [draw, wg]
    for layer in shapes:
        for polygon in component.polygons(layer):
            additive_input.add_polygon(polygon, draw)
    additive = gf.merge(additive_input, layer=draw)

    result = gf.Component()
    for polygon in additive.polygons(draw):
        result.add_polygon(polygon, draw)

    if etch is not None:
        etch_input = gf.Component()
        for polygon in component.polygons(etch):
            etch_input.add_polygon(polygon, etch)
        subtraction = gf.Component()
        for polygon in additive.polygons(draw):
            subtraction.add_polygon(polygon, etch)
        negative = gf.boolean(
            etch_input,
            subtraction,
            operation="not",
            layer=etch,
        )
        for polygon in negative.polygons(etch):
            result.add_polygon(polygon, etch)
    return result


@gf.cell(
    symbol="symbols/straight_shorted.svg",
    tags=["waveguides", "resonators", "terminations"],
)
def straight_shorted(
    length: float = 10.0,
    cross_section: CrossSectionSpec = cpw,
    npoints: int = 2,
) -> gf.Component:
    """Return a straight waveguide whose far end is shorted.

    The CPW slots stop at the far end, joining its center trace to ground.

    Args:
        length: Length of the straight waveguide in um.
        cross_section: Cross-section specification.
        npoints: Number of points for the waveguide.
    """
    if isinstance(cross_section, str):
        cross_section = _resolve_cross_section(cross_section)
    c = gf.Component()
    straight_ref = c << straight(
        length=length, cross_section=cross_section, npoints=npoints
    )
    c.add_port(port=straight_ref.ports["o1"])
    c.add_port(port=straight_ref.ports["o2"], port_type="placement")
    return c


@gf.cell(tags=["waveguides", "resonators"])
def straight_double_open(
    length: float = 10.0,
    cross_section: CrossSectionSpec = cpw,
    npoints: int = 2,
) -> gf.Component:
    r"""Return a straight waveguide with etched gaps at both ends.

    Note:
        This may be treated as a :math:`\lambda/2` straight resonator in some contexts.

    Args:
        length: Length of the straight waveguide in um.
        cross_section: Cross-section specification.
        npoints: Number of points for the waveguide.
    """
    if isinstance(cross_section, str):
        cross_section = _resolve_cross_section(cross_section)
    c = gf.Component()
    straight_ref = c << straight_open(
        length=length, cross_section=cross_section, npoints=npoints
    )
    c.add_port(port=straight_ref.ports["o1"], port_type="placement")
    c.add_port(port=straight_ref.ports["o2"], port_type="placement")
    xs = _resolve_cross_section(cross_section)
    etch_layer, etch_width = _etch_band(xs)
    etch_ref = c << gf.c.rectangle(
        size=(etch_width, xs.width + 2 * etch_width),
        layer=etch_layer,
        centered=True,
        port_type=None,
    )
    etch_ref.movex(-etch_width / 2)
    return c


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


@gf.cell(symbol="symbols/coupler_straight.svg", tags=["waveguides", "couplers"])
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

    Raises:
        ValueError: If the cross-section has no core layer.
    """
    xs = _resolve_cross_section(cross_section)
    if xs.layer is None:
        msg = f"Cross-section '{xs.name}' has no core layer."
        raise ValueError(msg)
    core_layer = xs.layer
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
    mark_coupling_regions(
        component,
        lower,
        upper,
        gap=gap,
        layer=_resolve_layer(core_layer),
    )
    return component


@gf.cell(symbol="symbols/coupler_ring.svg", tags=["waveguides", "couplers"])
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


AffineTransform = tuple[float, float, bool, float, float]


def _parse_transform(transform: object) -> AffineTransform:
    """Return (magnification, angle, mirror_x, dx, dy) from a v10 transform."""
    if isinstance(transform, (tuple, list)):
        if len(transform) == 2:
            return (1.0, 0.0, False, float(transform[0]), float(transform[1]))
        if len(transform) == 5:
            mag, angle, mirror, dx, dy = transform
            return (float(mag), float(angle), bool(mirror), float(dx), float(dy))
        raise ValueError(
            "transform sequence must be (dx, dy) or (mag, angle, mirror, dx, dy)"
        )
    mag = float(getattr(transform, "mag", 1.0))
    angle = float(getattr(transform, "angle", 0.0))
    if hasattr(transform, "is_mirror") and callable(transform.is_mirror):
        mirror = bool(transform.is_mirror())
    else:
        mirror = bool(
            getattr(transform, "mirror", getattr(transform, "reflection", False))
        )
    disp = getattr(transform, "disp", transform)
    if hasattr(disp, "x") and hasattr(disp, "y"):
        x = disp.x
        y = disp.y
    elif isinstance(disp, (tuple, list)) and len(disp) == 2:
        x, y = disp
    else:
        raise TypeError("transform must provide disp or (x, y)")
    dx, dy = float(x), float(y)
    if isinstance(x, int) and not isinstance(x, bool):
        dx, dy = dx / 1000.0, dy / 1000.0
    return (mag, angle, mirror, dx, dy)


def _transform_point(
    point: tuple[float, float], transform: AffineTransform
) -> tuple[float, float]:
    """Apply magnification, x mirror, rotation, and translation to a point."""
    mag, angle, mirror, dx, dy = transform
    x = float(point[0]) * mag
    y = float(point[1]) * mag
    if mirror:
        y = -y
    radians = math.radians(angle)
    cos, sin = math.cos(radians), math.sin(radians)
    return (x * cos - y * sin + dx, x * sin + y * cos + dy)


def _transform_orientation(orientation: float, transform: AffineTransform) -> float:
    """Map a port orientation in degrees through a transform."""
    _mag, angle, mirror, _dx, _dy = transform
    mapped = angle - orientation if mirror else angle + orientation
    return mapped % 360.0


@gf.cell(tags=["waveguides"])
def circle(
    radius: float = 10.0,
    angle_resolution: float = 2.5,
    layer: LayerSpec = "WG",
) -> gf.Component:
    """Generate a circle geometry centered on the origin.

    Args:
        radius: Circle radius in um.
        angle_resolution: Degrees per polygon point.
        layer: Layer for the circle.

    Returns:
        The circle component.
    """
    return gf.c.circle(
        radius=radius,
        angle_resolution=angle_resolution,
        layer=_resolve_layer(layer),
    )


@gf.cell(tags=["waveguides"])
def ring(
    radius: float = 10.0,
    width: float = 0.5,
    angle_resolution: float = 2.5,
    layer: LayerSpec = "WG",
    angle: float = 360.0,
    distance_resolution: float | None = None,
) -> gf.Component:
    """Return a ring as one polygon.

    Args:
        radius: Ring centreline radius in um.
        width: Ring width in um.
        angle_resolution: Maximum degrees per polygon point.
        layer: Layer for the ring.
        angle: Angular coverage of the ring in degrees.
        distance_resolution: Maximum distance between points in um, which takes
            precedence over angle_resolution when set.
    """
    return gf.c.ring(
        radius=radius,
        width=width,
        angle_resolution=angle_resolution,
        layer=_resolve_layer(layer),
        angle=angle,
        distance_resolution=distance_resolution,
    )


def _add_transformed_polygons(
    result: gf.Component,
    component: gf.Component,
    transform: AffineTransform,
) -> None:
    """Add a component's own polygons to result, transformed."""
    for layer in component.layer_pairs():
        for polygon in component.polygons(layer):
            result.add_polygon(
                [_transform_point(point, transform) for point in polygon],
                layer=layer,
            )


def _instance_magnification(instance: gf.Instance, child: gf.Component) -> float:
    """Return a placed instance's magnification inferred from its bounds."""
    ((xmin, ymin), (xmax, ymax)) = child.bounds()
    width = xmax - xmin
    height = ymax - ymin
    radians = math.radians(instance.angle)
    cos, sin = abs(math.cos(radians)), abs(math.sin(radians))
    expected_width = cos * width + sin * height
    expected_height = sin * width + cos * height
    ratios = []
    if expected_width > 0.0:
        ratios.append(instance.dxsize / expected_width)
    if expected_height > 0.0:
        ratios.append(instance.dysize / expected_height)
    if not ratios:
        return 1.0
    return sum(ratios) / len(ratios)


def _add_transformed_instances(
    result: gf.Component,
    component: gf.Component,
    transform: AffineTransform,
) -> None:
    """Add a component's child references to result, transformed."""
    mag, angle, mirror, _dx, _dy = transform
    for instance in component.insts:
        child = instance.cell
        instance_mag = _instance_magnification(instance, child)
        new_origin = _transform_point(instance.origin, transform)
        new_angle = angle - instance.angle if mirror else angle + instance.angle
        columns, rows, column_pitch, row_pitch = instance.array
        result.add_ref(
            child,
            x=new_origin[0],
            y=new_origin[1],
            angle=new_angle % 360.0,
            reflection=mirror ^ instance.mirrored,
            mag=mag * instance_mag,
            columns=columns,
            rows=rows,
            column_pitch=column_pitch * mag,
            row_pitch=row_pitch * mag,
            name=instance.explicit_name,
        )


def _add_transformed_ports(
    result: gf.Component,
    component: gf.Component,
    transform: AffineTransform,
) -> None:
    """Add a component's interface ports to result, transformed."""
    mag, _angle, mirror, _dx, _dy = transform
    scale_width = not math.isclose(mag, 1.0)
    for port in component.ports:
        result.add_port(
            name=port.name,
            port=port,
            center=_transform_point(port.center, transform),
            orientation=_transform_orientation(port.orientation, transform),
            width=port.width * mag if scale_width else None,
            mirror=port.mirror ^ mirror,
        )


def transform_component(component: gf.Component, transform: object) -> gf.Component:
    """Return a transformed copy of a component, preserving ports and hierarchy.

    KLayout applies magnification, then reflection about the x axis, then
    counter-clockwise rotation, then displacement. Accepts a v10 transform with
    ``angle`` and ``disp`` such as :func:`gf.kdb.DTrans`, or a ``(dx, dy)`` or
    ``(magnification, angle, mirror, dx, dy)`` tuple.

    Args:
        component: The component to transform.
        transform: Transform to apply.

    Returns:
        The transformed component.
    """
    affine = _parse_transform(transform)
    result = gf.Component(component.name)
    result.info.update(component.info)
    _add_transformed_polygons(result, component, affine)
    _add_transformed_instances(result, component, affine)
    _add_transformed_ports(result, component, affine)
    return result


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
        name1 = _LAYER_MAP.get_layer_name(tuple(layer1)) or str(tuple(layer1))
        name2 = _LAYER_MAP.get_layer_name(tuple(layer2)) or str(tuple(layer2))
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
