"""Josephson junction and SQUID cells for gdsfactory 10."""

import math

import gdsfactory as gf
from gdsfactory.typings import ComponentSpec, CrossSectionSpec, LayerSpec

from qpdk.cells.waveguides import straight
from qpdk.tech import (
    LAYER,
    josephson_junction_cross_section_narrow,
    josephson_junction_cross_section_wide,
)


def _rotate_xy(x: float, y: float, angle: float) -> tuple[float, float]:
    """Rotate a vector by an angle in degrees."""
    radians = math.radians(angle)
    cos, sin = math.cos(radians), math.sin(radians)
    return x * cos - y * sin, x * sin + y * cos


def _port_local_shift(port: gf.Port, dx: float, dy: float = 0.0) -> tuple[float, float]:
    """Return the centre of a point shifted in a port's local frame."""
    shift_x, shift_y = _rotate_xy(dx, dy, port.orientation)
    return port.center[0] + shift_x, port.center[1] + shift_y


@gf.cell(tags=["junctions"])
def single_josephson_junction_wire(
    wide_straight_length: float = 8.3,
    narrow_straight_length: float = 0.5,
    taper_length: float = 4.7,
    cross_section_wide: CrossSectionSpec = josephson_junction_cross_section_wide,
    cross_section_narrow: CrossSectionSpec = josephson_junction_cross_section_narrow,
    layer_patch: LayerSpec = LAYER.JJ_PATCH,
    size_patch: tuple[float, float] = (1.5, 1.0),
) -> gf.Component:
    r"""Create a single wire to use in a Josephson junction.

    .. svgbob::

        ┌───┐
        │o1 │━━━━────╶╶╶╶╶ o2
        └───┘
               wide  narrow

    Args:
        wide_straight_length: Length of the wide straight section in µm.
        narrow_straight_length: Length of the narrow straight section in µm.
        taper_length: Length of the taper section in µm.
        cross_section_wide: Cross-section specification for the wide section.
        cross_section_narrow: Cross-section specification for the narrow section.
        layer_patch: Layer for the patch that creates the overlap region.
        size_patch: Size of the patch that creates the overlap region.

    Returns:
        The junction wire component.
    """
    c = gf.Component()

    wide_straight_ref = c << straight(
        length=wide_straight_length, cross_section=cross_section_wide
    )
    taper_ref = c << gf.c.taper_cross_section(
        length=taper_length,
        cross_section1=cross_section_wide,
        cross_section2=cross_section_narrow,
        linear=True,
    )
    narrow_straight_ref = c << straight(
        length=narrow_straight_length, cross_section=cross_section_narrow
    )

    taper_ref.connect("o1", wide_straight_ref.ports["o2"])
    narrow_straight_ref.connect("o1", taper_ref.ports["o2"])

    if layer_patch:
        patch = c << gf.c.rectangle(
            size=size_patch,
            layer=layer_patch,
            centered=True,
        )
        # Overlap with one fourth offset to one side.
        patch.move((
            wide_straight_ref.dxmin - size_patch[0] / 4,
            wide_straight_ref.y,
        ))

    c.add_port(port=wide_straight_ref.ports["o1"], name="o1")
    c.add_port(port=narrow_straight_ref.ports["o2"], name="o2")

    return c


@gf.cell(symbol="symbols/josephson_junction.svg", tags=["junctions"])
def josephson_junction(
    junction_overlap_displacement: float = 1.8,
    wide_straight_length: float = 8.3,
    narrow_straight_length: float = 0.5,
    taper_length: float = 4.7,
    cross_section_wide: CrossSectionSpec = josephson_junction_cross_section_wide,
    cross_section_narrow: CrossSectionSpec = josephson_junction_cross_section_narrow,
    layer_patch: LayerSpec = LAYER.JJ_PATCH,
    size_patch: tuple[float, float] = (1.5, 1.0),
) -> gf.Component:
    r"""Create a single Josephson junction component.

    A Josephson junction consists of two superconducting electrodes separated
    by a thin insulating barrier allowing tunnelling.

    Args:
        junction_overlap_displacement: Displacement of the overlap region in µm.
            Measured from the centers of the junction ports.
        wide_straight_length: Length of the wide straight section in µm.
        narrow_straight_length: Length of the narrow straight section in µm.
        taper_length: Length of the taper section in µm.
        cross_section_wide: Cross-section specification for the wide section.
        cross_section_narrow: Cross-section specification for the narrow section.
        layer_patch: Layer for the patch that creates the overlap region.
        size_patch: Size of the patch that creates the overlap region.

    Returns:
        The Josephson junction component.
    """
    c = gf.Component()

    total_length = wide_straight_length + narrow_straight_length + taper_length
    left_wire = c.add_ref(
        single_josephson_junction_wire(
            wide_straight_length=wide_straight_length,
            narrow_straight_length=narrow_straight_length,
            taper_length=taper_length,
            cross_section_wide=cross_section_wide,
            cross_section_narrow=cross_section_narrow,
            layer_patch=layer_patch,
            size_patch=size_patch,
        ),
        x=total_length,
        y=-total_length + junction_overlap_displacement,
        angle=90.0,
    )
    right_wire = c.add_ref(
        single_josephson_junction_wire(
            wide_straight_length=wide_straight_length,
            narrow_straight_length=narrow_straight_length,
            taper_length=taper_length,
            cross_section_wide=cross_section_wide,
            cross_section_narrow=cross_section_narrow,
            layer_patch=layer_patch,
            size_patch=size_patch,
        ),
        x=junction_overlap_displacement,
        y=0.0,
    )

    c.add_port(
        name="left_wide",
        port=left_wire.ports["o1"],
    )
    c.add_port(
        name="right_wide",
        port=right_wire.ports["o1"],
    )
    c.add_port(
        name="overlap",
        center=_port_local_shift(left_wire.ports["o2"], -junction_overlap_displacement),
        width=left_wire.ports["o2"].width,
        orientation=left_wire.ports["o2"].orientation,
        layer=left_wire.ports["o2"].layer,
        port_type="placement",
    )

    return c


@gf.cell(symbol="symbols/josephson_junction.svg", tags=["junctions"])
def josephson_junction_long(
    junction_overlap_displacement: float = 1.8,
    narrow_straight_length: float = 0.5,
    taper_length: float = 4.7,
    cross_section_wide: CrossSectionSpec = josephson_junction_cross_section_wide,
    cross_section_narrow: CrossSectionSpec = josephson_junction_cross_section_narrow,
    layer_patch: LayerSpec = LAYER.JJ_PATCH,
    size_patch: tuple[float, float] = (1.5, 1.0),
) -> gf.Component:
    """Josephson junction with wide_straight_length=12.

    Args:
        junction_overlap_displacement: Displacement of the overlap region in µm,
            measured from the centers of the junction ports.
        narrow_straight_length: Length of the narrow straight section in µm.
        taper_length: Length of the taper section in µm.
        cross_section_wide: Cross-section specification for the wide section.
        cross_section_narrow: Cross-section specification for the narrow section.
        layer_patch: Layer for the patch that creates the overlap region.
        size_patch: Width and height of the overlap patch in µm.

    Returns:
        The Josephson junction component with long wires.
    """
    return josephson_junction(
        junction_overlap_displacement=junction_overlap_displacement,
        wide_straight_length=12,
        narrow_straight_length=narrow_straight_length,
        taper_length=taper_length,
        cross_section_wide=cross_section_wide,
        cross_section_narrow=cross_section_narrow,
        layer_patch=layer_patch,
        size_patch=size_patch,
    )


@gf.cell(symbol="symbols/squid_junction.svg", tags=["junctions"])
def squid_junction(
    junction_spec: ComponentSpec = josephson_junction,
    loop_area: float = 4,
) -> gf.Component:
    """Create a SQUID (Superconducting Quantum Interference Device) junction component.

    A SQUID consists of two Josephson junctions connected in parallel, forming a loop.

    Args:
        junction_spec: Component specification for the Josephson junction component.
        loop_area: Area of the SQUID loop in µm².
            This does not take into account the junction wire widths.

    Returns:
        The SQUID junction component.
    """
    c = gf.Component()

    junction_comp = gf.get_component(junction_spec)
    left_junction = c << junction_comp

    overlap_port = left_junction.ports["overlap"]
    displacement_xy = loop_area**0.5
    shift_x = -left_junction.xmax + (left_junction.xmax - overlap_port.center[0])
    angle = overlap_port.orientation + 90.0
    dx, dy = _rotate_xy(shift_x + displacement_xy, displacement_xy, angle)
    right_junction = c.add_ref(
        junction_comp,
        x=overlap_port.center[0] + dx,
        y=overlap_port.center[1] + dy,
        angle=angle,
    )

    for junction_name, junction in [("left", left_junction), ("right", right_junction)]:
        for port_side in ["left", "right"]:
            port_name = f"{junction_name}_{port_side}_wide"
            c.add_port(name=port_name, port=junction.ports[f"{port_side}_wide"])

    c.add_port(
        name="left_overlap",
        port=left_junction.ports["overlap"],
        port_type="placement",
    )
    c.add_port(
        name="right_overlap",
        port=right_junction.ports["overlap"],
        port_type="placement",
    )
    left_overlap = left_junction.ports["overlap"]
    right_overlap = right_junction.ports["overlap"]
    c.add_port(
        name="loop_center",
        center=(
            (left_overlap.center[0] + right_overlap.center[0]) / 2,
            (left_overlap.center[1] + right_overlap.center[1]) / 2,
        ),
        layer=left_overlap.layer,
        width=left_overlap.width,
        orientation=0.0,
        port_type="placement",
    )
    return c


@gf.cell(symbol="symbols/squid_junction.svg", tags=["junctions"])
def squid_junction_long(loop_area: float = 4) -> gf.Component:
    """SQUID junction with josephson_junction_long.

    Args:
        loop_area: Area of the SQUID loop in µm².

    Returns:
        The SQUID junction component with long wires.
    """
    return squid_junction(junction_spec=josephson_junction_long, loop_area=loop_area)
