"""Transmon qubit components for gdsfactory 10."""

from __future__ import annotations

import math

import gdsfactory as gf
from gdsfactory.typings import ComponentSpec, LayerSpec

from qpdk._v10 import LAYER
from qpdk._v10.junctions import squid_junction, squid_junction_long
from qpdk._v10.vertical import indium_bump

__all__ = [
    "double_pad_transmon",
    "double_pad_transmon_with_bbox",
    "flipmon",
    "flipmon_with_bbox",
    "xmon_transmon",
]

JunctionAffine = tuple[float, float, bool, float, float]
JunctionDisplacement = (
    float | tuple[float, float] | tuple[float, float, bool, float, float] | None
)


def _layer_tuple(layer: LayerSpec) -> tuple[int, int]:
    """Resolve a layer specification to a GDS layer and datatype pair."""
    return LAYER.get_layer_tuple(layer)


def _rotate_xy(x: float, y: float, angle: float) -> tuple[float, float]:
    """Rotate a vector counterclockwise by an angle in degrees."""
    radians = math.radians(angle)
    cos, sin = math.cos(radians), math.sin(radians)
    return x * cos - y * sin, x * sin + y * cos


def _open_ring(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Drop the repeated closing point of a closed polygon."""
    if len(points) > 1 and points[0] == points[-1]:
        return points[:-1]
    return points


def _snap_center(center: tuple[float, float]) -> tuple[float, float]:
    """Snap a port center to the 2 nm grid."""
    return (
        gf.snap.snap_to_grid(center[0], grid_factor=2),
        gf.snap.snap_to_grid(center[1], grid_factor=2),
    )


def _parse_displacement(
    displacement: JunctionDisplacement,
) -> JunctionAffine | None:
    """Return an affine transform for a tuple displacement, else None."""
    if not isinstance(displacement, (tuple, list)):
        return None
    if len(displacement) == 2:
        return (
            1.0,
            0.0,
            False,
            float(displacement[0]),
            float(displacement[1]),
        )
    if len(displacement) == 5:
        return (
            float(displacement[0]),
            float(displacement[1]),
            bool(displacement[2]),
            float(displacement[3]),
            float(displacement[4]),
        )
    raise ValueError("junction_displacement tuple must have 2 or 5 entries")


def _apply_affine(
    point: tuple[float, float],
    transform: JunctionAffine,
) -> tuple[float, float]:
    """Apply magnification, x reflection, rotation, and translation to a point."""
    magnification, angle, mirror_x, dx, dy = transform
    x, y = point
    if mirror_x:
        y = -y
    radians = math.radians(angle)
    cos, sin = math.cos(radians), math.sin(radians)
    return (
        magnification * (x * cos - y * sin) + dx,
        magnification * (x * sin + y * cos) + dy,
    )


def _compose_affine(
    outer: JunctionAffine,
    inner: JunctionAffine,
) -> JunctionAffine:
    """Compose two affine transforms, applying inner before outer."""
    outer_mag, outer_angle, outer_mirror, _outer_dx, _outer_dy = outer
    inner_mag, inner_angle, inner_mirror, inner_dx, inner_dy = inner
    angle = outer_angle - inner_angle if outer_mirror else outer_angle + inner_angle
    final_dx, final_dy = _apply_affine((inner_dx, inner_dy), outer)
    return (
        outer_mag * inner_mag,
        angle,
        outer_mirror ^ inner_mirror,
        final_dx,
        final_dy,
    )


def _transformed_width(
    junction_cell: gf.Component,
    transform: JunctionAffine,
) -> float:
    """Return the snapped port width of a transformed junction bbox."""
    (xmin, ymin), (xmax, ymax) = junction_cell.bounds()
    ys = [
        _apply_affine((x, y), transform)[1] for x in (xmin, xmax) for y in (ymin, ymax)
    ]
    min_y = round(min(ys), 3)
    max_y = round(max(ys), 3)
    return gf.snap.snap_to_grid(max_y - min_y, grid_factor=2)


def _bake_junction(
    component: gf.Component,
    junction_cell: gf.Component,
    transform: JunctionAffine,
) -> None:
    """Add a positioned junction's polygons with one coordinate rounding."""
    for layer, polygons in junction_cell.get_polygons(by="tuple").items():
        for polygon in polygons:
            points = []
            for vertex in _open_ring(polygon):
                rotated_x, rotated_y = _apply_affine(vertex, transform)
                points.append((round(rotated_x, 3), round(rotated_y, 3)))
            component.add_polygon(points, layer=layer)


def _place_junction(
    component: gf.Component,
    junction_cell: gf.Component,
    junction_ref: gf.Instance,
    displacement: JunctionDisplacement,
    port_orientation: float = 90.0,
) -> tuple[float, tuple[float, float], float]:
    """Apply a junction displacement, bake it, and return its port data."""
    affine = _parse_displacement(displacement)
    if affine is None:
        if displacement is None:
            orientation = port_orientation % 360
        elif isinstance(displacement, (tuple, list)):
            raise ValueError("junction_displacement tuple must have 2 or 5 entries")
        else:
            junction_ref.rotate(displacement, center=junction_ref.center)
            orientation = float((port_orientation + displacement) % 360)
        center = junction_ref.dcenter
        width = gf.snap.snap_to_grid(junction_ref.size_info.height, grid_factor=2)
        final_transform: JunctionAffine = (
            1.0,
            junction_ref.angle,
            False,
            *junction_ref.origin,
        )
    else:
        radians = math.radians(port_orientation)
        direction_x, direction_y = _apply_affine(
            (math.cos(radians), math.sin(radians)),
            (affine[0], affine[1], affine[2], 0.0, 0.0),
        )
        orientation = math.degrees(math.atan2(direction_y, direction_x)) % 360
        center = _apply_affine(junction_ref.dcenter, affine)
        base_transform: JunctionAffine = (
            1.0,
            junction_ref.angle,
            False,
            *junction_ref.origin,
        )
        final_transform = _compose_affine(affine, base_transform)
        width = _transformed_width(junction_cell, final_transform)
    _bake_junction(component, junction_cell, final_transform)
    return orientation, _snap_center(center), width


def _subtract_draw_from_etch(
    component: gf.Component,
    etch_shape: gf.Component,
    etch_layer: LayerSpec,
    draw_layer: LayerSpec,
) -> None:
    """Subtract draw-layer geometry from an etch shape and add the result."""
    etch = _layer_tuple(etch_layer)
    draw = _layer_tuple(draw_layer)
    result = gf.boolean(
        etch_shape,
        component,
        operation="not",
        layer=etch,
        layer1=etch,
        layer2=draw,
    )
    for polygon in result.polygons(etch):
        component.add_polygon(_open_ring(polygon), layer=etch)


@gf.cell(tags=["qubits", "transmons"])
def double_pad_transmon(
    pad_size: tuple[float, float] = (250.0, 400.0),
    pad_gap: float = 15.0,
    junction_spec: ComponentSpec = squid_junction,
    junction_displacement: JunctionDisplacement = None,
    layer_metal: LayerSpec = LAYER.M1_DRAW,
) -> gf.Component:
    """Create a double capacitor pad transmon qubit with a Josephson junction.

    Two rectangular capacitor pads are joined by a Josephson junction placed
    in the gap between them.

    Args:
        pad_size: Width and height of each capacitor pad in um.
        pad_gap: Gap between the two capacitor pads in um.
        junction_spec: Component specification for the Josephson junction.
        junction_displacement: Optional in-place rotation in degrees, (dx, dy)
            translation, or (magnification, angle_degrees, mirror_x, dx, dy)
            affine transform.
        layer_metal: Layer for the metal pads.

    Returns:
        Component with the transmon geometry and ports.
    """
    metal = _layer_tuple(layer_metal)
    c = gf.Component()
    pad_width, pad_height = pad_size

    for x_offset in (-pad_width - pad_gap / 2, pad_gap / 2):
        pad = gf.components.rectangle(size=pad_size, layer=metal)
        pad_ref = c.add_ref(pad)
        pad_ref.move((x_offset, -pad_height / 2))

    junction_cell = gf.get_component(junction_spec)
    scratch = gf.Component()
    junction_ref = scratch.add_ref(junction_cell)
    junction_ref.rotate(45)
    junction_ref.center = c.dcenter
    junction_orientation, junction_center, junction_width = _place_junction(
        c,
        junction_cell,
        junction_ref,
        junction_displacement,
    )

    ports_config = [
        {
            "name": "left_pad",
            "center": (-pad_width - pad_gap / 2, 0),
            "width": pad_height,
            "orientation": 180,
            "layer": metal,
            "port_type": "electrical",
        },
        {
            "name": "left_pad_inner",
            "center": (-pad_gap / 2, 0),
            "width": pad_height,
            "orientation": 0,
            "layer": metal,
            "port_type": "placement",
        },
        {
            "name": "right_pad",
            "center": (pad_width + pad_gap / 2, 0),
            "width": pad_height,
            "orientation": 0,
            "layer": metal,
            "port_type": "electrical",
        },
        {
            "name": "right_pad_inner",
            "center": (pad_gap / 2, 0),
            "width": pad_height,
            "orientation": 180,
            "layer": metal,
            "port_type": "placement",
        },
        {
            "name": "junction",
            "center": junction_center,
            "width": junction_width,
            "orientation": junction_orientation,
            "layer": _layer_tuple(LAYER.JJ_AREA),
            "port_type": "placement",
        },
    ]
    for port_config in ports_config:
        c.add_port(**port_config)

    c.info["qubit_type"] = "transmon"
    return c


@gf.cell(tags=["qubits", "transmons"])
def double_pad_transmon_with_bbox(
    bbox_extension: float = 200.0,
    pad_size: tuple[float, float] = (250.0, 400.0),
    pad_gap: float = 15.0,
    junction_spec: ComponentSpec = squid_junction,
    junction_displacement: JunctionDisplacement = None,
    layer_metal: LayerSpec = LAYER.M1_DRAW,
    layer_etch: LayerSpec = LAYER.M1_ETCH,
) -> gf.Component:
    """Create a double capacitor pad transmon with an etched bounding box.

    Args:
        bbox_extension: Extension of the bounding box beyond the qubit in um.
        pad_size: Width and height of each capacitor pad in um.
        pad_gap: Gap between the two capacitor pads in um.
        junction_spec: Component specification for the Josephson junction.
        junction_displacement: Optional in-place rotation in degrees, (dx, dy)
            translation, or (magnification, angle_degrees, mirror_x, dx, dy)
            affine transform.
        layer_metal: Layer for the metal pads.
        layer_etch: Layer for the etched bounding box.

    Returns:
        Component with the transmon geometry, etched box, and ports.
    """
    etch = _layer_tuple(layer_etch)
    c = gf.Component()
    double_pad_ref = c << double_pad_transmon(
        pad_size=pad_size,
        pad_gap=pad_gap,
        junction_spec=junction_spec,
        junction_displacement=junction_displacement,
        layer_metal=layer_metal,
    )
    double_pad_size = (
        double_pad_ref.size_info.width,
        double_pad_ref.size_info.height,
    )
    bbox_size = (
        double_pad_size[0] + 2 * bbox_extension,
        double_pad_size[1] + 2 * bbox_extension,
    )
    bbox = gf.components.rectangle(size=bbox_size, layer=etch, centered=True)
    _subtract_draw_from_etch(
        component=c,
        etch_shape=bbox,
        etch_layer=layer_etch,
        draw_layer=layer_metal,
    )
    c.add_ports(double_pad_ref.ports)
    return c


@gf.cell(tags=["qubits", "transmons", "flip-chip"])
def flipmon(
    inner_circle_radius: float = 60.0,
    outer_ring_radius: float = 110.0,
    outer_ring_width: float = 60.0,
    top_circle_radius: float = 110.0,
    junction_spec: ComponentSpec = squid_junction_long,
    junction_displacement: JunctionDisplacement = None,
    layer_metal: LayerSpec = LAYER.M1_DRAW,
    layer_metal_top: LayerSpec = LAYER.M2_DRAW,
    junction_position_rotation: float = 0.0,
    bump_diameter: float = 15.0,
) -> gf.Component:
    """Create a circular transmon qubit with flip-chip geometry.

    An inner circular pad and an outer ring form the capacitor, with a top
    circular pad and a central indium bump for flip-chip integration.

    Args:
        inner_circle_radius: Radius of the inner circular pad in um.
        outer_ring_radius: Central radius of the outer ring in um.
        outer_ring_width: Width of the outer ring in um.
        top_circle_radius: Radius of the top circular pad in um.
        junction_spec: Component specification for the Josephson junction.
        junction_displacement: Optional in-place rotation in degrees, (dx, dy)
            translation, or (magnification, angle_degrees, mirror_x, dx, dy)
            affine transform.
        layer_metal: Layer for the metal pads.
        layer_metal_top: Layer for the top metal pad.
        junction_position_rotation: Rotation in degrees of the junction about
            the ring center.
        bump_diameter: Diameter of the central indium bump in um.

    Returns:
        Component with the circular transmon geometry and ports.
    """
    metal = _layer_tuple(layer_metal)
    metal_top = _layer_tuple(layer_metal_top)
    c = gf.Component()

    _ = c << gf.c.circle(radius=inner_circle_radius, layer=metal)
    _ = c << gf.c.ring(
        radius=outer_ring_radius,
        width=outer_ring_width,
        layer=metal,
    )

    junction_cell = gf.get_component(junction_spec)
    scratch = gf.Component()
    junction_ref = scratch.add_ref(junction_cell)
    junction_ref.center = c.dcenter
    junction_height = junction_ref.size_info.height
    junction_origin = junction_ref.origin
    radial_offset = (inner_circle_radius + outer_ring_radius - outer_ring_width / 2) / 2
    junction_ref.rotate(45, center=junction_origin)
    move_x, move_y = _rotate_xy(radial_offset, -junction_height, 45)
    junction_ref.move((move_x, move_y))
    junction_ref.y = 0
    junction_ref.rotate(junction_position_rotation, center=c.dcenter)
    junction_orientation, junction_center, junction_width = _place_junction(
        c,
        junction_cell,
        junction_ref,
        junction_displacement,
        port_orientation=90 + junction_position_rotation,
    )

    top_circle = gf.components.circle(radius=top_circle_radius, layer=metal_top)
    top_circle_ref = c.add_ref(top_circle)
    top_circle_ref.center = c.dcenter

    bump = indium_bump(diameter=bump_diameter)
    bump_ref = c.add_ref(bump)
    bump_ref.center = c.dcenter
    c.add_ports(bump_ref.ports)

    c.add_port(
        name="inner_ring_near_junction",
        center=(inner_circle_radius / 2, 0),
        width=outer_ring_width,
        orientation=0,
        layer=metal,
        port_type="placement",
    )
    c.add_port(
        name="outer_ring_near_junction",
        center=(outer_ring_radius - outer_ring_width / 2, 0),
        width=outer_ring_width,
        orientation=180,
        layer=metal,
        port_type="placement",
    )
    c.add_port(
        name="outer_ring_outside",
        center=(outer_ring_radius + outer_ring_width / 2, 0),
        width=outer_ring_width,
        orientation=0,
        layer=metal,
        port_type="electrical",
    )
    c.add_port(
        name="junction",
        center=junction_center,
        width=junction_width,
        orientation=junction_orientation,
        layer=_layer_tuple(LAYER.JJ_AREA),
        port_type="placement",
    )
    return c


@gf.cell(tags=["qubits", "transmons", "flip-chip"])
def flipmon_with_bbox(
    inner_circle_radius: float = 60.0,
    outer_ring_radius: float = 110.0,
    outer_ring_width: float = 60.0,
    top_circle_radius: float = 110.0,
    junction_spec: ComponentSpec = squid_junction_long,
    junction_displacement: JunctionDisplacement = None,
    layer_metal: LayerSpec = LAYER.M1_DRAW,
    layer_metal_top: LayerSpec = LAYER.M2_DRAW,
    layer_etch: LayerSpec = LAYER.M1_ETCH,
    layer_etch_top: LayerSpec = LAYER.M2_ETCH,
    m1_etch_extension_gap: float = 30.0,
    m2_etch_extension_gap: float = 40.0,
    junction_position_rotation: float = 0.0,
    bump_diameter: float = 15.0,
) -> gf.Component:
    """Create a flipmon transmon qubit with circular etched bounding boxes.

    Args:
        inner_circle_radius: Radius of the inner circular pad in um.
        outer_ring_radius: Central radius of the outer ring in um.
        outer_ring_width: Width of the outer ring in um.
        top_circle_radius: Radius of the top circular pad in um.
        junction_spec: Component specification for the Josephson junction.
        junction_displacement: Optional in-place rotation in degrees, (dx, dy)
            translation, or (magnification, angle_degrees, mirror_x, dx, dy)
            affine transform.
        layer_metal: Layer for the metal pads.
        layer_metal_top: Layer for the top metal pad.
        layer_etch: Layer for the M1 etched bounding box.
        layer_etch_top: Layer for the M2 etched bounding box.
        m1_etch_extension_gap: Radius extension of the M1 etch box in um.
        m2_etch_extension_gap: Radius extension of the M2 etch box in um.
        junction_position_rotation: Rotation in degrees of the junction about
            the ring center.
        bump_diameter: Diameter of the central indium bump in um.

    Returns:
        Component with the flipmon geometry, etched boxes, and ports.
    """
    c = gf.Component()
    flipmon_ref = c << flipmon(
        inner_circle_radius=inner_circle_radius,
        outer_ring_radius=outer_ring_radius,
        outer_ring_width=outer_ring_width,
        top_circle_radius=top_circle_radius,
        junction_spec=junction_spec,
        junction_displacement=junction_displacement,
        layer_metal=layer_metal,
        layer_metal_top=layer_metal_top,
        junction_position_rotation=junction_position_rotation,
        bump_diameter=bump_diameter,
    )
    m1_bbox_radius = outer_ring_radius + outer_ring_width / 2 + m1_etch_extension_gap
    m2_bbox_radius = top_circle_radius + m2_etch_extension_gap

    for etch_layer, draw_layer, bbox_radius in [
        (layer_etch, layer_metal, m1_bbox_radius),
        (layer_etch_top, layer_metal_top, m2_bbox_radius),
    ]:
        _subtract_draw_from_etch(
            component=c,
            etch_shape=gf.components.circle(
                radius=bbox_radius,
                layer=_layer_tuple(etch_layer),
            ),
            etch_layer=etch_layer,
            draw_layer=draw_layer,
        )

    c.add_ports(flipmon_ref.ports)
    return c


@gf.cell(tags=["qubits", "transmons"])
def xmon_transmon(
    arm_width: tuple[float, float, float, float] = (30.0, 20.0, 30.0, 20.0),
    arm_lengths: tuple[float, float, float, float] = (160.0, 120.0, 160.0, 120.0),
    gap_width: float = 10.0,
    junction_spec: ComponentSpec = squid_junction,
    junction_displacement: JunctionDisplacement = None,
    layer_metal: LayerSpec = LAYER.M1_DRAW,
    layer_etch: LayerSpec = LAYER.M1_ETCH,
) -> gf.Component:
    """Create an Xmon transmon qubit with cross-shaped capacitor geometry.

    Args:
        arm_width: Arm widths in the order top, right, bottom, left in um.
        arm_lengths: Arm lengths from the center in the order top, right,
            bottom, left in um.
        gap_width: Width of the etched gap around the arms in um.
        junction_spec: Component specification for the Josephson junction.
        junction_displacement: Optional in-place rotation in degrees, (dx, dy)
            translation, or (magnification, angle_degrees, mirror_x, dx, dy)
            affine transform.
        layer_metal: Layer for the metal pads.
        layer_etch: Layer for the etched regions.

    Returns:
        Component with the Xmon geometry and ports.
    """
    metal = _layer_tuple(layer_metal)
    etch = _layer_tuple(layer_etch)

    arm_width_top, arm_width_right, arm_width_bottom, arm_width_left = arm_width
    arm_length_top, arm_length_right, arm_length_bottom, arm_length_left = arm_lengths
    arm_configs = [
        ((arm_width_top, arm_length_top), (-arm_width_top / 2, 0)),
        (
            (arm_length_right, arm_width_right),
            (0, -arm_width_right / 2),
        ),
        (
            (arm_width_bottom, arm_length_bottom),
            (-arm_width_bottom / 2, -arm_length_bottom),
        ),
        ((arm_length_left, arm_width_left), (-arm_length_left, -arm_width_left / 2)),
    ]
    arms = gf.Component()
    for size, move_offset in arm_configs:
        arm = gf.components.rectangle(size=size, layer=metal)
        for polygon in arm.polygons(metal):
            translated = [
                (x + move_offset[0], y + move_offset[1]) for x, y in _open_ring(polygon)
            ]
            arms.add_polygon(translated, layer=metal)
    c = gf.merge(arms, layer=metal)

    etch_shape = gf.Component()
    for polygon in c.get_polygons(layer=metal, merge=True):
        etch_shape.add_polygon(_open_ring(polygon), layer=etch)
    etch_shape.offset(etch, gap_width)
    _subtract_draw_from_etch(
        component=c,
        etch_shape=etch_shape,
        etch_layer=layer_etch,
        draw_layer=layer_metal,
    )

    junction_cell = gf.get_component(junction_spec)
    scratch = gf.Component()
    junction_ref = scratch.add_ref(junction_cell)
    junction_ref.rotate(-45)
    junction_ref.center = (0, c.ymin + gap_width / 2)
    junction_orientation, junction_center, junction_width = _place_junction(
        c,
        junction_cell,
        junction_ref,
        junction_displacement,
    )

    for name, width, center, orientation in zip(
        ["top_arm", "right_arm", "bottom_arm", "left_arm"],
        arm_width,
        [
            (0, arm_length_top),
            (arm_length_right, 0),
            (0, -arm_length_bottom),
            (-arm_length_left, 0),
        ],
        [90, 0, 270, 180],
    ):
        c.add_port(
            name=name,
            center=center,
            width=width,
            orientation=orientation,
            layer=metal,
            port_type="electrical",
        )

    c.add_port(
        name="junction",
        center=junction_center,
        width=junction_width,
        orientation=junction_orientation,
        layer=_layer_tuple(LAYER.JJ_AREA),
        port_type="placement",
    )

    c.info["qubit_type"] = "xmon"
    return c
