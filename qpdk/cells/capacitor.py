"""Capacitive coupler components."""

from __future__ import annotations

from itertools import chain
from math import ceil, floor

import gdsfactory as gf
from gdsfactory.typings import CrossSectionSpec, LayerSpec

from qpdk.cells._coupling import (
    _layer_polygons,
    _polygon_bounds,
    _rectangle,
    mark_coupling_regions,
)
from qpdk.cells.waveguides import (
    _add_etch_gap,
    _etch_bands,
    bend_circular,
    straight,
)
from qpdk.tech import LAYER, _resolve_cross_section, _resolve_layer
from qpdk.utils import merge_layers_with_etch


def _shift_points(
    points: list[tuple[float, float]], dx: float, dy: float
) -> list[tuple[float, float]]:
    """Translate polygon points by (dx, dy) in um."""
    return [(x + dx, y + dy) for x, y in points]


def _interdigital_capacitor(
    fingers: int,
    finger_length: float,
    finger_gap: float,
    thickness: float,
    layer_metal: LayerSpec,
    etch_layer: LayerSpec | None,
    etch_bbox_margin: float,
    cross_section: CrossSectionSpec,
    half: bool,
) -> gf.Component:
    """Shared geometry of the interdigital capacitor variants.

    Args:
        fingers: Total number of fingers of the capacitor (must be >= 1).
        finger_length: Length of each finger in μm.
        finger_gap: Gap between adjacent fingers in μm.
        thickness: Thickness of fingers and the base section in μm.
        layer_metal: Layer for the metal fingers.
        etch_layer: Optional layer for etching around the capacitor.
        etch_bbox_margin: Margin around the capacitor for the etch layer in μm.
        cross_section: Cross-section for the short straight from the etch box capacitor.
        half: If True, creates a single-sided capacitor (half of the interdigital capacitor).

    Returns:
        Component: A gdsfactory component with the interdigital capacitor
            geometry and one port ('o1'), plus a second one ('o2') on the
            opposing side unless *half* is True.

    Raises:
        ValueError: If fingers is less than 1.
    """
    if fingers < 1:
        raise ValueError("Must have at least 1 finger")

    width = (
        2 * thickness + finger_length + finger_gap
        if not half
        else thickness + finger_length
    )
    height = fingers * thickness + (fingers - 1) * finger_gap
    dx = -width / 2
    dy = -height / 2
    metal_layer = _resolve_layer(layer_metal)
    etch_layer_tuple = _resolve_layer(etch_layer) if etch_layer is not None else None
    component = gf.Component()

    points_1 = [
        (0.0, 0.0),
        (0, height),
        (thickness + finger_length, height),
        (thickness + finger_length, height - thickness),
        (thickness, height - thickness),
        *chain.from_iterable(
            (
                (thickness, height - (2 * i) * (thickness + finger_gap)),
                (
                    thickness + finger_length,
                    height - (2 * i) * (thickness + finger_gap),
                ),
                (
                    thickness + finger_length,
                    height - (2 * i) * (thickness + finger_gap) - thickness,
                ),
                (thickness, height - (2 * i) * (thickness + finger_gap) - thickness),
            )
            for i in range(ceil(fingers / 2))
        ),
        (thickness, 0),
        (0.0, 0.0),
    ]
    component.add_polygon(_shift_points(points_1, dx, dy), layer=metal_layer)

    if not half:
        points_2 = [
            (width, 0),
            (width, height),
            (width - thickness, height),
            *chain.from_iterable(
                (
                    (
                        width - thickness,
                        height - (1 + 2 * i) * thickness - (1 + 2 * i) * finger_gap,
                    ),
                    (
                        width - (thickness + finger_length),
                        height - (1 + 2 * i) * thickness - (1 + 2 * i) * finger_gap,
                    ),
                    (
                        width - (thickness + finger_length),
                        height - (2 + 2 * i) * thickness - (1 + 2 * i) * finger_gap,
                    ),
                    (
                        width - thickness,
                        height - (2 + 2 * i) * thickness - (1 + 2 * i) * finger_gap,
                    ),
                )
                for i in range(floor(fingers / 2))
            ),
            (width - thickness, 0),
            (width, 0),
        ]
        component.add_polygon(_shift_points(points_2, dx, dy), layer=metal_layer)

    if etch_layer_tuple is not None:
        etch_bbox = [
            (-etch_bbox_margin, -etch_bbox_margin),
            (width + etch_bbox_margin, -etch_bbox_margin),
            (width + etch_bbox_margin, height + etch_bbox_margin),
            (-etch_bbox_margin, height + etch_bbox_margin),
        ]
        component.add_polygon(_shift_points(etch_bbox, dx, dy), layer=etch_layer_tuple)

    straight_cross_section = _resolve_cross_section(cross_section)
    if straight_cross_section.layer is None:
        msg = f"Cross-section '{straight_cross_section.name}' has no core layer."
        raise ValueError(msg)
    core_layer = straight_cross_section.layer
    straight_out_of_etch = straight(
        length=etch_bbox_margin, cross_section=straight_cross_section
    )
    straight_left = component.add_ref(straight_out_of_etch).move((
        -(width / 2 + etch_bbox_margin),
        0.0,
    ))
    straight_right = None
    if not half:
        straight_right = component.add_ref(straight_out_of_etch).move((width / 2, 0.0))

    port_specs: list[tuple[str, tuple[float, float], float, float]] = []
    left_port = straight_left.ports["o1"]
    port_specs.append((
        "o1",
        tuple(left_port.center),
        left_port.width,
        left_port.orientation,
    ))
    if not half and straight_right is not None:
        right_port = straight_right.ports["o2"]
        port_specs.append((
            "o2",
            tuple(right_port.center),
            right_port.width,
            right_port.orientation,
        ))

    component.flatten()
    result = merge_layers_with_etch(
        component=component,
        draw_layer=metal_layer,
        wg_layer=core_layer,
        etch_layer=etch_layer_tuple,
    )
    for name, center, port_width, orientation in port_specs:
        result.add_port(
            name=name,
            width=port_width,
            center=center,
            orientation=orientation,
            layer=core_layer,
            port_type="electrical",
        )
    return result


@gf.cell(symbol="symbols/interdigital_capacitor.svg", tags=["capacitors"])
def interdigital_capacitor(
    fingers: int = 4,
    finger_length: float = 20.0,
    finger_gap: float = 2.0,
    thickness: float = 5.0,
    layer_metal: LayerSpec = LAYER.M1_DRAW,
    etch_layer: LayerSpec | None = "M1_ETCH",
    etch_bbox_margin: float = 2.0,
    cross_section: CrossSectionSpec = "cpw",
) -> gf.Component:
    """Generate an interdigital capacitor component with ports on both ends.

    An interdigital capacitor consists of interleaved metal fingers that create
    a distributed capacitance. This component creates a planar capacitor with
    two sets of interleaved fingers extending from opposite ends.
    See for example :cite:`leizhuAccurateCircuitModel2000`.

    Note:
        ``finger_length=0`` effectively provides a parallel plate capacitor.
        The capacitance scales approximately linearly with the number of fingers
        and finger length.

    The matching SAX model is
    :func:`~qpdk.models.capacitor.interdigital_capacitor`. The single-sided
    variant is its own factory, :func:`interdigital_capacitor_half`, with a
    different port contract.

    Args:
        fingers: Total number of fingers of the capacitor (must be >= 1).
        finger_length: Length of each finger in μm.
        finger_gap: Gap between adjacent fingers in μm.
        thickness: Thickness of fingers and the base section in μm.
        layer_metal: Layer for the metal fingers.
        etch_layer: Optional layer for etching around the capacitor.
        etch_bbox_margin: Margin around the capacitor for the etch layer in μm.
        cross_section: Cross-section for the short straight from the etch box capacitor.

    Returns:
        Component: A gdsfactory component with the interdigital capacitor geometry
            and two ports ('o1' and 'o2') on opposing sides.
    """
    return _interdigital_capacitor(
        fingers=fingers,
        finger_length=finger_length,
        finger_gap=finger_gap,
        thickness=thickness,
        layer_metal=layer_metal,
        etch_layer=etch_layer,
        etch_bbox_margin=etch_bbox_margin,
        cross_section=cross_section,
        half=False,
    )


@gf.cell(tags=["capacitors"])
def interdigital_capacitor_half(
    fingers: int = 4,
    finger_length: float = 20.0,
    finger_gap: float = 2.0,
    thickness: float = 5.0,
    layer_metal: LayerSpec = LAYER.M1_DRAW,
    etch_layer: LayerSpec | None = "M1_ETCH",
    etch_bbox_margin: float = 2.0,
    cross_section: CrossSectionSpec = "cpw",
) -> gf.Component:
    """Generate a single-sided interdigital capacitor with a single port.

    This is one comb of the interdigital capacitor, for layouts whose second
    plate is a separate object. It exposes only port 'o1', so the two-port
    :func:`~qpdk.models.capacitor.interdigital_capacitor` model does not
    describe it and no SAX model is registered for this factory.

    Args:
        fingers: Total number of fingers of the capacitor (must be >= 1).
        finger_length: Length of each finger in μm.
        finger_gap: Gap between adjacent fingers in μm.
        thickness: Thickness of fingers and the base section in μm.
        layer_metal: Layer for the metal fingers.
        etch_layer: Optional layer for etching around the capacitor.
        etch_bbox_margin: Margin around the capacitor for the etch layer in μm.
        cross_section: Cross-section for the short straight from the etch box capacitor.

    Returns:
        Component: A gdsfactory component with the single-sided interdigital
            capacitor geometry and a single port ('o1').
    """
    return _interdigital_capacitor(
        fingers=fingers,
        finger_length=finger_length,
        finger_gap=finger_gap,
        thickness=thickness,
        layer_metal=layer_metal,
        etch_layer=etch_layer,
        etch_bbox_margin=etch_bbox_margin,
        cross_section=cross_section,
        half=True,
    )


@gf.cell(symbol="symbols/plate_capacitor.svg", tags=["capacitors", "couplers"])
def plate_capacitor(
    length: float = 80.0,
    width: float = 10.0,
    gap: float = 7.0,
    offset: float = 0.0,
) -> gf.Component:
    """Two facing plate capacitor pads with the dataset's coplanar ground frame.

    Reuses two :func:`plate_capacitor_single` cells. The first pad is centered
    at the origin and the second is shifted vertically by ``offset``. Ports
    ``o1`` and ``o2`` lie at the outer ends of the pads' short CPW necks.
    A grounded frame, 45 um wide and 10 um from the electrode bounding box,
    matches :func:`qpdk.models.plate_capacitor` on silicon. The frame is
    part of the modeled environment and surrounds both port reference planes.

    The model includes the coupling and both capacitances to ground. Its
    validated dimensions are length 40 to 120 um, width 5 to 20 um, gap 4 to
    10 um and offset -12 to 12 um. The lookup returns NaN outside that range.

    Args:
        length: Vertical pad length in um.
        width: Horizontal pad width in um.
        gap: Horizontal separation between facing pad edges in um.
        offset: Vertical displacement of the second pad in um.

    Returns:
        Component with two signal ports and an implicit common ground.

    Raises:
        ValueError: If length, width or gap is not positive.
    """
    if width <= 0:
        raise ValueError(f"width must be positive, got {width}")
    if length <= 0:
        raise ValueError(f"length must be positive, got {length}")
    if gap <= 0:
        raise ValueError(f"gap must be positive, got {gap}")

    component = gf.Component()
    pad = plate_capacitor_single(length=length, width=width)
    first = component.add_ref(pad)
    second = component.add_ref(pad)
    second.rotate(180)
    second.move((width + gap, offset))
    component.add_port(name="o1", port=first.ports["o1"])
    component.add_port(name="o2", port=second.ports["o1"])

    metal = _resolve_layer(LAYER.M1_DRAW)
    etch = _resolve_layer(LAYER.M1_ETCH)
    electrodes_polygons = _layer_polygons(component, metal, merge=True)
    electrodes = gf.Component()
    for polygon in electrodes_polygons:
        electrodes.add_polygon(polygon, layer=metal)

    xmin, ymin, xmax, ymax = _polygon_bounds(electrodes_polygons)
    inner_bounds = (xmin - 10.0, ymin - 10.0, xmax + 10.0, ymax + 10.0)
    outer_bounds = (
        inner_bounds[0] - 45.0,
        inner_bounds[1] - 45.0,
        inner_bounds[2] + 45.0,
        inner_bounds[3] + 45.0,
    )
    inner = _rectangle(inner_bounds, metal)
    outer = _rectangle(outer_bounds, metal)
    frame = gf.boolean(
        outer, inner, operation="not", layer=metal, layer1=metal, layer2=metal
    )
    for polygon in _layer_polygons(frame, metal):
        component.add_polygon(polygon, layer=metal)

    etch_region = gf.boolean(
        inner, electrodes, operation="not", layer=etch, layer1=metal, layer2=metal
    )
    for polygon in _layer_polygons(etch_region, etch):
        component.add_polygon(polygon, layer=etch)

    mark_coupling_regions(component, first, second, gap=gap)
    return component


@gf.cell(symbol="symbols/plate_capacitor_single.svg", tags=["capacitors", "couplers"])
def plate_capacitor_single(
    length: float = 26.0,
    width: float = 5.0,
    layer_metal: LayerSpec = LAYER.M1_DRAW,
    etch_layer: LayerSpec | None = "M1_ETCH",
    etch_bbox_margin: float = 2.0,
    cross_section: CrossSectionSpec = "cpw",
) -> gf.Component:
    """Creates a single plate capacitor for coupling.

    This is essentially half of a :func:`~plate_capacitor`.

    Args:
        length: Length (vertical extent) of the capacitor pad in μm.
        width: Width (horizontal extent) of the capacitor pad in μm.
        layer_metal: Layer for the metal pad.
        etch_layer: Optional layer for etching around the capacitor.
        etch_bbox_margin: Margin around the capacitor for the etch layer in μm.
        cross_section: Cross-section for the short straight from the etch box capacitor.

    Returns:
        A gdsfactory component with the plate capacitor geometry.

    Raises:
        ValueError: If width or length is not positive.
    """
    if width <= 0:
        raise ValueError(f"width must be positive, got {width}")
    if length <= 0:
        raise ValueError(f"length must be positive, got {length}")

    xs = _resolve_cross_section(cross_section)
    if xs.layer is None:
        msg = f"Cross-section '{xs.name}' has no core layer."
        raise ValueError(msg)
    core_layer = xs.layer
    metal = _resolve_layer(layer_metal)
    component = gf.Component()

    component.add_polygon(
        [
            (-width / 2, -length / 2),
            (-width / 2, length / 2),
            (width / 2, length / 2),
            (width / 2, -length / 2),
        ],
        layer=metal,
    )
    if etch_layer is not None:
        etch = _resolve_layer(etch_layer)
        x0 = -(width / 2 + etch_bbox_margin)
        x1 = width / 2 + etch_bbox_margin
        y0 = -(length / 2 + etch_bbox_margin)
        y1 = length / 2 + etch_bbox_margin
        component.add_polygon(
            [(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
            layer=etch,
        )

    straight_ref = component.add_ref(
        straight(length=etch_bbox_margin, cross_section=xs)
    )
    straight_ref.move((-(width / 2 + etch_bbox_margin), 0.0))
    port = straight_ref.ports["o1"]
    port_center = port.center
    port_width = port.width
    port_orientation = port.orientation

    component.flatten()
    result = merge_layers_with_etch(
        component=component,
        draw_layer=metal,
        wg_layer=core_layer,
        etch_layer=etch_layer,
    )
    result.add_port(
        name="o1",
        width=port_width,
        center=port_center,
        orientation=port_orientation,
        layer=LAYER.M1_DRAW,
        port_type="electrical",
    )
    return result


@gf.cell(symbol="symbols/half_circle_coupler.svg", tags=["capacitors", "couplers"])
def half_circle_coupler(
    radius: float = 50.0,
    angle: float = 180.0,
    extension_length: float = 10.0,
    cross_section: CrossSectionSpec = "cpw",
    extra_straight_length: float = 20.0,
    open_end: bool = True,
) -> gf.Component:
    """Creates a half-circle coupler for readout.

    This coupler consists of a circular bend (typically 180 degrees) that wraps
    around a resonator arm for capacitive coupling.

    Args:
        radius: Inner radius of the half-circle in μm.
        angle: Angle of the circular arc in degrees.
        extension_length: Length of the straight sections extending from the
            ends of the half-circle in μm.
        cross_section: Cross-section specification for the coupler.
        extra_straight_length: Length of the straight section extending from the
            bottom of the half-circle in μm.
        open_end: If True, adds an etched gap at the ends of the extensions.

    Returns:
        Component: A gdsfactory component with the half-circle coupler geometry.

    Raises:
        ValueError: If the cross-section has no core layer or no etch section.
    """
    xs = _resolve_cross_section(cross_section)
    if xs.layer is None:
        msg = f"Cross-section '{xs.name}' has no core layer."
        raise ValueError(msg)
    core_layer = xs.layer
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

    draw_layer = _resolve_layer(core_layer)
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
