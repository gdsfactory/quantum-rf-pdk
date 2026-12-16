"""Capacitor cells for gdsfactory 10."""

from __future__ import annotations

from itertools import chain
from math import ceil, floor

import gdsfactory as gf
from gdsfactory.typings import CrossSectionSpec, LayerSpec

from qpdk._v10 import LAYER, straight
from qpdk._v10.devices import (
    _merge_layers_with_etch,
    _resolve_cross_section,
    _resolve_layer,
    plate_capacitor_single,
)


def _shift_points(
    points: list[tuple[float, float]], dx: float, dy: float
) -> list[tuple[float, float]]:
    """Translate polygon points by (dx, dy) in um."""
    return [(x + dx, y + dy) for x, y in points]


def _layer_polygons(
    component: gf.Component, layer: LayerSpec, *, merge: bool = False
) -> list:
    """Return a component's polygons on one layer, including references."""
    return component.get_polygons(merge=merge, by="tuple").get(
        _resolve_layer(layer), []
    )


def _polygon_bounds(polygons: list) -> tuple[float, float, float, float]:
    """Return xmin, ymin, xmax and ymax over polygons."""
    xs = [float(x) for polygon in polygons for x, _ in polygon]
    ys = [float(y) for polygon in polygons for _, y in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def _rectangle(
    bounds: tuple[float, float, float, float], layer: tuple[int, int]
) -> gf.Component:
    """Create a flat component holding one rectangle."""
    x0, y0, x1, y1 = bounds
    component = gf.Component()
    component.add_polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], layer=layer)
    return component


def _copy_layer(source: gf.Component, layer: tuple[int, int]) -> gf.Component:
    """Copy one layer of a component into a new flat component."""
    result = gf.Component()
    for polygon in _layer_polygons(source, layer):
        result.add_polygon(polygon, layer=layer)
    return result


def _mark_coupling_regions(
    component: gf.Component,
    ref_a: gf.Instance,
    ref_b: gf.Instance,
    *,
    gap: float,
    layer: LayerSpec = LAYER.M1_DRAW,
) -> None:
    """Draw a COUPLING marker in the corridor between two references."""
    layer_tuple = _resolve_layer(layer)
    coupling_layer = _resolve_layer(LAYER.COUPLING)
    reach = round(gap / component.kcl.dbu)
    if reach <= 0:
        raise ValueError(f"gap must be positive, got {gap}")

    region_a = _copy_layer(ref_a.to_component(), layer_tuple)
    region_b = _copy_layer(ref_b.to_component(), layer_tuple)
    pair = gf.boolean(
        region_a,
        region_b,
        operation="or",
        layer=layer_tuple,
        layer1=layer_tuple,
        layer2=layer_tuple,
    )
    pair_polygons = _layer_polygons(pair, layer_tuple)
    if not pair_polygons:
        return

    grown_a = region_a.copy()
    grown_a.offset(layer=layer_tuple, distance=reach * component.kcl.dbu)
    grown_b = region_b.copy()
    grown_b.offset(layer=layer_tuple, distance=reach * component.kcl.dbu)
    overlap = gf.boolean(
        grown_a,
        grown_b,
        operation="and",
        layer=layer_tuple,
        layer1=layer_tuple,
        layer2=layer_tuple,
    )
    corridor = gf.boolean(
        overlap,
        pair,
        operation="not",
        layer=layer_tuple,
        layer1=layer_tuple,
        layer2=layer_tuple,
    )
    if not _layer_polygons(corridor, layer_tuple):
        return

    xmin, ymin, xmax, ymax = _polygon_bounds(pair_polygons)
    clip = _rectangle((xmin, ymin, xmax, ymax), layer_tuple)
    clipped = gf.boolean(
        corridor,
        clip,
        operation="and",
        layer=coupling_layer,
        layer1=layer_tuple,
        layer2=layer_tuple,
    )
    for polygon in _layer_polygons(clipped, coupling_layer):
        component.add_polygon(polygon, layer=coupling_layer)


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
    """Build the shared geometry of the interdigital capacitor variants."""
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
    result = _merge_layers_with_etch(
        component=component,
        draw_layer=metal_layer,
        wg_layer=straight_cross_section.layer,
        etch_layer=etch_layer_tuple,
    )
    for name, center, port_width, orientation in port_specs:
        result.add_port(
            name=name,
            width=port_width,
            center=center,
            orientation=orientation,
            layer=straight_cross_section.layer,
            port_type="electrical",
        )
    return result


@gf.cell(tags=["capacitors"])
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
    """Generate an interdigital capacitor with ports on both ends.

    An interdigital capacitor consists of interleaved metal fingers that create
    a distributed capacitance. The geometry is centered at the origin with
    electrical ports ``o1`` and ``o2`` on opposing sides.

    Args:
        fingers: Total number of fingers of the capacitor (must be >= 1).
        finger_length: Length of each finger in um.
        finger_gap: Gap between adjacent fingers in um.
        thickness: Thickness of fingers and the base section in um.
        layer_metal: Layer for the metal fingers.
        etch_layer: Optional layer for etching around the capacitor.
        etch_bbox_margin: Margin around the capacitor for the etch layer in um.
        cross_section: Cross-section for the short straights from the etch box.

    Returns:
        A component with the interdigital capacitor geometry and ports ``o1``
        and ``o2``.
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
    """Generate a single-sided interdigital capacitor with one port.

    This is one comb of the interdigital capacitor, for layouts whose second
    plate is a separate object. It exposes only port ``o1``.

    Args:
        fingers: Total number of fingers of the capacitor (must be >= 1).
        finger_length: Length of each finger in um.
        finger_gap: Gap between adjacent fingers in um.
        thickness: Thickness of fingers and the base section in um.
        layer_metal: Layer for the metal fingers.
        etch_layer: Optional layer for etching around the capacitor.
        etch_bbox_margin: Margin around the capacitor for the etch layer in um.
        cross_section: Cross-section for the short straight from the etch box.

    Returns:
        A component with the single-sided geometry and port ``o1``.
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


@gf.cell(tags=["capacitors", "couplers"])
def plate_capacitor(
    length: float = 80.0,
    width: float = 10.0,
    gap: float = 7.0,
    offset: float = 0.0,
) -> gf.Component:
    """Create two facing plate capacitor pads with a grounded frame.

    Reuses two :func:`plate_capacitor_single` cells. The first pad is centered
    at the origin and the second is shifted by ``width + gap`` horizontally and
    ``offset`` vertically. Ports ``o1`` and ``o2`` lie at the outer ends of the
    pads' short CPW necks. A grounded frame, 45 um wide and 10 um from the
    electrode bounding box, surrounds both port reference planes, and the gap
    between the pads is marked on the coupling layer.

    Args:
        length: Vertical pad length in um.
        width: Horizontal pad width in um.
        gap: Horizontal separation between facing pad edges in um.
        offset: Vertical displacement of the second pad in um.

    Returns:
        Component with two electrical signal ports and an implicit common
        ground.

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

    _mark_coupling_regions(component, first, second, gap=gap)
    return component
