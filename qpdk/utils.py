"""Helper functions for QPDK cells."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, TypedDict

import gdsfactory as gf
from gdsfactory import Component
from gdsfactory.typings import Layer, LayerSpec

from qpdk.logger import logger
from qpdk.tech import (
    CHIP_LAYERS,
    LAYER,
    NON_METADATA_LAYERS,
    _resolve_layer,
)

if TYPE_CHECKING:
    from gdsfactory.typings import Position


class PortConfig(TypedDict, total=False):
    """Keyword arguments for :meth:`gdsfactory.Component.add_port`."""

    name: str
    center: Position
    width: float
    orientation: float
    layer: LayerSpec
    port_type: str


type AffineTransform = tuple[float, float, bool, float, float]


def _parse_transform(transform: object) -> AffineTransform:
    """Return (magnification, angle, mirror_x, dx, dy) from a v10 transform."""
    match transform:
        case tuple() | list() if len(transform) == 2:
            return (1.0, 0.0, False, float(transform[0]), float(transform[1]))
        case tuple() | list() if len(transform) == 5:
            mag, angle, mirror, dx, dy = transform
            return (float(mag), float(angle), bool(mirror), float(dx), float(dy))
        case tuple() | list():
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
    match disp:
        case _ if hasattr(disp, "x") and hasattr(disp, "y"):
            x = disp.x
            y = disp.y
        case tuple() | list() if len(disp) == 2:
            x, y = disp
        case _:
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


def _add_transformed_polygons(
    result: Component,
    component: Component,
    transform: AffineTransform,
) -> None:
    """Add a component's own polygons to result, transformed."""
    for layer in component.layer_pairs():
        for polygon in component.polygons(layer):
            result.add_polygon(
                [_transform_point(point, transform) for point in polygon],
                layer=layer,
            )


def _instance_magnification(instance: gf.Instance, child: Component) -> float:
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
    result: Component,
    component: Component,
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
    result: Component,
    component: Component,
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


def transform_component(component: Component, transform: object) -> Component:
    """Return a transformed copy of a component, preserving ports and hierarchy.

    Accepts a transform with ``angle`` and ``disp`` such as an instance's
    ``dtrans``, or a ``(dx, dy)`` or
    ``(magnification, angle, mirror, dx, dy)`` tuple.

    Args:
        component: The component to transform.
        transform: The transform to apply.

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


def add_rect(
    c: Component,
    layer: LayerSpec,
    *,
    x0: float | None = None,
    x1: float | None = None,
    y0: float | None = None,
    y1: float | None = None,
    x_center: float | None = None,
    y_center: float | None = None,
    width: float | None = None,
    height: float | None = None,
) -> None:
    """Add a rectangle to component *c* using flexible coordinates.

    Coordinates can be specified using either (x0, x1) or (x_center, width),
    and similarly for y.

    Args:
        c: Component to add the rectangle to.
        layer: Layer specification for the rectangle.
        x0: Left x-coordinate.
        x1: Right x-coordinate.
        y0: Bottom y-coordinate.
        y1: Top y-coordinate.
        x_center: Center x-coordinate.
        y_center: Center y-coordinate.
        width: Width of the rectangle.
        height: Height of the rectangle.

    Raises:
        ValueError: If coordinate specification is incomplete or ambiguous.
    """
    if x0 is not None and x1 is not None:
        x_lo, x_hi = min(x0, x1), max(x0, x1)
    elif x_center is not None and width is not None:
        x_lo, x_hi = x_center - width / 2, x_center + width / 2
    else:
        raise ValueError("Provide (x0, x1) or (x_center, width)")

    if y0 is not None and y1 is not None:
        y_lo, y_hi = min(y0, y1), max(y0, y1)
    elif y_center is not None and height is not None:
        y_lo, y_hi = y_center - height / 2, y_center + height / 2
    else:
        raise ValueError("Provide (y0, y1) or (y_center, height)")

    c.add_polygon([(x_lo, y_lo), (x_hi, y_lo), (x_hi, y_hi), (x_lo, y_hi)], layer=layer)


_EXCLUDE_LAYERS_DEFAULT_M1 = [
    (LAYER.M1_ETCH, 80),
    (LAYER.M1_DRAW, 80),
    (LAYER.WG, 80),
]


def fill_magnetic_vortices(
    component: Component | None = None,
    rectangle_size: tuple[float, float] = (15.0, 15.0),
    gap: float | tuple[float, float] = 15.0,
    stagger: float | tuple[float, float] = 3.0,
    exclude_layers: Iterable[tuple[LayerSpec, float]] | None = None,
    fill_layer: LayerSpec = LAYER.M1_ETCH,
) -> Component:
    """Fill a component with small rectangles to trap magnetic vortices.

    This function fills the bounding box area of a given component with small etch
    rectangles in an array placed with specified gaps. The purpose is to trap
    local magnetic vortices in superconducting quantum circuits.

    This is a simple wrapper over :func:`~gdsfactory.Component.fill`.

    Args:
        component: The component to fill with vortex trapping rectangles.
            If None, a default straight waveguide (:func:`gf.components.straight`)
            with length 100 µm is used.
        rectangle_size: Size of the fill rectangles in µm (width, height).
        gap: Gap between rectangles in µm.
            A tuple (x_gap, y_gap) can be provided for different gaps in x and y directions.
        stagger: Amount of staggering in µm to apply to pattern.
            A tuple (x_stagger, y_stagger) can be provided for different staggering in x and y.
        exclude_layers: Layers to ignore. Tuples of layer and keepout in µm.
            Defaults to M1_ETCH, M1_DRAW, and WG layers with 80 µm keepout.
        fill_layer: Layer for the fill rectangles.

    Returns:
        A new component with the original component plus fill rectangles.

    Example:
        >>> from qpdk.cells.resonator import resonator_quarter_wave
        >>> from qpdk.utils import fill_magnetic_vortices
        >>> resonator = resonator_quarter_wave()
        >>> filled_resonator = fill_magnetic_vortices(resonator)
        >>> # Or use with default component
        >>> filled_default = fill_magnetic_vortices()
    """
    if component is None:
        component = gf.components.straight(length=100.0)

    c = gf.Component()
    if component.reference is None:
        _add_polygons(c, _layer_polygons(component))
    else:
        c.add_ref(component)

    if isinstance(gap, tuple):
        gap_x, gap_y = gap
    else:
        gap_x = gap_y = float(gap)
    if isinstance(stagger, tuple):
        stagger_x, stagger_y = stagger
    else:
        stagger_x = stagger_y = float(stagger)

    exclude: Iterable[tuple[LayerSpec, float]] = (
        exclude_layers or _EXCLUDE_LAYERS_DEFAULT_M1
    )
    resolved_exclude_layers = [
        (_resolve_layer(layer_spec), keepout) for layer_spec, keepout in exclude
    ]

    fill_cell = gf.components.rectangle(
        size=rectangle_size,
        layer=_resolve_layer(fill_layer),
    )

    ((x0, y0), (x1, y1)) = c.bbox
    used_layers = set(c.get_polygons(by="tuple"))
    region_layer = (1001, 0)
    while region_layer in used_layers:
        region_layer = (region_layer[0] + 1, 0)
    c.add_polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], layer=region_layer)

    c.fill(
        fill_cell=fill_cell,
        fill_layers=[(region_layer, 0)],
        exclude_layers=resolved_exclude_layers,
        row_step=(rectangle_size[0] + float(gap_x), float(stagger_y)),
        col_step=(-float(stagger_x), rectangle_size[1] + float(gap_y)),
    )
    c.remove_layers([region_layer])
    return c


def _layer_polygons(
    component: Component,
) -> dict[tuple[int, int], list[Sequence[tuple[float, float]]]]:
    """Return a flat snapshot of a component's polygons grouped by layer."""
    return {
        layer: list(polygons)
        for layer, polygons in component.get_polygons(by="tuple").items()
        if polygons
    }


def _add_polygons(
    target: Component,
    polygons_by_layer: Mapping[
        tuple[int, int], Sequence[Sequence[tuple[float, float]]]
    ],
) -> None:
    """Add flat polygons grouped by layer to a component."""
    for layer, polygons in polygons_by_layer.items():
        for polygon in polygons:
            target.add_polygon(polygon, layer=layer)


def _component_from_polygons(
    polygons_by_layer: Mapping[
        tuple[int, int], Sequence[Sequence[tuple[float, float]]]
    ],
) -> Component:
    """Build a flat component containing the given polygons by layer."""
    result = gf.Component()
    _add_polygons(result, polygons_by_layer)
    return result


def merge_layers_with_etch(
    component: Component,
    draw_layer: LayerSpec,
    wg_layer: LayerSpec,
    etch_layer: LayerSpec | None,
) -> Component:
    """Merge waveguide marker layer with draw layer and create an etch negative.

    This function:

    1. Merges the waveguide (WG) marker layer shapes with the draw layer
       via boolean OR, producing a unified additive component.
    2. If `etch_layer` is provided, subtracts the merged additive shapes
       from the etch layer to produce a clean etch negative.
    3. Returns a fresh component containing the merged layers.

    This is used in capacitor components to combine the CPW cross-section
    waveguide markers with the capacitor metal draw layer and generate
    the corresponding etch layer.

    Args:
        component: The component containing both draw and WG layer shapes.
        draw_layer: The additive metal layer (e.g., M1_DRAW).
        wg_layer: The waveguide marker layer to merge into the draw layer.
        etch_layer: Optional etch layer for the negative mask.

    Returns:
        A new component with merged draw and (optionally) etch layers.
    """
    c_additive = gf.boolean(
        component,
        component,
        operation="or",
        layer=draw_layer,
        layer1=draw_layer,
        layer2=wg_layer,
    )
    result = _component_from_polygons(_layer_polygons(c_additive))

    if etch_layer is not None:
        c_negative = gf.boolean(
            component,
            c_additive,
            operation="not",
            layer=etch_layer,
            layer1=etch_layer,
            layer2=draw_layer,
        )
        _add_polygons(result, _layer_polygons(c_negative))

    return result


def subtract_draw_from_etch(
    component: Component,
    etch_shape: Component,
    etch_layer: LayerSpec,
    draw_layer: LayerSpec,
) -> None:
    """Subtract draw layer from an etch shape and absorb the result into a component.

    This is commonly used to create etch regions around qubit components where
    metal is preserved wherever the draw layer defines features, and the remaining
    area is etched away.

    Args:
        component: The target component to absorb the result into.
            Its draw layer shapes are subtracted from the etch shape.
        etch_shape: The component defining the full etch area (e.g., a bounding box).
        etch_layer: The etch layer for the result.
        draw_layer: The draw layer to subtract from the etch shape.
    """
    result = gf.boolean(
        etch_shape,
        component,
        operation="not",
        layer=etch_layer,
        layer1=etch_layer,
        layer2=draw_layer,
    )
    _add_polygons(component, _layer_polygons(result))


#: ``(draw, etch)`` layer pairs of every metal level: the front and back face
#: of each chip in :data:`~qpdk.tech.CHIP_LAYERS` (M1, MB, M2 and MB2).
METAL_LAYER_PAIRS: tuple[tuple[Layer, Layer], ...] = tuple(
    pair
    for layers in CHIP_LAYERS.values()
    for pair in (
        (layers.front_draw, layers.front_etch),
        (layers.back_draw, layers.back_etch),
    )
)


def apply_additive_metals(component: Component) -> Component:
    """Apply additive metal layers and remove them.

    Removes additive metal layers from etch layers, leading to a negative mask.
    This is applied to every metal level in :data:`METAL_LAYER_PAIRS`.

    TODO: Implement without flattening via gdsfactory boolean operations.

    Args:
        component: The component to apply additive metals to.

    Returns:
        Component with additive metals applied.
    """
    for additive, etch in METAL_LAYER_PAIRS:
        component_etch_only = gf.boolean(
            component,
            component,
            operation="not",
            layer=etch,
            layer1=etch,
            layer2=additive,
        )
        replacements = _layer_polygons(component_etch_only)
        component.flatten()
        component.remove_layers([etch, additive])
        _add_polygons(component, replacements)
    return component


def invert_mask_polarity(component: Component) -> Component:
    """Invert mask polarity of a component.

    Converts DRAW layers to ETCH layers by subtracting the DRAW layer from the
    component's bounding box, and similarly converts ETCH layers to DRAW layers.
    This is applied to every metal level in :data:`METAL_LAYER_PAIRS` (M1,
    MB, M2 and MB2). All other layers are copied intact.

    Args:
        component: The component to invert.

    Returns:
        A new component with inverted mask polarity.
    """
    polygons = _layer_polygons(component)
    ((x0, y0), (x1, y1)) = component.bbox
    bbox_points = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    affected_layers = {layer for pair in METAL_LAYER_PAIRS for layer in pair}
    result: dict[tuple[int, int], list[Sequence[tuple[float, float]]]] = {}

    for additive, etch in METAL_LAYER_PAIRS:
        additive_polygons = polygons.get(additive, [])
        etch_polygons = polygons.get(etch, [])
        if not additive_polygons and not etch_polygons:
            logger.debug(
                "Skipping empty layers: {}, {} in component {}",
                additive,
                etch,
                component.name,
            )
            continue

        bbox_for_draw = _component_from_polygons({etch: [bbox_points]})
        etch_source = _component_from_polygons({etch: etch_polygons})
        new_draw = gf.boolean(
            bbox_for_draw,
            etch_source,
            operation="not",
            layer=additive,
            layer1=etch,
            layer2=etch,
        )
        bbox_for_etch = _component_from_polygons({additive: [bbox_points]})
        additive_source = _component_from_polygons({additive: additive_polygons})
        new_etch = gf.boolean(
            bbox_for_etch,
            additive_source,
            operation="not",
            layer=etch,
            layer1=additive,
            layer2=additive,
        )

        for layer, output in ((additive, new_draw), (etch, new_etch)):
            replacements = output.get_polygons(by="tuple").get(layer, [])
            if replacements:
                result[layer] = list(replacements)

    for layer, layer_polygons in polygons.items():
        if layer not in affected_layers and layer_polygons:
            result[layer] = list(layer_polygons)

    return _component_from_polygons(result)


def add_margin_to_layer(
    component: Component, layer_margins: Sequence[tuple[Layer, float]]
) -> Component:
    """Increase the component bounding box by adding a margin to given draw layers.

    For each specified layer in the component, it is extended outwards
    by the specified margin. This effectively increases the bounding box of the
    component which can be useful to define the simulation area in HFSS.

    Args:
        component: The component to modify.
        layer_margins: Sequence of tuples containing the layer to modify and the margin to add in µm.

    Returns:
        A new component with extended layers.
    """
    polygons = _layer_polygons(component)
    ((x0, y0), (x1, y1)) = component.bbox
    dbu = component.kcl.dbu
    result = _component_from_polygons(polygons)
    margins = {_resolve_layer(layer): margin for layer, margin in layer_margins}

    for layer, margin in margins.items():
        if layer not in polygons:
            continue
        margin_dbu = int(margin / dbu)
        if margin_dbu <= 0:
            continue
        margin_um = margin_dbu * dbu
        left = x0 - margin_um
        right = x1 + margin_um
        bottom = y0 - margin_um
        top = y1 + margin_um
        result.add_polygon(
            [(left, bottom), (x0, bottom), (x0, top), (left, top)],
            layer=layer,
        )
        result.add_polygon(
            [(x1, bottom), (right, bottom), (right, top), (x1, top)],
            layer=layer,
        )
        result.add_polygon(
            [(x0, bottom), (x1, bottom), (x1, y0), (x0, y0)],
            layer=layer,
        )
        result.add_polygon(
            [(x0, y1), (x1, y1), (x1, top), (x0, top)],
            layer=layer,
        )

    return result


def remove_metadata_layers(component: Component) -> Component:
    """Remove metadata layers from a component.

    Retains only physical and base layers:
    M1_DRAW, M1_ETCH, M2_DRAW, M2_ETCH, AB_DRAW, AB_VIA,
    JJ_AREA, JJ_PATCH, VG_TOP, VG_SAC, IND, TSV, DICE, ALN_TOP, ALN_BOT.

    All other layers are stripped out.

    Args:
        component: The component to clean.

    Returns:
        A new component with metadata layers removed.
    """
    allowed_layers: set[tuple[int, int]] = set(NON_METADATA_LAYERS)
    polygons = {
        layer: layer_polygons
        for layer, layer_polygons in _layer_polygons(component).items()
        if layer in allowed_layers
    }
    return _component_from_polygons(polygons)
