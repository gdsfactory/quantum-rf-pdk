"""QPDK v10 device cells: terminations and a plate capacitor."""

import gdsfactory as gf
from gdsfactory.typings import CrossSectionSpec, LayerSpec

from qpdk._v10 import (
    LAYER,
    _etch_band,
    coplanar_waveguide,
    cpw,
    straight,
    straight_open,
)


def _resolve_cross_section(cross_section: CrossSectionSpec) -> gf.CrossSection:
    """Resolve a cross-section spec, mapping QPDK names to the v10 CPW."""
    if isinstance(cross_section, str) and cross_section in {
        "cpw",
        "coplanar_waveguide",
    }:
        return coplanar_waveguide()
    return gf.get_cross_section(cross_section)


def _resolve_layer(layer: LayerSpec) -> tuple[int, int]:
    """Resolve a QPDK layer spec to a GDS layer and datatype pair."""
    return LAYER.get_layer_tuple(layer)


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


@gf.cell(tags=["waveguides", "resonators", "terminations"])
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


@gf.cell(tags=["capacitors", "couplers"])
def plate_capacitor_single(
    length: float = 26.0,
    width: float = 5.0,
    layer_metal: LayerSpec = LAYER.M1_DRAW,
    etch_layer: LayerSpec | None = "M1_ETCH",
    etch_bbox_margin: float = 2.0,
    cross_section: CrossSectionSpec = "cpw",
) -> gf.Component:
    """Create a single plate capacitor for coupling.

    This is essentially half of a :func:`~plate_capacitor`.

    Args:
        length: Length (vertical extent) of the capacitor pad in um.
        width: Width (horizontal extent) of the capacitor pad in um.
        layer_metal: Layer for the metal pad.
        etch_layer: Optional layer for etching around the capacitor.
        etch_bbox_margin: Margin around the capacitor for the etch layer in um.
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
    result = _merge_layers_with_etch(
        component=component,
        draw_layer=metal,
        wg_layer=xs.layer,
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
