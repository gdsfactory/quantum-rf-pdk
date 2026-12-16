"""Line primitives for gdsfactory 10."""

from __future__ import annotations

import math

import gdsfactory as gf
from gdsfactory.typings import CrossSectionSpec, Ints, LayerSpec, Size

from qpdk._v10 import LAYER, _etch_band, cpw, straight
from qpdk._v10.devices import _resolve_cross_section, _resolve_layer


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


@gf.cell(tags=["terminations"])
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


@gf.cell(tags=["terminations"])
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
    """
    xs = _resolve_cross_section(cross_section)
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
        layer=xs.layer,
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
