"""Chip edge cell for gdsfactory 10."""

from __future__ import annotations

import gdsfactory as gf
from gdsfactory.typings import LayerSpec

from qpdk.cells.waveguides import rectangle


@gf.cell(tags=["chip"])
def chip_edge(
    size: tuple[float, float] = (10000.0, 10000.0),
    width: float = 200.0,
    layer: LayerSpec = "M1_ETCH",
    footprint_layer: LayerSpec | None = None,
) -> gf.Component:
    """Return a chip edge component with a hollow rectangle frame.

    Args:
        size: Width and height of the chip edge area in um.
        width: Width of the etched frame border in um.
        layer: Layer to put the etched frame on.
        footprint_layer: Optional layer filling the whole chip area, such as
            ``SUBSTRATE``. The 3D preview builds that chip's substrate and
            ground planes from it.
    """
    c = gf.Component()
    rect_configs = [
        {"size": (size[0], width), "position": (0.0, size[1] - width)},
        {"size": (size[0], width), "position": (0.0, 0.0)},
        {"size": (width, size[1]), "position": (0.0, 0.0)},
        {"size": (width, size[1]), "position": (size[0] - width, 0.0)},
    ]
    for config in rect_configs:
        rect = c << rectangle(
            size=config["size"],
            layer=layer,
            centered=False,
            port_type=None,
        )
        rect.move(config["position"])
    if footprint_layer is not None:
        c << rectangle(
            size=size,
            layer=footprint_layer,
            centered=False,
            port_type=None,
        )
    return c
