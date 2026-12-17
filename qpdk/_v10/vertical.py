"""Vertical interconnect cells: indium bumps and through-silicon vias."""

from __future__ import annotations

from typing import Literal

import gdsfactory as gf
import numpy as np

from qpdk._v10 import LAYER


@gf.cell(
    tags=["interconnects", "flip-chip", "3d-integration"],
)
def indium_bump(diameter: float = 15.0) -> gf.Component:
    """Create an indium bump for 3D integration.

    Args:
        diameter: Diameter of the indium bump in um.

    Returns:
        A gdsfactory Component representing the indium bump.
    """
    c = gf.Component()
    indium_layer = LAYER.get_layer_tuple(LAYER.IND)
    circle = gf.c.circle(radius=diameter / 2, layer=indium_layer)
    ref = c.add_ref(circle)
    ref.move((0.0, 0.0))
    c.add_port(
        name="center",
        center=(0, 0),
        orientation=0,
        layer=indium_layer,
        width=diameter,
        port_type="placement",
    )
    return c


@gf.cell(
    tags=["interconnects", "flip-chip", "3d-integration"],
)
def indium_bump_array(
    columns: int = 4,
    rows: int = 4,
    pitch: float = 200.0,
    diameter: float = 15.0,
) -> gf.Component:
    """Create a rectangular field of indium bumps centred at the origin.

    Args:
        columns: Number of bumps along x.
        rows: Number of bumps along y.
        pitch: Centre-to-centre pitch of the bumps along both axes in um.
        diameter: Diameter of each indium bump in um.

    Returns:
        A gdsfactory Component with columns * rows indium bumps.
    """
    c = gf.Component()
    c.add_ref(
        indium_bump(diameter=diameter),
        columns=columns,
        rows=rows,
        column_pitch=pitch,
        row_pitch=pitch,
    ).move((-(columns - 1) * pitch / 2, -(rows - 1) * pitch / 2))
    return c


def _stadium_points(width: float, length: float, n: int = 32) -> np.ndarray:
    """Return sampled stadium points of total length along x, centred at the origin."""
    r = width / 2
    dx = max(length - width, 0.0) / 2
    t = np.linspace(-np.pi / 2, np.pi / 2, n)
    right = np.column_stack([dx + r * np.cos(t), r * np.sin(t)])
    left = np.column_stack([-dx - r * np.cos(t), -r * np.sin(t)])
    return np.vstack([right, left])


Chip = Literal["bottom", "top"]


_CHIP_LAYERS: dict[
    Chip,
    tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
] = {
    "bottom": (
        LAYER.get_layer_tuple(LAYER.TSV),
        LAYER.get_layer_tuple(LAYER.M1_DRAW),
        LAYER.get_layer_tuple(LAYER.MB_DRAW),
    ),
    "top": (
        LAYER.get_layer_tuple(LAYER.TSV2),
        LAYER.get_layer_tuple(LAYER.M2_DRAW),
        LAYER.get_layer_tuple(LAYER.MB2_DRAW),
    ),
}


@gf.cell(tags=["interconnects", "3d-integration"])
def tsv(
    width: float = 10.0,
    length: float = 20.0,
    pad_margin: float = 2.0,
    chip: Chip = "bottom",
) -> gf.Component:
    """Create a slot-shaped superconducting through-silicon via.

    Args:
        width: Via width (short axis, along y) in um.
        length: Via length (long axis, along x) in um.
        pad_margin: Landing-pad enclosure of the via on each metal layer in um.
            0 omits the pads.
        chip: Chip the via goes through, "bottom" or "top".

    Returns:
        A gdsfactory Component representing the TSV.

    Raises:
        ValueError: If length is smaller than width.
    """
    if length < width:
        msg = f"TSV length ({length}) must be at least its width ({width})."
        raise ValueError(msg)
    tsv_layer, front_draw, back_draw = _CHIP_LAYERS[chip]
    c = gf.Component()
    c.add_polygon(_stadium_points(width, length), layer=tsv_layer)
    if pad_margin > 0:
        for pad_layer in (front_draw, back_draw):
            c.add_polygon(
                _stadium_points(width + 2 * pad_margin, length + 2 * pad_margin),
                layer=pad_layer,
            )
    c.add_port(
        name="center",
        center=(0, 0),
        orientation=0,
        layer=tsv_layer,
        width=width,
        port_type="placement",
    )
    return c
