"""Superconducting nanowire single-photon detector (SNSPD)."""

from __future__ import annotations

from typing import Literal

import gdsfactory as gf
import numpy as np
from gdsfactory.typings import LayerSpec, Port, Size

from qpdk._v10 import LAYER
from qpdk._v10.devices import _resolve_layer

_DBU = gf.kcl.dbu


def _snap_grid(value: float) -> float:
    """Snap a length in µm to the layout grid."""
    return float(gf.snap.snap_to_grid(value))


def _check_hairpin_fits(
    hairpin: gf.Component,
    layer: tuple[int, int],
    *,
    wire_width: float,
    wire_pitch: float,
    length: float,
) -> None:
    """Reject hairpins with a collapsed grid gap or an overlong realized span.

    Raises:
        ValueError: If the snapped arm spacing has no gap or the realized
            hairpin extent exceeds the requested meander half-width.
    """
    arm_spacing = abs(hairpin.ports["e1"].center[1] - hairpin.ports["e2"].center[1])
    if arm_spacing <= _snap_grid(wire_width):
        raise ValueError(
            f"wire_pitch={wire_pitch} leaves no gap above wire_width={wire_width} "
            "on the grid."
        )
    (xmin, _), (xmax, _) = hairpin.dbbox_bounds(layer)
    realized_length = xmax - xmin
    if realized_length > length + 2 * _DBU:
        raise ValueError(
            f"size width {2 * length:g} is too small for the hairpin: "
            f"realized hairpin spans {realized_length:g} µm, "
            f"but size allows {length:g} µm. Increase size width or reduce "
            "wire_pitch, wire_width, or turn_ratio."
        )


@gf.cell(tags=["detectors"])
def snspd(
    wire_width: float = 0.2,
    wire_pitch: float = 0.6,
    size: Size = (10, 8),
    num_squares: int | None = None,
    turn_ratio: float = 4,
    terminals_same_side: bool = False,
    layer: LayerSpec = LAYER.NbTiN,
    port_type: Literal["electrical", "optical"] = "electrical",
) -> gf.Component:
    """Creates an optimally-rounded SNSPD.

    .. svgbob::

        e1 ─────────────────────╮
        ╭───────────────────────╯
        ╰───────────────────────╮
        ╭───────────────────────╯
        ╰───────────────────────╮
        ╭───────────────────────╯
        ╰───────────────────────╮
           e2 ──────────────────╯

    Args:
        wire_width: Width of the wire.
        wire_pitch: Distance between two adjacent wires. Must be greater than `width`.
        size: Float2
            (width, height) of the rectangle formed by the outer boundary of the
            SNSPD.
        num_squares: int | None = None
            Total number of squares inside the SNSPD length. If given, overrides
            `size` with an approximately square SNSPD. The meander count is
            quantized to whole wire pitches, so the achieved square count
            (reported in `info["num_squares"]`) is close to but not exactly the
            requested one.
        turn_ratio: float
            Specifies how much of the SNSPD width is dedicated to the 180 degree
            turn. A `turn_ratio` of 10 will result in 20% of the width being
            comprised of the turn.
        terminals_same_side: If True, both ports will be located on the same side of the SNSPD.
        layer: layer spec to put polygon geometry on.
        port_type: type of port to add to the component (`"electrical"` or `"optical"`).

    Returns:
        A Component containing the SNSPD geometry.

    Raises:
        ValueError: If parameters are invalid or the SNSPD is too small for
            at least 3 meanders.
    """
    if num_squares is not None:
        if num_squares <= 0:
            raise ValueError(f"num_squares={num_squares} must be a positive integer.")
        xy = np.sqrt(num_squares * wire_pitch * wire_width)
        size = (xy, xy)

    xsize, ysize = size

    if xsize <= 0 or ysize <= 0:
        raise ValueError(f"size={size} dimensions must be positive.")
    if wire_width <= 0:
        raise ValueError(f"wire_width={wire_width} must be positive.")
    if wire_pitch <= wire_width:
        raise ValueError(
            f"wire_pitch={wire_pitch} must be greater than wire_width={wire_width}."
        )

    num_meanders = int(np.ceil(ysize / wire_pitch))

    if (not terminals_same_side and (num_meanders % 2) == 0) or (
        terminals_same_side and (num_meanders % 2) == 1
    ):
        num_meanders += 1

    if num_meanders < 3:
        raise ValueError(
            f"num_meanders={num_meanders} is too small; the SNSPD needs at least "
            "3 meanders. Increase `size` or `num_squares`, or decrease `wire_pitch`."
        )

    resolved_layer = _resolve_layer(layer)
    hairpin = gf.c.optimal_hairpin(
        width=wire_width,
        pitch=wire_pitch,
        turn_ratio=turn_ratio,
        length=xsize / 2,
        num_pts=20,
        layer=resolved_layer,
    )
    _check_hairpin_fits(
        hairpin,
        resolved_layer,
        wire_width=wire_width,
        wire_pitch=wire_pitch,
        length=xsize / 2,
    )
    component = gf.Component()

    start_nw = component.add_ref(
        gf.c.compass(size=(xsize / 2, wire_width), layer=resolved_layer)
    )

    hp_prev = component.add_ref(hairpin)
    hp_prev.connect("e1", start_nw.ports["e3"])
    alternate = True
    last_port: Port | None = None
    for _n in range(2, num_meanders):
        hp = component.add_ref(hairpin)
        if alternate:
            hp.connect("e2", hp_prev.ports["e2"])
        else:
            hp.connect("e1", hp_prev.ports["e1"])
        last_port = hp.ports["e2"] if terminals_same_side else hp.ports["e1"]
        hp_prev = hp
        alternate = not alternate

    finish_se = component.add_ref(
        gf.c.compass(size=(xsize / 2, wire_width), layer=resolved_layer)
    )
    if last_port is not None:
        finish_se.connect("e3", last_port)

    port_prefix = "e" if port_type == "electrical" else "o"
    component.add_port(
        port=start_nw.ports["e1"], name=f"{port_prefix}1", port_type=port_type
    )
    component.add_port(
        port=finish_se.ports["e1"], name=f"{port_prefix}2", port_type=port_type
    )

    component.info["num_squares"] = num_meanders * (xsize / wire_width)
    component.info["area"] = xsize * ysize
    component.info["xsize"] = xsize
    component.info["ysize"] = ysize
    component.flatten()
    return component
