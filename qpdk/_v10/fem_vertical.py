"""Flip-chip and through-silicon-via FEM region extraction for gdsfactory 10.

Converts the PDK's subtractive etch masks into explicit conductor and
dielectric regions for two-chip and double-sided models. Geometry operations
use gdsfactory 10's public polygon and boolean API.
"""

from __future__ import annotations

from typing import Any, Literal

import gdsfactory as gf

from qpdk._v10 import LAYER

__all__ = [
    "FLIP_CHIP_FEM_LAYERS",
    "TSV_FEM_LAYERS",
    "to_flip_chip_regions",
    "to_tsv_regions",
]

Chip = Literal["bottom", "top"]

_CHIP_LAYERS: dict[Chip, tuple[tuple[str, Any, Any], tuple[str, Any, Any]]] = {
    "bottom": (
        ("M1", LAYER.M1_ETCH, LAYER.M1_DRAW),
        ("MB", LAYER.MB_ETCH, LAYER.MB_DRAW),
    ),
    "top": (
        ("M2", LAYER.M2_ETCH, LAYER.M2_DRAW),
        ("MB2", LAYER.MB2_ETCH, LAYER.MB2_DRAW),
    ),
}

_CHIP_TSV_LAYERS: dict[Chip, Any] = {
    "bottom": LAYER.TSV,
    "top": LAYER.TSV2,
}


def _subtractive_conductor_polygons(
    component: gf.Component,
    sim: gf.Component,
    sim_layer: tuple[int, int],
    etch_layer: tuple[int, int],
    draw_layer: tuple[int, int],
    conductor_layer: tuple[int, int],
    name: str,
) -> list[Any]:
    """Return merged ``SIM_AREA - (ETCH - DRAW)`` polygons for one metal level.

    Raises:
        ValueError: If the level has neither etch nor draw shapes, which the
            subtractive convention would turn into a solid metal plane.
    """
    etch_polygons = _layer_polygons(component, etch_layer, merge=True)
    draw_polygons = _layer_polygons(component, draw_layer, merge=True)
    if not etch_polygons and not draw_polygons:
        msg = (
            f"metal level {name} has neither etch nor draw shapes;"
            " the subtractive convention would make it a solid plane"
        )
        raise ValueError(msg)
    conductor = _subtractive_conductor(
        component,
        sim,
        sim_layer,
        etch_layer,
        draw_layer,
        conductor_layer,
    )
    return _layer_polygons(conductor, conductor_layer, merge=True)


def to_flip_chip_regions(component: gf.Component) -> gf.Component:
    """Convert a two-metal-layer qpdk layout into explicit flip-chip regions.

    Both metal levels follow the same subtractive convention as the
    single-chip conversion (conductor is ``SIM_AREA - (ETCH - DRAW)``, per
    ``LAYER_STACK_FLIP_CHIP``), and the indium bump layer is copied to its
    own region. The regions land on the layer numbering of
    :data:`FLIP_CHIP_FEM_LAYERS`: two substrate slabs, two zero-thickness
    metal sheets, the vacuum gap, and the bumps. Junction masks are omitted
    because lumped ports represent them. Other fabrication layers are rejected.

    Args:
        component: Flip-chip layout with a ``SIM_AREA`` layer, M1/M2 metal
            and ``IND`` bump shapes, plus simulation ports.

    Returns:
        Component carrying the flip-chip regions plus the input ports. The
        result is flat and holds no child references.

    Raises:
        ValueError: If unsupported fabrication layers are present, the
            component carries no ``SIM_AREA`` shapes, a metal
            level has neither etch nor draw shapes (which the subtractive
            convention would turn into a solid metal plane shorting the
            model), is fully etched away, or there are no indium bumps to
            connect the two chips.
    """
    sim_layer = _layer_tuple(LAYER.SIM_AREA)
    m1_draw = _layer_tuple(LAYER.M1_DRAW)
    m1_etch = _layer_tuple(LAYER.M1_ETCH)
    m2_draw = _layer_tuple(LAYER.M2_DRAW)
    m2_etch = _layer_tuple(LAYER.M2_ETCH)
    ind_layer = _layer_tuple(LAYER.IND)
    _reject_unsupported_layers(
        component,
        {
            m1_draw,
            m1_etch,
            m2_draw,
            m2_etch,
            ind_layer,
            _layer_tuple(LAYER.JJ_AREA),
            _layer_tuple(LAYER.JJ_PATCH),
        },
    )
    sim_polygons = _layer_polygons(component, sim_layer, merge=True)
    if not sim_polygons:
        msg = "no SIM_AREA layer in the component; the FEM model would be empty"
        raise ValueError(msg)
    sim = _layer_component(component, sim_layer)

    m1_polygons = _subtractive_conductor_polygons(
        component,
        sim,
        sim_layer,
        m1_etch,
        m1_draw,
        FLIP_CHIP_FEM_LAYERS["M1"],
        "M1",
    )
    if not m1_polygons:
        msg = "metal level M1 is fully etched away"
        raise ValueError(msg)
    m2_polygons = _subtractive_conductor_polygons(
        component,
        sim,
        sim_layer,
        m2_etch,
        m2_draw,
        FLIP_CHIP_FEM_LAYERS["M2"],
        "M2",
    )
    if not m2_polygons:
        msg = "metal level M2 is fully etched away"
        raise ValueError(msg)

    bump = _layer_component(component, ind_layer)
    clipped_bumps = gf.boolean(
        bump,
        sim,
        operation="and",
        layer=ind_layer,
        layer1=ind_layer,
        layer2=sim_layer,
    )
    bump_polygons = _layer_polygons(clipped_bumps, ind_layer, merge=True)
    if not bump_polygons:
        msg = "no indium bumps in the component; the two chips would not connect"
        raise ValueError(msg)

    regions = gf.Component()
    for layer, polygons in [
        (FLIP_CHIP_FEM_LAYERS["SUBSTRATE"], sim_polygons),
        (FLIP_CHIP_FEM_LAYERS["M1"], m1_polygons),
        (FLIP_CHIP_FEM_LAYERS["VACUUM"], sim_polygons),
        (FLIP_CHIP_FEM_LAYERS["BUMP"], bump_polygons),
        (FLIP_CHIP_FEM_LAYERS["M2"], m2_polygons),
        (FLIP_CHIP_FEM_LAYERS["SUBSTRATE_TOP"], sim_polygons),
    ]:
        _add_polygons(regions, layer, polygons)
    for port in component.ports:
        regions.add_port(name=port.name, port=port)
    return regions


def to_tsv_regions(component: gf.Component, chip: Chip = "bottom") -> gf.Component:
    """Convert a double-sided qpdk layout into explicit TSV FEM regions.

    The front (M1) and back (MB) metal levels both follow the subtractive
    convention of the single-chip conversion (conductor is
    ``SIM_AREA - (ETCH - DRAW)``, per ``LAYER_STACK_BACKSIDE``), and the
    ``TSV`` layer is copied to its own region. Backside shapes are drawn in
    the front-side frame, so no mirroring is applied. The regions land on the
    layer numbering of :data:`TSV_FEM_LAYERS`. With ``chip="top"`` the
    flip-chip top chip is converted instead, reading M2, MB2 and TSV2 into
    the same regions.

    Args:
        component: Layout with a ``SIM_AREA`` layer, front and back metal and
            TSV shapes of ``chip``, plus simulation ports.
        chip: Chip to convert, ``"bottom"`` or ``"top"``.

    Returns:
        Component carrying the TSV regions plus the input ports. The result is
        flat and holds no child references.

    Raises:
        ValueError: If the component carries no ``SIM_AREA`` shapes, a metal
            level has neither etch nor draw shapes, or there are no TSVs
            inside the simulation area to connect the two faces.
    """
    sim_layer = _layer_tuple(LAYER.SIM_AREA)
    sim_polygons = _layer_polygons(component, sim_layer, merge=True)
    if not sim_polygons:
        msg = "no SIM_AREA layer in the component; the FEM model would be empty"
        raise ValueError(msg)
    sim = _layer_component(component, sim_layer)

    (front_name, front_etch, front_draw), (back_name, back_etch, back_draw) = (
        _CHIP_LAYERS[chip]
    )
    m1_layer = TSV_FEM_LAYERS["M1"]
    mb_layer = TSV_FEM_LAYERS["MB"]
    m1_polygons = _subtractive_conductor_polygons(
        component,
        sim,
        sim_layer,
        _layer_tuple(front_etch),
        _layer_tuple(front_draw),
        m1_layer,
        front_name,
    )
    mb_polygons = _subtractive_conductor_polygons(
        component,
        sim,
        sim_layer,
        _layer_tuple(back_etch),
        _layer_tuple(back_draw),
        mb_layer,
        back_name,
    )

    tsv_layer = _layer_tuple(_CHIP_TSV_LAYERS[chip])
    tsv = _layer_component(component, tsv_layer)
    clipped_tsvs = gf.boolean(
        tsv,
        sim,
        operation="and",
        layer=tsv_layer,
        layer1=tsv_layer,
        layer2=sim_layer,
    )
    tsv_polygons = _layer_polygons(clipped_tsvs, tsv_layer, merge=True)
    if not tsv_polygons:
        msg = "no TSVs in the simulation area; the two faces would not connect"
        raise ValueError(msg)

    regions = gf.Component()
    for layer, polygons in [
        (TSV_FEM_LAYERS["VACUUM_BOTTOM"], sim_polygons),
        (mb_layer, mb_polygons),
        (TSV_FEM_LAYERS["SUBSTRATE"], sim_polygons),
        (TSV_FEM_LAYERS["TSV"], tsv_polygons),
        (m1_layer, m1_polygons),
        (TSV_FEM_LAYERS["VACUUM"], sim_polygons),
    ]:
        _add_polygons(regions, layer, polygons)
    for port in component.ports:
        regions.add_port(name=port.name, port=port)
    return regions


from qpdk._v10.fem import (  # ruff: ignore[module-import-not-at-top-of-file]
    _add_polygons,
    _layer_component,
    _layer_polygons,
    _layer_tuple,
    _reject_unsupported_layers,
    _subtractive_conductor,
)
from qpdk.simulation.fem import (  # ruff: ignore[module-import-not-at-top-of-file]
    FLIP_CHIP_FEM_LAYERS,
    TSV_FEM_LAYERS,
)
