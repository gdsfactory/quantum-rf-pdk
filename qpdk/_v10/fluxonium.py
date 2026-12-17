"""Fluxonium qubit components for gdsfactory 10."""

from __future__ import annotations

import math
import operator
from typing import Literal

import gdsfactory as gf
from gdsfactory.typings import ComponentSpec, CrossSectionSpec, LayerSpec

from qpdk._v10 import LAYER, _etch_band, coplanar_waveguide
from qpdk._v10.devices import _resolve_cross_section
from qpdk._v10.junction_array import josephson_junction_array
from qpdk._v10.junctions import josephson_junction
from qpdk._v10.transmons import (
    JunctionDisplacement,
    _apply_affine,
    _bake_junction,
    _compose_affine,
    _layer_tuple,
    _parse_displacement,
    _subtract_draw_from_etch,
)

__all__ = ["fluxonium", "fluxonium_with_bbox"]


@gf.xsection
def superinductor_cross_section() -> gf.CrossSection:
    """Return the narrow NbTiN coplanar waveguide cross-section for superinductors."""
    return coplanar_waveguide(
        width=0.04,
        gap=0.09,
        waveguide_layer=LAYER.NbTiN,
        etch_layer=LAYER.M1_ETCH,
    )


def _add_rect(
    c: gf.Component,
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

    Raises:
        ValueError: If the horizontal or vertical coordinates are incomplete.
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

    c.add_polygon(
        [(x_lo, y_lo), (x_hi, y_lo), (x_hi, y_hi), (x_lo, y_hi)],
        layer=_layer_tuple(layer),
    )


def _snap_to_grid(value: float, grid: float = 0.002) -> float:
    """Snap a value up to the next grid multiple."""
    return math.ceil(value / grid) * grid


def _round_to_nm(value: float) -> float:
    """Round a length in µm to the nearest nm, ties away from zero."""
    return math.copysign(math.floor(abs(value) * 1000 + 0.5) / 1000, value)


Rect = tuple[float, float, float, float]


def _box_component(rect: Rect, layer: tuple[int, int]) -> gf.Component:
    """Return a component containing an axis-aligned rectangle on a layer."""
    x0, y0, x1, y1 = rect
    component = gf.Component()
    component.add_polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], layer=layer)
    return component


def _overlap_area(
    first: gf.Component, second: gf.Component, layer: tuple[int, int]
) -> float:
    """Return the intersection area of two components on a layer."""
    return gf.boolean(first, second, operation="and", layer=layer).area(layer)


def _bus_bottom(default_bottom: float, wire_y: float, wire_width: float) -> float:
    """Return the bus bottom extended to touch a terminal lead only when needed."""
    wire_top = _round_to_nm(wire_y + wire_width / 2)
    if wire_top <= _round_to_nm(default_bottom):
        return wire_y - wire_width / 2
    return default_bottom


def _validate_junction_connections(
    component: gf.Component,
    *,
    metal: tuple[int, int],
    pad_rects: tuple[Rect, Rect],
    wire_rects: tuple[Rect, Rect],
    junction_cell: gf.Component,
    transform: tuple[float, float, bool, float, float],
) -> None:
    """Validate pad isolation and junction terminal contacts for a displacement.

    Raises:
        ValueError: If the leads short or disconnect the pads or miss a terminal.
    """
    message = (
        "Unsupported junction_displacement: the leads would short or disconnect "
        "the pads or miss the junction terminals"
    )
    merged = gf.merge(component, layer=metal)
    networks = merged.polygons(metal)
    if len(networks) != 2:
        raise ValueError(message)

    pad_components = [_box_component(rect, metal) for rect in pad_rects]
    wire_components = [_box_component(rect, metal) for rect in wire_rects]
    network_components = []
    for polygon in networks:
        points = [tuple(point) for point in polygon]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        if len(points) != len(set(points)):
            raise ValueError(message)
        network = gf.Component()
        network.add_polygon(polygon, layer=metal)
        network_components.append(network)
        pad_count = sum(
            _overlap_area(network, pad, metal) > 1e-6 for pad in pad_components
        )
        wire_count = sum(
            _overlap_area(network, wire, metal) > 1e-6 for wire in wire_components
        )
        if pad_count != 1 or wire_count != 1:
            raise ValueError(message)

    probe_half_size = 0.05
    probe_area = (2 * probe_half_size) ** 2
    port_contacts = []
    for name in ("left_wide", "right_wide"):
        port = junction_cell.ports[name]
        point = _apply_affine(port.center, transform)
        port_layer = _layer_tuple(port.layer)
        probe_rect = (
            point[0] - probe_half_size,
            point[1] - probe_half_size,
            point[0] + probe_half_size,
            point[1] + probe_half_size,
        )
        junction = gf.merge(component, layer=port_layer)
        terminal_probe = _box_component(probe_rect, port_layer)
        if _overlap_area(junction, terminal_probe, port_layer) <= 1e-6:
            raise ValueError(message)
        metal_probe = _box_component(probe_rect, metal)
        matches = []
        for index, network in enumerate(network_components):
            if _overlap_area(network, metal_probe, metal) < 0.9 * probe_area:
                continue
            contact = gf.boolean(
                network,
                junction,
                operation="and",
                layer=metal,
                layer1=metal,
                layer2=port_layer,
            )
            if contact.area(metal) > 1e-6:
                matches.append(index)
        if len(matches) != 1:
            raise ValueError(message)
        port_contacts.append(matches[0])
    if len(set(port_contacts)) != 2:
        raise ValueError(message)


def _add_array_inductor(
    c: gf.Component,
    *,
    junction_bottom: float,
    junction_center_y: float,
    junction_wire_y: tuple[float, float],
    pad_height: float,
    pad_gap: float,
    junction_margin: float,
    inductor_margin_x: float,
    inductor_array_spec: ComponentSpec,
    connection_wire_width: float,
    layer_metal: LayerSpec,
) -> dict[str, int | float | str]:
    """Place a Josephson junction array below the junction and wire it to the pads.

    Returns:
        The ``info`` entries describing the array.

    Raises:
        ValueError: If the array ports do not face west and east, or if the array
            does not fit between the pads.
    """
    array = gf.get_component(inductor_array_spec)
    if (array.ports["o1"].orientation, array.ports["o2"].orientation) != (180, 0):
        raise ValueError(
            "inductor_array_spec must have o1 facing west and o2 facing east "
            "(use an even number of folds)"
        )
    array_ref = c.add_ref(array)
    array_ref.dymax = junction_bottom - junction_margin
    port_span = array.ports["o2"].center[0] - array.ports["o1"].center[0]
    if port_span > pad_gap - 2 * inductor_margin_x:
        raise ValueError(
            f"Junction array port span {port_span:g} µm does not fit in "
            f"pad_gap={pad_gap} with inductor_margin_x={inductor_margin_x}"
        )
    array_ref.dmove((
        -(array_ref.ports["o1"].center[0] + array_ref.ports["o2"].center[0]) / 2,
        0,
    ))
    lead_overlap = 0.5 * float(array.settings.model_dump().get("lead_length", 1.0))
    ind_o1 = array_ref.ports["o1"].center
    ind_o2 = array_ref.ports["o2"].center

    bus_top_y = -pad_height / 2 + 5.0  # 5 um overlap with pads
    for sign, port_center, wire_y in (
        (-1, ind_o1, junction_wire_y[0]),
        (1, ind_o2, junction_wire_y[1]),
    ):
        bus_x = sign * (pad_gap / 2 + connection_wire_width / 2)
        bus_bottom = _bus_bottom(
            min(junction_center_y, port_center[1]) - connection_wire_width / 2,
            wire_y,
            connection_wire_width,
        )
        _add_rect(
            c,
            layer=layer_metal,
            x_center=bus_x,
            width=connection_wire_width,
            y0=bus_bottom,
            y1=bus_top_y,
        )
        # Stub from the bus bar onto half of the array lead, so it cannot reach
        # past the end island and short the first or last junction.
        x_inner = port_center[0] - sign * lead_overlap
        _add_rect(
            c,
            layer=layer_metal,
            x0=min(sign * pad_gap / 2, x_inner),
            x1=max(sign * pad_gap / 2, x_inner),
            y_center=port_center[1],
            height=connection_wire_width,
        )

    return {
        "inductor": "array",
        "n_junctions": array.info["n_junctions"],
        "array_inductance_nH": array.info["array_inductance_nH"],
    }


@gf.cell(tags=["qubits", "inductors"])
def fluxonium(
    pad_size: tuple[float, float] = (250.0, 400.0),
    pad_gap: float = 25.0,
    junction_spec: ComponentSpec = josephson_junction,
    junction_displacement: JunctionDisplacement = None,
    junction_margin: float = 1.0,
    inductor_n_turns: int = 155,
    inductor_margin_x: float = 1.0,
    inductor_cross_section: CrossSectionSpec = superinductor_cross_section,
    connection_wire_width: float = 2.0,
    layer_metal: LayerSpec = LAYER.M1_DRAW,
    inductor: Literal["meander", "array"] = "meander",
    inductor_array_spec: ComponentSpec = josephson_junction_array,
) -> gf.Component:
    r"""Creates a fluxonium qubit with capacitor pads, Josephson junction, and superinductor.

    .. svgbob::

        +---------+           +---------+
        |         |           |         |
        |         |           |         |
        |  pad1   |           |  pad2   |
        |         |           |         |
        |         |           |         |
        +----+----+           +----+----+
             |                     |
             |      JJ             |
             +======XX=============+
             |                     |
             |      inductor       |
             +---------------------+

    See :cite:`manucharyan_fluxonium_2009` and :cite:`nguyen_blueprint_2019`.

    Args:
        pad_size: (width, height) of each capacitor pad in µm.
        pad_gap: Gap between the two capacitor pads in µm.
        junction_spec: Component specification for the Josephson junction.
        junction_displacement: Optional in-place rotation in degrees, (dx, dy)
            translation, or (magnification, angle_degrees, mirror_x, dx, dy)
            affine transform applied to the junction.
        junction_margin: Vertical margin between the junction and capacitor pads in µm.
        inductor_n_turns: Number of horizontal meander runs. Must be odd.
        inductor_margin_x: Horizontal margin for the inductor in µm.
        inductor_cross_section: Cross-section for the meander inductor.
        connection_wire_width: Width of the connecting wires in µm.
        layer_metal: Layer for the metal pads and connection wires.
        inductor: Superinductor implementation. ``"meander"`` draws a
            kinetic-inductance meander. ``"array"`` draws a Josephson junction
            array from ``inductor_array_spec`` instead, as in
            :cite:`manucharyan_fluxonium_2009`.
        inductor_array_spec: Component specification for the junction array, used
            when ``inductor="array"``. Its port ``o1`` must face west and ``o2``
            east, i.e. an even number of folds. The metal wires overlap half of
            the array's ``lead_length`` (0.5 µm if it has none), so they never
            reach the end islands.

    Returns:
        The fluxonium component.

    Raises:
        ValueError: If inductor_n_turns is even, if pad_gap is too small, or if
            the junction array does not fit between the pads.
    """
    if inductor not in {"meander", "array"}:
        raise ValueError(f"Unknown inductor {inductor!r}")
    if inductor == "meander" and inductor_n_turns % 2 == 0:
        raise ValueError("inductor_n_turns must be odd")

    xs = _resolve_cross_section(inductor_cross_section)
    inductor_wire_width = xs.width
    _, inductor_etch_width = _etch_band(xs)
    inductor_wire_gap = 2 * inductor_etch_width

    c = gf.Component()
    pad_width, pad_height = pad_size
    metal = _layer_tuple(layer_metal)

    junction_cell = gf.get_component(junction_spec)
    junction_points = [
        point
        for polygons in junction_cell.get_polygons(by="tuple").values()
        for polygon in polygons
        for point in polygon
    ]
    junction_xmin = min(x for x, _ in junction_points)
    junction_xmax = max(x for x, _ in junction_points)
    junction_ymin_local = min(y for _, y in junction_points)
    junction_ymax_local = max(y for _, y in junction_points)
    junction_rotated_height = junction_xmax - junction_xmin

    inductor_turn_length = pad_gap - 2 * inductor_margin_x
    inductor_total_height = (
        inductor_n_turns * inductor_wire_width
        + max(0, inductor_n_turns - 1) * inductor_wire_gap
    )

    if inductor_turn_length <= 0:
        raise ValueError(f"pad_gap={pad_gap} is too small")

    # Capacitor pads
    for x_offset in (-pad_width - pad_gap / 2, pad_gap / 2):
        c.add_polygon(
            [
                (x_offset, -pad_height / 2),
                (x_offset + pad_width, -pad_height / 2),
                (x_offset + pad_width, pad_height / 2),
                (x_offset, pad_height / 2),
            ],
            layer=metal,
        )

    # Josephson junction
    junction_y = -pad_height / 2 - junction_margin - junction_rotated_height / 2
    local_junction_center = (
        (junction_xmin + junction_xmax) / 2,
        (junction_ymin_local + junction_ymax_local) / 2,
    )
    rotated_center = _apply_affine(local_junction_center, (1.0, 45.0, False, 0.0, 0.0))
    base_origin = (-rotated_center[0], junction_y - rotated_center[1])
    base_transform = (1.0, 45.0, False, *base_origin)

    affine = _parse_displacement(junction_displacement)
    if affine is None:
        if isinstance(junction_displacement, (tuple, list)):
            raise ValueError("junction_displacement tuple must have 2 or 5 entries")
        if junction_displacement is None:
            final_transform = base_transform
        else:
            placed_center = _apply_affine(local_junction_center, base_transform)
            radians = math.radians(junction_displacement)
            cos_angle, sin_angle = math.cos(radians), math.sin(radians)
            center_x, center_y = placed_center
            rotation = (
                1.0,
                float(junction_displacement),
                False,
                center_x - (center_x * cos_angle - center_y * sin_angle),
                center_y - (center_x * sin_angle + center_y * cos_angle),
            )
            final_transform = _compose_affine(rotation, base_transform)
    else:
        final_transform = _compose_affine(affine, base_transform)

    junction_corners = [
        _apply_affine((x, y), final_transform)
        for x in (junction_xmin, junction_xmax)
        for y in (junction_ymin_local, junction_ymax_local)
    ]
    junction_bottom = min(y for _, y in junction_corners)
    junction_top = max(y for _, y in junction_corners)
    junction_xmin_final = _round_to_nm(min(x for x, _ in junction_corners))
    junction_xmax_final = _round_to_nm(max(x for x, _ in junction_corners))
    junction_ymin_final = _round_to_nm(junction_bottom)
    junction_ymax_final = _round_to_nm(junction_top)
    junction_center = (
        _round_to_nm((junction_xmin_final + junction_xmax_final) / 2),
        _round_to_nm((junction_ymin_final + junction_ymax_final) / 2),
    )
    placed_junction_center = _apply_affine(local_junction_center, final_transform)
    baked_transform = (
        final_transform[0],
        final_transform[1],
        final_transform[2],
        float(gf.snap.snap_to_grid(final_transform[3])),
        float(gf.snap.snap_to_grid(final_transform[4])),
    )
    _bake_junction(c, junction_cell, baked_transform)

    jj_ports = sorted(
        [
            _apply_affine(junction_cell.ports[name].center, final_transform)
            for name in ("left_wide", "right_wide")
        ],
        key=operator.itemgetter(0),
    )
    jj_p_left = jj_ports[0]
    jj_p_right = jj_ports[1]

    # Superinductor
    if inductor == "array":
        inductor_info = _add_array_inductor(
            c,
            junction_bottom=junction_bottom,
            junction_center_y=placed_junction_center[1],
            junction_wire_y=(jj_p_left[1], jj_p_right[1]),
            pad_height=pad_height,
            pad_gap=pad_gap,
            junction_margin=junction_margin,
            inductor_margin_x=inductor_margin_x,
            inductor_array_spec=inductor_array_spec,
            connection_wire_width=connection_wire_width,
            layer_metal=layer_metal,
        )
    else:
        if inductor_n_turns < 1:
            raise ValueError("Must have at least 1 turn")
        if inductor_wire_gap <= 0:
            raise ValueError(f"wire_gap must be positive, got {inductor_wire_gap}")
        meander_layer = _layer_tuple(xs.layer)
        meander_pitch = inductor_wire_width + inductor_wire_gap
        inductor_y = (
            placed_junction_center[1]
            - junction_rotated_height / 2
            - junction_margin
            - inductor_total_height / 2
        )
        x_start = -inductor_turn_length / 2
        y_start = inductor_y - inductor_total_height / 2

        for i in range(inductor_n_turns):
            y0 = y_start + i * meander_pitch
            c.add_polygon(
                [
                    (x_start, y0),
                    (x_start + inductor_turn_length, y0),
                    (x_start + inductor_turn_length, y0 + inductor_wire_width),
                    (x_start, y0 + inductor_wire_width),
                ],
                layer=meander_layer,
            )
        for i in range(inductor_n_turns - 1):
            y0 = y_start + i * meander_pitch + inductor_wire_width
            y1 = y_start + (i + 1) * meander_pitch
            x0 = (
                x_start + inductor_turn_length - inductor_wire_width
                if i % 2 == 0
                else x_start
            )
            c.add_polygon(
                [
                    (x0, y0),
                    (x0 + inductor_wire_width, y0),
                    (x0 + inductor_wire_width, y1),
                    (x0, y1),
                ],
                layer=meander_layer,
            )

        ind_o1 = (x_start, y_start + inductor_wire_width / 2)
        last_run_center_y = (
            y_start + (inductor_n_turns - 1) * meander_pitch + inductor_wire_width / 2
        )
        ind_o2 = (x_start + inductor_turn_length, last_run_center_y)

        # Connection wires
        bus_left_x = -pad_gap / 2 - connection_wire_width / 2
        bus_right_x = pad_gap / 2 + connection_wire_width / 2
        bus_top_y = -pad_height / 2 + 5.0  # 5 um overlap with pads
        jj_conn_y0 = placed_junction_center[1] - connection_wire_width / 2
        left_bus_y0 = _bus_bottom(jj_conn_y0, jj_p_left[1], connection_wire_width)
        right_bus_y0 = _bus_bottom(jj_conn_y0, jj_p_right[1], connection_wire_width)
        nbtin = _layer_tuple(LAYER.NbTiN)

        # Left bus bar
        _add_rect(
            c,
            layer=metal,
            x_center=bus_left_x,
            width=connection_wire_width,
            y0=left_bus_y0,
            y1=bus_top_y,
        )
        # Tapered vertical NbTiN lead
        c.add_polygon(
            [
                (-pad_gap / 2, jj_conn_y0),
                (-pad_gap / 2 - connection_wire_width, jj_conn_y0),
                (
                    -pad_gap / 2 - inductor_wire_width,
                    ind_o1[1] - inductor_wire_width / 2,
                ),
                (-pad_gap / 2, ind_o1[1] - inductor_wire_width / 2),
            ],
            layer=nbtin,
        )

        # Right bus bar
        _add_rect(
            c,
            layer=metal,
            x_center=bus_right_x,
            width=connection_wire_width,
            y0=right_bus_y0,
            y1=bus_top_y,
        )
        # Tapered vertical NbTiN lead
        c.add_polygon(
            [
                (pad_gap / 2, jj_conn_y0),
                (pad_gap / 2 + connection_wire_width, jj_conn_y0),
                (
                    pad_gap / 2 + inductor_wire_width,
                    ind_o2[1] - inductor_wire_width / 2,
                ),
                (pad_gap / 2, ind_o2[1] - inductor_wire_width / 2),
            ],
            layer=nbtin,
        )

        # Inductor stubs - fixed height to prevent shorting
        _add_rect(
            c,
            layer=LAYER.NbTiN,
            x0=-pad_gap / 2,
            x1=ind_o1[0],
            y_center=ind_o1[1],
            height=inductor_wire_width,
        )
        _add_rect(
            c,
            layer=LAYER.NbTiN,
            x0=ind_o2[0],
            x1=pad_gap / 2,
            y_center=ind_o2[1],
            height=inductor_wire_width,
        )
        inductor_info: dict[str, int | float | str] = {
            "inductor_n_turns": inductor_n_turns,
            "inductor_total_wire_length": inductor_n_turns * inductor_turn_length
            + max(0, inductor_n_turns - 1) * inductor_wire_gap,
        }

    # Junction wires
    _add_rect(
        c,
        layer=layer_metal,
        x0=-pad_gap / 2,
        x1=jj_p_left[0] + 1.0,  # 1 um overlap to ensure contact
        y_center=jj_p_left[1],
        height=connection_wire_width,
    )
    _add_rect(
        c,
        layer=layer_metal,
        x0=jj_p_right[0] - 1.0,  # 1 um overlap
        x1=pad_gap / 2,
        y_center=jj_p_right[1],
        height=connection_wire_width,
    )
    left_wire_rect = (
        min(-pad_gap / 2, jj_p_left[0] + 1.0),
        jj_p_left[1] - connection_wire_width / 2,
        max(-pad_gap / 2, jj_p_left[0] + 1.0),
        jj_p_left[1] + connection_wire_width / 2,
    )
    right_wire_rect = (
        min(jj_p_right[0] - 1.0, pad_gap / 2),
        jj_p_right[1] - connection_wire_width / 2,
        max(jj_p_right[0] - 1.0, pad_gap / 2),
        jj_p_right[1] + connection_wire_width / 2,
    )
    if junction_displacement is not None:
        _validate_junction_connections(
            c,
            metal=metal,
            pad_rects=(
                (
                    -pad_width - pad_gap / 2,
                    -pad_height / 2,
                    -pad_gap / 2,
                    pad_height / 2,
                ),
                (
                    pad_gap / 2,
                    -pad_height / 2,
                    pad_width + pad_gap / 2,
                    pad_height / 2,
                ),
            ),
            wire_rects=(left_wire_rect, right_wire_rect),
            junction_cell=junction_cell,
            transform=baked_transform,
        )

    # Ports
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
            "width": _snap_to_grid(junction_top - junction_bottom),
            "orientation": 90,
            "layer": _layer_tuple(LAYER.JJ_AREA),
            "port_type": "placement",
        },
    ]
    for port_config in ports_config:
        c.add_port(**port_config)

    c.info["qubit_type"] = "fluxonium"
    for key, value in inductor_info.items():
        c.info[key] = value

    return c


@gf.cell(tags=["qubits", "inductors"])
def fluxonium_with_bbox(
    bbox_extension: float = 200.0,
    pad_size: tuple[float, float] = (250.0, 400.0),
    pad_gap: float = 25.0,
    junction_spec: ComponentSpec = josephson_junction,
    junction_displacement: JunctionDisplacement = None,
    junction_margin: float = 1.0,
    inductor_n_turns: int = 155,
    inductor_margin_x: float = 1.0,
    inductor_cross_section: CrossSectionSpec = superinductor_cross_section,
    connection_wire_width: float = 2.0,
    layer_metal: LayerSpec = LAYER.M1_DRAW,
    inductor: Literal["meander", "array"] = "meander",
    inductor_array_spec: ComponentSpec = josephson_junction_array,
) -> gf.Component:
    """Fluxonium with an etched bounding box.

    Args:
        bbox_extension: Extension of the bounding box from the fluxonium edge in µm.
        pad_size: (width, height) of each capacitor pad in µm.
        pad_gap: Gap between the two capacitor pads in µm.
        junction_spec: Component specification for the Josephson junction.
        junction_displacement: Optional in-place rotation in degrees, (dx, dy)
            translation, or (magnification, angle_degrees, mirror_x, dx, dy)
            affine transform applied to the junction.
        junction_margin: Vertical margin between the junction and capacitor pads in µm.
        inductor_n_turns: Number of horizontal meander runs. Must be odd.
        inductor_margin_x: Horizontal margin for the inductor in µm.
        inductor_cross_section: Cross-section for the meander inductor.
        connection_wire_width: Width of the connecting wires in µm.
        layer_metal: Layer for the metal pads and connection wires.
        inductor: Superinductor implementation. ``"meander"`` draws a
            kinetic-inductance meander. ``"array"`` draws a Josephson junction
            array from ``inductor_array_spec`` instead, as in
            :cite:`manucharyan_fluxonium_2009`.
        inductor_array_spec: Component specification for the junction array, used
            when ``inductor="array"``. Its port ``o1`` must face west and ``o2``
            east, i.e. an even number of folds.

    Returns:
        The fluxonium component with a bounding box.
    """
    c = gf.Component()
    flux_ref = c << fluxonium(
        pad_size=pad_size,
        pad_gap=pad_gap,
        junction_spec=junction_spec,
        junction_displacement=junction_displacement,
        junction_margin=junction_margin,
        inductor_n_turns=inductor_n_turns,
        inductor_margin_x=inductor_margin_x,
        inductor_cross_section=inductor_cross_section,
        connection_wire_width=connection_wire_width,
        layer_metal=layer_metal,
        inductor=inductor,
        inductor_array_spec=inductor_array_spec,
    )
    flux_size = (flux_ref.size_info.width, flux_ref.size_info.height)
    bbox_size = (
        flux_size[0] + 2 * bbox_extension,
        flux_size[1] + 2 * bbox_extension,
    )
    half_width = _round_to_nm(bbox_size[0] / 2)
    half_height = _round_to_nm(bbox_size[1] / 2)
    bbox = gf.Component()
    bbox.add_polygon(
        [
            (-half_width, -half_height),
            (half_width, -half_height),
            (half_width, half_height),
            (-half_width, half_height),
        ],
        layer=_layer_tuple(LAYER.M1_ETCH),
    )
    _subtract_draw_from_etch(
        component=c,
        etch_shape=bbox,
        etch_layer=LAYER.M1_ETCH,
        draw_layer=LAYER.M1_DRAW,
    )

    c.add_ports(flux_ref.ports)
    return c
