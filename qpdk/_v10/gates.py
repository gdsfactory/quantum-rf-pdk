r"""Gatemon and graphene JoFET cells for gdsfactory 10."""

from __future__ import annotations

import math

import gdsfactory as gf
from gdsfactory.typings import CrossSectionSpec, LayerSpec

from qpdk._v10 import LAYER, straight
from qpdk._v10.devices import _resolve_cross_section, _resolve_layer
from qpdk._v10.transmons import _open_ring, _subtract_draw_from_etch

__all__ = [
    "gatemon",
    "gatemon_coupler",
    "jofet",
    "jofet_dc_witness",
    "jofet_gate_access",
]

_GRID = 0.002  # µm, twice the 1 nm database unit


def _dbu(value: float) -> int:
    """Return ``value`` in µm as a whole number of 1 nm database units."""
    return round(value / (_GRID / 2))


def _snap_coordinate(value: float, dbu: float) -> float:
    """Snap a coordinate to the database grid, rounding halves away from zero."""
    units = value / dbu
    return math.copysign(math.floor(abs(units) + 0.5), units) * dbu


def _check_grid(**values: float) -> None:
    """Raise if a dimension is not a positive multiple of 2 nm.

    Raises:
        ValueError: If a value is not positive or off the 2 nm grid.
    """
    for name, value in values.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
        if abs(value / _GRID - round(value / _GRID)) > 1e-6:
            raise ValueError(f"{name}={value} µm must be a multiple of 2 nm")


def _add_rect(
    component: gf.Component,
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
    """Add a rectangle using edge or centre coordinates."""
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
    component.add_polygon(
        [(x_lo, y_lo), (x_hi, y_lo), (x_hi, y_hi), (x_lo, y_hi)],
        layer=_resolve_layer(layer),
    )


def _layer_region(component: gf.Component, layer: LayerSpec) -> gf.Component:
    """Return one layer of a component as a flat component."""
    layer_tuple = _resolve_layer(layer)
    region = gf.Component()
    for polygon in component.polygons(layer_tuple):
        region.add_polygon(_open_ring(polygon), layer=layer_tuple)
    return region


def _boolean_region(
    a: gf.Component,
    b: gf.Component,
    operation: str,
    layer_a: LayerSpec,
    layer_b: LayerSpec,
    output_layer: LayerSpec,
) -> gf.Component:
    """Apply a boolean operation between two layers of two components."""
    return gf.boolean(
        a,
        b,
        operation=operation,
        layer=_resolve_layer(output_layer),
        layer1=_resolve_layer(layer_a),
        layer2=_resolve_layer(layer_b),
    )


def _has_polygons(component: gf.Component, layer: LayerSpec) -> bool:
    """Return whether a component holds any polygon on a layer."""
    return bool(component.polygons(_resolve_layer(layer)))


@gf.cell(tags=["qubits"])
def gatemon(
    island_size: tuple[float, float] = (150.0, 150.0),
    pocket_gap: float = 60.0,
    pocket_gap_top: float = 40.0,
    electrode_size: tuple[float, float] = (60.0, 60.0),
    electrode_spacing: float = 100.0,
    lead_width: float = 2.0,
    junction_length: float = 1.0,
    junction_width: float = 0.002,
    junction_offset: float = 20.0,
    nanotube_contact_overlap: float = 0.5,
    hbn_size: tuple[float, float] = (80.0, 80.0),
    size_patch: tuple[float, float] = (60.0, 50.0),
    electrode_offset: float = -40.0,
    gate_offset: float = 100.0,
    gate_tip_width: float = 16.0,
    gate_tip_gap: float = 5.0,
    gate_length: float = 50.0,
    gate_cross_section: CrossSectionSpec = "cpw",
    layer_metal: LayerSpec = LAYER.M1_DRAW,
    layer_etch: LayerSpec = LAYER.M1_ETCH,
) -> gf.Component:
    r"""Create a gatemon with contact pads, rectangular hBN and a boxy top gate.

    The upper Nb/Au pad overlaps the island and its lower counterpart overlaps
    ground. Thin contact stems approach each other beneath the island's left
    half, then branch right to the nanotube. The top gate has a rectangular tip
    over the weak link and a right-angle elbow onto exposed M1.
    A rectangular hBN footprint encloses the tube and insulates every
    gate/contact overlap. Al reconnection pads overlap the Nb/Au and M1 pads.

    The contact proportions follow Fig. 1b of
    :cite:`riechertCarbonNanotubeGatemon2025`, with idealized rectangular hBN
    and gate geometry. Register the actual flake and nanotube positions before
    fabrication. ``CNT`` is a native GDS placement path of nominal width, with
    overlap onto both contacts. The weak link belongs in the circuit model and
    is excluded from the PEC extrusions in ``qpdk.tech.LAYER_STACK_GATEMON``.

    Args:
        island_size: Island (width, height) in µm.
        pocket_gap: Gap between the island and the pocket side walls in µm.
        pocket_gap_top: Gap from the island to the readout side of the pocket in µm.
        electrode_size: Nb/Au landing-pad (width, height) in µm.
        electrode_spacing: Gap between the two landing pads in µm.
        lead_width: Width of the Nb/Au stems and contact branches in µm.
        junction_length: Gap between the contact tips in µm.
        junction_width: Width of the nanotube placement trace in µm.
        junction_offset: Horizontal distance from the stems to the weak link in µm.
        nanotube_contact_overlap: Tube overlap onto each contact tip in µm.
        hbn_size: Rectangular hBN footprint (width, height) in µm.
        size_patch: Al contact-reconnection pad (width, height) in µm.
        electrode_offset: Horizontal position of the contact stems relative to the island.
        gate_offset: Horizontal distance from the stems to the M1 gate feed in µm.
        gate_tip_width: Width of the top-gate tip and neck in µm.
        gate_tip_gap: Lateral clearance from hBN to the M1 gate landing in µm.
        gate_length: M1 gate-feed length beyond the pocket in µm.
        gate_cross_section: Cross-section of the gate feed at the cell boundary.
        layer_metal: Layer for M1 metal.
        layer_etch: Layer for the etched pocket.

    Returns:
        Gatemon with readout, gate and junction placement ports.

    Raises:
        ValueError: If dimensions are invalid, pads or gate leave the pocket,
            the nanotube is exposed, or a gate/contact overlap lacks hBN.
    """
    c = gf.Component()
    iw, ih = island_size
    ew, eh = electrode_size
    hw, hh = hbn_size
    xs = _resolve_cross_section(gate_cross_section)
    if (
        min(
            *island_size,
            pocket_gap,
            pocket_gap_top,
            *electrode_size,
            electrode_spacing,
            lead_width,
            junction_length,
            junction_width,
            junction_offset,
            nanotube_contact_overlap,
            *hbn_size,
            *size_patch,
            gate_tip_width,
            gate_tip_gap,
            gate_length,
        )
        <= 0
    ):
        raise ValueError("Gatemon dimensions must be positive")
    if junction_width < 2 * c.kcl.dbu:
        raise ValueError(
            "Nanotube placement width must span at least two database units"
        )
    if junction_width > lead_width or nanotube_contact_overlap > lead_width:
        raise ValueError("Nanotube trace and overlap must fit on the contact tips")
    if junction_length + 2 * lead_width >= electrode_spacing:
        raise ValueError("The contact branches must fit between the electrode pads")
    if lead_width > ew or size_patch[0] > ew or size_patch[1] > 0.85 * eh:
        raise ValueError(
            "Contact leads and reconnection patches must fit the electrodes"
        )
    if abs(electrode_offset) + ew / 2 > iw / 2:
        raise ValueError("The junction electrodes must lie under the island")

    pocket_half_width = iw / 2 + pocket_gap
    gate_x = electrode_offset + gate_offset
    junction_x = electrode_offset + junction_offset
    gate_half_extent = max(
        gate_tip_width / 2,
        *(abs(section.offset) + section.width / 2 for section in xs.get_sections()),
    )
    if gate_offset - xs.width / 2 <= ew / 2:
        raise ValueError("The gate line overlaps the junction electrodes")
    if gate_x + gate_half_extent >= pocket_half_width:
        raise ValueError("The gate line is outside the pocket")

    # The optical image shows the upper pad mostly on the island and the lower pad on ground.
    upper_bottom = -ih / 2 - 0.15 * eh
    lower_top = upper_bottom - electrode_spacing
    pocket_bottom = lower_top - 0.2 * eh
    junction_y = (upper_bottom + lower_top) / 2
    branch_offset = (junction_length + lead_width) / 2
    upper_tip = _snap_coordinate(junction_y + branch_offset - lead_width / 2, c.kcl.dbu)
    lower_tip = _snap_coordinate(junction_y - branch_offset + lead_width / 2, c.kcl.dbu)
    if upper_tip <= lower_tip:
        raise ValueError(
            "The contact tips must stay separated on the database grid; "
            "increase junction_length"
        )
    stem_right = electrode_offset + lead_width / 2
    gate_tip_left = junction_x - gate_tip_width / 2
    if gate_tip_left <= stem_right:
        raise ValueError("The gate tip must clear the left contact stems")
    hbn_left = (stem_right + gate_tip_left) / 2
    gate_landing_x = hbn_left + hw + gate_tip_gap
    if gate_landing_x >= gate_x - xs.width / 2:
        raise ValueError(
            "The hBN footprint and gate landing must fit before the gate line"
        )
    if hbn_left <= -pocket_half_width:
        raise ValueError("The hBN footprint is outside the pocket")
    if junction_y - hh / 2 <= pocket_bottom or junction_y + hh / 2 >= -ih / 2:
        raise ValueError("The hBN footprint must fit between island and ground")

    _add_rect(c, layer_metal, x_center=0, width=iw, y_center=0, height=ih)
    for y0, y1 in ((upper_bottom, upper_bottom + eh), (lower_top - eh, lower_top)):
        _add_rect(
            c,
            LAYER.CNT_CONTACT,
            x_center=electrode_offset,
            width=ew,
            y0=y0,
            y1=y1,
        )
    for y0, y1 in (
        (junction_y + junction_length / 2, upper_bottom),
        (lower_top, junction_y - junction_length / 2),
    ):
        _add_rect(
            c,
            LAYER.CNT_CONTACT,
            x_center=electrode_offset,
            width=lead_width,
            y0=y0,
            y1=y1,
        )
    for sign in (-1, 1):
        _add_rect(
            c,
            LAYER.CNT_CONTACT,
            x0=electrode_offset - lead_width / 2,
            x1=junction_x + lead_width / 2,
            y_center=junction_y + sign * (junction_length + lead_width) / 2,
            height=lead_width,
        )

    nanotube_length = junction_length + 2 * nanotube_contact_overlap
    c.add_path(
        _resolve_layer(LAYER.CNT),
        junction_width,
        [
            (junction_x, junction_y - nanotube_length / 2),
            (junction_x, junction_y + nanotube_length / 2),
        ],
    )
    _add_rect(
        c,
        LAYER.HBN,
        x0=hbn_left,
        x1=hbn_left + hw,
        y_center=junction_y,
        height=hh,
    )
    for y in (-ih / 2 + size_patch[1] / 2, lower_top - eh / 2):
        _add_rect(
            c,
            LAYER.JJ_PATCH,
            x_center=electrode_offset,
            width=size_patch[0],
            y_center=y,
            height=size_patch[1],
        )

    _add_rect(
        c,
        layer_metal,
        x_center=gate_x,
        width=xs.width,
        y0=pocket_bottom,
        y1=junction_y + gate_tip_width / 2,
    )
    _add_rect(
        c,
        layer_metal,
        x0=gate_landing_x,
        x1=gate_x + xs.width / 2,
        y_center=junction_y,
        height=gate_tip_width,
    )
    _add_rect(
        c,
        LAYER.TOP_GATE,
        x0=junction_x - gate_tip_width / 2,
        x1=gate_x + gate_tip_width / 2,
        y_center=junction_y,
        height=gate_tip_width,
    )
    _add_rect(
        c,
        LAYER.TOP_GATE,
        x_center=gate_x,
        width=gate_tip_width,
        y0=pocket_bottom + gate_tip_gap,
        y1=junction_y + gate_tip_width / 2,
    )

    hbn = _layer_region(c, LAYER.HBN)
    tube = _layer_region(c, LAYER.CNT)
    if _has_polygons(
        _boolean_region(tube, hbn, "not", LAYER.CNT, LAYER.HBN, LAYER.CNT),
        LAYER.CNT,
    ):
        raise ValueError("hBN must enclose the entire nanotube")
    gate_overlap = _boolean_region(
        _layer_region(c, LAYER.TOP_GATE),
        _layer_region(c, LAYER.CNT_CONTACT),
        "and",
        LAYER.TOP_GATE,
        LAYER.CNT_CONTACT,
        LAYER.TOP_GATE,
    )
    if _has_polygons(
        _boolean_region(
            gate_overlap, hbn, "not", LAYER.TOP_GATE, LAYER.HBN, LAYER.TOP_GATE
        ),
        LAYER.TOP_GATE,
    ):
        raise ValueError("hBN must insulate every top-gate contact overlap")
    if _has_polygons(
        _boolean_region(
            hbn,
            _layer_region(c, LAYER.JJ_PATCH),
            "and",
            LAYER.HBN,
            LAYER.JJ_PATCH,
            LAYER.HBN,
        ),
        LAYER.HBN,
    ):
        raise ValueError("hBN must leave the reconnection patches exposed")

    pocket = gf.Component()
    _add_rect(
        pocket,
        layer_etch,
        x_center=0,
        width=2 * pocket_half_width,
        y0=pocket_bottom,
        y1=ih / 2 + pocket_gap_top,
    )
    _subtract_draw_from_etch(
        component=c,
        etch_shape=pocket,
        etch_layer=layer_etch,
        draw_layer=layer_metal,
    )
    gate_ref = c.add_ref(straight(length=gate_length, cross_section=xs))
    gate_ref.rotate(-90)
    gate_ref.move((
        gate_x - gate_ref.ports["o1"].x,
        pocket_bottom - gate_ref.ports["o1"].y,
    ))
    gate_port = gate_ref.ports["o2"]
    gate_center = gate_port.center
    gate_orientation = gate_port.orientation
    c.flatten()
    c.add_port(
        name="readout",
        center=(0, ih / 2),
        width=iw,
        orientation=90,
        layer=_resolve_layer(layer_metal),
        port_type="electrical",
    )
    c.add_port(
        name="gate",
        center=gate_center,
        orientation=gate_orientation,
        cross_section=xs,
    )
    c.add_port(
        name="junction",
        center=(junction_x, junction_y),
        width=gf.snap.snap_to_grid(junction_width, grid_factor=2),
        orientation=90,
        layer=_resolve_layer(LAYER.CNT),
        port_type="placement",
    )
    c.info["qubit_type"] = "gatemon"
    return c


@gf.cell(tags=["couplers"])
def gatemon_coupler(
    length: float = 600.0,
    coupling_position: float = 200.0,
    island_width: float = 150.0,
    pocket_gap_top: float = 40.0,
    qubit_side: str = "bottom",
    coupling_capacitance: float = 5.4e-15,
    cross_section: CrossSectionSpec = "cpw",
) -> gf.Component:
    """Return a passing CPW with a capacitive island reference port.

    The qubit port sits at the island edge across the etched gap. Its circuit
    branch represents a lumped capacitance, so no metal spur crosses that gap.
    The capacitance is a nominal circuit estimate, not a layout extraction.

    Args:
        length: Complete CPW length in µm.
        coupling_position: Island center measured from o1 in µm.
        island_width: Width of the island reference plane in µm.
        pocket_gap_top: Clearance from island to the CPW conductor edge in µm.
        qubit_side: Island side of the CPW, bottom or top.
        coupling_capacitance: Nominal mutual capacitance in F for the SAX model.
        cross_section: Cross-section of the passing CPW.

    Returns:
        CPW with o1, o2 and qubit ports.

    Raises:
        ValueError: If the island reference plane lies outside the line.
    """
    if (
        not 0 < coupling_position < length
        or min(island_width, pocket_gap_top) <= 0
        or coupling_capacitance < 0
        or qubit_side not in {"bottom", "top"}
    ):
        raise ValueError("Invalid gatemon coupling reference plane")
    c = gf.Component()
    xs = _resolve_cross_section(cross_section)
    line = c << straight(length=length, cross_section=xs)
    c.add_ports(line.ports)
    side = -1 if qubit_side == "bottom" else 1
    gap = xs.width / 2 + pocket_gap_top
    c.add_port(
        "qubit",
        center=(coupling_position, side * gap),
        width=island_width,
        orientation=270 if side < 0 else 90,
        layer=_resolve_layer(xs.layer),
        port_type="electrical",
    )
    c.info["length"] = length
    c.info["coupling_capacitance"] = coupling_capacitance
    return c


@gf.cell(tags=["junctions"])
def jofet(
    channel_length: float = 0.35,
    channel_width: float = 20.0,
    contact_overlap: float = 1.0,
    contact_length: float = 3.0,
    contact_enclosure: float = 0.5,
    gate_overlap: float = 0.1,
    gate_extension: float = 1.0,
) -> gf.Component:
    r"""Create an intrinsic three-terminal graphene JoFET.

    The graphene mesa runs ``contact_overlap`` under each contact. The top gate
    covers the channel, overlaps each contact by ``gate_overlap`` across the
    ALD film, and extends ``gate_extension`` past the contacts in y. Ports
    ``d``, ``s`` and ``g`` sit on the outer edges of the contacts and the gate.

    Args:
        channel_length: Source-drain spacing :math:`L` in µm.
        channel_width: Graphene channel width :math:`W` in µm.
        contact_overlap: Graphene length under each contact in µm.
        contact_length: Contact length along x in µm.
        contact_enclosure: Contact extension past the graphene edge in y, in µm.
        gate_overlap: Gate overlap onto each contact in µm.
        gate_extension: Gate extension past the contacts in y, in µm.

    Returns:
        Component with electrical ports ``d``, ``s`` and ``g``.

    Raises:
        ValueError: If a dimension is not a positive multiple of 2 nm, or if
            the graphene or the gate does not end on the contacts.
    """
    _check_grid(
        channel_length=channel_length,
        channel_width=channel_width,
        contact_overlap=contact_overlap,
        contact_length=contact_length,
        contact_enclosure=contact_enclosure,
        gate_overlap=gate_overlap,
        gate_extension=gate_extension,
    )
    if contact_overlap >= contact_length:
        raise ValueError("contact_overlap must be shorter than contact_length")
    if gate_overlap >= contact_length:
        raise ValueError("gate_overlap must be shorter than contact_length")

    c = gf.Component()
    x_channel = channel_length / 2
    x_edge = x_channel + contact_length
    x_gate = x_channel + gate_overlap
    y_graphene = channel_width / 2
    y_contact = y_graphene + contact_enclosure
    y_edge = y_contact + gate_extension

    _add_rect(
        c,
        LAYER.GRAPHENE,
        x_center=0,
        width=2 * (x_channel + contact_overlap),
        y0=-y_graphene,
        y1=y_graphene,
    )
    for sign in (-1, 1):
        _add_rect(
            c,
            LAYER.GRAPHENE_CONTACT,
            x0=min(sign * x_channel, sign * x_edge),
            x1=max(sign * x_channel, sign * x_edge),
            y0=-y_contact,
            y1=y_contact,
        )
    _add_rect(c, LAYER.TOP_GATE, x_center=0, width=2 * x_gate, y0=-y_edge, y1=y_edge)

    for name, sign in (("d", 1), ("s", -1)):
        c.add_port(
            name,
            center=(sign * x_edge, 0),
            width=2 * y_contact,
            orientation=0 if sign > 0 else 180,
            layer=_resolve_layer(LAYER.GRAPHENE_CONTACT),
            port_type="electrical",
        )
    c.add_port(
        "g",
        center=(0, y_edge),
        width=2 * x_gate,
        orientation=90,
        layer=_resolve_layer(LAYER.TOP_GATE),
        port_type="electrical",
    )
    c.info["channel_length"] = channel_length
    c.info["channel_width"] = channel_width
    return c


@gf.cell(tags=["junctions"])
def jofet_gate_access(
    access_length: float = 10.0,
    sd_access_width: float = 5.0,
    gate_neck_length: float = 2.0,
    gate_access_width: float = 2.0,
    channel_length: float = 0.35,
    channel_width: float = 20.0,
    contact_overlap: float = 1.0,
    contact_length: float = 3.0,
    contact_enclosure: float = 0.5,
    gate_overlap: float = 0.1,
    gate_extension: float = 1.0,
) -> gf.Component:
    r"""Create a graphene JoFET with source, drain and gate access leads.

    Source and drain leads run ``access_length`` outwards from the contacts in
    the contact metal. The gate keeps its finger width for
    ``gate_neck_length`` past the device, then widens to ``gate_access_width``
    for the rest of ``access_length``. The ports sit at the lead ends, so this
    cell bounds the device with its feed parasitics.

    Args:
        access_length: Lead length beyond the device in µm.
        sd_access_width: Source and drain lead width in µm.
        gate_neck_length: Length of the narrow gate section in µm.
        gate_access_width: Width of the wide gate lead in µm.
        channel_length: Source-drain spacing :math:`L` in µm.
        channel_width: Graphene channel width :math:`W` in µm.
        contact_overlap: Graphene length under each contact in µm.
        contact_length: Contact length along x in µm.
        contact_enclosure: Contact extension past the graphene edge in y, in µm.
        gate_overlap: Gate overlap onto each contact in µm.
        gate_extension: Gate extension past the contacts in y, in µm.

    Returns:
        Component with electrical ports ``d``, ``s`` and ``g``.

    Raises:
        ValueError: If a dimension is not a positive multiple of 2 nm, a lead is
            wider than its contact, the gate lead extends past the signal ports,
            or the neck is not shorter than the lead.
    """
    _check_grid(
        access_length=access_length,
        sd_access_width=sd_access_width,
        gate_neck_length=gate_neck_length,
        gate_access_width=gate_access_width,
    )
    c = gf.Component()
    device = c.add_ref(
        jofet(
            channel_length=channel_length,
            channel_width=channel_width,
            contact_overlap=contact_overlap,
            contact_length=contact_length,
            contact_enclosure=contact_enclosure,
            gate_overlap=gate_overlap,
            gate_extension=gate_extension,
        )
    )
    drain, gate = device.ports["d"], device.ports["g"]
    if sd_access_width > drain.width:
        raise ValueError("sd_access_width must not exceed the contact width")
    if gate_neck_length >= access_length:
        raise ValueError("gate_neck_length must be shorter than access_length")

    x_edge, y_edge = drain.center[0], gate.center[1]
    x_out, y_out = x_edge + access_length, y_edge + access_length
    if _dbu(gate_access_width) > _dbu(2 * x_out):
        raise ValueError(
            "gate_access_width must keep both signal ports at the cell boundary"
        )
    for sign in (-1, 1):
        _add_rect(
            c,
            LAYER.GRAPHENE_CONTACT,
            x0=min(sign * x_edge, sign * x_out),
            x1=max(sign * x_edge, sign * x_out),
            y_center=0,
            height=sd_access_width,
        )
    y_neck = y_edge + gate_neck_length
    _add_rect(c, LAYER.TOP_GATE, x_center=0, width=gate.width, y0=y_edge, y1=y_neck)
    _add_rect(
        c, LAYER.TOP_GATE, x_center=0, width=gate_access_width, y0=y_neck, y1=y_out
    )

    for name, sign in (("d", 1), ("s", -1)):
        c.add_port(
            name,
            center=(sign * x_out, 0),
            width=sd_access_width,
            orientation=0 if sign > 0 else 180,
            layer=_resolve_layer(LAYER.GRAPHENE_CONTACT),
            port_type="electrical",
        )
    c.add_port(
        "g",
        center=(0, y_out),
        width=gate_access_width,
        orientation=90,
        layer=_resolve_layer(LAYER.TOP_GATE),
        port_type="electrical",
    )
    device_info = {
        key: device.cell.info[key] for key in ("channel_length", "channel_width")
    }
    # The leads join the device ports with drawn metal, so no instance carries
    # the cell ports. Flatten the device to make the cell a netlist leaf.
    c.flatten()
    for key, value in device_info.items():
        c.info[key] = value
    return c


@gf.cell(tags=["junctions"])
def jofet_dc_witness(
    pad_size: float = 100.0,
    pad_offset: float = 200.0,
    sd_lead_width: float = 5.0,
    gate_lead_width: float = 2.0,
    kelvin: bool = True,
    sense_width: float = 2.0,
    sense_tap_offset: float = 20.0,
) -> gf.Component:
    r"""Create a graphene JoFET with access leads, routed to DC probe pads.

    Pads ``s``, ``d`` and ``g`` sit ``pad_offset`` from the device centre at
    -x, +x and +y. Source and drain pads are in the contact metal and the gate
    pad in the gate metal. With ``kelvin=True``, two sense taps branch off the
    source and drain leads ``sense_tap_offset`` beyond the
    :func:`jofet_gate_access` ports and run to pads ``sense_s`` and
    ``sense_d`` at :math:`(\mp d, -d)`, with :math:`d` = ``pad_offset``. The
    taps are four-wire wiring, so the device stays three-terminal. The voltage
    they sense includes the access leads up to the taps.

    Nothing is drawn over the :func:`jofet_gate_access` cell, so a witness
    measures the same device that cell bounds.

    Args:
        pad_size: Square pad side in µm.
        pad_offset: Distance of the pad centres from the device centre in µm.
        sd_lead_width: Source and drain lead width in µm, also used for the
            access leads.
        gate_lead_width: Gate lead width in µm, also used for the wide gate
            access lead.
        kelvin: Add the two sense taps and their pads.
        sense_width: Sense-tap width in µm.
        sense_tap_offset: Tap distance beyond the access-lead ends in µm.

    Returns:
        Component with electrical ports ``d``, ``s`` and ``g`` at the outer pad
        edges and, with ``kelvin``, ``sense_d`` and ``sense_s``.

    Raises:
        ValueError: If a dimension is not a positive multiple of 2 nm, or a pad
            is narrower than its lead or overlaps the access leads, another
            pad or, with ``kelvin``, a tap.
    """
    _check_grid(
        pad_size=pad_size,
        pad_offset=pad_offset,
        sd_lead_width=sd_lead_width,
        gate_lead_width=gate_lead_width,
        sense_width=sense_width,
        sense_tap_offset=sense_tap_offset,
    )
    if pad_size < max(sd_lead_width, gate_lead_width, sense_width if kelvin else 0):
        raise ValueError("pad_size must be at least the width of each connected lead")
    c = gf.Component()
    device = c.add_ref(
        jofet_gate_access(
            sd_access_width=sd_lead_width, gate_access_width=gate_lead_width
        )
    )
    x_device = device.ports["d"].center[0]
    y_device = device.ports["g"].center[1]
    half = pad_size / 2
    x_pad = pad_offset - half
    x_tap = x_device + sense_tap_offset
    # Without taps, a pad only has to clear the access lead it continues.
    x_clear = x_device
    if kelvin:
        if sense_tap_offset < sense_width / 2:
            raise ValueError("The sense taps must start beyond the access leads")
        x_clear = x_tap + sense_width / 2
    # Compare on the database grid, where float sums of exact inputs can land
    # either side of a touching edge.
    if pad_size >= pad_offset or _dbu(x_pad) <= _dbu(x_clear):
        raise ValueError("The pads must clear the device, the taps and each other")
    if _dbu(y_device) >= _dbu(x_pad):
        raise ValueError("The gate pad overlaps the device")

    for sign in (-1, 1):
        _add_rect(
            c,
            LAYER.GRAPHENE_CONTACT,
            x0=min(sign * x_device, sign * x_pad),
            x1=max(sign * x_device, sign * x_pad),
            y_center=0,
            height=sd_lead_width,
        )
        if kelvin:
            _add_rect(
                c,
                LAYER.GRAPHENE_CONTACT,
                x_center=sign * x_tap,
                width=sense_width,
                y0=-pad_offset - sense_width / 2,
                y1=0,
            )
            _add_rect(
                c,
                LAYER.GRAPHENE_CONTACT,
                x0=min(sign * (x_tap - sense_width / 2), sign * x_pad),
                x1=max(sign * (x_tap - sense_width / 2), sign * x_pad),
                y_center=-pad_offset,
                height=sense_width,
            )
    _add_rect(
        c, LAYER.TOP_GATE, x_center=0, width=gate_lead_width, y0=y_device, y1=x_pad
    )

    pads = {
        "d": ((pad_offset, 0.0), LAYER.GRAPHENE_CONTACT, 0),
        "s": ((-pad_offset, 0.0), LAYER.GRAPHENE_CONTACT, 180),
        "g": ((0.0, pad_offset), LAYER.TOP_GATE, 90),
    }
    if kelvin:
        pads["sense_d"] = ((pad_offset, -pad_offset), LAYER.GRAPHENE_CONTACT, 0)
        pads["sense_s"] = ((-pad_offset, -pad_offset), LAYER.GRAPHENE_CONTACT, 180)
    for name, ((x, y), layer, orientation) in pads.items():
        _add_rect(c, layer, x_center=x, width=pad_size, y_center=y, height=pad_size)
        edge = {0: (x + half, y), 180: (x - half, y), 90: (x, y + half)}
        c.add_port(
            name,
            center=edge[orientation],
            width=pad_size,
            orientation=orientation,
            layer=_resolve_layer(layer),
            port_type="electrical",
        )
    device_info = {
        key: device.cell.info[key] for key in ("channel_length", "channel_width")
    }
    # The leads join the device ports with drawn metal, so no instance carries
    # the cell ports. Flatten the device to make the cell a netlist leaf.
    c.flatten()
    for key, value in device_info.items():
        c.info[key] = value
    return c
