"""Tests for the graphene JoFET cells and layer stack.

Dimensions are compared exactly in database units (1 nm): every vertex is
placed on the grid, so any deviation is a bug.
"""

from typing import cast

import gdsfactory as gf
import klayout.db as kdb
import pytest
from gdsfactory.component import Component
from gdsfactory.port import Port
from gdsfactory.technology import DerivedLayer

from qpdk import PDK
from qpdk.cells.jofet import jofet, jofet_dc_witness, jofet_gate_access
from qpdk.tech import LAYER, LAYER_STACK_JOFET

PDK.activate()

DBU = 0.001
CHANNEL_LENGTH = 350
CHANNEL_WIDTH = 20_000
CONTACT_OVERLAP = 1_000
GATE_OVERLAP = 100
T_ALD = 30

CELLS = {
    "jofet": jofet,
    "jofet_gate_access": jofet_gate_access,
    "jofet_dc_witness": jofet_dc_witness,
}


def _region(c: Component, layer: tuple[int, int]) -> kdb.Region:
    """Merged region of ``layer`` in ``c``, hierarchy flattened."""
    return kdb.Region(c.begin_shapes_rec(c.kcl.layout.layer(*layer))).merged()


def _probe(port: Port, *, inward: bool) -> kdb.Region:
    """A 2 nm box just inside (or just outside) the port edge, at its centre."""
    x, y = round(port.center[0] / DBU), round(port.center[1] / DBU)
    dx, dy = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}[
        round(port.orientation) % 360
    ]
    s = -1 if inward else 1
    cx, cy = x + s * dx, y + s * dy
    box = kdb.Box(min(x, cx), min(y, cy), max(x, cx), max(y, cy))
    return kdb.Region(box.enlarged(abs(dy), abs(dx)))


def _polygon_index(r: kdb.Region, port: Port) -> int:
    """Index of the merged polygon of ``r`` that the port's inward probe hits."""
    probe = _probe(port, inward=True)
    hits = [
        i
        for i, polygon in enumerate(r.each())
        if not (kdb.Region(polygon) & probe).is_empty()
    ]
    assert len(hits) == 1, f"port {port.name} touches {len(hits)} polygons"
    return hits[0]


def _port_layer(name: str) -> tuple[int, int]:
    return LAYER.TOP_GATE if name == "g" else LAYER.GRAPHENE_CONTACT


def test_jofet_dimensions() -> None:
    """Channel, graphene, gate and overlap dimensions in database units."""
    c = jofet()
    contacts = _region(c, LAYER.GRAPHENE_CONTACT)
    assert contacts.count() == 2
    left, right = sorted((p.bbox() for p in contacts.each()), key=lambda b: b.left)
    assert right.left - left.right == CHANNEL_LENGTH

    graphene = _region(c, LAYER.GRAPHENE).bbox()
    assert graphene.height() == CHANNEL_WIDTH
    assert graphene.width() == CHANNEL_LENGTH + 2 * CONTACT_OVERLAP

    gate = _region(c, LAYER.TOP_GATE)
    assert gate.bbox().width() == CHANNEL_LENGTH + 2 * GATE_OVERLAP
    overlap = gate & contacts
    assert overlap.count() == 2
    assert all(p.bbox().width() == GATE_OVERLAP for p in overlap.each())

    assert c.info["channel_length"] == pytest.approx(CHANNEL_LENGTH * DBU)
    assert c.info["channel_width"] == pytest.approx(CHANNEL_WIDTH * DBU)


@pytest.mark.parametrize("name", CELLS)
def test_terminals_are_distinct_conductors(name: str) -> None:
    """Source and drain are separate contact polygons and the gate is its own metal."""
    c = CELLS[name]()
    contacts = _region(c, LAYER.GRAPHENE_CONTACT)
    assert _polygon_index(contacts, c.ports["d"]) != _polygon_index(
        contacts, c.ports["s"]
    )
    _polygon_index(_region(c, LAYER.TOP_GATE), c.ports["g"])
    if name == "jofet_dc_witness":
        for terminal in ("d", "s"):
            assert _polygon_index(contacts, c.ports[terminal]) == _polygon_index(
                contacts, c.ports[f"sense_{terminal}"]
            )


@pytest.mark.parametrize("name", CELLS)
def test_ports_on_drawn_lead_edges(name: str) -> None:
    """Each port sits on the outer edge of its lead: metal inside, none outside."""
    c = CELLS[name]()
    for port in c.ports:
        layer = _port_layer(port.name)
        assert port.layer == c.kcl.layout.layer(*layer)
        assert port.port_type == "electrical"
        r = _region(c, layer)
        assert not (r & _probe(port, inward=True)).is_empty(), port.name
        assert (r & _probe(port, inward=False)).is_empty(), port.name


@pytest.mark.parametrize("name", ["jofet", "jofet_gate_access"])
def test_ports_on_cell_boundary(name: str) -> None:
    """The ports of the extractable cells lie on the bounding box."""
    c = CELLS[name]()
    box = c.dbbox()
    edge = {0: box.right, 180: box.left, 90: box.top}
    for port in c.ports:
        orientation = round(port.orientation)
        coordinate = port.center[0] if orientation in {0, 180} else port.center[1]
        assert coordinate == pytest.approx(edge[orientation]), port.name


@pytest.mark.parametrize("name", ["jofet", "jofet_gate_access"])
def test_terminal_order(name: str) -> None:
    """Cells and their schematic agree on the d, s, g terminal order."""
    c = CELLS[name]()
    assert [p.name for p in c.ports] == ["d", "s", "g"]
    schematic = gf.kcl.factories[name].get_schematic()
    ports = cast("list[dict[str, str]]", schematic.info["ports"])
    assert [p["name"] for p in ports] == ["d", "s", "g"]


def test_witness_matches_gate_access_inside_its_box() -> None:
    """Inside the gate-access bounding box, the witness draws nothing extra."""
    witness, access = jofet_dc_witness(), jofet_gate_access()
    box = kdb.Region(access.ibbox())
    for layer in (LAYER.GRAPHENE, LAYER.GRAPHENE_CONTACT, LAYER.TOP_GATE):
        assert (
            (_region(witness, layer) & box) ^ (_region(access, layer) & box)
        ).is_empty(), layer


def test_witness_without_kelvin() -> None:
    """``kelvin=False`` drops the sense taps and their pads."""
    c = jofet_dc_witness(kelvin=False)
    assert [p.name for p in c.ports] == ["d", "s", "g"]
    assert _region(c, LAYER.GRAPHENE_CONTACT).count() == 2
    # Without taps, the tap offset is not checked.
    jofet_dc_witness(kelvin=False, sense_width=4.0, sense_tap_offset=1.0)
    # Without taps, the pads only have to clear the access leads.
    small = jofet_dc_witness(kelvin=False, pad_size=50.0, pad_offset=55.0)
    assert _region(small, LAYER.GRAPHENE_CONTACT).count() == 2
    with pytest.raises(ValueError, match="pads"):
        jofet_dc_witness(kelvin=True, pad_size=50.0, pad_offset=55.0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"channel_length": 0.351}, "2 nm"),
        ({"gate_overlap": 0}, "positive"),
        ({"contact_overlap": 3.0}, "contact_overlap"),
        ({"gate_overlap": 3.0}, "gate_overlap"),
    ],
)
def test_jofet_rejects_invalid_dimensions(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        jofet(**kwargs)


def test_gate_access_limits() -> None:
    """A lead may be as wide as its contact but not wider."""
    jofet_gate_access(sd_access_width=21.0)
    with pytest.raises(ValueError, match="sd_access_width"):
        jofet_gate_access(sd_access_width=21.002)
    with pytest.raises(ValueError, match="gate_neck_length"):
        jofet_gate_access(gate_neck_length=10.0)


def test_witness_limits() -> None:
    """The taps start beyond the access leads and the pads clear the device."""
    jofet_dc_witness(sense_width=4.0, sense_tap_offset=2.0)
    with pytest.raises(ValueError, match="sense taps"):
        jofet_dc_witness(sense_width=4.0, sense_tap_offset=1.998)
    with pytest.raises(ValueError, match="pads"):
        jofet_dc_witness(pad_size=200.0)


def test_check_detects_a_channel_short() -> None:
    """Negative control: a contact-metal bridge across the channel is caught."""
    good = jofet()
    bad = Component()
    bad.add_ref(good)
    bad.add_polygon(
        [(-0.2, -1), (0.2, -1), (0.2, 1), (-0.2, 1)], layer=LAYER.GRAPHENE_CONTACT
    )
    bad.add_ports(good.ports)
    contacts = _region(bad, LAYER.GRAPHENE_CONTACT)
    assert _polygon_index(contacts, bad.ports["d"]) == _polygon_index(
        contacts, bad.ports["s"]
    )


def test_extruded_gate_clears_contacts() -> None:
    """The low gate level keeps at least t_ALD from the contacts, laterally and in z."""
    level = LAYER_STACK_JOFET.layers["TopGateChannel"]
    assert isinstance(level.layer, DerivedLayer)
    c = jofet_gate_access()
    low = level.layer.get_shapes(c).merged()
    contacts = _region(c, LAYER.GRAPHENE_CONTACT)
    assert not low.is_empty()
    assert (low & contacts).is_empty()
    assert low.separation_check(contacts, T_ALD).is_empty()
    # Across the channel, the low gate stops t_ALD short of each contact.
    channel = kdb.Region(kdb.Box(-CHANNEL_LENGTH, -100, CHANNEL_LENGTH, 100))
    assert (low & channel).bbox().width() == CHANNEL_LENGTH - 2 * T_ALD

    contact = LAYER_STACK_JOFET.layers["GrapheneContact"]
    top = LAYER_STACK_JOFET.layers["TopGate"]
    assert top.zmin - (contact.zmin + contact.thickness) == pytest.approx(T_ALD * DBU)
    assert level.zmin + level.thickness == pytest.approx(top.zmin)
    assert level.zmin == pytest.approx(0.032)


def test_stack_planar_order() -> None:
    """Oxide ends at z = 0 on the substrate and the gate dielectric meets the gate."""
    stack = LAYER_STACK_JOFET.layers
    oxide, substrate = stack["Oxide"], stack["Substrate"]
    assert oxide.zmin + oxide.thickness == pytest.approx(0)
    assert substrate.zmin + substrate.thickness == pytest.approx(oxide.zmin)
    dielectric = stack["GateOxide"]
    assert dielectric.zmin + dielectric.thickness == pytest.approx(
        stack["TopGate"].zmin
    )
    assert dielectric.mesh_order > stack["GrapheneContact"].mesh_order
    assert all(
        getattr(level.layer, "layer", None) != LAYER.GRAPHENE
        for level in stack.values()
    )
