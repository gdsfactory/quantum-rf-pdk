"""Tests for the graphene JoFET cells and layer stack.

Dimensions are compared exactly in database units (1 nm): every vertex is
placed on the grid, so any deviation is a bug. The property tests draw every
dimension as an integer number of nm in 2 nm steps.
"""

from typing import Any, cast

import gdsfactory as gf
import pytest
from gdsfactory._gdsf import kernel
from gdsfactory.component import Component
from gdsfactory.port import Port
from gdsfactory.technology import DerivedLayer
from gdsfactory.typings import LayerSpec
from hypothesis import given, settings, strategies as st

from qpdk import PDK
from qpdk.cells.jofet import jofet, jofet_dc_witness, jofet_gate_access
from qpdk.samples.jofet_switch_branch import TERMINALS, jofet_switch_branch
from qpdk.tech import (
    LAYER,
    LAYER_STACK_JOFET,
    get_jofet_layer_stack,
    get_level_geometry,
)

PDK.activate()

DBU = 0.001
CHANNEL_LENGTH = 350
CHANNEL_WIDTH = 20_000
CONTACT_OVERLAP = 1_000
GATE_OVERLAP = 100
T_ALD = 30
PROPERTY_SETTINGS = settings(max_examples=25, deadline=None)

CELLS = {
    "jofet": jofet,
    "jofet_gate_access": jofet_gate_access,
    "jofet_dc_witness": jofet_dc_witness,
}


def _box_region(x0: int, y0: int, x1: int, y1: int) -> kernel.Region:
    """Return a box region from database-unit bounds."""
    return kernel.Region([kernel.Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])])


def _region(c: Component, layer: LayerSpec) -> kernel.Region:
    """Merged region of ``layer`` in ``c``, hierarchy flattened."""
    layer_tuple = gf.get_layer_tuple(layer)
    dbu = float(c.kcl.dbu)
    region = kernel.Region()
    polygons = c.get_polygons(by="tuple").get(layer_tuple, [])
    for polygon in polygons:
        points = [(round(float(x) / dbu), round(float(y) / dbu)) for x, y in polygon]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        if len(points) >= 3:
            region.insert(kernel.Polygon(points))
    return region.merged()


def _probe(port: Port, *, inward: bool) -> kernel.Region:
    """A 2 nm box just inside (or just outside) the port edge, at its centre."""
    x, y = round(port.center[0] / DBU), round(port.center[1] / DBU)
    dx, dy = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}[
        round(port.orientation) % 360
    ]
    s = -1 if inward else 1
    cx, cy = x + s * dx, y + s * dy
    return _box_region(
        min(x, cx) - abs(dy),
        min(y, cy) - abs(dx),
        max(x, cx) + abs(dy),
        max(y, cy) + abs(dx),
    )


def _polygon_index(r: kernel.Region, port: Port) -> int:
    """Index of the merged polygon of ``r`` that the port's inward probe hits."""
    probe = _probe(port, inward=True)
    hits = [
        i
        for i, polygon in enumerate(r.each())
        if not (kernel.Region([polygon]) & probe).is_empty()
    ]
    assert len(hits) == 1, f"port {port.name} touches {len(hits)} polygons"
    return hits[0]


def _port_layer(name: str) -> tuple[int, int]:
    """Return the drawn layer of the JoFET terminal called ``name``."""
    return gf.get_layer_tuple(LAYER.TOP_GATE if name == "g" else LAYER.GRAPHENE_CONTACT)


def test_jofet_dimensions() -> None:
    """Channel, graphene, gate and overlap dimensions in database units."""
    c = jofet()
    contacts = _region(c, LAYER.GRAPHENE_CONTACT)
    assert contacts.count() == 2
    left, right = sorted(
        (p.bounding_box() for p in contacts.each()), key=lambda b: b.left
    )
    assert right.left - left.right == CHANNEL_LENGTH

    graphene = _region(c, LAYER.GRAPHENE).bbox()
    assert graphene.height() == CHANNEL_WIDTH
    assert graphene.width() == CHANNEL_LENGTH + 2 * CONTACT_OVERLAP

    gate = _region(c, LAYER.TOP_GATE)
    assert gate.bbox().width() == CHANNEL_LENGTH + 2 * GATE_OVERLAP
    overlap = gate & contacts
    assert overlap.count() == 2
    assert all(p.bounding_box().width() == GATE_OVERLAP for p in overlap.each())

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
        assert tuple(port.layer) == layer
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
    """Cells and their circuit interface agree on the d, s, g terminal order."""
    c = CELLS[name]()
    assert [p.name for p in c.ports] == ["d", "s", "g"]
    circuit = c.get_circuit()
    ports = cast("list[dict[str, str]]", circuit["interface"])
    assert [p["name"] for p in ports] == ["d", "s", "g"]


def _nm(lo: int, hi: int) -> st.SearchStrategy[int]:
    """Lengths from ``lo`` to ``hi`` nm in 2 nm steps."""
    return st.integers(lo // 2, hi // 2).map(lambda k: 2 * k)


def _below(limit: int) -> st.SearchStrategy[int]:
    """Lengths under ``limit`` nm, often the largest one 2 nm short of it."""
    return st.one_of(st.just(limit - 2), _nm(2, limit - 2))


@st.composite
def _jofet_nm(draw: st.DrawFn) -> dict[str, int]:
    """Valid :func:`jofet` dimensions in nm, often at the overlap limits."""
    contact_length = draw(_nm(4, 5_000))
    return {
        "channel_length": draw(_nm(2, 2_000)),
        "channel_width": draw(_nm(2, 40_000)),
        "contact_overlap": draw(_below(contact_length)),
        "contact_length": contact_length,
        "contact_enclosure": draw(_nm(2, 2_000)),
        "gate_overlap": draw(_below(contact_length)),
        "gate_extension": draw(_nm(2, 2_000)),
    }


def _um(**nm: int) -> dict[str, Any]:
    """Return ``nm`` dimensions converted to micrometres."""
    return {name: value * DBU for name, value in nm.items()}


def _assert_device(c: Component, dims: dict[str, int]) -> None:
    """Drawn gap, graphene and gate overlap match ``dims``; terminals stay apart."""
    contacts = _region(c, LAYER.GRAPHENE_CONTACT)
    assert contacts.count() == 2
    left, right = sorted(
        (p.bounding_box() for p in contacts.each()), key=lambda b: b.left
    )
    assert right.left - left.right == dims["channel_length"]

    graphene = _region(c, LAYER.GRAPHENE).bbox()
    assert graphene.height() == dims["channel_width"]
    assert graphene.width() == dims["channel_length"] + 2 * dims["contact_overlap"]

    overlap = _region(c, LAYER.TOP_GATE) & contacts
    assert overlap.count() == 2
    assert all(p.bounding_box().width() == dims["gate_overlap"] for p in overlap.each())

    assert _polygon_index(contacts, c.ports["d"]) != _polygon_index(
        contacts, c.ports["s"]
    )


def _assert_ports_on_leads(c: Component) -> None:
    """Assert each port has metal on its inward probe and none outside."""
    for port in c.ports:
        r = _region(c, _port_layer(port.name))
        assert not (r & _probe(port, inward=True)).is_empty(), port.name
        assert (r & _probe(port, inward=False)).is_empty(), port.name
    _polygon_index(_region(c, LAYER.TOP_GATE), c.ports["g"])


@given(dims=_jofet_nm())
@PROPERTY_SETTINGS
def test_jofet_properties(dims: dict[str, int]) -> None:
    """Gap and overlaps follow the inputs and each port lands on its lead."""
    c = jofet(**_um(**dims))
    _assert_device(c, dims)
    _assert_ports_on_leads(c)


@given(data=st.data())
@PROPERTY_SETTINGS
def test_gate_access_properties(data: st.DataObject) -> None:
    """Leads up to the contact width keep the device and land on their ports."""
    dims = {
        "channel_length": data.draw(_nm(2, 2_000)),
        "contact_overlap": CONTACT_OVERLAP,
        "channel_width": CHANNEL_WIDTH,
        "gate_overlap": data.draw(_below(3_000)),
    }
    access_length = data.draw(_nm(4, 20_000))
    gate_width_max = dims["channel_length"] + 2 * (3_000 + access_length)
    leads = {
        "access_length": access_length,
        # The default contact is 21 µm wide.
        "sd_access_width": data.draw(st.one_of(st.just(21_000), _nm(2, 21_000))),
        "gate_neck_length": data.draw(_below(access_length)),
        "gate_access_width": data.draw(
            st.one_of(st.just(gate_width_max), _nm(2, gate_width_max))
        ),
    }
    channel = {k: dims[k] for k in ("channel_length", "gate_overlap")}
    c = jofet_gate_access(**_um(**leads, **channel))
    _assert_device(c, dims)
    _assert_ports_on_leads(c)
    assert c.ports["d"].width == pytest.approx(leads["sd_access_width"] * DBU)
    assert c.ports["g"].width == pytest.approx(leads["gate_access_width"] * DBU)


@given(
    kelvin=st.booleans(),
    pad_size=_nm(2, 150_000),
    sd_lead_width=st.one_of(st.just(21_000), _nm(2, 21_000)),
    gate_lead_width=_nm(2, 20_000),
    margin=st.one_of(st.just(0), _nm(0, 50_000)),
)
@PROPERTY_SETTINGS
def test_witness_properties(
    kelvin: bool, pad_size: int, sd_lead_width: int, gate_lead_width: int, margin: int
) -> None:
    """Pads at and near the clearance limit; each sense pad joins only its force pad."""
    pad_size = max(pad_size, sd_lead_width, gate_lead_width, 2_000 if kelvin else 0)
    leads = _um(sd_lead_width=sd_lead_width, gate_lead_width=gate_lead_width)
    access = jofet_gate_access(
        sd_access_width=leads["sd_lead_width"],
        gate_access_width=leads["gate_lead_width"],
    )
    x_device = round(access.ports["d"].center[0] / DBU)
    y_device = round(access.ports["g"].center[1] / DBU)
    # Default taps: 2 µm wide, 20 µm beyond the access leads.
    x_clear = x_device + (20_000 + 1_000 if kelvin else 0)
    half = pad_size // 2
    limit = max(pad_size, x_clear + half, y_device + half)
    first = limit + 2 - limit % 2  # smallest valid pad_offset on the 2 nm grid
    with pytest.raises(ValueError, match="pad"):
        jofet_dc_witness(
            kelvin=kelvin, **_um(pad_size=pad_size, pad_offset=first - 2), **leads
        )

    c = jofet_dc_witness(
        kelvin=kelvin, **_um(pad_size=pad_size, pad_offset=first + margin), **leads
    )
    sense = ["sense_d", "sense_s"] if kelvin else []
    assert [p.name for p in c.ports] == ["d", "s", "g", *sense]
    _assert_ports_on_leads(c)
    contacts = _region(c, LAYER.GRAPHENE_CONTACT)
    assert contacts.count() == 2
    force = {t: _polygon_index(contacts, c.ports[t]) for t in ("d", "s")}
    assert force["d"] != force["s"]
    for terminal in sense:
        assert _polygon_index(contacts, c.ports[terminal]) == force[terminal[-1]]


def test_witness_matches_gate_access_inside_its_box() -> None:
    """Inside the gate-access bounding box, the witness draws nothing extra."""
    witness, access = jofet_dc_witness(), jofet_gate_access()
    bounds = access.dbbox()
    to_dbu = access.kcl.to_dbu
    box = _box_region(
        round(to_dbu(bounds.left)),
        round(to_dbu(bounds.bottom)),
        round(to_dbu(bounds.right)),
        round(to_dbu(bounds.top)),
    )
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
    """Off-grid, non-positive or overlapping dimensions are rejected."""
    with pytest.raises(ValueError, match=match):
        jofet(**kwargs)


def test_gate_access_limits() -> None:
    """A lead may be as wide as its contact but not wider."""
    jofet_gate_access(sd_access_width=21.0)
    with pytest.raises(ValueError, match="sd_access_width"):
        jofet_gate_access(sd_access_width=21.002)
    with pytest.raises(ValueError, match="gate_neck_length"):
        jofet_gate_access(gate_neck_length=10.0)
    jofet_gate_access(gate_access_width=26.35)
    with pytest.raises(ValueError, match="gate_access_width"):
        jofet_gate_access(gate_access_width=26.352)


def test_witness_limits() -> None:
    """The taps start beyond the access leads and the pads clear the device."""
    jofet_dc_witness(sense_width=4.0, sense_tap_offset=2.0)
    with pytest.raises(ValueError, match="sense taps"):
        jofet_dc_witness(sense_width=4.0, sense_tap_offset=1.998)
    with pytest.raises(ValueError, match="pads"):
        jofet_dc_witness(pad_size=200.0)
    jofet_dc_witness(pad_size=5.0)
    with pytest.raises(ValueError, match="pad_size"):
        jofet_dc_witness(pad_size=4.998)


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


def test_gate_stem_scales_clearance_to_database_units() -> None:
    """The gate stem grows by the clearance in the stack's database units."""
    stack = get_jofet_layer_stack(dbu=0.002)
    stem = stack.layers["TopGateChannel"].layer
    assert isinstance(stem, DerivedLayer)
    c = jofet_gate_access()
    contacts = _region(c, LAYER.GRAPHENE_CONTACT)
    geometry = get_level_geometry(c, stack.layers["TopGateChannel"])
    channel = _region(geometry, LAYER.TOP_GATE) & _box_region(-350, -100, 350, 100)
    assert channel.separation_check(contacts, 15).is_empty()
    assert not channel.separation_check(contacts, 16).is_empty()


def test_extruded_gate_clears_contacts() -> None:
    """The low gate level keeps at least t_ALD from the contacts, laterally and in z."""
    level = LAYER_STACK_JOFET.layers["TopGateChannel"]
    assert isinstance(level.layer, DerivedLayer)
    c = jofet_gate_access()
    geometry = get_level_geometry(c, level)
    low = _region(geometry, LAYER.TOP_GATE)
    contacts = _region(c, LAYER.GRAPHENE_CONTACT)
    assert not low.is_empty()
    assert (low & contacts).is_empty()
    assert low.separation_check(contacts, T_ALD).is_empty()
    # Across the channel, the low gate stops t_ALD short of each contact.
    channel = _box_region(-CHANNEL_LENGTH, -100, CHANNEL_LENGTH, 100)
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


def test_switch_branch_terminal_map() -> None:
    """Signal pads land on separate contact conductors and the gate on its own metal."""
    c = jofet_switch_branch()
    assert [p.name for p in c.ports] == list(TERMINALS)
    contacts = _region(c, LAYER.GRAPHENE_CONTACT)
    signal_in, signal_out = (
        _polygon_index(contacts, c.ports[name]) for name in ("signal_in", "signal_out")
    )
    assert signal_in != signal_out
    _polygon_index(_region(c, LAYER.TOP_GATE), c.ports["gate_bias"])
    assert c.ports["signal_in"].center[0] < 0 < c.ports["signal_out"].center[0]
    # Mirrored in x, the drain sits at -x: signal_in carries d.
    witness = jofet_dc_witness(kelvin=False)
    assert c.ports["signal_in"].center[0] == -witness.ports["d"].center[0]
