"""Tests for the gatemon qubit cell."""

import gdsfactory as gf
import hypothesis.strategies as st
import pytest
from gdsfactory._gdsf import kernel
from gdsfactory.typings import LayerSpec
from hypothesis import given, settings

from qpdk import PDK
from qpdk.cells.gatemon import gatemon, gatemon_coupler
from qpdk.cells.waveguides import straight
from qpdk.tech import LAYER

PDK.activate()


def _box_region(x0: int, y0: int, x1: int, y1: int) -> kernel.Region:
    """Return a box region from database-unit bounds."""
    return kernel.Region([kernel.Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])])


def _region(component: gf.Component, layer: LayerSpec) -> kernel.Region:
    """Return a component's flattened geometry on a layer in database units."""
    layer_tuple = gf.get_layer_tuple(layer)
    dbu = float(component.kcl.dbu)
    region = kernel.Region()
    polygons = component.get_polygons(by="tuple").get(layer_tuple, [])
    for polygon in polygons:
        points = [(round(float(x) / dbu), round(float(y) / dbu)) for x, y in polygon]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        if len(points) >= 3:
            region.insert(kernel.Polygon(points))
    return region


def _metal_nets(**kwargs) -> tuple[kernel.Region, float]:
    """Return the merged final M1 metal of a gatemon and the database unit.

    Final metal is the ground plane outside the etch plus the drawn metal.
    The window ends at the gate port so the open end of the gate line is not
    connected to ground beyond the cell boundary.
    """
    c = gatemon(**kwargs)
    dbu = float(c.kcl.dbu)
    draw = _region(c, LAYER.M1_DRAW)
    etch = _region(c, LAYER.M1_ETCH)
    bbox = c.dbbox()
    window = _box_region(
        round((bbox.left - 20) / dbu),
        round(bbox.bottom / dbu),
        round((bbox.right + 20) / dbu),
        round((bbox.top + 20) / dbu),
    )
    metal = (window - etch + draw).merged()
    return metal, dbu


def _net_of(metal: kernel.Region, dbu: float, x: float, y: float) -> int:
    """Return the index of the merged metal polygon containing a point."""
    point = (round(x / dbu), round(y / dbu))
    hits = [i for i, polygon in enumerate(metal.each()) if polygon.contains(point)]
    assert len(hits) == 1, f"point ({x}, {y}) is in {len(hits)} metal polygons"
    return hits[0]


def test_gatemon_ports() -> None:
    """Test that the gatemon exposes readout, gate and junction ports."""
    c = gatemon()
    assert {p.name for p in c.ports} == {"readout", "gate", "junction"}
    assert c.ports["readout"].orientation == 90
    assert c.ports["gate"].orientation == 270
    assert c.ports["junction"].port_type == "placement"
    assert c.info["qubit_type"] == "gatemon"


@pytest.mark.parametrize(("side", "sign"), [("bottom", -1), ("top", 1)])
def test_gatemon_coupler_preserves_the_physical_gap(side: str, sign: int) -> None:
    """A circuit reference plane must not add a conducting spur to the island."""
    cell = gatemon_coupler(qubit_side=side)
    line = straight(length=600)
    for layer in (LAYER.M1_DRAW, LAYER.M1_ETCH):
        assert (_region(cell, layer) ^ _region(line, layer)).is_empty()
    for name in ("o1", "o2"):
        assert cell.ports[name].center == line.ports[name].center
        assert cell.ports[name].width == line.ports[name].width
        assert cell.ports[name].orientation == line.ports[name].orientation
    assert cell.ports["qubit"].center == (200, sign * 45)
    assert cell.ports["qubit"].width == 150


def test_gatemon_no_shorts() -> None:
    """Test that island, gate and ground are three separate M1 nets.

    The M1 island, gate feed and ground remain separate before adding the
    transferred nanotube and insulated top gate.
    """
    metal, dbu = _metal_nets()
    assert metal.count() == 3

    island = _net_of(metal, dbu, 0, 0)
    upper_pad = _net_of(metal, dbu, -40, -50)
    gate_tip = _net_of(metal, dbu, 60, -134)
    gate_port = _net_of(metal, dbu, 60, -245)
    ground = _net_of(metal, dbu, -150, 0)
    lower_pad = _net_of(metal, dbu, -40, -220)

    assert island == upper_pad
    assert gate_tip == gate_port
    assert ground == lower_pad
    assert len({island, gate_tip, ground}) == 3


def test_gatemon_junction_bridges_lead_gap() -> None:
    """The transferred nanotube overlaps two contacts without a metal short."""
    c = gatemon()
    dbu = float(c.kcl.dbu)
    contacts = _region(c, LAYER.CNT_CONTACT)
    tube = _region(c, LAYER.CNT)
    x, y = c.ports["junction"].center
    assert (x, y) == pytest.approx((-20, -134))

    assert contacts.merged().count() == 2
    assert tube.merged().flatten().count() == 1
    assert (contacts & tube).merged().count() == 2
    assert _region(c, LAYER.JJ_AREA).is_empty()
    assert (_region(c, LAYER.JJ_PATCH) & tube).is_empty()
    assert (_region(c, LAYER.M1_DRAW) & tube).is_empty()
    gap = _box_region(
        round((x - 0.05) / dbu),
        round((y - 0.4) / dbu),
        round((x + 0.05) / dbu),
        round((y + 0.4) / dbu),
    )
    assert (contacts & gap).is_empty()
    assert tube.bbox().width() * dbu == pytest.approx(0.002)
    cnt_layer = gf.get_layer_tuple(LAYER.CNT)
    assert len(c.polygons(cnt_layer)) == 1
    paths = c.paths(cnt_layer)
    assert len(paths) == 1


def test_gatemon_hbn_insulates_top_gate() -> None:
    """Every gate/contact overlap and the entire tube lie under hBN."""
    c = gatemon()
    hbn = _region(c, LAYER.HBN)
    tube = _region(c, LAYER.CNT)
    gate = _region(c, LAYER.TOP_GATE)
    contacts = _region(c, LAYER.CNT_CONTACT)
    patches = _region(c, LAYER.JJ_PATCH)

    assert (tube - hbn).is_empty()
    assert hbn.bbox().left * c.kcl.dbu > -39
    assert not (gate & tube).is_empty()
    assert (gate & tube - hbn).is_empty()
    assert (gate & contacts).merged().count() == 2
    assert ((gate & contacts) - hbn).is_empty()
    assert (patches & hbn).is_empty()
    assert patches.merged().count() == 2


def test_gatemon_reconnection_patches() -> None:
    """Electrode patches reconnect to M1, and the gate contacts M1 directly."""
    c = gatemon()
    m1, dbu = _metal_nets()
    contacts = _region(c, LAYER.CNT_CONTACT)
    gate = _region(c, LAYER.TOP_GATE)
    patches = _region(c, LAYER.JJ_PATCH)
    lower_metal = (m1 | contacts | patches).merged()
    assert lower_metal.count() == 3
    assert _net_of(lower_metal, dbu, 0, 0) == _net_of(lower_metal, dbu, -40, -100)
    assert _net_of(lower_metal, dbu, -150, 0) == _net_of(lower_metal, dbu, -40, -160)
    assert (patches & contacts).merged().count() == 2
    assert (patches & gate).is_empty()
    assert (gate & m1).merged().count() == 1
    assert ((gate & m1) & _region(c, LAYER.HBN)).is_empty()


@given(
    junction_length=st.floats(min_value=0.2, max_value=4, allow_nan=False),
    overlap=st.floats(min_value=0.2, max_value=1, allow_nan=False),
)
@settings(deadline=None, max_examples=20)
def test_nanotube_enclosure(junction_length: float, overlap: float) -> None:
    """Coverage survives changes to the weak-link span and contact overlap."""
    c = gatemon(junction_length=junction_length, nanotube_contact_overlap=overlap)
    tube = _region(c, LAYER.CNT)
    assert (tube - _region(c, LAYER.HBN)).is_empty()
    assert (tube & _region(c, LAYER.CNT_CONTACT)).merged().count() == 2


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"hbn_size": (10.0, 1.0)}, "enclose the entire nanotube"),
        ({"hbn_size": (20.0, 3.0)}, "insulate every"),
        ({"hbn_size": (80.0, 160.0)}, "between island and ground"),
        ({"hbn_size": (200.0, 10.0)}, "gate landing"),
        ({"nanotube_contact_overlap": 30.0}, "contact tips"),
        ({"junction_width": 0.001}, "database units"),
        ({"gate_tip_gap": 0.0}, "positive"),
        ({"lead_width": 61.0}, "contact branches"),
        ({"size_patch": (60.0, 55.0)}, "fit the electrodes"),
    ],
)
def test_gatemon_rejects_invalid_stack_geometry(kwargs: dict, message: str) -> None:
    """Invalid stack dimensions raise errors that name the constraint."""
    with pytest.raises(ValueError, match=message):
        gatemon(**kwargs)


def test_gatemon_electrodes_under_left_half_of_island() -> None:
    """Test that the default electrodes sit under the island's left half.

    The gate line enters to the right of the electrodes, as in Fig. 1b of
    Riechert et al. (2025).
    """
    c = gatemon()
    junction_x = c.ports["junction"].x
    assert -75 < junction_x < 0
    assert c.ports["gate"].x > junction_x


@pytest.mark.parametrize(
    "electrode_offset",
    [-40.0, -20.0, 0.0],
)
def test_gatemon_no_shorts_for_electrode_offsets(electrode_offset: float) -> None:
    """Test that moving the electrodes keeps island, gate and ground separate."""
    metal, _ = _metal_nets(electrode_offset=electrode_offset)
    assert metal.count() == 3


def test_gatemon_gate_overlapping_electrode_raises() -> None:
    """Test that a gate line on top of the junction electrodes is rejected."""
    with pytest.raises(ValueError, match="junction electrodes"):
        gatemon(gate_offset=20)


def test_gatemon_gate_outside_pocket_raises() -> None:
    """Test that a gate line running outside the pocket is rejected."""
    with pytest.raises(ValueError, match="outside the pocket"):
        gatemon(gate_offset=170)


def test_gatemon_electrodes_outside_island_raises() -> None:
    """Test that electrodes beyond the island edge are rejected."""
    with pytest.raises(ValueError, match="under the island"):
        gatemon(electrode_offset=-60)
