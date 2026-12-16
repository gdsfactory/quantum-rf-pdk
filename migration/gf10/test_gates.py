"""Geometry, port, metadata and validation tests for the QPDK v10 gate cells."""

from __future__ import annotations

import gdsfactory as gf
import pytest

import qpdk
from qpdk import LAYER, PDK, cells

coplanar_waveguide = cells.coplanar_waveguide
gatemon = cells.gatemon
gatemon_coupler = cells.gatemon_coupler
jofet = cells.jofet
jofet_dc_witness = cells.jofet_dc_witness
jofet_gate_access = cells.jofet_gate_access

M1_DRAW = (1, 0)
M1_ETCH = (1, 1)
M2_DRAW = (2, 0)
M2_ETCH = (2, 1)
CNT_CONTACT = (21, 0)
TOP_GATE = (22, 0)
HBN = (23, 0)
CNT = (24, 0)
GRAPHENE = (26, 0)
GRAPHENE_CONTACT = (27, 0)
WG = (102, 0)


def _flattened(component: gf.Component) -> gf.Component:
    """Return a flattened copy of a component for geometry checks."""
    geometry = component.copy()
    geometry.flatten()
    return geometry


def _bounds(
    geometry: gf.Component, layer: tuple[int, int]
) -> tuple[float, float, float, float]:
    """Return xmin, ymin, xmax and ymax of geometry on a layer."""
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(layer)
    return xmin, ymin, xmax, ymax


def _check_port(
    port: gf.Port,
    *,
    center: tuple[float, float],
    orientation: float,
    width: float,
    layer: tuple[int, int],
    port_type: str = "electrical",
) -> None:
    """Check a port's placement, width, layer, type and domain."""
    assert port.center == pytest.approx(center)
    assert port.orientation % 360 == pytest.approx(orientation % 360)
    assert port.width == pytest.approx(width)
    assert tuple(port.layer) == layer
    assert port.port_type == port_type
    assert port.domain == ("unspecified" if port_type == "placement" else "electrical")


def test_public_names() -> None:
    """Check the gate factories through qpdk.cells and PDK.cells."""
    assert qpdk.cells is cells
    for name, factory in (
        ("gatemon", gatemon),
        ("gatemon_coupler", gatemon_coupler),
        ("jofet", jofet),
        ("jofet_dc_witness", jofet_dc_witness),
        ("jofet_gate_access", jofet_gate_access),
    ):
        assert getattr(cells, name) is factory
        assert PDK.cells[name] is factory


def test_gatemon_defaults() -> None:
    """Check the default gatemon masks, ports, info, settings and tags."""
    component = gatemon()
    geometry = _flattened(component)

    assert set(geometry.get_polygons(by="tuple")) == {
        M1_DRAW,
        M1_ETCH,
        CNT_CONTACT,
        TOP_GATE,
        HBN,
        CNT,
        (20, 1),
        WG,
    }
    assert geometry.area(M1_DRAW) == pytest.approx(23756.0)
    assert geometry.area(M1_ETCH) == pytest.approx(61314.0)
    assert geometry.area(CNT_CONTACT) == pytest.approx(7478.0)
    assert geometry.area(TOP_GATE) == pytest.approx(2320.0)
    assert geometry.area(HBN) == pytest.approx(6400.0)
    assert geometry.area(LAYER.JJ_PATCH) == pytest.approx(6000.0)
    assert geometry.area(CNT) == pytest.approx(0.004)
    assert geometry.area(WG) == pytest.approx(500.0)

    assert _bounds(geometry, M1_DRAW) == pytest.approx((-75.0, -246.0, 75.0, 75.0))
    assert _bounds(geometry, M1_ETCH) == pytest.approx((-135.0, -246.0, 135.0, 115.0))
    assert _bounds(geometry, CNT_CONTACT) == pytest.approx((
        -70.0,
        -244.0,
        -10.0,
        -24.0,
    ))
    assert _bounds(geometry, TOP_GATE) == pytest.approx((-28.0, -191.0, 68.0, -126.0))
    assert _bounds(geometry, HBN) == pytest.approx((-33.5, -174.0, 46.5, -94.0))
    assert _bounds(geometry, LAYER.JJ_PATCH) == pytest.approx((
        -70.0,
        -239.0,
        -10.0,
        -25.0,
    ))
    assert _bounds(geometry, CNT) == pytest.approx((-20.001, -135.0, -19.999, -133.0))
    assert _bounds(geometry, WG) == pytest.approx((55.0, -246.0, 65.0, -196.0))

    paths = component.paths(CNT)
    assert len(paths) == 1
    path_width, points = paths[0]
    assert path_width == pytest.approx(0.002)
    assert len(points) == 2
    assert points[0] == pytest.approx((-20.0, -135.0))
    assert points[1] == pytest.approx((-20.0, -133.0))

    assert set(component.ports.names()) == {"readout", "gate", "junction"}
    assert len(component.ports) == 3
    _check_port(
        component.ports["readout"],
        center=(0.0, 75.0),
        orientation=90.0,
        width=150.0,
        layer=M1_DRAW,
    )
    _check_port(
        component.ports["gate"],
        center=(60.0, -246.0),
        orientation=270.0,
        width=10.0,
        layer=M1_DRAW,
    )
    _check_port(
        component.ports["junction"],
        center=(-20.0, -134.0),
        orientation=90.0,
        width=0.002,
        layer=CNT,
        port_type="placement",
    )
    assert component.info["qubit_type"] == "gatemon"
    assert set(component.settings) == {
        "island_size",
        "pocket_gap",
        "pocket_gap_top",
        "electrode_size",
        "electrode_spacing",
        "lead_width",
        "junction_length",
        "junction_width",
        "junction_offset",
        "nanotube_contact_overlap",
        "hbn_size",
        "size_patch",
        "electrode_offset",
        "gate_offset",
        "gate_tip_width",
        "gate_tip_gap",
        "gate_length",
        "gate_cross_section",
        "layer_metal",
        "layer_etch",
    }
    assert tuple(component.settings["island_size"]) == pytest.approx((150.0, 150.0))
    assert component.settings["gate_cross_section"] == "cpw"
    assert set(gatemon.tags) == {"qubits"}
    assert not component.has_bare_children


def test_gatemon_custom_layers_and_offset() -> None:
    """Check a gatemon on custom metal layers with shifted electrodes."""
    cross_section = coplanar_waveguide(
        waveguide_layer=LAYER.M2_DRAW,
        etch_layer=LAYER.M2_ETCH,
    )
    component = gatemon(
        electrode_offset=-20.0,
        gate_cross_section=cross_section,
        layer_metal=LAYER.M2_DRAW,
        layer_etch=LAYER.M2_ETCH,
    )
    geometry = _flattened(component)
    assert geometry.area(M1_DRAW) == pytest.approx(0.0)
    assert geometry.area(M1_ETCH) == pytest.approx(0.0)
    assert geometry.area(M2_DRAW) > 0.0
    assert geometry.area(M2_ETCH) > 0.0
    _check_port(
        component.ports["readout"],
        center=(0.0, 75.0),
        orientation=90.0,
        width=150.0,
        layer=M2_DRAW,
    )
    _check_port(
        component.ports["gate"],
        center=(80.0, -246.0),
        orientation=270.0,
        width=10.0,
        layer=M2_DRAW,
    )
    _check_port(
        component.ports["junction"],
        center=(0.0, -134.0),
        orientation=90.0,
        width=0.002,
        layer=CNT,
        port_type="placement",
    )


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
def test_gatemon_rejects_invalid_geometry(kwargs: dict, message: str) -> None:
    """Check the default gatemon geometry validation errors."""
    with pytest.raises(ValueError, match=message):
        gatemon(**kwargs)


@pytest.mark.parametrize("junction_length", [0.0001, 0.0005, 0.0009, 0.001])
def test_gatemon_rejects_merged_contact_tips(junction_length: float) -> None:
    """Check junction lengths whose snapped contact tips merge are rejected."""
    with pytest.raises(ValueError, match="junction_length"):
        gatemon(junction_length=junction_length)


@pytest.mark.parametrize(
    ("kwargs", "expected_gap"),
    [
        ({"junction_length": 0.0011}, 0.002),
        ({"junction_length": 0.002}, 0.002),
        ({"junction_length": 0.0005, "electrode_spacing": 100.001}, 0.001),
    ],
)
def test_gatemon_resolves_snapped_contact_tip_gap(
    kwargs: dict, expected_gap: float
) -> None:
    """Check snapped contact tips resolve to the expected separation."""
    component = gatemon(**kwargs)
    geometry = _flattened(component)
    contacts = geometry.get_polygons(merge=True, by="tuple")[CNT_CONTACT]
    assert len(contacts) == 2
    bounds = sorted(
        (min(y for _, y in polygon), max(y for _, y in polygon)) for polygon in contacts
    )
    assert bounds[1][0] - bounds[0][1] == pytest.approx(expected_gap)


def test_gatemon_rejects_bad_gate_and_electrode_positions() -> None:
    """Check gate and electrode placement errors."""
    with pytest.raises(ValueError, match="junction electrodes"):
        gatemon(gate_offset=20)
    with pytest.raises(ValueError, match="outside the pocket"):
        gatemon(gate_offset=170)
    with pytest.raises(ValueError, match="under the island"):
        gatemon(electrode_offset=-60)


@pytest.mark.parametrize(
    ("side", "sign", "orientation"), [("bottom", -1, 270.0), ("top", 1, 90.0)]
)
def test_gatemon_coupler_defaults(side: str, sign: int, orientation: float) -> None:
    """Check the default gatemon coupler masks, ports, info and settings."""
    component = gatemon_coupler(qubit_side=side)
    geometry = _flattened(component)

    assert set(geometry.get_polygons(by="tuple")) == {M1_DRAW, M1_ETCH, WG}
    assert geometry.area(M1_DRAW) == pytest.approx(6000.0)
    assert geometry.area(M1_ETCH) == pytest.approx(7200.0)
    assert geometry.area(WG) == pytest.approx(6000.0)
    assert _bounds(geometry, M1_DRAW) == pytest.approx((0.0, -5.0, 600.0, 5.0))
    assert _bounds(geometry, M1_ETCH) == pytest.approx((0.0, -11.0, 600.0, 11.0))

    assert set(component.ports.names()) == {"o1", "o2", "qubit"}
    assert len(component.ports) == 3
    _check_port(
        component.ports["o1"],
        center=(0.0, 0.0),
        orientation=180.0,
        width=10.0,
        layer=M1_DRAW,
    )
    _check_port(
        component.ports["o2"],
        center=(600.0, 0.0),
        orientation=0.0,
        width=10.0,
        layer=M1_DRAW,
    )
    _check_port(
        component.ports["qubit"],
        center=(200.0, sign * 45.0),
        orientation=orientation,
        width=150.0,
        layer=M1_DRAW,
    )
    assert component.info["length"] == pytest.approx(600.0)
    assert component.info["coupling_capacitance"] == pytest.approx(5.4e-15)
    assert set(component.settings) == {
        "length",
        "coupling_position",
        "island_width",
        "pocket_gap_top",
        "qubit_side",
        "coupling_capacitance",
        "cross_section",
    }
    assert component.settings["qubit_side"] == side
    assert set(gatemon_coupler.tags) == {"couplers"}
    assert not component.has_bare_children


def test_gatemon_coupler_custom_cross_section() -> None:
    """Check a gatemon coupler with custom CPW dimensions."""
    xs = coplanar_waveguide(width=8.0, gap=5.0)
    component = gatemon_coupler(
        length=400.0,
        coupling_position=120.0,
        island_width=100.0,
        pocket_gap_top=30.0,
        cross_section=xs,
    )
    geometry = _flattened(component)
    assert geometry.area(M1_DRAW) == pytest.approx(8.0 * 400.0)
    assert geometry.area(M1_ETCH) == pytest.approx(2 * 5.0 * 400.0)
    _check_port(
        component.ports["qubit"],
        center=(120.0, -34.0),
        orientation=270.0,
        width=100.0,
        layer=M1_DRAW,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"length": 100.0, "coupling_position": 100.0},
        {"length": 100.0, "coupling_position": 0.0},
        {"island_width": 0.0},
        {"pocket_gap_top": 0.0},
        {"coupling_capacitance": -1.0},
        {"qubit_side": "left"},
    ],
)
def test_gatemon_coupler_rejects_invalid_reference_plane(kwargs: dict) -> None:
    """Check the coupler rejects invalid reference-plane settings."""
    with pytest.raises(ValueError, match="Invalid gatemon coupling reference plane"):
        gatemon_coupler(**kwargs)


def test_jofet_defaults() -> None:
    """Check the default JoFET masks, ports, info, settings and tags."""
    component = jofet()
    geometry = _flattened(component)

    assert set(geometry.get_polygons(by="tuple")) == {
        GRAPHENE,
        GRAPHENE_CONTACT,
        TOP_GATE,
    }
    assert geometry.area(GRAPHENE) == pytest.approx(47.0)
    assert geometry.area(GRAPHENE_CONTACT) == pytest.approx(126.0)
    assert geometry.area(TOP_GATE) == pytest.approx(12.65)
    assert _bounds(geometry, GRAPHENE) == pytest.approx((-1.175, -10.0, 1.175, 10.0))
    assert _bounds(geometry, GRAPHENE_CONTACT) == pytest.approx((
        -3.175,
        -10.5,
        3.175,
        10.5,
    ))
    assert _bounds(geometry, TOP_GATE) == pytest.approx((-0.275, -11.5, 0.275, 11.5))
    assert len(geometry.get_polygons(merge=True, by="tuple")[GRAPHENE_CONTACT]) == 2

    assert [port.name for port in component.ports] == ["d", "s", "g"]
    _check_port(
        component.ports["d"],
        center=(3.175, 0.0),
        orientation=0.0,
        width=21.0,
        layer=GRAPHENE_CONTACT,
    )
    _check_port(
        component.ports["s"],
        center=(-3.175, 0.0),
        orientation=180.0,
        width=21.0,
        layer=GRAPHENE_CONTACT,
    )
    _check_port(
        component.ports["g"],
        center=(0.0, 11.5),
        orientation=90.0,
        width=0.55,
        layer=TOP_GATE,
    )
    assert component.info["channel_length"] == pytest.approx(0.35)
    assert component.info["channel_width"] == pytest.approx(20.0)
    assert set(component.settings) == {
        "channel_length",
        "channel_width",
        "contact_overlap",
        "contact_length",
        "contact_enclosure",
        "gate_overlap",
        "gate_extension",
    }
    assert set(jofet.tags) == {"junctions"}
    assert not component.has_bare_children


def test_jofet_gate_access_defaults() -> None:
    """Check gate access leads, masks, ports, info, settings and tags."""
    component = jofet_gate_access()
    geometry = _flattened(component)

    assert set(geometry.get_polygons(by="tuple")) == {
        GRAPHENE,
        GRAPHENE_CONTACT,
        TOP_GATE,
    }
    assert geometry.area(GRAPHENE) == pytest.approx(47.0)
    assert geometry.area(GRAPHENE_CONTACT) == pytest.approx(226.0)
    assert geometry.area(TOP_GATE) == pytest.approx(29.75)
    assert _bounds(geometry, GRAPHENE_CONTACT) == pytest.approx((
        -13.175,
        -10.5,
        13.175,
        10.5,
    ))
    assert _bounds(geometry, TOP_GATE) == pytest.approx((-1.0, -11.5, 1.0, 21.5))

    assert [port.name for port in component.ports] == ["d", "s", "g"]
    _check_port(
        component.ports["d"],
        center=(13.175, 0.0),
        orientation=0.0,
        width=5.0,
        layer=GRAPHENE_CONTACT,
    )
    _check_port(
        component.ports["s"],
        center=(-13.175, 0.0),
        orientation=180.0,
        width=5.0,
        layer=GRAPHENE_CONTACT,
    )
    _check_port(
        component.ports["g"],
        center=(0.0, 21.5),
        orientation=90.0,
        width=2.0,
        layer=TOP_GATE,
    )
    assert component.info["channel_length"] == pytest.approx(0.35)
    assert component.info["channel_width"] == pytest.approx(20.0)
    assert set(component.settings) == {
        "access_length",
        "sd_access_width",
        "gate_neck_length",
        "gate_access_width",
        "channel_length",
        "channel_width",
        "contact_overlap",
        "contact_length",
        "contact_enclosure",
        "gate_overlap",
        "gate_extension",
    }
    assert set(jofet_gate_access.tags) == {"junctions"}
    assert not component.has_bare_children


def test_jofet_gate_access_custom_device() -> None:
    """Check gate access forwards custom channel and gate dimensions."""
    component = jofet_gate_access(
        access_length=4.0,
        sd_access_width=3.0,
        gate_neck_length=1.0,
        gate_access_width=1.5,
        channel_length=0.5,
        channel_width=10.0,
        contact_overlap=0.5,
        contact_length=2.0,
        contact_enclosure=0.25,
        gate_overlap=0.2,
        gate_extension=0.5,
    )
    assert [port.name for port in component.ports] == ["d", "s", "g"]
    _check_port(
        component.ports["d"],
        center=(6.25, 0.0),
        orientation=0.0,
        width=3.0,
        layer=GRAPHENE_CONTACT,
    )
    _check_port(
        component.ports["s"],
        center=(-6.25, 0.0),
        orientation=180.0,
        width=3.0,
        layer=GRAPHENE_CONTACT,
    )
    _check_port(
        component.ports["g"],
        center=(0.0, 9.75),
        orientation=90.0,
        width=1.5,
        layer=TOP_GATE,
    )
    assert component.info["channel_length"] == pytest.approx(0.5)
    assert component.info["channel_width"] == pytest.approx(10.0)


def test_jofet_dc_witness_defaults() -> None:
    """Check the default Kelvin witness pads, ports, info and settings."""
    component = jofet_dc_witness()
    geometry = _flattened(component)

    assert geometry.area(GRAPHENE) == pytest.approx(47.0)
    assert geometry.area(TOP_GATE) == pytest.approx(10286.75)
    assert _bounds(geometry, GRAPHENE_CONTACT) == pytest.approx((
        -250.0,
        -250.0,
        250.0,
        50.0,
    ))
    assert _bounds(geometry, TOP_GATE) == pytest.approx((-50.0, -11.5, 50.0, 250.0))
    assert len(geometry.get_polygons(merge=True, by="tuple")[GRAPHENE_CONTACT]) == 2

    assert [port.name for port in component.ports] == [
        "d",
        "s",
        "g",
        "sense_d",
        "sense_s",
    ]
    _check_port(
        component.ports["d"],
        center=(250.0, 0.0),
        orientation=0.0,
        width=100.0,
        layer=GRAPHENE_CONTACT,
    )
    _check_port(
        component.ports["s"],
        center=(-250.0, 0.0),
        orientation=180.0,
        width=100.0,
        layer=GRAPHENE_CONTACT,
    )
    _check_port(
        component.ports["g"],
        center=(0.0, 250.0),
        orientation=90.0,
        width=100.0,
        layer=TOP_GATE,
    )
    _check_port(
        component.ports["sense_d"],
        center=(250.0, -200.0),
        orientation=0.0,
        width=100.0,
        layer=GRAPHENE_CONTACT,
    )
    _check_port(
        component.ports["sense_s"],
        center=(-250.0, -200.0),
        orientation=180.0,
        width=100.0,
        layer=GRAPHENE_CONTACT,
    )
    assert component.info["channel_length"] == pytest.approx(0.35)
    assert component.info["channel_width"] == pytest.approx(20.0)
    assert set(component.settings) == {
        "pad_size",
        "pad_offset",
        "sd_lead_width",
        "gate_lead_width",
        "kelvin",
        "sense_width",
        "sense_tap_offset",
    }
    assert set(jofet_dc_witness.tags) == {"junctions"}
    assert not component.has_bare_children


def test_jofet_dc_witness_without_kelvin() -> None:
    """Check kelvin=False drops the sense taps and their pads."""
    component = jofet_dc_witness(kelvin=False)
    geometry = _flattened(component)
    assert [port.name for port in component.ports] == ["d", "s", "g"]
    assert _bounds(geometry, GRAPHENE_CONTACT) == pytest.approx((
        -250.0,
        -50.0,
        250.0,
        50.0,
    ))
    assert geometry.area(TOP_GATE) == pytest.approx(10286.75)
    assert len(geometry.get_polygons(merge=True, by="tuple")[GRAPHENE_CONTACT]) == 2


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"channel_length": 0.351}, "2 nm"),
        ({"gate_overlap": 0}, "positive"),
        ({"contact_overlap": 3.0}, "contact_overlap"),
        ({"gate_overlap": 3.0}, "gate_overlap"),
    ],
)
def test_jofet_rejects_invalid_dimensions(kwargs: dict, message: str) -> None:
    """Check the JoFET grid and overlap validation."""
    with pytest.raises(ValueError, match=message):
        jofet(**kwargs)


def test_jofet_gate_access_limits() -> None:
    """Check gate access lead width and neck limits."""
    jofet_gate_access(sd_access_width=21.0)
    with pytest.raises(ValueError, match="sd_access_width"):
        jofet_gate_access(sd_access_width=21.002)
    with pytest.raises(ValueError, match="gate_neck_length"):
        jofet_gate_access(gate_neck_length=10.0)
    jofet_gate_access(gate_access_width=26.35)
    with pytest.raises(ValueError, match="gate_access_width"):
        jofet_gate_access(gate_access_width=26.352)


def test_jofet_dc_witness_limits() -> None:
    """Check the witness tap and pad clearance limits."""
    jofet_dc_witness(sense_width=4.0, sense_tap_offset=2.0)
    with pytest.raises(ValueError, match="sense taps"):
        jofet_dc_witness(sense_width=4.0, sense_tap_offset=1.998)
    with pytest.raises(ValueError, match="pads"):
        jofet_dc_witness(pad_size=200.0)
    jofet_dc_witness(pad_size=5.0)
    with pytest.raises(ValueError, match="pad_size"):
        jofet_dc_witness(pad_size=4.998)
    jofet_dc_witness(kelvin=False, sense_width=4.0, sense_tap_offset=1.0)
    jofet_dc_witness(kelvin=False, pad_size=50.0, pad_offset=55.0)
    with pytest.raises(ValueError, match="pads"):
        jofet_dc_witness(kelvin=True, pad_size=50.0, pad_offset=55.0)
