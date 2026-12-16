"""Geometry, port, metadata, validation, and netlist tests for the v10 unimon cells."""

from __future__ import annotations

from functools import partial

import gdsfactory as gf
import pytest

from qpdk import LAYER, PDK, cells, logger
from qpdk.cells.waveguides import bend_circular
from qpdk.tech import coplanar_waveguide

unimon = cells.unimon
unimon_arm = cells.unimon_arm
unimon_coupled = cells.unimon_coupled

M1_DRAW = (1, 0)
M2_DRAW = (2, 0)
JJ_AREA = (20, 0)
JJ_PATCH = (20, 1)


def _flattened(component: gf.Component) -> gf.Component:
    """Return a flattened copy of a component for geometry checks."""
    geometry = component.copy()
    geometry.flatten()
    return geometry


def _m2_cross_section() -> gf.CrossSection:
    """Return a CPW cross-section on the top-chip M2 front face."""
    return coplanar_waveguide(waveguide_layer=LAYER.M2_DRAW, etch_layer=LAYER.M2_ETCH)


def _check_port(
    port: gf.Port,
    *,
    center: tuple[float, float],
    orientation: float,
    width: float,
    layer: tuple[int, int],
    port_type: str,
    abs_tol: float = 1e-2,
) -> None:
    """Check a port's center, orientation, width, layer, type, and domain."""
    assert port.center == pytest.approx(center, abs=abs_tol)
    assert port.orientation % 360 == pytest.approx(orientation % 360, abs=1e-6)
    assert port.width == pytest.approx(width, abs=1e-2)
    assert tuple(port.layer) == layer
    assert port.port_type == port_type
    assert port.domain == ("electrical" if port_type == "electrical" else "unspecified")


def _instance_keys(netlist: dict, leaf: str) -> list[str]:
    """Return sorted netlist instance keys whose component leaf matches."""
    return sorted(
        name
        for name, instance in netlist["instances"].items()
        if instance["component"].rsplit(".", 1)[-1] == leaf
    )


def _net_pairs(netlist: dict) -> set[frozenset[str]]:
    """Return each recorded net as a pair of endpoint names."""
    return {frozenset(net.values()) for net in netlist["nets"]}


def _no_etch_cross_section() -> gf.CrossSection:
    """Return a cross-section with no etch band for validation tests."""
    return gf.CrossSection(
        "no_etch",
        [(M1_DRAW, -5.0, 5.0)],
        domain="electrical",
    )


def test_public_names() -> None:
    """Check the unimon factories are exposed through qpdk.cells and PDK.cells."""
    for name, factory in (
        ("unimon", unimon),
        ("unimon_arm", unimon_arm),
        ("unimon_coupled", unimon_coupled),
    ):
        assert getattr(cells, name) is factory
        assert PDK.cells[name] is factory


def test_factory_tags() -> None:
    """Check the qubit, resonator, and coupler tags are preserved."""
    assert set(unimon_arm.tags) == {"qubits", "resonators"}
    assert set(unimon.tags) == {"qubits"}
    assert set(unimon_coupled.tags) == {"qubits", "couplers"}


def test_unimon_arm_defaults() -> None:
    """Check the default arm geometry, ports, info, and settings."""
    component = unimon_arm()
    assert set(component.ports.names()) == {"o1", "o2", "readout"}
    _check_port(
        component.ports["o1"],
        center=(0.0, 0.0),
        orientation=180.0,
        width=10.0,
        layer=M1_DRAW,
        port_type="electrical",
    )
    _check_port(
        component.ports["o2"],
        center=(82.802, -1200.0),
        orientation=0.0,
        width=10.0,
        layer=M1_DRAW,
        port_type="electrical",
    )
    _check_port(
        component.ports["readout"],
        center=(0.061, -1100.0),
        orientation=180.0,
        width=10.0,
        layer=M1_DRAW,
        port_type="placement",
    )
    assert set(component.info) == {"radius"}
    assert component.info["radius"] == pytest.approx(100.0)
    assert set(component.settings) == {
        "arm_length",
        "arm_meanders",
        "bend_spec",
        "cross_section",
        "junction_gap",
    }
    assert component.settings["arm_length"] == pytest.approx(3000.0)
    assert component.settings["arm_meanders"] == 6
    assert component.settings["cross_section"] == "cpw"
    assert component.settings["junction_gap"] == pytest.approx(6.0)


def test_unimon_arm_m2_readout_layer() -> None:
    """Check a standalone M2 arm keeps its readout port on M2_DRAW."""
    component = unimon_arm(cross_section=_m2_cross_section())
    _check_port(
        component.ports["readout"],
        center=(0.061, -1100.0),
        orientation=180.0,
        width=10.0,
        layer=M2_DRAW,
        port_type="placement",
    )
    geometry = _flattened(component)
    assert geometry.area(LAYER.M2_DRAW) > 0.0
    assert geometry.area(LAYER.M2_ETCH) > 0.0
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(0.0)


def test_unimon_arm_custom_radius_and_validation() -> None:
    """Check a non-default bend radius is recorded and missing etch fails."""
    radius = 50.0
    component = unimon_arm(bend_spec=partial(bend_circular, radius=radius))
    assert component.info["radius"] == pytest.approx(radius)

    with pytest.raises(ValueError, match="etch"):
        unimon_arm(cross_section=_no_etch_cross_section())


def test_unimon_arm_netlist() -> None:
    """Check the arm records its resonator-to-straight connection and ports."""
    component = unimon_arm()
    netlist = component.get_netlist(on_dangling_port="ignore")
    resonator_keys = _instance_keys(netlist, "resonator")
    straight_keys = _instance_keys(netlist, "straight")
    assert len(resonator_keys) == 1
    assert len(straight_keys) == 1
    resonator_key = resonator_keys[0]
    straight_key = straight_keys[0]
    assert _net_pairs(netlist) == {
        frozenset({f"{resonator_key},o2", f"{straight_key},o1"})
    }
    assert netlist["ports"]["o1"] == f"{resonator_key},o1"
    assert netlist["ports"]["o2"] == f"{straight_key},o2"


def test_unimon_defaults() -> None:
    """Check the default unimon geometry, ports, info, and settings."""
    component = unimon()
    assert set(component.ports.names()) == {
        "o1",
        "o2",
        "junction",
        "readout_top",
        "readout_bottom",
    }
    _check_port(
        component.ports["o1"],
        center=(85.802, -1200.0),
        orientation=0.0,
        width=10.0,
        layer=M1_DRAW,
        port_type="placement",
    )
    _check_port(
        component.ports["o2"],
        center=(-85.802, 1200.0),
        orientation=180.0,
        width=10.0,
        layer=M1_DRAW,
        port_type="placement",
    )
    _check_port(
        component.ports["readout_top"],
        center=(85.741, -100.0),
        orientation=0.0,
        width=10.0,
        layer=M1_DRAW,
        port_type="placement",
    )
    _check_port(
        component.ports["readout_bottom"],
        center=(-85.741, 100.0),
        orientation=180.0,
        width=10.0,
        layer=M1_DRAW,
        port_type="placement",
    )
    _check_port(
        component.ports["junction"],
        center=(0.0, 0.0),
        orientation=0.0,
        width=19.304,
        layer=JJ_AREA,
        port_type="placement",
    )
    assert component.info["qubit_type"] == "unimon"
    assert component.info["arm_length"] == pytest.approx(3000.0)
    assert component.info["total_resonator_length"] == pytest.approx(6000.0)
    assert component.info["meander_radius"] == pytest.approx(100.0)
    assert set(component.settings) == {
        "arm_length",
        "arm_meanders",
        "bend_spec",
        "cross_section",
        "junction_spec",
        "junction_gap",
        "junction_etch_width",
    }
    assert component.settings["arm_length"] == pytest.approx(3000.0)
    assert component.settings["arm_meanders"] == 6
    assert component.settings["cross_section"] == "cpw"
    assert component.settings["junction_gap"] == pytest.approx(10.0)
    assert component.settings["junction_etch_width"] == pytest.approx(22.0)


def test_unimon_custom_bend_radius_metadata() -> None:
    """Check the unimon reports the actual bend radius of its arms."""
    radius = 50.0
    component = unimon(bend_spec=partial(bend_circular, radius=radius))
    assert component.info["meander_radius"] == pytest.approx(radius)


def test_unimon_netlist_and_junction_position() -> None:
    """Check the unimon child placement, junction rotation, and recorded nets."""
    component = unimon()
    netlist = component.get_netlist(on_dangling_port="ignore")
    arm_keys = _instance_keys(netlist, "unimon_arm")
    rectangle_keys = _instance_keys(netlist, "rectangle")
    junction_keys = _instance_keys(netlist, "squid_junction")
    assert len(arm_keys) == 2
    assert len(rectangle_keys) == 1
    assert len(junction_keys) == 1
    rectangle_key = rectangle_keys[0]
    junction_key = junction_keys[0]

    nets = _net_pairs(netlist)
    assert len(nets) == 2
    for pair in nets:
        assert any(endpoint.startswith(f"{rectangle_key},") for endpoint in pair)
        assert any(
            endpoint.startswith(f"{arm_key},")
            for endpoint in pair
            for arm_key in arm_keys
        )
    assert {
        endpoint
        for pair in nets
        for endpoint in pair
        if endpoint.startswith(f"{rectangle_key},")
    } == {f"{rectangle_key},o1", f"{rectangle_key},o2"}

    for name in ("readout_top", "readout_bottom"):
        endpoint = netlist["ports"][name]
        instance_key, port_name = endpoint.rsplit(",", 1)
        assert port_name == "readout"
        assert instance_key in arm_keys

    placements = netlist["placements"]
    assert placements[junction_key].get("rotation", 0.0) % 360 == pytest.approx(225.0)
    assert sorted(
        placements[arm_key].get("rotation", 0.0) % 360 for arm_key in arm_keys
    ) == pytest.approx([0.0, 180.0])
    assert placements[rectangle_key].get("rotation", 0.0) % 360 == pytest.approx(0.0)


def test_unimon_validation() -> None:
    """Check a cross-section without an etch section is rejected."""
    xs = _no_etch_cross_section()
    with pytest.raises(ValueError, match="etch"):
        unimon(cross_section=xs)
    with pytest.raises(ValueError, match="etch"):
        unimon_coupled(cross_section=xs)


def test_unimon_rejects_unsupported_chip_face() -> None:
    """Check the SQUID assembly rejects arms on an unsupported chip face."""
    for waveguide_layer, etch_layer in (
        (LAYER.M2_DRAW, LAYER.M2_ETCH),
        (LAYER.MB_DRAW, LAYER.MB_ETCH),
    ):
        xs = coplanar_waveguide(waveguide_layer=waveguide_layer, etch_layer=etch_layer)
        with pytest.raises(ValueError, match="chip face"):
            unimon(cross_section=xs)
        with pytest.raises(ValueError, match="chip face"):
            unimon_coupled(cross_section=xs)


def test_unimon_rejects_disconnected_patch_contacts() -> None:
    """Check junctions whose patches miss the resonator arms are rejected."""
    with pytest.raises(ValueError, match="contact"):
        unimon(junction_gap=30.0)
    with pytest.raises(ValueError, match="contact"):
        unimon(junction_spec=cells.squid_junction_long)


def test_unimon_patch_contacts_both_arms() -> None:
    """Check both SQUID patches on each arm make positive-area contact."""
    component = unimon()
    geometry = _flattened(component)
    assert len(geometry.polygons(JJ_PATCH)) == 4
    arm_instances = [inst for inst in component.insts if "unimon_arm" in inst.cell.name]
    assert len(arm_instances) == 2
    for arm_instance in arm_instances:
        contact = gf.boolean(
            component,
            arm_instance.to_component(),
            operation="and",
            layer=M1_DRAW,
            layer1=JJ_PATCH,
            layer2=M1_DRAW,
        )
        assert contact.area(M1_DRAW) > 0.0
        assert len(contact.polygons(M1_DRAW)) == 2


def test_unimon_coupled_defaults() -> None:
    """Check the default coupled unimon ports, metadata, and settings."""
    component = unimon_coupled()
    assert set(component.ports.names()) == {
        "coupling_o3",
        "unimon_junction",
        "unimon_o1",
        "unimon_o2",
        "unimon_readout_bottom",
    }
    _check_port(
        component.ports["coupling_o3"],
        center=(256.741, -100.0),
        orientation=0.0,
        width=10.0,
        layer=M1_DRAW,
        port_type="electrical",
    )
    _check_port(
        component.ports["unimon_junction"],
        center=(0.0, 0.0),
        orientation=0.0,
        width=19.304,
        layer=JJ_AREA,
        port_type="placement",
    )
    _check_port(
        component.ports["unimon_o1"],
        center=(85.802, -1200.0),
        orientation=0.0,
        width=10.0,
        layer=M1_DRAW,
        port_type="placement",
    )
    _check_port(
        component.ports["unimon_o2"],
        center=(-85.802, 1200.0),
        orientation=180.0,
        width=10.0,
        layer=M1_DRAW,
        port_type="placement",
    )
    _check_port(
        component.ports["unimon_readout_bottom"],
        center=(-85.741, 100.0),
        orientation=180.0,
        width=10.0,
        layer=M1_DRAW,
        port_type="placement",
    )
    assert component.info["qubit_type"] == "unimon"
    assert component.info["arm_length"] == pytest.approx(3000.0)
    assert component.info["total_resonator_length"] == pytest.approx(6000.0)
    assert component.info["meander_radius"] == pytest.approx(100.0)
    assert component.info["coupling_gap"] == pytest.approx(30.0)
    assert component.info["coupling_radius"] == pytest.approx(140.0)
    assert set(component.settings) == {
        "arm_length",
        "arm_meanders",
        "bend_spec",
        "cross_section",
        "junction_spec",
        "junction_gap",
        "junction_etch_width",
        "coupling_gap",
        "coupling_angle",
        "coupling_extension_length",
        "cross_section_non_resonator",
    }
    assert component.settings["arm_length"] == pytest.approx(3000.0)
    assert component.settings["arm_meanders"] == 6
    assert component.settings["cross_section"] == "cpw"
    assert component.settings["junction_gap"] == pytest.approx(6.0)
    assert component.settings["junction_etch_width"] == pytest.approx(22.0)
    assert component.settings["coupling_gap"] == pytest.approx(30.0)
    assert component.settings["coupling_angle"] == pytest.approx(180.0)
    assert component.settings["coupling_extension_length"] == pytest.approx(50.0)
    assert component.settings["cross_section_non_resonator"] == "cpw"


def test_unimon_coupled_geometry_markers() -> None:
    """Check the coupling marker exists and the unimon and coupler do not overlap."""
    component = unimon_coupled()
    geometry = _flattened(component)
    assert geometry.area(LAYER.COUPLING) > 0.0
    assert geometry.area(LAYER.M1_DRAW) > 0.0
    assert geometry.area(LAYER.M1_ETCH) > 0.0

    unimon_inst = next(inst for inst in component.insts if "unimon" in inst.cell.name)
    coupler_inst = next(
        inst for inst in component.insts if "half_circle_coupler" in inst.cell.name
    )
    overlap = gf.boolean(
        unimon_inst.to_component(),
        coupler_inst.to_component(),
        operation="and",
        layer=M1_DRAW,
        layer1=M1_DRAW,
        layer2=M1_DRAW,
    )
    assert overlap.area(M1_DRAW) == pytest.approx(0.0, abs=1e-6)


def test_unimon_coupled_netlist() -> None:
    """Check the coupled unimon's ports and anchor connection are recorded."""
    component = unimon_coupled()
    netlist = component.get_netlist(on_dangling_port="ignore")
    unimon_keys = _instance_keys(netlist, "unimon")
    coupler_keys = _instance_keys(netlist, "half_circle_coupler")
    assert len(unimon_keys) == 1
    assert len(coupler_keys) == 1
    unimon_key = unimon_keys[0]
    coupler_key = coupler_keys[0]

    assert _net_pairs(netlist) == {
        frozenset({f"{coupler_key},anchor", f"{unimon_key},readout_top"})
    }
    assert netlist["ports"] == {
        "coupling_o3": f"{coupler_key},o3",
        "unimon_junction": f"{unimon_key},junction",
        "unimon_o1": f"{unimon_key},o1",
        "unimon_o2": f"{unimon_key},o2",
        "unimon_readout_bottom": f"{unimon_key},readout_bottom",
    }


def test_unimon_coupled_radius_formula() -> None:
    """Check coupling_radius follows the meander radius and both trace widths."""
    radius = 50.0
    component = unimon_coupled(
        bend_spec=partial(bend_circular, radius=radius),
        coupling_gap=30.0,
    )
    assert component.info["meander_radius"] == pytest.approx(radius)
    assert component.info["coupling_radius"] == pytest.approx(radius + 30.0 + 10.0)

    xs = coplanar_waveguide(width=8.0, gap=5.0)
    component = unimon_coupled(cross_section_non_resonator=xs)
    assert component.info["coupling_radius"] == pytest.approx(100.0 + 30.0 + 5.0 + 4.0)
    assert component.ports["coupling_o3"].width == pytest.approx(8.0)


def test_unimon_coupled_small_radius_warns() -> None:
    """Check a bend radius bringing the coupler onto a meander straight warns."""
    messages: list[str] = []
    handler_id = logger.add(messages.append, level="WARNING")
    try:
        component = unimon_coupled(bend_spec=partial(bend_circular, radius=22.0))
    finally:
        logger.remove(handler_id)
    assert any("overlap the resonator" in str(message) for message in messages)
    assert component.info["coupling_radius"] == pytest.approx(62.0)

    messages.clear()
    handler_id = logger.add(messages.append, level="WARNING")
    try:
        unimon_coupled()
    finally:
        logger.remove(handler_id)
    assert not any("overlap the resonator" in str(message) for message in messages)
