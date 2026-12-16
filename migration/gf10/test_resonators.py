"""Geometry, port, info, and connectivity tests for the v10 resonator cells."""

from __future__ import annotations

import gdsfactory as gf
import pytest

import qpdk
from qpdk import PDK, cells

coplanar_waveguide = cells.coplanar_waveguide
quarter_wave_resonator_coupled = cells.quarter_wave_resonator_coupled
resonator = cells.resonator
resonator_coupled = cells.resonator_coupled
resonator_half_wave = cells.resonator_half_wave
resonator_meander = cells.resonator_meander
resonator_quarter_wave = cells.resonator_quarter_wave

M1_DRAW = (1, 0)
M1_ETCH = (1, 1)


def _check_port(
    component: gf.Component,
    name: str,
    *,
    center: tuple[float, float],
    orientation: float,
    width: float,
    layer: tuple[int, int],
) -> None:
    """Check an electrical signal port's placement and geometry."""
    port = component.ports[name]
    assert port.center == pytest.approx(center, abs=1e-2)
    assert port.orientation % 360 == pytest.approx(orientation % 360, abs=1e-6)
    assert port.width == pytest.approx(width)
    assert tuple(port.layer) == layer
    assert port.domain == "electrical"
    assert port.port_type == "electrical"


def _instance_keys(netlist: dict, leaf: str) -> list[str]:
    """Return netlist instance keys whose component leaf matches."""
    return sorted(
        name
        for name, instance in netlist["instances"].items()
        if instance["component"].rsplit(".", 1)[-1] == leaf
    )


def _net_pairs(netlist: dict) -> set[frozenset[str]]:
    """Return each recorded net as its pair of endpoint names."""
    return {frozenset(net.values()) for net in netlist["nets"]}


def test_public_names() -> None:
    """Check the resonator factories and bend aliases through qpdk.cells."""
    assert qpdk.cells is cells
    for name in (
        "resonator",
        "resonator_quarter_wave",
        "resonator_half_wave",
        "resonator_coupled",
        "quarter_wave_resonator_coupled",
        "resonator_meander",
    ):
        factory = getattr(cells, name)
        assert PDK.cells[name] is factory
    xs = coplanar_waveguide(width=8.0, gap=5.0)
    for name, base, start_with_bend, end_with_bend in (
        ("resonator_quarter_wave_bend_start", resonator_quarter_wave, True, False),
        ("resonator_half_wave_bend_start", resonator_half_wave, True, False),
        ("resonator_quarter_wave_bend_end", resonator_quarter_wave, False, True),
        ("resonator_half_wave_bend_end", resonator_half_wave, False, True),
        ("resonator_quarter_wave_bend_both", resonator_quarter_wave, True, True),
        ("resonator_half_wave_bend_both", resonator_half_wave, True, True),
    ):
        alias = getattr(cells, name)
        assert callable(alias)
        assert alias.__name__ == name
        assert alias.cell_name == f"qpdk.cells.resonator.{name}"
        assert PDK.cells[name] is alias

        component = alias(length=3000.0, meanders=4, cross_section=xs)
        reference = base(
            length=3000.0,
            meanders=4,
            cross_section=xs,
            start_with_bend=start_with_bend,
            end_with_bend=end_with_bend,
        )
        assert component.settings["length"] == pytest.approx(3000.0)
        assert component.settings["meanders"] == 4
        assert component.settings["start_with_bend"] is start_with_bend
        assert component.settings["end_with_bend"] is end_with_bend
        assert component.get_netlist() == reference.get_netlist()


def test_resonator_default_ports_info() -> None:
    """Check the default quarter-wave resonator ports, metadata, and settings."""
    component = resonator()
    assert set(component.ports.names()) == {"o1", "o2"}
    _check_port(
        component,
        "o1",
        center=(-6.0, 0.0),
        orientation=180.0,
        width=22.0,
        layer=M1_ETCH,
    )
    _check_port(
        component,
        "o2",
        center=(302.204, -1200.0),
        orientation=0.0,
        width=10.0,
        layer=M1_DRAW,
    )
    assert component.info["length"] == pytest.approx(4000.0)
    assert component.info["resonator_type"] == "quarter_wave"
    assert component.info["cross_section_name"] == "coplanar_waveguide"
    assert set(component.settings) == {
        "length",
        "meanders",
        "bend_spec",
        "cross_section",
        "start_with_bend",
        "end_with_bend",
        "open_start",
        "open_end",
    }
    assert component.settings["length"] == pytest.approx(4000.0)
    assert component.settings["meanders"] == 6
    assert component.settings["start_with_bend"] is False
    assert component.settings["end_with_bend"] is False
    assert component.settings["open_start"] is True
    assert component.settings["open_end"] is False

    netlist = component.get_netlist()
    assert len(_instance_keys(netlist, "straight")) == 7
    assert len(_instance_keys(netlist, "bend_circular")) == 6
    assert len(_instance_keys(netlist, "rectangle")) == 1


def test_resonator_quarter_wave_defaults() -> None:
    """Check the quarter-wave wrapper's open end and metadata."""
    component = resonator_quarter_wave()
    assert set(component.ports.names()) == {"o1", "o2"}
    _check_port(
        component,
        "o1",
        center=(0.0, 0.0),
        orientation=180.0,
        width=10.0,
        layer=M1_DRAW,
    )
    _check_port(
        component,
        "o2",
        center=(308.204, -1200.0),
        orientation=0.0,
        width=22.0,
        layer=M1_ETCH,
    )
    assert component.info["resonator_type"] == "quarter_wave"
    assert component.info["cross_section_name"] == "coplanar_waveguide"
    assert set(component.settings) == {
        "length",
        "meanders",
        "bend_spec",
        "cross_section",
        "start_with_bend",
        "end_with_bend",
        "open_start",
        "open_end",
    }
    assert component.settings["open_start"] is False
    assert component.settings["open_end"] is True


def test_resonator_half_wave_defaults() -> None:
    """Check the half-wave wrapper opens both ends."""
    component = resonator_half_wave()
    assert set(component.ports.names()) == {"o1", "o2"}
    _check_port(
        component,
        "o1",
        center=(-6.0, 0.0),
        orientation=180.0,
        width=22.0,
        layer=M1_ETCH,
    )
    _check_port(
        component,
        "o2",
        center=(308.204, -1200.0),
        orientation=0.0,
        width=22.0,
        layer=M1_ETCH,
    )
    assert component.info["resonator_type"] == "half_wave"
    assert component.settings["open_start"] is True
    assert component.settings["open_end"] is True


def test_resonator_meander_defaults_and_flatten() -> None:
    """Check the meander section ports and flattened hierarchy."""
    component = resonator_meander()
    assert set(component.ports.names()) == {"o1", "o2"}
    _check_port(
        component,
        "o1",
        center=(0.0, 0.0),
        orientation=90.0,
        width=10.0,
        layer=M1_DRAW,
    )
    _check_port(
        component,
        "o2",
        center=(-1200.0, 0.0),
        orientation=270.0,
        width=10.0,
        layer=M1_DRAW,
    )
    assert component.info["length"] == pytest.approx(3700.0)
    assert len(component.insts) == 0
    netlist = component.get_netlist()
    assert not netlist["instances"]
    assert not netlist["nets"]
    assert set(component.settings) == {
        "length",
        "meanders",
        "bend_spec",
        "cross_section",
        "end_with_bend",
    }


@pytest.mark.parametrize("length", [3700.0, 4450.0])
def test_resonator_meander_physical_lengths(length: float) -> None:
    """Check meander port anchors and realized physical length."""
    component = resonator_meander(length=length)
    assert component.info["length"] == pytest.approx(length)
    _check_port(
        component,
        "o1",
        center=(0.0, 0.0),
        orientation=90.0,
        width=10.0,
        layer=M1_DRAW,
    )
    _check_port(
        component,
        "o2",
        center=(-1200.0, 0.0),
        orientation=270.0,
        width=10.0,
        layer=M1_DRAW,
    )


def test_resonator_coupled_defaults() -> None:
    """Check the coupled resonator's parallel bus ports and metadata."""
    component = resonator_coupled()
    assert set(component.ports.names()) == {
        "resonator_o1",
        "resonator_o2",
        "coupling_o1",
        "coupling_o2",
    }
    _check_port(
        component,
        "coupling_o1",
        center=(-6.0, 30.0),
        orientation=180.0,
        width=10.0,
        layer=M1_DRAW,
    )
    _check_port(
        component,
        "coupling_o2",
        center=(194.0, 30.0),
        orientation=0.0,
        width=10.0,
        layer=M1_DRAW,
    )
    _check_port(
        component,
        "resonator_o1",
        center=(-6.0, 0.0),
        orientation=180.0,
        width=22.0,
        layer=M1_ETCH,
    )
    _check_port(
        component,
        "resonator_o2",
        center=(302.204, -1200.0),
        orientation=0.0,
        width=10.0,
        layer=M1_DRAW,
    )
    assert component.info["length"] == pytest.approx(4000.0)
    assert component.info["resonator_type"] == "quarter_wave"
    assert component.info["cross_section_name"] == "coplanar_waveguide"
    assert component.info["coupling_length"] == pytest.approx(200.0)
    assert component.info["coupling_gap"] == pytest.approx(20.0)

    netlist = component.get_netlist()
    resonator_keys = _instance_keys(netlist, "resonator")
    straight_keys = _instance_keys(netlist, "straight")
    assert len(resonator_keys) == 1
    assert len(straight_keys) == 1
    resonator_key = resonator_keys[0]
    straight_key = straight_keys[0]
    assert netlist["ports"] == {
        "resonator_o1": f"{resonator_key},o1",
        "resonator_o2": f"{resonator_key},o2",
        "coupling_o1": f"{straight_key},o1",
        "coupling_o2": f"{straight_key},o2",
    }
    assert not netlist["nets"]


def test_quarter_wave_resonator_coupled_defaults() -> None:
    """Check the split layout, fixed terminations, ports, and connectivity."""
    component = quarter_wave_resonator_coupled()
    assert set(component.ports.names()) == {
        "coupling_o1",
        "coupling_o2",
        "resonator_o1",
    }
    _check_port(
        component,
        "coupling_o1",
        center=(0.0, 0.0),
        orientation=180.0,
        width=10.0,
        layer=M1_DRAW,
    )
    _check_port(
        component,
        "coupling_o2",
        center=(200.0, 0.0),
        orientation=0.0,
        width=10.0,
        layer=M1_DRAW,
    )
    _check_port(
        component,
        "resonator_o1",
        center=(0.0, -30.0),
        orientation=180.0,
        width=22.0,
        layer=M1_ETCH,
    )
    assert component.info["length"] == pytest.approx(4000.0, abs=1.0)
    assert component.info["resonator_type"] == "quarter_wave"
    assert component.info["cross_section_name"] == "coplanar_waveguide"
    assert component.info["coupling_length"] == pytest.approx(200.0)
    assert component.info["coupling_gap"] == pytest.approx(20.0)

    netlist = component.get_netlist()
    for leaf in ("coupler_straight", "open_2_port", "resonator_meander", "short"):
        assert len(_instance_keys(netlist, leaf)) == 1, leaf
    coupler_key = _instance_keys(netlist, "coupler_straight")[0]
    open_key = _instance_keys(netlist, "open_2_port")[0]
    meander_key = _instance_keys(netlist, "resonator_meander")[0]
    short_key = _instance_keys(netlist, "short")[0]
    assert _net_pairs(netlist) == {
        frozenset({f"{coupler_key},o1", f"{open_key},o1"}),
        frozenset({f"{coupler_key},o4", f"{meander_key},o1"}),
        frozenset({f"{meander_key},o2", f"{short_key},o1"}),
    }
    assert netlist["ports"] == {
        "coupling_o1": f"{coupler_key},o2",
        "coupling_o2": f"{coupler_key},o3",
        "resonator_o1": f"{open_key},o2",
    }


@pytest.mark.parametrize(
    ("meanders", "start_with_bend"),
    [(0, False), (2, True)],
)
def test_quarter_wave_resonator_coupled_nested_branch(
    meanders: int, start_with_bend: bool
) -> None:
    """Check layouts without a usable first straight keep the nested cell."""
    component = quarter_wave_resonator_coupled(
        length=2000.0,
        meanders=meanders,
        start_with_bend=start_with_bend,
    )
    assert set(component.ports.names()) == {
        "coupling_o1",
        "coupling_o2",
        "resonator_o1",
    }
    assert component.info["resonator_type"] == "quarter_wave"
    assert component.info["coupling_length"] == pytest.approx(200.0)
    assert component.info["coupling_gap"] == pytest.approx(20.0)

    netlist = component.get_netlist()
    assert len(_instance_keys(netlist, "resonator_coupled")) == 1
    assert len(_instance_keys(netlist, "short")) == 1
    assert len(_instance_keys(netlist, "coupler_straight")) == 0
    coupled_key = _instance_keys(netlist, "resonator_coupled")[0]
    short_key = _instance_keys(netlist, "short")[0]
    assert _net_pairs(netlist) == {
        frozenset({f"{coupled_key},resonator_o2", f"{short_key},o1"}),
    }
    assert set(netlist["ports"]) == {"coupling_o1", "coupling_o2", "resonator_o1"}


def test_quarter_wave_resonator_coupled_no_split_straight() -> None:
    """Keep the nested layout when the split meander has no straight section."""
    component = quarter_wave_resonator_coupled(
        length=2000.0,
        meanders=1,
        end_with_bend=True,
    )
    assert component.info["length"] == pytest.approx(2000.0)
    assert set(component.ports.names()) == {
        "coupling_o1",
        "coupling_o2",
        "resonator_o1",
    }
    netlist = component.get_netlist()
    assert len(_instance_keys(netlist, "resonator_coupled")) == 1
    assert len(_instance_keys(netlist, "short")) == 1
    assert len(_instance_keys(netlist, "coupler_straight")) == 0
    assert len(_instance_keys(netlist, "resonator_meander")) == 0
    coupled_key = _instance_keys(netlist, "resonator_coupled")[0]
    short_key = _instance_keys(netlist, "short")[0]
    assert _net_pairs(netlist) == {
        frozenset({f"{coupled_key},resonator_o2", f"{short_key},o1"}),
    }


def test_resonator_custom_geometry_and_cross_section() -> None:
    """Check custom resonator flags and cross-section dimensions."""
    xs = coplanar_waveguide(width=8.0, gap=5.0)
    component = resonator(
        length=3000.0,
        meanders=4,
        cross_section=xs,
        start_with_bend=True,
        end_with_bend=False,
        open_start=False,
        open_end=True,
    )
    assert set(component.ports.names()) == {"o1", "o2"}
    _check_port(
        component,
        "o1",
        center=(0.0, 0.0),
        orientation=90.0,
        width=8.0,
        layer=M1_DRAW,
    )
    o2 = component.ports["o2"]
    assert o2.orientation % 360 == pytest.approx(270.0)
    assert o2.width == pytest.approx(18.0)
    assert tuple(o2.layer) == M1_ETCH
    assert o2.domain == "electrical"
    assert o2.port_type == "electrical"
    assert component.info["length"] == pytest.approx(3000.0)
    assert component.info["resonator_type"] == "quarter_wave"
    assert component.info["cross_section_name"] == "coplanar_waveguide"


def test_resonator_meander_custom_geometry() -> None:
    """Check a custom meander length, number of bends, and ending bend."""
    xs = coplanar_waveguide(width=8.0, gap=5.0)
    component = resonator_meander(
        length=1500.0,
        meanders=4,
        cross_section=xs,
        end_with_bend=True,
    )
    assert set(component.ports.names()) == {"o1", "o2"}
    for name in ("o1", "o2"):
        port = component.ports[name]
        assert port.width == pytest.approx(8.0)
        assert tuple(port.layer) == M1_DRAW
        assert port.domain == "electrical"
        assert port.port_type == "electrical"
    assert component.info["length"] == pytest.approx(1500.0)
    assert component.settings["end_with_bend"] is True


def test_resonator_coupled_custom_geometry() -> None:
    """Check a custom coupling length, gap, and CPW cross-section."""
    xs = coplanar_waveguide(width=8.0, gap=5.0)
    component = resonator_coupled(
        length=3000.0,
        meanders=4,
        cross_section=xs,
        cross_section_non_resonator=xs,
        coupling_straight_length=150.0,
        coupling_gap=10.0,
    )
    assert component.info["length"] == pytest.approx(3000.0)
    assert component.info["coupling_length"] == pytest.approx(150.0)
    assert component.info["coupling_gap"] == pytest.approx(10.0)
    _check_port(
        component,
        "coupling_o1",
        center=(-5.0, 18.0),
        orientation=180.0,
        width=8.0,
        layer=M1_DRAW,
    )
    _check_port(
        component,
        "coupling_o2",
        center=(145.0, 18.0),
        orientation=0.0,
        width=8.0,
        layer=M1_DRAW,
    )
    resonator_o1 = component.ports["resonator_o1"]
    assert resonator_o1.width == pytest.approx(18.0)
    assert tuple(resonator_o1.layer) == M1_ETCH
    assert resonator_o1.domain == "electrical"


def test_quarter_wave_resonator_coupled_custom_geometry() -> None:
    """Check a custom-length split coupled quarter-wave resonator."""
    xs = coplanar_waveguide(width=8.0, gap=5.0)
    component = quarter_wave_resonator_coupled(
        length=3000.0,
        meanders=4,
        cross_section=xs,
        cross_section_non_resonator=xs,
        coupling_straight_length=100.0,
        coupling_gap=10.0,
    )
    assert set(component.ports.names()) == {
        "coupling_o1",
        "coupling_o2",
        "resonator_o1",
    }
    _check_port(
        component,
        "coupling_o1",
        center=(0.0, 0.0),
        orientation=180.0,
        width=8.0,
        layer=M1_DRAW,
    )
    _check_port(
        component,
        "coupling_o2",
        center=(100.0, 0.0),
        orientation=0.0,
        width=8.0,
        layer=M1_DRAW,
    )
    resonator_o1 = component.ports["resonator_o1"]
    assert resonator_o1.center == pytest.approx((0.0, -18.0), abs=1e-2)
    assert resonator_o1.orientation % 360 == pytest.approx(180.0)
    assert resonator_o1.width == pytest.approx(18.0)
    assert tuple(resonator_o1.layer) == M1_ETCH
    assert resonator_o1.domain == "electrical"
    assert component.info["length"] == pytest.approx(3000.0, abs=1.0)
    assert component.info["coupling_length"] == pytest.approx(100.0)
    assert component.info["coupling_gap"] == pytest.approx(10.0)

    netlist = component.get_netlist()
    for leaf in ("coupler_straight", "open_2_port", "resonator_meander", "short"):
        assert len(_instance_keys(netlist, leaf)) == 1, leaf


def test_resonator_validation_errors() -> None:
    """Check the ported validation branches keep their error messages."""
    with pytest.raises(ValueError, match="fewer than 0 straight sections"):
        resonator(
            length=4000.0,
            meanders=0,
            start_with_bend=True,
            end_with_bend=True,
        )
    with pytest.raises(ValueError, match="too short"):
        resonator(length=10.0, meanders=6)
    with pytest.raises(
        ValueError,
        match=r"Resonator length 1800(?:\.0)? is too short for 6 meanders",
    ):
        quarter_wave_resonator_coupled(length=1800.0, meanders=6)
