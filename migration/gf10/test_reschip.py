"""Geometry, port, routing, and setting tests for the v10 resonator test chip."""

from __future__ import annotations

import gdsfactory as gf
import pytest

import qpdk
from qpdk import LAYER, PDK, cells
from qpdk.samples.resonator_test_chip import (
    filled_resonator_test_chip,
    resonator_test_chip_python,
)


def _flattened(component: gf.Component) -> gf.Component:
    """Return a flattened copy of a component for geometry checks."""
    geometry = component.copy()
    geometry.flatten()
    return geometry


def _instance(component: gf.Component, name: str) -> gf.Instance:
    """Return a named instance and fail if it is missing."""
    instance = component.instance(name)
    assert instance is not None, name
    return instance


def _netlist_instances(component: gf.Component) -> dict:
    """Return netlist instances keyed by instance name."""
    return component.get_netlist(on_dangling_port="ignore")["instances"]


def _expected_resonator_lengths(length: float) -> list[float]:
    """Return the linear resonator length ramp used by the chip."""
    start = 0.9 * length
    stop = 1.275 * length
    return [start + (stop - start) * index / 15 for index in range(16)]


def test_public_name() -> None:
    """Check the chip is registered on the PDK with its sample tags."""
    assert qpdk.cells is cells
    assert PDK.cells["resonator_test_chip_python"] is resonator_test_chip_python
    assert set(resonator_test_chip_python.tags) == {"samples", "resonators"}
    assert callable(filled_resonator_test_chip)


def test_default_ports_and_settings() -> None:
    """Check the four launcher waveports and the recorded defaults."""
    component = resonator_test_chip_python()
    expected_ports = {
        "o1": ((0.0, 1000.0), 180.0),
        "o2": ((9000.0, 1000.0), 0.0),
        "o3": ((0.0, 0.0), 180.0),
        "o4": ((9000.0, 0.0), 0.0),
    }

    assert set(component.ports.names()) == set(expected_ports)
    assert len(component.ports) == 4
    for name, (center, orientation) in expected_ports.items():
        port = component.ports[name]
        assert port.center == pytest.approx(center)
        assert port.orientation % 360 == pytest.approx(orientation)
        assert port.width == pytest.approx(200.0)
        assert tuple(port.layer) == (1, 0)
        assert port.domain == "electrical"
        assert port.port_type == "electrical"

    assert set(component.settings) == {
        "probeline_length",
        "probeline_separation",
        "resonator_length",
        "coupling_length",
        "coupling_gap",
    }
    assert component.settings["probeline_length"] == pytest.approx(9000.0)
    assert component.settings["probeline_separation"] == pytest.approx(1000.0)
    assert component.settings["resonator_length"] == pytest.approx(4000.0)
    assert component.settings["coupling_length"] == pytest.approx(200.0)
    assert component.settings["coupling_gap"] == pytest.approx(4.0)


def test_route_lengths_and_placements() -> None:
    """Check the named instances, route lengths, and probeline placements."""
    component = resonator_test_chip_python()
    assert len(list(component.insts)) == 42
    expected_lengths = _expected_resonator_lengths(4000.0)
    netlist_instances = _netlist_instances(component)
    spacing = 1000.0
    coupling_length = 200.0
    first_x_by_line = {"bot": 920.286, "top": 928.619}

    for line_index, (line, y_pos) in enumerate((("bot", 0.0), ("top", 1000.0))):
        first_x = first_x_by_line[line]
        west_sbend_length = first_x - 500.0
        east_sbend_length = 1100.0 - first_x

        west_sbend = _instance(component, f"probeline_sbend_west_{line}")
        west_netlist = netlist_instances[f"probeline_sbend_west_{line}"]
        west_settings = west_netlist["settings"]
        assert tuple(west_settings["size"]) == pytest.approx(
            (west_sbend_length, 0.0), abs=2e-3
        )
        assert west_settings["cross_section"] == "coplanar_waveguide"
        assert west_sbend.ports["o1"].center == pytest.approx((300.0, y_pos), abs=2e-3)
        assert west_sbend.ports["o2"].center == pytest.approx(
            (first_x - 200.0, y_pos), abs=2e-3
        )

        west_straight = _instance(component, f"probeline_straight_west_{line}")
        west_straight_settings = netlist_instances[f"probeline_straight_west_{line}"][
            "settings"
        ]
        assert west_straight_settings["length"] == pytest.approx(200.0)
        assert west_straight_settings["cross_section"] == "coplanar_waveguide"
        assert west_straight.ports["o1"].center == pytest.approx(
            (first_x, y_pos), abs=2e-3
        )
        assert west_straight.ports["o2"].center == pytest.approx(
            (first_x - 200.0, y_pos), abs=2e-3
        )

        east_straight = _instance(component, f"probeline_straight_east_{line}")
        east_straight_settings = netlist_instances[f"probeline_straight_east_{line}"][
            "settings"
        ]
        assert east_straight_settings["length"] == pytest.approx(400.0)
        assert east_straight_settings["cross_section"] == "coplanar_waveguide"
        assert east_straight.ports["o1"].center == pytest.approx(
            (first_x + 7200.0, y_pos), abs=2e-3
        )
        assert east_straight.ports["o2"].center == pytest.approx(
            (first_x + 7600.0, y_pos), abs=2e-3
        )

        east_sbend = _instance(component, f"probeline_sbend_east_{line}")
        east_settings = netlist_instances[f"probeline_sbend_east_{line}"]["settings"]
        assert tuple(east_settings["size"]) == pytest.approx(
            (east_sbend_length, 0.0), abs=2e-3
        )
        assert east_settings["cross_section"] == "coplanar_waveguide"
        assert east_sbend.ports["o1"].center == pytest.approx(
            (first_x + 7600.0, y_pos), abs=2e-3
        )
        assert east_sbend.ports["o2"].center == pytest.approx((8700.0, y_pos), abs=2e-3)

        for route_index in range(1, 8):
            route_name = f"probeline_straight_{line}_{route_index}"
            route = _instance(component, route_name)
            route_settings = netlist_instances[route_name]["settings"]
            assert route_settings["length"] == pytest.approx(800.0, abs=2e-3)
            assert route_settings["cross_section"] == "coplanar_waveguide"
            start_x = first_x + (route_index - 1) * spacing + coupling_length
            assert route.ports["o1"].center == pytest.approx((start_x, y_pos), abs=2e-3)
            assert route.ports["o2"].center == pytest.approx(
                (start_x + spacing - coupling_length, y_pos), abs=2e-3
            )

        for resonator_index in range(1, 9):
            resonator_name = f"resonator_{line}_{resonator_index}"
            resonator = _instance(component, resonator_name)
            settings = netlist_instances[resonator_name]["settings"]
            expected_length = expected_lengths[line_index + 2 * (resonator_index - 1)]
            assert settings["length"] == pytest.approx(expected_length)
            assert settings["coupling_gap"] == pytest.approx(4.0)
            assert settings["coupling_straight_length"] == pytest.approx(200.0)
            assert settings["meanders"] == 6
            assert settings["cross_section"] == "coplanar_waveguide"
            assert settings["cross_section_non_resonator"] == "coplanar_waveguide"
            x_position = first_x + (resonator_index - 1) * spacing
            assert resonator.ports["coupling_o1"].center == pytest.approx(
                (x_position, y_pos), abs=2e-3
            )
            assert resonator.ports["coupling_o2"].center == pytest.approx(
                (x_position + coupling_length, y_pos), abs=2e-3
            )


def test_custom_chip_parameters() -> None:
    """Check custom parameters move ports and resize the probeline routes."""
    probeline_length = 7200.0
    probeline_separation = 600.0
    resonator_length = 3600.0
    coupling_length = 150.0
    coupling_gap = 10.0
    component = resonator_test_chip_python(
        probeline_length=probeline_length,
        probeline_separation=probeline_separation,
        resonator_length=resonator_length,
        coupling_length=coupling_length,
        coupling_gap=coupling_gap,
    )

    assert component.settings["probeline_length"] == pytest.approx(7200.0)
    assert component.settings["probeline_separation"] == pytest.approx(600.0)
    assert component.settings["resonator_length"] == pytest.approx(3600.0)
    assert component.settings["coupling_length"] == pytest.approx(150.0)
    assert component.settings["coupling_gap"] == pytest.approx(10.0)

    for name, center, orientation in (
        ("o1", (0.0, 600.0), 180.0),
        ("o2", (7200.0, 600.0), 0.0),
        ("o3", (0.0, 0.0), 180.0),
        ("o4", (7200.0, 0.0), 0.0),
    ):
        port = component.ports[name]
        assert port.center == pytest.approx(center)
        assert port.orientation % 360 == pytest.approx(orientation)
        assert port.width == pytest.approx(200.0)

    netlist_instances = _netlist_instances(component)
    route = _instance(component, "probeline_straight_bot_1")
    expected_route_length = probeline_length / 9 - coupling_length
    route_settings = netlist_instances["probeline_straight_bot_1"]["settings"]
    assert route_settings["length"] == pytest.approx(expected_route_length, abs=2e-3)
    assert route_settings["cross_section"] == "coplanar_waveguide"
    route_span = route.ports["o2"].center[0] - route.ports["o1"].center[0]
    assert route_span == pytest.approx(expected_route_length, abs=2e-3)

    resonator_settings = netlist_instances["resonator_bot_1"]["settings"]
    assert resonator_settings["length"] == pytest.approx(3240.0)
    assert resonator_settings["coupling_gap"] == pytest.approx(10.0)
    assert resonator_settings["coupling_straight_length"] == pytest.approx(150.0)


def test_flattened_mask_layers_and_bounds() -> None:
    """Check the flattened mask extents and the open-stub draw area difference."""
    geometry = _flattened(resonator_test_chip_python())
    expected_bounds_and_areas = {
        LAYER.M1_DRAW: ((0.0, -1219.0, 9000.0, 2219.0), 1066154.781184),
        LAYER.M1_ETCH: ((0.0, -1225.0, 9000.0, 2225.0), 1245258.686728),
        LAYER.WG: ((0.0, -1219.0, 9000.0, 2219.0), 1065994.781184),
    }
    for layer, (bounds, area) in expected_bounds_and_areas.items():
        assert geometry.area(layer) == pytest.approx(area, abs=0.01)
        (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(layer)
        assert (xmin, ymin, xmax, ymax) == pytest.approx(bounds, abs=1e-3)

    draw_area = geometry.area(LAYER.M1_DRAW)
    wg_area = geometry.area(LAYER.WG)
    assert draw_area > wg_area > 0.0
    # Each of the 16 open terminations adds a 10 um^2 draw-only stub.
    assert draw_area - wg_area == pytest.approx(160.0)
