"""SAX model mapping and circuit tests for the v10 coupled quarter-wave resonator."""

from __future__ import annotations

import gdsfactory as gf
import jax.numpy as jnp
import numpy as np
import pytest
import sax

import qpdk
from qpdk._v10.circuit import get_circuit_netlist
from qpdk.models import models as qpdk_models
from qpdk.models.cpw import get_cpw_dimensions
from qpdk.models.resonator import (
    quarter_wave_resonator_coupled as quarter_wave_resonator_coupled_model,
)
from qpdk.models.waveguides import CHIP_LAYERS, tsv_transition_double_sided

_FREQUENCIES = jnp.linspace(4e9, 8e9, 21)
_CIRCUIT_PORTS = ("coupling_o1", "coupling_o2", "resonator_o1")
_REQUIRED_MODELS = {
    "coupler_straight": "qpdk.models.couplers",
    "open_2_port": "qpdk.models.generic",
    "resonator_coupled": "qpdk.models.resonator",
    "resonator_meander": "qpdk.models.resonator_sections",
    "short": "qpdk.models.generic",
    "straight": "qpdk.models.waveguides",
}


def _instance_keys(netlist: dict, leaf: str) -> list[str]:
    """Return sorted netlist instance keys whose component leaf matches."""
    return sorted(
        name
        for name, instance in netlist["instances"].items()
        if instance["component"].rsplit(".", 1)[-1] == leaf
    )


def _s_matrix(
    s_params: sax.SDict,
    ports: tuple[str, ...],
    n_frequencies: int,
) -> jnp.ndarray:
    """Return the dense S-matrix in port order from a SAX result."""
    matrix = jnp.zeros((n_frequencies, len(ports), len(ports)), dtype=complex)
    for row, output_port in enumerate(ports):
        for column, input_port in enumerate(ports):
            value = s_params.get((output_port, input_port))
            if value is not None:
                matrix = matrix.at[:, row, column].set(value)
    return matrix


def _assert_passive(
    s_params: sax.SDict,
    ports: tuple[str, ...],
    n_frequencies: int,
) -> None:
    """Assert that every singular value of the S-matrix is at most one."""
    matrix = _s_matrix(s_params, ports, n_frequencies)
    singular_values = jnp.linalg.svd(matrix, compute_uv=False)
    assert bool(jnp.isfinite(matrix).all())
    assert float(jnp.max(singular_values)) <= 1.0 + 1e-6


def _assert_valid_instance_names(netlist: dict) -> None:
    """Assert every netlist instance name is a valid Python identifier."""
    assert all(name.isidentifier() for name in netlist["instances"])


def _replace_open_2_port_with_open(netlist: dict) -> dict:
    """Replace the open_2_port instance with a single ideal open on o1."""
    open_key = _instance_keys(netlist, "open_2_port")[0]
    instances = dict(netlist["instances"])
    instances[open_key] = {
        **instances[open_key],
        "component": "open",
        "settings": {},
    }
    replaced = dict(netlist)
    replaced["instances"] = instances
    replaced["ports"] = {
        name: endpoint
        for name, endpoint in netlist["ports"].items()
        if name != "resonator_o1"
    }
    if "connections" in netlist:
        endpoint = f"{open_key},o2"
        replaced["connections"] = {
            p1: p2
            for p1, p2 in netlist["connections"].items()
            if endpoint not in {p1, p2}
        }
    return replaced


def test_resonator_model_mapping_uses_qpdk_models() -> None:
    """Check the mapping exposes the existing QPDK models for netlist names."""
    for name, module in _REQUIRED_MODELS.items():
        model = qpdk_models[name]
        assert callable(model)
        assert model.__module__ == module


def test_quarter_wave_resonator_coupled_netlist() -> None:
    """Evaluate the split resonator netlist from the public v10 cell."""
    component = qpdk.cells.quarter_wave_resonator_coupled()
    netlist = get_circuit_netlist(component)

    assert set(netlist["ports"]) == set(_CIRCUIT_PORTS)
    _assert_valid_instance_names(netlist)
    for leaf in ("coupler_straight", "open_2_port", "resonator_meander", "short"):
        assert len(_instance_keys(netlist, leaf)) == 1

    circuit, _ = sax.circuit(
        netlist, models=qpdk_models, ignore_impossible_connections=False
    )
    s_params = circuit(f=_FREQUENCIES)

    assert set(sax.get_ports(s_params)) == set(_CIRCUIT_PORTS)
    _assert_passive(s_params, _CIRCUIT_PORTS, len(_FREQUENCIES))


def test_quarter_wave_resonator_coupled_with_explicit_open_termination() -> None:
    """Replace open_2_port with one ideal open and check the feedline response."""
    component = qpdk.cells.quarter_wave_resonator_coupled()
    netlist = get_circuit_netlist(component)
    original_circuit, _ = sax.circuit(
        netlist, models=qpdk_models, ignore_impossible_connections=False
    )
    original_s = original_circuit(f=_FREQUENCIES)
    assert set(sax.get_ports(original_s)) == set(_CIRCUIT_PORTS)

    terminated = _replace_open_2_port_with_open(netlist)
    assert "resonator_o1" not in terminated["ports"]
    coupler_key = _instance_keys(terminated, "coupler_straight")[0]
    open_key = _instance_keys(terminated, "open")[0]
    coupler_open = {f"{coupler_key},o1", f"{open_key},o1"}
    assert any({net["p1"], net["p2"]} == coupler_open for net in terminated["nets"])

    circuit, _ = sax.circuit(
        terminated, models=qpdk_models, ignore_impossible_connections=False
    )
    s_params = circuit(f=_FREQUENCIES)
    probeline_ports = ("coupling_o1", "coupling_o2")

    assert set(sax.get_ports(s_params)) == set(probeline_ports)
    _assert_passive(s_params, probeline_ports, len(_FREQUENCIES))
    for output_port in probeline_ports:
        for input_port in probeline_ports:
            key = (output_port, input_port)
            assert jnp.allclose(s_params[key], original_s[key], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    ("meanders", "start_with_bend"),
    [(0, False), (2, True)],
)
def test_quarter_wave_resonator_coupled_nested_branch(
    meanders: int,
    start_with_bend: bool,
) -> None:
    """Evaluate the nested coupled-resonator fallback through its model."""
    component = qpdk.cells.quarter_wave_resonator_coupled(
        length=2000.0,
        meanders=meanders,
        start_with_bend=start_with_bend,
    )
    netlist = get_circuit_netlist(component)

    assert len(_instance_keys(netlist, "resonator_coupled")) == 1
    assert len(_instance_keys(netlist, "short")) == 1
    assert set(netlist["ports"]) == set(_CIRCUIT_PORTS)
    _assert_valid_instance_names(netlist)

    circuit, _ = sax.circuit(
        netlist, models=qpdk_models, ignore_impossible_connections=False
    )
    s_params = circuit(f=_FREQUENCIES)

    assert set(sax.get_ports(s_params)) == set(_CIRCUIT_PORTS)
    _assert_passive(s_params, _CIRCUIT_PORTS, len(_FREQUENCIES))


@pytest.mark.parametrize(
    "layout_settings",
    [
        {},
        {"end_with_bend": True, "meanders": 3},
        {"start_with_bend": True},
        {"meanders": 0},
        {"meanders": 1},
        {"coupling_straight_length": 500.0},
    ],
)
def test_layout_netlist_matches_whole_device_model(
    layout_settings: dict[str, int | bool | float],
) -> None:
    """Check the extracted netlist response matches the whole-device model."""
    frequencies = jnp.linspace(4e9, 10e9, 101)
    layout = qpdk.cells.quarter_wave_resonator_coupled(**layout_settings)
    netlist = get_circuit_netlist(layout)
    _assert_valid_instance_names(netlist)
    circuit, _ = sax.circuit(
        netlist, models=qpdk_models, ignore_impossible_connections=False
    )
    section_response = circuit(f=frequencies)
    modeled_length = sum(
        instance["settings"]["length"]
        for instance in netlist["instances"].values()
        if instance["component"].rsplit(".", 1)[-1]
        in {"resonator_coupled", "resonator_meander", "straight"}
        or instance["component"].rsplit(".", 1)[-1] == "coupler_straight"
    )
    assert abs(modeled_length - layout.info["length"]) <= 0.003
    whole_response = quarter_wave_resonator_coupled_model(
        f=frequencies,
        length=modeled_length,
        coupling_straight_length=float(
            layout_settings.get("coupling_straight_length", 200.0)
        ),
    )
    for key in whole_response:
        np.testing.assert_allclose(
            section_response[key], whole_response[key], rtol=1e-10, atol=1e-10
        )


@pytest.mark.parametrize(
    ("chip", "front_layer", "back_layer"),
    [("bottom", (1, 0), (3, 0)), ("top", (2, 0), (4, 0))],
)
def test_tsv_transition_double_sided_cross_sections(
    chip: str,
    front_layer: tuple[int, int],
    back_layer: tuple[int, int],
) -> None:
    """Resolve each chip's cross-sections and evaluate the two-sided TSV."""
    layers = CHIP_LAYERS[chip]
    front_xs = gf.get_cross_section(layers.front_cross_section)
    back_xs = gf.get_cross_section(layers.back_cross_section)
    assert tuple(front_xs.layer) == front_layer
    assert tuple(back_xs.layer) == back_layer
    assert get_cpw_dimensions(layers.front_cross_section) == pytest.approx((10.0, 6.0))
    assert get_cpw_dimensions(layers.back_cross_section) == pytest.approx((10.0, 6.0))

    frequencies = jnp.linspace(4e9, 10e9, 7)
    s_params = tsv_transition_double_sided(f=frequencies, chip=chip)
    assert set(sax.get_ports(s_params)) == {"o1", "o2"}
    assert all(jnp.isfinite(value).all() for value in s_params.values())
    _assert_passive(s_params, ("o1", "o2"), len(frequencies))
