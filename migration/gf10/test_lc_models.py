"""SAX tests for the v10 inductor, drum and nanowire models."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import pytest
import sax

import qpdk.models as models_module
from qpdk import cells, tech
from qpdk.models import (
    drum_lc_resonator,
    drum_lc_resonator_fem_model,
    lumped_element_resonator,
    meander_inductor,
    meander_inductor_fullwave_model,
    meander_inductor_inductance_analytical,
    models as model_registry,
    nanowire_resonator,
    vacuum_gap_capacitance_analytical,
    vacuum_gap_capacitor,
)
from qpdk.models.capacitor import interdigital_capacitor_capacitance_analytical
from qpdk.models.cpw import cpw_ep_r_from_cross_section
from qpdk.models.drum import DRUM_PARASITIC_CAPACITANCE, DRUM_THICKNESS, VACUUM_GAP
from qpdk.models.generic import (
    capacitor as lumped_capacitor,
    inductor as lumped_inductor,
    lc_resonator,
)
from qpdk.models.nanowire import nanowire_resonator_parameters
from qpdk.models.waveguides import straight as straight_model


def _s_matrix(s_params: sax.SDict, ports: tuple[str, ...]) -> jnp.ndarray:
    """Return the dense S-matrix in port order."""
    n_frequencies = jnp.shape(s_params[ports[0], ports[0]])[0]
    matrix = jnp.zeros((n_frequencies, len(ports), len(ports)), dtype=complex)
    for row, output_port in enumerate(ports):
        for column, input_port in enumerate(ports):
            value = s_params.get((output_port, input_port))
            if value is not None:
                matrix = matrix.at[:, row, column].set(value)
    return matrix


def _assert_finite_passive(s_params: sax.SDict, ports: tuple[str, ...]) -> None:
    """Assert complete, finite, reciprocal and passive S-parameters."""
    assert set(sax.get_ports(s_params)) == set(ports)
    assert set(s_params) == {(a, b) for a in ports for b in ports}
    matrix = _s_matrix(s_params, ports)
    assert bool(jnp.isfinite(matrix).all())
    singular_values = jnp.linalg.svd(matrix, compute_uv=False)
    assert float(jnp.max(singular_values)) <= 1.0 + 1e-6
    assert bool(jnp.allclose(matrix, matrix.swapaxes(-1, -2), atol=1e-6, rtol=1e-5))


def test_public_registry_exposes_lc_models() -> None:
    """The public registry exposes the enabled inductor, drum and nanowire models."""
    expected = {
        "drum_lc_resonator": "qpdk.models.drum",
        "lumped_element_resonator": "qpdk.models.inductor",
        "meander_inductor": "qpdk.models.inductor",
        "nanowire_resonator": "qpdk.models.nanowire",
        "vacuum_gap_capacitor": "qpdk.models.drum",
    }
    for name, module in expected.items():
        assert name in models_module.__all__
        model = getattr(models_module, name)
        assert model_registry[name] is model
        assert model.__module__ == module
    assert "meander_inductor_fullwave_model" not in model_registry
    assert "drum_lc_resonator_fem_model" not in model_registry
    assert callable(meander_inductor_fullwave_model)
    assert callable(drum_lc_resonator_fem_model)


@pytest.mark.parametrize(
    "model",
    [
        meander_inductor,
        lumped_element_resonator,
        nanowire_resonator,
        vacuum_gap_capacitor,
        drum_lc_resonator,
    ],
    ids=[
        "meander_inductor",
        "lumped_element_resonator",
        "nanowire_resonator",
        "vacuum_gap_capacitor",
        "drum_lc_resonator",
    ],
)
def test_models_jit_finite_and_passive(model: Callable[..., sax.SDict]) -> None:
    """Every enabled two-port LC model jits to finite, passive S-parameters."""
    frequencies = jnp.linspace(4e9, 8e9, 9)
    result = jax.jit(lambda f: model(f=f))(frequencies)
    jax.block_until_ready(result)
    _assert_finite_passive(result, ("o1", "o2"))


@pytest.mark.parametrize(
    ("cross_section", "n_turns", "turn_length"),
    [
        ("meander_inductor_cross_section", 3, 80.0),
        ("meander_inductor_cross_section", 5, 120.0),
        ("cpw", 3, 120.0),
    ],
)
def test_meander_model_matches_drawn_layout(
    cross_section: str,
    n_turns: int,
    turn_length: float,
) -> None:
    """The inductor model uses the wire width and gap the v10 cell draws."""
    component = cells.meander_inductor(
        n_turns=n_turns,
        turn_length=turn_length,
        cross_section=cross_section,
    )
    wire_width = component.ports["o1"].width
    wire_gap = (
        abs(component.ports["o2"].center[1] - component.ports["o1"].center[1])
        / (n_turns - 1)
        - wire_width
    )
    assert component.info["n_squares"] == pytest.approx(
        (n_turns * turn_length + (n_turns - 1) * wire_gap) / wire_width
    )
    sheet_inductance = 0.4e-12
    inductance = meander_inductor_inductance_analytical(
        n_turns=n_turns,
        turn_length=turn_length,
        wire_width=wire_width,
        wire_gap=wire_gap,
        sheet_inductance=sheet_inductance,
    )
    frequencies = jnp.linspace(4e9, 8e9, 7)
    expected = lumped_inductor(f=frequencies, inductance=inductance)
    actual = meander_inductor(
        f=frequencies,
        n_turns=n_turns,
        turn_length=turn_length,
        cross_section=cross_section,
        sheet_inductance=sheet_inductance,
    )
    for key, value in expected.items():
        assert jnp.allclose(actual[key], value, rtol=1e-6, atol=1e-12), key


def test_lumped_element_model_matches_layout_settings() -> None:
    """The lumped resonator model follows the v10 cell settings and geometry."""
    fingers = 5
    finger_length = 20.0
    finger_gap = 2.0
    finger_thickness = 5.0
    n_turns = 5
    cross_section = "meander_inductor_cross_section"
    sheet_inductance = 0.4e-12
    component = cells.lumped_element_resonator(
        fingers=fingers,
        finger_length=finger_length,
        finger_gap=finger_gap,
        finger_thickness=finger_thickness,
        n_turns=n_turns,
        cross_section=cross_section,
    )
    assert component.info["capacitor_fingers"] == fingers
    assert component.info["capacitor_finger_length"] == pytest.approx(finger_length)
    wire_width = component.ports["o1"].width
    cap_width = 2 * finger_thickness + finger_length + finger_gap
    turn_length = cap_width - 4 * wire_width
    wire_gap = (
        component.info["total_wire_length"] - 2 * wire_width - n_turns * turn_length
    ) / (n_turns - 1)
    assert component.info["inductor_n_squares"] == pytest.approx(
        component.info["total_wire_length"] / wire_width
    )
    capacitance = interdigital_capacitor_capacitance_analytical(
        fingers=fingers,
        finger_length=finger_length,
        finger_gap=finger_gap,
        thickness=finger_thickness,
        ep_r=cpw_ep_r_from_cross_section(cross_section),
    )
    inductance = meander_inductor_inductance_analytical(
        n_turns=n_turns,
        turn_length=turn_length,
        wire_width=wire_width,
        wire_gap=wire_gap,
        sheet_inductance=sheet_inductance,
    )
    frequencies = jnp.linspace(4e9, 8e9, 7)
    expected = lc_resonator(
        f=frequencies,
        capacitance=capacitance,
        inductance=inductance,
    )
    actual = lumped_element_resonator(
        f=frequencies,
        fingers=fingers,
        finger_length=finger_length,
        finger_gap=finger_gap,
        finger_thickness=finger_thickness,
        n_turns=n_turns,
        sheet_inductance=sheet_inductance,
        cross_section=cross_section,
    )
    for key, value in expected.items():
        assert jnp.allclose(actual[key], value, rtol=1e-6, atol=1e-12), key


@pytest.mark.parametrize("corner_style", ["sharp", "round"])
def test_nanowire_model_matches_layout_settings(corner_style: str) -> None:
    """The nanowire model shares layout settings and squares with the v10 cell."""
    shared = {
        "wire_width": 0.2,
        "wire_length": 30.0,
        "n_turns": 3,
        "wire_gap": 0.5,
        "lead_length": 0.4,
        "corner_style": corner_style,
        "pad_width": 200.0,
        "pad_height": 100.0,
        "pad_ground_gap": 30.0,
        "coupling_gap": 3.0,
        "cross_section": "cpw",
    }
    component = cells.nanowire_resonator(**shared, feedline_length=300.0)
    params = nanowire_resonator_parameters(**shared)
    assert component.info["wire_gap"] == pytest.approx(shared["wire_gap"])
    assert component.info["lead_length"] == pytest.approx(shared["lead_length"])
    assert float(params["n_squares"]) == pytest.approx(component.info["n_squares"])
    assert float(params["n_squares"]) == pytest.approx(
        tech.meander_n_squares_drawn(
            shared["n_turns"],
            shared["wire_length"],
            shared["wire_width"],
            shared["wire_gap"],
            corner_style,
            None,
        )
        + 2 * shared["lead_length"] / shared["wire_width"]
    )


def test_nanowire_model_shares_cell_defaults() -> None:
    """The nanowire model and v10 cell share parameter names and defaults."""
    model_parameters = inspect.signature(nanowire_resonator).parameters
    parameter_parameters = inspect.signature(nanowire_resonator_parameters).parameters
    cell_parameters = inspect.signature(cells.nanowire_resonator).parameters
    circuit_only = {"f", "sheet_inductance", "thickness", "coupling_capacitance"}
    shared = set(model_parameters) - circuit_only
    assert shared <= set(cell_parameters)
    for name in shared:
        assert model_parameters[name].default == cell_parameters[name].default, name
    layout_only = set(parameter_parameters) - {
        "sheet_inductance",
        "thickness",
        "coupling_capacitance",
    }
    assert layout_only <= set(cell_parameters)
    for name in layout_only:
        assert parameter_parameters[name].default == cell_parameters[name].default, name


def test_nanowire_model_uses_layout_feedline() -> None:
    """The far-off-resonance phase follows the drawn feedline length."""
    shared = {
        "wire_width": 0.2,
        "wire_length": 30.0,
        "n_turns": 3,
        "wire_gap": 0.5,
        "lead_length": 0.4,
        "pad_width": 200.0,
        "pad_height": 100.0,
        "pad_ground_gap": 30.0,
        "coupling_gap": 3.0,
        "cross_section": "cpw",
    }
    component = cells.nanowire_resonator(**shared, feedline_length=300.0)
    feedline_length = abs(
        component.ports["o2"].center[0] - component.ports["o1"].center[0]
    )
    assert feedline_length == pytest.approx(300.0)
    frequencies = jnp.array([20e9])
    actual = nanowire_resonator(
        f=frequencies,
        **shared,
        feedline_length=feedline_length,
        coupling_capacitance=1e-20,
    )
    expected = straight_model(
        f=frequencies,
        length=feedline_length,
        cross_section="cpw",
    )
    assert jnp.allclose(actual["o2", "o1"], expected["o2", "o1"], atol=1e-6)


def test_vacuum_gap_capacitor_matches_layout_radius_and_stack() -> None:
    """The drum capacitor model follows the v10 cell radius and stack gap."""
    radius = 5.0
    component = cells.vacuum_gap_capacitor(radius=radius)
    gap = component.info["vacuum_gap"]
    assert gap == pytest.approx(tech.get_vacuum_gap())
    assert gap == pytest.approx(VACUUM_GAP)
    assert (
        pytest.approx(tech.LAYER_STACK.layers["VacuumGap_Top"].thickness)
        == DRUM_THICKNESS
    )
    assert component.info["overlap_area"] == pytest.approx(math.pi * radius**2)
    capacitance = vacuum_gap_capacitance_analytical(radius=radius, gap=gap)
    frequencies = jnp.linspace(4e9, 8e9, 7)
    expected = lumped_capacitor(f=frequencies, capacitance=capacitance)
    actual = vacuum_gap_capacitor(f=frequencies, radius=radius)
    for key, value in expected.items():
        assert jnp.allclose(actual[key], value, rtol=1e-6, atol=1e-12), key


def test_drum_resonator_model_matches_layout_settings() -> None:
    """The drum resonator model follows the v10 cell inductance and capacitance."""
    radius = 4.0
    n_turns = 3
    turn_length = 40.0
    layout = cells.drum_lc_resonator(
        radius=radius,
        support="legs",
        n_turns=n_turns,
        turn_length=turn_length,
        coupling_gap=5.0,
        coupling_pad_size=10.0,
        margin=8.0,
    )
    assert layout.settings["radius"] == pytest.approx(radius)
    assert layout.settings["n_turns"] == n_turns
    assert layout.settings["turn_length"] == pytest.approx(turn_length)
    wire_width = layout.info["total_wire_length"] / layout.info["n_squares"]
    wire_gap = (layout.info["total_wire_length"] - n_turns * turn_length) / (
        n_turns - 1
    )
    assert wire_width == pytest.approx(2.0)
    assert wire_gap == pytest.approx(4.0)
    inductance = meander_inductor_inductance_analytical(
        n_turns=n_turns,
        turn_length=turn_length,
        wire_width=wire_width,
        wire_gap=wire_gap,
        sheet_inductance=0.4e-12,
    )
    drum_capacitance = vacuum_gap_capacitance_analytical(
        radius=radius,
        gap=layout.info["vacuum_gap"],
    )
    total_capacitance = drum_capacitance + DRUM_PARASITIC_CAPACITANCE + 1e-15
    resonance = 1 / (2 * jnp.pi * jnp.sqrt(inductance * total_capacitance))
    frequencies = jnp.array([0.9, 1.0, 1.1]) * resonance
    s21 = jnp.abs(
        drum_lc_resonator(
            f=frequencies,
            radius=radius,
            n_turns=n_turns,
            turn_length=turn_length,
        )["o2", "o1"]
    )
    assert float(s21[1]) < 1e-2
    assert float(s21[0]) > 0.99
    assert float(s21[2]) > 0.99


def test_drum_model_shares_cell_defaults() -> None:
    """The drum model and v10 cells share geometry parameter defaults."""
    model_parameters = inspect.signature(drum_lc_resonator).parameters
    cell_parameters = inspect.signature(cells.drum_lc_resonator).parameters
    for name in ("radius", "n_turns", "turn_length", "inductor_cross_section"):
        assert model_parameters[name].default == cell_parameters[name].default, name
    capacitor_model = inspect.signature(vacuum_gap_capacitor).parameters
    capacitor_cell = inspect.signature(cells.vacuum_gap_capacitor).parameters
    assert capacitor_model["radius"].default == capacitor_cell["radius"].default
