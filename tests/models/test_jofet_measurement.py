"""Tests for qpdk.models.jofet_measurement - JoFET comparison metrics."""

import math

import hypothesis.strategies as st
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings
from numpy.testing import assert_allclose

from qpdk.logger import logger
from qpdk.models.jofet import rsj_mean_voltage
from qpdk.models.jofet_measurement import (
    gate_pulse_metrics,
    resistive_slope,
    retrapping_current,
    switching_current,
)

TAU = 1e-9
EDGE = 10e-9
TIME = jnp.linspace(0.0, 400e-9, 40001)


def _rsj_sweep(ic: float, rn: float, i_max: float, n: int = 20001):
    current = jnp.linspace(0.0, i_max, n)
    return current, rsj_mean_voltage(current, ic, rn)


@settings(deadline=None)
@given(
    ic=st.floats(min_value=50e-9, max_value=2e-6),
    rn=st.floats(min_value=10.0, max_value=200.0),
    threshold=st.floats(min_value=1e-7, max_value=5e-6),
)
def test_switching_current_matches_rsj(ic: float, rn: float, threshold: float) -> None:
    """On an RSJ curve, I_sw = sqrt(Ic² + (V_th/Rn)²)."""
    expected = math.hypot(ic, threshold / rn)
    current, voltage = _rsj_sweep(ic, rn, 3 * expected)
    assert_allclose(switching_current(current, voltage, threshold), expected, rtol=2e-3)


def test_retrapping_current_on_hysteretic_sweep() -> None:
    """A down-sweep retraps where the voltage first falls to the criterion."""
    ic, rn, ir = 1e-6, 30.0, 0.6e-6
    down = jnp.linspace(3e-6, 0.0, 30001)
    voltage = jnp.where(down > ir, rn * down, 0.0)
    assert_allclose(retrapping_current(down, voltage, 1e-6), ir, rtol=1e-3)
    up = down[::-1]
    up_voltage = rsj_mean_voltage(up, ic, rn)
    assert switching_current(up, up_voltage, 1e-6) > retrapping_current(
        down, voltage, 1e-6
    )


def test_negative_branch_keeps_sign() -> None:
    current, voltage = _rsj_sweep(1e-6, 30.0, 3e-6)
    isw = switching_current(-current, -voltage, 1e-6)
    assert_allclose(isw, -math.hypot(1e-6, 1e-6 / 30.0), rtol=2e-3)


def test_sweep_criteria_return_nan_when_undefined() -> None:
    current, voltage = _rsj_sweep(1e-6, 30.0, 3e-6)
    # Never reaches the criterion.
    assert jnp.isnan(switching_current(current, voltage, 1.0))
    # Starts resistive: the switching point is not on this sweep.
    assert jnp.isnan(switching_current(current[-100:], voltage[-100:], 1e-6))
    # A down-sweep that starts superconducting never retraps.
    assert jnp.isnan(retrapping_current(current[:10][::-1], voltage[:10][::-1], 1e-6))


def test_resistive_slope() -> None:
    current = jnp.linspace(-3e-6, 3e-6, 601)
    assert_allclose(resistive_slope(current, 42.0 * current + 1e-6, 1e-6, 3e-6), 42.0)
    # dV/dI = Rn I / sqrt(I² - Ic²) on the RSJ curve.
    current = jnp.linspace(-3e-6, 3e-6, 60001)
    voltage = rsj_mean_voltage(current, 1e-6, 30.0)
    assert_allclose(
        resistive_slope(current, voltage, 2.99e-6, 3e-6),
        30.0 * 3 / math.sqrt(8),
        rtol=1e-3,
    )
    assert jnp.isnan(resistive_slope(current, voltage, 5e-6, 6e-6))


def _first_order_step(amplitude: float) -> jnp.ndarray:
    return jnp.where(TIME >= EDGE, amplitude * (1 - jnp.exp(-(TIME - EDGE) / TAU)), 0.0)


@pytest.mark.parametrize("amplitude", [1e-5, -2e-6])
def test_first_order_step(amplitude: float) -> None:
    """A single-pole step has rise τ ln 9 and settling τ ln(1/tol)."""
    m = gate_pulse_metrics(TIME, _first_order_step(amplitude), EDGE, noise=0.0)
    assert_allclose(m.step, amplitude, rtol=1e-9)
    assert_allclose(m.rise_time, TAU * math.log(9), rtol=1e-4)
    assert_allclose(m.settling_time, TAU * math.log(50), rtol=1e-4)
    assert_allclose(m.feedthrough, 0.0, atol=0.0)


def test_feedthrough_spike_without_step() -> None:
    spike = jnp.where(TIME >= EDGE, 3e-6 * jnp.exp(-(TIME - EDGE) / TAU), 0.0)
    m = gate_pulse_metrics(TIME, spike, EDGE, noise=0.0)
    assert_allclose(m.feedthrough, 3e-6)
    assert abs(m.step) < 1e-12
    assert math.isnan(m.rise_time)
    assert math.isnan(m.settling_time)


def test_noise_is_estimated_and_limits_settling() -> None:
    rng = np.random.default_rng(0)
    sigma = 1e-7
    noisy = _first_order_step(1e-5) + rng.normal(0.0, sigma, TIME.size)
    m = gate_pulse_metrics(TIME, noisy, EDGE)
    assert_allclose(m.noise, sigma, rtol=0.2)
    assert_allclose(m.rise_time, TAU * math.log(9), rtol=0.1)
    # A 6 % band is 6 σ, above the noise margin z ≈ 5.2 for 39000 samples.
    settled = gate_pulse_metrics(TIME, noisy, EDGE, tolerance=0.06)
    assert_allclose(settled.settling_time, TAU * math.log(1 / 0.06), rtol=0.1)
    # 1 σ and 3.6 σ bands are crossed by noise somewhere on this long trace.
    for tolerance in (0.01, 0.036):
        m = gate_pulse_metrics(TIME, noisy, EDGE, tolerance=tolerance)
        assert math.isnan(m.settling_time)


def test_unsettled_trace_warns() -> None:
    """A trace cut at 2 τ after the edge has not settled."""
    time = jnp.linspace(0.0, EDGE + 2 * TAU, 12001)
    voltage = jnp.where(time >= EDGE, 1e-5 * (1 - jnp.exp(-(time - EDGE) / TAU)), 0.0)
    messages: list[str] = []
    handler_id = logger.add(messages.append, level="WARNING")
    try:
        m = gate_pulse_metrics(time, voltage, EDGE, noise=0.0)
    finally:
        logger.remove(handler_id)
    assert math.isnan(m.settling_time)
    assert any("extend the trace" in str(msg) for msg in messages)


@pytest.mark.parametrize("edge_time", [None, math.nan, math.inf])
def test_missing_edge_time_is_an_error(edge_time: float | None) -> None:
    with pytest.raises(ValueError, match="edge_time is required"):
        gate_pulse_metrics(TIME, _first_order_step(1e-5), edge_time, noise=0.0)  # pyrefly: ignore[bad-argument-type]


def test_edge_outside_trace_is_an_error() -> None:
    with pytest.raises(ValueError, match="outside the trace"):
        gate_pulse_metrics(TIME, _first_order_step(1e-5), -1e-9, noise=0.0)


def test_noise_needs_samples_before_the_edge() -> None:
    edge = float(TIME[3])
    with pytest.raises(ValueError, match="cannot estimate the noise"):
        gate_pulse_metrics(TIME, _first_order_step(1e-5), edge)
    # An explicit noise value makes the same trace usable.
    m = gate_pulse_metrics(TIME, _first_order_step(1e-5), edge, noise=0.0)
    assert_allclose(m.step, 1e-5, rtol=1e-6)
    assert_allclose(m.rise_time, TAU * math.log(9), rtol=1e-4)


def test_rejects_unordered_time() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        gate_pulse_metrics(TIME[::-1], _first_order_step(1e-5), EDGE, noise=0.0)
