"""Tests for qpdk.models.jofet - graphene JoFET compact model."""

import csv
import re
from pathlib import Path

import hypothesis.strategies as st
import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from hypothesis import given, settings
from numpy.testing import assert_allclose
from scipy.stats import spearmanr

from qpdk.models.constants import e, h, ħ
from qpdk.models.jofet import (
    JofetParameters,
    graphene_quantum_capacitance,
    jofet_carrier_density,
    jofet_critical_current,
    jofet_gate_capacitance,
    jofet_normal_resistance,
    jofet_stewart_mccumber,
    rsj_mean_voltage,
    stewart_mccumber,
)
from qpdk.simulation.vacask import VACASK_MODELS_DIR

DATA = Path(__file__).parent / "data" / "jofet_arxiv2401_05089_tg2_digitized.csv"
P = JofetParameters()
GATE = st.floats(min_value=-30.0, max_value=30.0)


def test_hand_computed_values() -> None:
    """Values worked out by hand from the published equations and the defaults."""
    vg = jnp.array([-15.0, -12.5, -6.0, 0.0, 5.0, 10.0])
    assert_allclose(
        jofet_normal_resistance(vg),
        [54.75, 135.28, 31.85, 24.48, 22.18, 20.90],
        rtol=5e-4,
    )
    assert_allclose(
        jofet_critical_current(vg),
        [396.2e-9, 160.3e-9, 681.0e-9, 885.9e-9, 977.9e-9, 1037.9e-9],
        rtol=5e-4,
    )


def test_dirac_point() -> None:
    """At the Dirac point only the residual density remains."""
    assert_allclose(jofet_carrier_density(P.dirac_voltage), P.residual_density)
    rn = P.contact_resistance + P.gate_length / (
        P.width * e * P.mobility * P.residual_density
    )
    assert_allclose(jofet_normal_resistance(P.dirac_voltage), rn)


@settings(deadline=None)
@given(vg=GATE)
def test_icrn_product_is_gate_independent(vg: float) -> None:
    product = jofet_critical_current(vg) * jofet_normal_resistance(vg)
    assert_allclose(product, P.alpha * P.induced_gap / e, rtol=1e-12)


@settings(deadline=None)
@given(dv=st.floats(min_value=0.0, max_value=40.0))
def test_symmetric_about_dirac_point(dv: float) -> None:
    above = jofet_normal_resistance(P.dirac_voltage + dv)
    below = jofet_normal_resistance(P.dirac_voltage - dv)
    assert_allclose(above, below, rtol=1e-12)


@settings(deadline=None)
@given(vg=GATE)
def test_bounds(vg: float) -> None:
    """Rn lies between Rc and its Dirac-point value, so Ic is bounded too."""
    rn = float(jofet_normal_resistance(vg))
    assert P.contact_resistance < rn <= float(jofet_normal_resistance(P.dirac_voltage))
    ic = float(jofet_critical_current(vg))
    assert ic >= float(jofet_critical_current(P.dirac_voltage)) * (1 - 1e-12)
    assert ic < P.alpha * P.induced_gap / (e * P.contact_resistance)


def test_far_from_dirac_point_approaches_contact_resistance() -> None:
    assert_allclose(jofet_normal_resistance(1e5), P.contact_resistance, rtol=1e-4)


def test_overdamped_for_defaults() -> None:
    """The defaults give a non-hysteretic junction over the gate range."""
    beta = jofet_stewart_mccumber(jnp.linspace(-15.0, 10.0, 51))
    assert float(beta.max()) < 1
    assert_allclose(beta.max(), jofet_stewart_mccumber(P.dirac_voltage))


@settings(deadline=None)
@given(
    ic=st.floats(min_value=1e-9, max_value=1e-5),
    ratio=st.floats(min_value=0.0, max_value=1.0),
)
def test_rsj_zero_below_critical_current(ic: float, ratio: float) -> None:
    assert_allclose(rsj_mean_voltage(ratio * ic, ic, 20.0), 0, atol=0)
    assert_allclose(rsj_mean_voltage(-ratio * ic, ic, 20.0), 0, atol=0)


@settings(deadline=None)
@given(
    ic=st.floats(min_value=1e-9, max_value=1e-5),
    ratio=st.floats(min_value=1.001, max_value=1e3),
    rn=st.floats(min_value=1.0, max_value=1e3),
)
def test_rsj_running_state(ic: float, ratio: float, rn: float) -> None:
    """Odd in the current, below I Rn, and approaching I Rn at large bias."""
    i = ratio * ic
    v = float(rsj_mean_voltage(i, ic, rn))
    assert_allclose(v, rn * np.sqrt(i**2 - ic**2), rtol=1e-12)
    assert_allclose(float(rsj_mean_voltage(-i, ic, rn)), -v, rtol=1e-12)
    assert 0 < v < i * rn
    assert_allclose(v / (i * rn), 1, atol=1 / ratio**2)


def test_rsj_gradient_is_finite() -> None:
    grad = jax.vmap(jax.grad(rsj_mean_voltage))(
        jnp.array([0.0, 0.5e-6, 1e-6, 2e-6]), jnp.full(4, 1e-6), jnp.full(4, 20.0)
    )
    assert bool(jnp.all(jnp.isfinite(grad)))
    assert_allclose(grad[:3], 0)


def test_quantum_capacitance_hand_value() -> None:
    """C_q at the residual density, worked out by hand, and its sqrt(n) scaling."""
    c_q = graphene_quantum_capacitance(P.residual_density)
    assert_allclose(c_q * P.gate_length * P.width, 195.1e-15, rtol=1e-3)
    assert_allclose(graphene_quantum_capacitance(4 * P.residual_density), 2 * c_q)


def test_quantum_capacitance_matches_density_of_states() -> None:
    """C_q = e² D(E_F) with the Dirac density of states D = 2 E_F / (π (ħ v_F)²)."""
    n, v_f = 1e16, 1e6
    e_f = ħ * v_f * np.sqrt(np.pi * n)
    assert_allclose(
        graphene_quantum_capacitance(n, v_f),
        e**2 * 2 * e_f / (np.pi * (ħ * v_f) ** 2),
        rtol=1e-12,
    )


@settings(deadline=None)
@given(vg=GATE, c_geo=st.floats(min_value=1e-16, max_value=1e-12))
def test_gate_capacitance_series_limits(vg: float, c_geo: float) -> None:
    """The series C is below both parts and tends to each when the other is large."""
    c_q = graphene_quantum_capacitance(jofet_carrier_density(vg)) * (
        P.gate_length * P.width
    )
    c_g = float(jofet_gate_capacitance(vg, c_geo))
    assert c_g < min(c_geo, float(c_q))
    assert_allclose(c_g, c_geo * c_q / (c_geo + c_q), rtol=1e-12)
    assert_allclose(jofet_gate_capacitance(vg, 1e-3), c_q, rtol=1e-6)
    assert_allclose(jofet_gate_capacitance(vg, c_geo * 1e-9), c_geo * 1e-9, rtol=1e-6)


def test_gate_capacitance_zero_and_infinite_geometry() -> None:
    """Zero has unit slope and infinite geometry recovers the channel Cq."""

    def c_g(c: float) -> jax.Array:
        return jofet_gate_capacitance(0.0, c)

    assert_allclose(c_g(0.0), 0.0)
    assert_allclose(jax.grad(c_g)(0.0), 1.0)
    c_q = (
        graphene_quantum_capacitance(jofet_carrier_density(0.0, P))
        * P.gate_length
        * P.width
    )
    assert_allclose(c_g(jnp.inf), c_q)
    assert jnp.isnan(c_g(-1e-15))


def test_gate_capacitance_is_smallest_at_dirac_point() -> None:
    """The quantum capacitance, and so the gate loading, is lowest at V_Dir."""
    vg = jnp.linspace(-15.0, 10.0, 251)
    c_g = jofet_gate_capacitance(vg, 10e-15)
    assert_allclose(vg[jnp.argmin(c_g)], P.dirac_voltage, atol=0.1)


@settings(deadline=None)
@given(
    ic=st.floats(min_value=1e-9, max_value=1e-3),
    r=st.floats(min_value=0.1, max_value=1e4),
    c=st.floats(min_value=1e-16, max_value=1e-10),
)
def test_stewart_mccumber_scaling(ic: float, r: float, c: float) -> None:
    """β_c = 2π Ic R² C / Φ0: linear in Ic and C, quadratic in R."""
    beta = float(stewart_mccumber(ic, r, c))
    assert_allclose(beta, 2 * np.pi * ic * r**2 * c / (h / (2 * e)), rtol=1e-12)
    assert_allclose(stewart_mccumber(ic, 2 * r, c), 4 * beta, rtol=1e-12)
    assert_allclose(stewart_mccumber(2 * ic, r, 3 * c), 6 * beta, rtol=1e-12)


def test_stewart_mccumber_unity_at_plasma_damping() -> None:
    """β_c = 1 exactly when R C equals 1 / ω_p, the junction plasma frequency."""
    ic, c = 1e-6, 100e-15
    omega_p = np.sqrt(2 * e * ic / (ħ * c))
    assert_allclose(stewart_mccumber(ic, 1 / (omega_p * c), c), 1.0, rtol=1e-12)


def test_jit_vmap_and_grad() -> None:
    vg = jnp.linspace(-15.0, 10.0, 11)
    assert_allclose(jax.jit(jofet_critical_current)(vg), jofet_critical_current(vg))
    # Ic is smallest at the Dirac point, so its slope changes sign there.
    slope = jax.vmap(jax.grad(jofet_critical_current))(vg)
    assert bool(jnp.all(slope[vg < P.dirac_voltage] < 0))
    assert bool(jnp.all(slope[vg > P.dirac_voltage] > 0))
    # The parameters are a pytree, so they can be traced and differentiated.
    grads = jax.jit(jax.grad(jofet_critical_current, argnums=1))(0.0, P)
    assert isinstance(grads, JofetParameters)
    assert float(grads.alpha) > 0


def test_float32_stewart_mccumber_with_small_capacitance() -> None:
    """Both the value and its weighted gradient stay finite in float32."""

    def beta(params: JofetParameters) -> jax.Array:
        return jofet_stewart_mccumber(jnp.float32(P.dirac_voltage), params)

    with jax.enable_x64(False):
        params = P._replace(capacitance=1e-17)
        assert_allclose(beta(params), 8.916e-5, rtol=1e-4)
        derivative = jax.grad(lambda p: 1e5 * beta(p))(params).capacitance
        assert_allclose(derivative, 8.916e17, rtol=1e-4)


def test_rsj_broadcasts_resistance_sequences() -> None:
    """List inputs are supported for the shunt resistance."""
    assert_allclose(
        rsj_mean_voltage(2e-6, 1e-6, [10.0, 20.0]),
        jnp.sqrt(3.0) * 1e-6 * jnp.array([10.0, 20.0]),
    )


def test_verilog_a_defaults_match() -> None:
    """jofet.va and JofetParameters share their defaults."""
    text = (VACASK_MODELS_DIR / "jofet.va").read_text()
    defaults = dict(
        re.findall(r"parameter real (\w+)\s*=\s*(.+?)(?:\s+from\b|;)", text)
    )
    expected = {
        "lg": P.gate_length,
        "w": P.width,
        "eps_r": P.epsilon_r,
        "tox": P.oxide_thickness,
        "mu": P.mobility,
        "rc": P.contact_resistance,
        "nr": P.residual_density,
        "alpha": P.alpha,
        "vdir": P.dirac_voltage,
        "cj": P.capacitance,
    }
    for name, value in expected.items():
        assert_allclose(float(defaults[name]), value, rtol=0, err_msg=name)
    assert defaults["delta"] == "90e-6 * `P_Q"
    assert_allclose(float(defaults["gmin"]), 1e-15, rtol=0, atol=0)
    assert_allclose(90e-6 * e, P.induced_gap)


def _digitized(
    quantity: str,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    with DATA.open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["quantity"] == quantity]
    return (
        np.array([float(row["vg_V"]) for row in rows], dtype=np.float64),
        np.array([float(row["value"]) for row in rows], dtype=np.float64),
    )


def test_trend_matches_digitized_device_data() -> None:
    """The defaults follow device TG#2 of arXiv:2401.05089 (approximate data).

    The data are digitized from published figures, and Ic there is a switching
    current read on a ~12.5 nA grid. The defaults are a least-squares fit to
    these data, so the check covers the trend, the RMS relative error over the
    whole range and the worst point away from the Dirac point, where the
    symmetric model is least accurate.
    """
    for quantity, model, rms_max, tolerance in [
        ("Rn_ohm", jofet_normal_resistance, 0.06, 0.10),
        ("Ic_A", jofet_critical_current, 0.08, 0.16),
    ]:
        vg, measured = _digitized(quantity)
        assert vg.size == 97
        predicted = np.asarray(model(vg), dtype=np.float64)
        rho = spearmanr(predicted.tolist(), measured.tolist()).statistic
        assert rho > 0.98, quantity
        rms = float(np.sqrt(np.mean((predicted / measured - 1) ** 2)))
        assert rms < rms_max, quantity
        away = vg >= -11.0
        assert_allclose(predicted[away], measured[away], rtol=tolerance)
