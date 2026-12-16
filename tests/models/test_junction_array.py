"""Tests for the Josephson junction array model."""

import itertools
from functools import partial
from typing import Any, final, override

import hypothesis.strategies as st
import jax
import jax.numpy as jnp
import pytest
import sax
from hypothesis import given, settings
from numpy.testing import assert_allclose
from scipy.optimize import brentq

from qpdk.models import models as sax_models
from qpdk.models.constants import Φ_0
from qpdk.models.generic import shunt_admittance
from qpdk.models.junction import (
    _abcd_power,
    _rcsj_admittance,
    josephson_junction,
    josephson_junction_array,
)

from .base import TwoPortModelTestSuite

L_J = 1.9e-9
C_J = 40e-15
IC = Φ_0 / (2 * jnp.pi * L_J)


def _junction(
    f: sax.FloatArrayLike = 5e9,
    ic: float = IC,
    capacitance: float = C_J,
    resistance: float = 1e5,
    ib: float = 0.0,
) -> sax.SDict:
    """The ``josephson_junction`` model with ports ``o1`` and ``o2``."""
    return sax.rename_ports(
        josephson_junction(
            f=f, ic=ic, capacitance=capacitance, resistance=resistance, ib=ib
        ),
        {"left_wide": "o1", "right_wide": "o2"},
    )


def _abcd_b(s: sax.SDict, z0: float = 50.0) -> jax.Array:
    """ABCD ``B`` element of a two-port from its S-parameters (Pozar Table 4.2)."""
    s11, s12, s21, s22 = s["o1", "o1"], s["o1", "o2"], s["o2", "o1"], s["o2", "o2"]
    return z0 * ((1 + s11) * (1 + s22) - s12 * s21) / (2 * s21)


def _analytic_modes(n: int, l_j: float, c_j: float, c_g: float) -> list[float]:
    """Mode frequencies in Hz of the grounded ideal chain, Masluk et al. Eq. (7)."""
    ω_p = 1 / jnp.sqrt(l_j * c_j)
    k = jnp.arange(1, n)
    x = 1 - jnp.cos(jnp.pi * k / n)
    return [
        float(f_k) for f_k in ω_p * jnp.sqrt(x / (c_g / (2 * c_j) + x)) / (2 * jnp.pi)
    ]


@final
class TestJosephsonJunctionArray(TwoPortModelTestSuite):
    """Passivity, reciprocity and shape checks for ``josephson_junction_array``."""

    model_function = josephson_junction_array

    @override
    @staticmethod
    def get_model_kwargs() -> dict:
        """Return a twenty-junction chain with finite shunt resistance."""
        return {"n_junctions": 20, "resistance": 1e6}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ic": 1e-6, "capacitance": 5e-15, "resistance": 10e3},
        {"ic": 2e-7, "capacitance": 40e-15, "resistance": 1e5, "ib": 1e-7},
    ],
)
def test_single_junction_limit(kwargs: dict) -> None:
    """N = 1 is one RCSJ junction in series, referenced to 50 Ω."""
    f = jnp.linspace(1e9, 20e9, 41)
    s_array = josephson_junction_array(f=f, n_junctions=1, **kwargs)
    s_single = _junction(f=f, **kwargs)
    for key, value in s_single.items():
        assert_allclose(s_array[key], value, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("n_junctions", [2, 3, 5])
def test_matches_sax_netlist(n_junctions: int) -> None:
    """The ABCD cascade matches a SAX circuit of junctions and island capacitors."""
    f = jnp.linspace(1e9, 25e9, 31)
    c_g = 2e-15
    resistance = 1e5

    instances = {f"j{i}": "junction" for i in range(n_junctions)}
    instances |= {f"g{i}": "island" for i in range(n_junctions - 1)}
    connections = {}
    for i in range(n_junctions - 1):
        connections[f"j{i},o2"] = f"g{i},o1"
        connections[f"g{i},o2"] = f"j{i + 1},o1"
    circuit, _ = sax.circuit(
        netlist={
            "instances": instances,
            "connections": connections,
            "ports": {"o1": "j0,o1", "o2": f"j{n_junctions - 1},o2"},
        },
        models={
            "junction": partial(_junction, resistance=resistance),
            "island": partial(shunt_admittance, y=2j * jnp.pi * f * c_g),
        },
    )
    s_netlist = circuit(f=f)
    s_array = josephson_junction_array(
        f=f,
        n_junctions=n_junctions,
        ic=IC,
        capacitance=C_J,
        ground_capacitance=c_g,
        resistance=resistance,
    )
    for key in [("o1", "o1"), ("o1", "o2"), ("o2", "o1"), ("o2", "o2")]:
        assert_allclose(s_array[key], s_netlist[key], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    ("n_junctions", "c_g"), [(10, 1e-15), (10, 0.04e-15), (33, 2e-15)]
)
def test_dispersion_matches_analytic(n_junctions: int, c_g: float) -> None:
    """Shorted-chain resonances (zeros of ABCD ``B``) follow Masluk et al. Eq. (7)."""

    def im_b(f: float) -> float:
        """Return the imaginary part of ABCD ``B`` at one frequency."""
        s = josephson_junction_array(
            f=jnp.array([f]),
            n_junctions=n_junctions,
            ic=IC,
            capacitance=C_J,
            ground_capacitance=c_g,
        )
        return float(jnp.imag(_abcd_b(s))[0])

    modes = _analytic_modes(n_junctions, L_J, C_J, c_g)
    # Bracket each root by a tenth of the gap to its neighbours; for small C_g
    # the modes crowd just below the plasma frequency.
    gaps = [b - a for a, b in itertools.pairwise(modes)]
    for k, f_k in enumerate(modes):
        half_width = 0.1 * min(gaps[max(k - 1, 0)], gaps[min(k, len(gaps) - 1)])
        root = brentq(im_b, f_k - half_width, f_k + half_width, xtol=1e-3)
        assert root == pytest.approx(f_k, rel=1e-8)


def test_plasma_frequency_cutoff() -> None:
    """Transmission vanishes at the single-junction plasma frequency 1/√(L_J C_J)."""
    f_p = 1 / (2 * jnp.pi * jnp.sqrt(L_J * C_J))
    assert float(f_p) == pytest.approx(18.26e9, rel=1e-3)
    s = josephson_junction_array(f=jnp.array([f_p]), n_junctions=5)
    assert float(jnp.abs(s["o2", "o1"])[0]) < 1e-6


def test_masluk_lowest_self_resonance() -> None:
    """The fit parameters give the 14.2 GHz lowest mode Masluk et al. report for N = 80."""
    s_grid = jnp.linspace(13e9, 15e9, 2001)
    s = josephson_junction_array(f=s_grid, n_junctions=80)
    im_b = jnp.imag(_abcd_b(s))
    crossing = jnp.flatnonzero(jnp.diff(jnp.sign(im_b)) != 0)
    assert crossing.size == 1
    assert float(s_grid[crossing[0]]) == pytest.approx(14.2e9, rel=5e-3)


def test_low_frequency_inductance() -> None:
    """Well below the self-resonances the chain is a series inductance N L_J."""
    f = jnp.array([10e6])
    n = 43
    s = josephson_junction_array(f=f, n_junctions=n)
    z = _abcd_b(s)
    l_eff = jnp.imag(z) / (2 * jnp.pi * f)
    assert float(l_eff[0]) == pytest.approx(n * L_J, rel=1e-4)


def test_large_array_is_jittable_and_finite() -> None:
    """A 1000-junction chain compiles under jit and stays finite."""
    f = jnp.linspace(1e9, 10e9, 11)
    result = jax.jit(lambda f: josephson_junction_array(f=f, n_junctions=1000))(f)
    assert all(jnp.all(jnp.isfinite(value)) for value in result.values())


@pytest.mark.parametrize("n_junctions", [0, -3, 2**24])
def test_invalid_n_junctions(n_junctions: int) -> None:
    """Reject junction counts outside ``1 <= N < 2**24``."""
    with pytest.raises(ValueError, match="n_junctions"):
        josephson_junction_array(n_junctions=n_junctions)


def test_traced_n_junctions() -> None:
    """``n_junctions`` can be traced: one compilation serves every N."""
    f = jnp.array([5e9, 15e9])
    model = jax.jit(lambda n: josephson_junction_array(f=f, n_junctions=n))
    for n in (1, 7, 43):
        expected = josephson_junction_array(f=f, n_junctions=n)
        result = model(jnp.asarray(n))
        assert_allclose(result["o2", "o1"], expected["o2", "o1"], rtol=1e-12)
    assert jnp.all(jnp.isnan(model(jnp.asarray(0))["o2", "o1"]))


@pytest.mark.parametrize(
    "component", ["josephson_junction_array", "josephson_junction_array_compact"]
)
def test_usable_in_sax_circuit(component: str) -> None:
    """The registered model runs from a SAX netlist, which passes settings as arrays."""
    f = jnp.array([5e9, 15e9])
    cases: list[dict[str, Any]] = [{}, {"n_junctions": 10, "ground_capacitance": 1e-15}]
    # The compact cell shares the array model under its cell name.
    models = {
        **sax_models,
        "josephson_junction_array_compact": josephson_junction_array,
    }
    for settings_ in cases:
        circuit, _ = sax.circuit(
            netlist={
                "instances": {"a": {"component": component, "settings": settings_}},
                "connections": {},
                "ports": {"o1": "a,o1", "o2": "a,o2"},
            },
            models=models,
        )
        s = circuit(f=f)
        expected = josephson_junction_array(f=f, **settings_)
        assert_allclose(s["o2", "o1"], expected["o2", "o1"], rtol=1e-9)


def test_reciprocity_of_long_cascade() -> None:
    """A 1000-junction cascade keeps det(T) = 1, the basis for setting S12 = S21.

    Checked in the passband below the plasma frequency, where the lossless chain's
    ABCD entries stay bounded.
    """
    f = jnp.linspace(1e9, 15e9, 29)
    z_j = 1 / _rcsj_admittance(f, IC, C_J, jnp.inf, 0.0)
    y_g = 2j * jnp.pi * f * 0.04e-15
    t_cell = jnp.stack(
        [
            jnp.stack([1 + z_j * y_g, z_j], axis=-1),
            jnp.stack([y_g, jnp.ones_like(z_j)], axis=-1),
        ],
        axis=-2,
    )
    t = _abcd_power(t_cell, jnp.asarray(999))
    det = t[..., 0, 0] * t[..., 1, 1] - t[..., 0, 1] * t[..., 1, 0]
    assert_allclose(det, 1, atol=1e-6)


@given(
    n_junctions=st.integers(min_value=1, max_value=60),
    c_g=st.floats(min_value=1e-18, max_value=1e-14),
    resistance=st.floats(min_value=1e3, max_value=1e9),
)
@settings(deadline=None, max_examples=20)
def test_passive_hypothesis(n_junctions: int, c_g: float, resistance: float) -> None:
    """The chain is passive for any lossy or lossless parameters."""
    f = jnp.linspace(1e9, 30e9, 15)
    s = josephson_junction_array(
        f=f, n_junctions=n_junctions, ground_capacitance=c_g, resistance=resistance
    )
    for port in ("o1", "o2"):
        power = jnp.abs(s[port, "o1"]) ** 2 + jnp.abs(s[port, "o2"]) ** 2
        assert jnp.all(power <= 1 + 1e-9)
