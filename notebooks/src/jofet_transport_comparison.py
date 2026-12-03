# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [raw] tags=["remove-cell"]
# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = [
#   "qpdk[models] @ git+https://github.com/gdsfactory/quantum-rf-pdk.git",
# ]
# ///

# %% [markdown]
# # Comparing the graphene JoFET model with transport data
#
# ::::{admonition} Required extras
# :class: tip
#
# Needs `models`: `uv sync --extra models` (or `pip install "qpdk[models]"`).
# See the {ref}`extras reference <notebook-extras>`.
# ::::
#
# The compact model in {mod}`qpdk.models.jofet` predicts the normal-state
# resistance $R_\text{n}(V_\text{g})$ and critical current
# $I_\text{c}(V_\text{g})$ of a graphene Josephson field-effect transistor
# (JoFET) {cite:p}`gamaethigeDeviceModelsJosephson2026`. This notebook
#
# 1. fits the model to values digitized from device TG#2 of
#    {cite:t}`generalovWaferscaleCMOScompatibleGraphene2024` and checks the
#    fit on gate voltages it did not see, and
# 2. shows the metrics of {mod}`qpdk.models.jofet_measurement`, which reduce
#    current-voltage sweeps and gate-pulse traces to numbers the model
#    predicts, so that model and measurement go through the same extraction.

# %% tags=["hide-input", "hide-output"]
import sys

if "google.colab" in sys.modules:
    import subprocess

    print("Running in Google Colab. Installing dependencies...")
    subprocess.check_call([
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "qpdk[models] @ git+https://github.com/gdsfactory/quantum-rf-pdk.git",
    ])

# %% tags=["hide-input"]
import csv
import io
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.optimize import minimize
from matplotlib import font_manager, pyplot as plt

import qpdk.colormaps  # ruff: ignore[unused-import] - registers the style colormap
from qpdk.config import PATH
from qpdk.models.jofet import (
    JofetParameters,
    jofet_critical_current,
    jofet_normal_resistance,
    rsj_mean_voltage,
)
from qpdk.models.jofet_measurement import (
    gate_pulse_metrics,
    resistive_slope,
    retrapping_current,
    switching_current,
)

# Agg suppresses notebook figure outputs in headless CI.
if "ipykernel" in sys.modules:
    from IPython import get_ipython
    from matplotlib_inline.backend_inline import set_matplotlib_formats

    if (ipython := get_ipython()) is not None:
        ipython.run_line_magic("matplotlib", "inline")
        set_matplotlib_formats("png", "svg")

jax.config.update("jax_enable_x64", True)

# The checkout stylesheet is absent from installed wheels.
for _style in (PATH.docs / "qpdk.mplstyle", "qpdk"):
    try:
        plt.style.use(_style)
    except OSError:
        continue
    break

# The stylesheet names fonts that only the docs build ships; register them so
# they resolve without docs/ipython_config.py.
_font_dir = os.environ.get("QPDK_DOCS_FONTS_DIR")
for _fonts in (Path(_font_dir) if _font_dir else None, PATH.repo / "build/docs-fonts"):
    if _fonts is not None and _fonts.is_dir():
        for _font in sorted(_fonts.iterdir()):
            if _font.suffix in {".otf", ".ttf"}:
                font_manager.fontManager.addfont(str(_font))
        break


def show_plot() -> None:
    """Show the current figure with Outfit titles, as the docs config does."""
    fig = plt.gcf()
    for text in [ax.title for ax in fig.axes] + list(fig.texts):
        if text.get_text():
            text.set_fontfamily("Outfit")
            text.set_fontweight("bold")
    plt.show()


# %% [markdown]
# ## Digitized device data
#
# The values are digitized from Fig. 2 of
# {cite:t}`generalovWaferscaleCMOScompatibleGraphene2024` and are
# approximate. The measured $I_\text{c}$ is a switching current. The data ship
# with the repository tests through Git LFS, so run this notebook from a
# checkout.

# %% tags=["hide-input"]
data_file = PATH.repo / "tests/models/data/jofet_arxiv2401_05089_tg2_digitized.csv"
text = data_file.read_text() if data_file.is_file() else ""
# A checkout without Git LFS holds a pointer file instead of the CSV.
if not text or text.startswith("version https"):
    raise FileNotFoundError(
        f"{data_file} is missing or a Git LFS pointer; run this notebook from a "
        "repository checkout with `git lfs pull`"
    )
rows = list(csv.DictReader(io.StringIO(text)))


def digitized(quantity: str) -> tuple[jax.Array, jax.Array]:
    """Gate voltages and values of one digitized quantity."""
    selected = [row for row in rows if row["quantity"] == quantity]
    return (
        jnp.array([float(row["vg_V"]) for row in selected]),
        jnp.array([float(row["value"]) for row in selected]),
    )


vg_rn, rn_data = digitized("Rn_ohm")
vg_ic, ic_data = digitized("Ic_A")
print(
    f"{vg_rn.size} R_n and {vg_ic.size} I_c points from "
    f"{float(vg_rn.min()):.0f} V to {float(vg_rn.max()):.0f} V"
)

# %% [markdown]
# ## Fit and held-out split
#
# The split is fixed before fitting. The fit sees two of every three points
# with $V_\text{g} \le 2\,\text{V}$. The remaining third tests interpolation,
# and every point above $2\,\text{V}$ tests extrapolation to the electron
# side.
#
# Five parameters are free: the contact resistance $R_\text{c}$, the mobility
# $\mu$, the residual density $n_\text{r}$, the Dirac voltage
# $V_\text{Dir}$ and the $I_\text{c} R_\text{n}$ scaling factor $\alpha$.
# The geometry, gate oxide and induced gap stay at the defaults. The cost is
# the mean squared log ratio of model to data, so relative errors in
# $R_\text{n}$ and $I_\text{c}$ weigh equally, minimized with BFGS on
# gradients from {func}`jax.grad`. The positive parameters are fitted as
# logarithms.

# %% tags=["hide-input"]
EXTRAPOLATION_FROM = 2.0  # V


def split(vg: jax.Array) -> dict[str, jax.Array]:
    """Masks of the fit, interpolation and extrapolation points."""
    inside = vg <= EXTRAPOLATION_FROM
    third = jnp.arange(vg.size) % 3 == 2
    return {
        "fit": inside & ~third,
        "interpolation": inside & third,
        "extrapolation": ~inside,
    }


masks_rn, masks_ic = split(vg_rn), split(vg_ic)
defaults = JofetParameters()


FREE = ("contact_resistance", "mobility", "residual_density", "dirac_voltage", "alpha")
# Positive parameters are fitted as logarithms; V_Dir can have either sign.
FITTED_AS_LOG = jnp.array([name != "dirac_voltage" for name in FREE])


def to_params(theta: jax.Array) -> JofetParameters:
    """Model parameters from the unconstrained fit vector."""
    values = jnp.where(FITTED_AS_LOG, jnp.exp(theta), theta)
    return defaults._replace(**dict(zip(FREE, values, strict=True)))


def log_ratios(params: JofetParameters) -> tuple[jax.Array, jax.Array]:
    """Log ratio of model to data for R_n and I_c."""
    return (
        jnp.log(jofet_normal_resistance(vg_rn, params) / rn_data),
        jnp.log(jofet_critical_current(vg_ic, params) / ic_data),
    )


def cost(theta: jax.Array) -> jax.Array:
    """Mean squared log ratio on the fit points, R_n and I_c weighted equally."""
    r_rn, r_ic = log_ratios(to_params(theta))
    fit_rn, fit_ic = masks_rn["fit"], masks_ic["fit"]
    return (
        jnp.sum(jnp.where(fit_rn, r_rn, 0.0) ** 2) / fit_rn.sum()
        + jnp.sum(jnp.where(fit_ic, r_ic, 0.0) ** 2) / fit_ic.sum()
    )


theta0 = jnp.array([getattr(defaults, name) for name in FREE])
theta0 = jnp.where(FITTED_AS_LOG, jnp.log(theta0), theta0)
result = minimize(cost, theta0, method="BFGS")
fitted = to_params(result.x)
if not bool(result.success):
    raise RuntimeError(f"fit did not converge (status {int(result.status)})")

print(f"{'parameter':<22}{'default':>12}{'fitted':>12}")
for name, scale, unit in [
    ("contact_resistance", 1.0, "Ω"),
    ("mobility", 1e4, "cm²/(V s)"),
    ("residual_density", 1e-4, "cm⁻²"),
    ("dirac_voltage", 1.0, "V"),
    ("alpha", 1.0, ""),
]:
    print(
        f"{name:<22}{scale * getattr(defaults, name):>12.4g}"
        f"{scale * float(getattr(fitted, name)):>12.4g}  {unit}"
    )

# %% [markdown]
# The table gives the root-mean-square log ratio on each group of points.
# A value of 0.1 is roughly a 10 % typical error.

# %% tags=["hide-input"]
print(f"{'':<10}{'group':<15}{'R_n':>8}{'I_c':>8}")
for label, params in [("default", defaults), ("fitted", fitted)]:
    r_rn, r_ic = log_ratios(params)
    for group in ("fit", "interpolation", "extrapolation"):
        rms_rn = float(jnp.sqrt(jnp.mean(r_rn[masks_rn[group]] ** 2)))
        rms_ic = float(jnp.sqrt(jnp.mean(r_ic[masks_ic[group]] ** 2)))
        print(f"{label:<10}{group:<15}{rms_rn:>8.3f}{rms_ic:>8.3f}")

# %% tags=["hide-input"]
vg = jnp.linspace(-16.0, 12.0, 561)
fig, axes = plt.subplots(
    2,
    2,
    figsize=(10, 6),
    sharex=True,
    height_ratios=(3, 1.4),
    layout="constrained",
)
for col, (model, vg_data, values, masks, scale, ylabel) in enumerate([
    (jofet_normal_resistance, vg_rn, rn_data, masks_rn, 1.0, r"$R_\mathrm{n}$ (Ω)"),
    (jofet_critical_current, vg_ic, ic_data, masks_ic, 1e9, r"$I_\mathrm{c}$ (nA)"),
]):
    ax, ax_res = axes[:, col]
    ax.plot(vg, scale * model(vg, defaults), "--", label="default")
    ax.plot(vg, scale * model(vg, fitted), label="fitted")
    for group, marker in [("fit", "."), ("interpolation", "x"), ("extrapolation", "^")]:
        m = masks[group]
        ax.plot(vg_data[m], scale * values[m], marker, ms=4, ls="none", label=group)
        ax_res.plot(
            vg_data[m],
            100 * (model(vg_data[m], fitted) / values[m] - 1),
            marker,
            ms=4,
            ls="none",
        )
    for a in (ax, ax_res):
        a.axvspan(EXTRAPOLATION_FROM, float(vg.max()), color="0.92", zorder=0)
    ax_res.axhline(0.0, color="0.5", lw=0.8)
    ax.set_ylabel(ylabel)
    ax_res.set_ylabel("fitted − data (%)")
    ax_res.set_xlabel(r"Gate voltage $V_\mathrm{g}$ (V)")
axes[0, 0].legend()
fig.suptitle("JoFET model fitted to TG#2, with held-out points")
show_plot()

# %% [markdown]
# The defaults are already a least-squares fit to every point, so this fit,
# restricted to $V_\text{g} \le 2\,\text{V}$, has little left to gain. It
# lowers $R_\text{c}$, $\mu$ and $\alpha$ and raises $n_\text{r}$. On the
# interpolation points it cuts the $I_\text{c}$ error by about a fifth and
# leaves the $R_\text{n}$ error about the same, but above $2\,\text{V}$ both
# errors grow: the symmetric model cannot follow the asymmetric hole side
# near the Dirac point and the electron-side tail at the same time, and a fit
# restricted to one side buys accuracy there at the cost of the other. Fit over the gate range the circuit will use, and judge
# the fit on held-out points rather than on the fit residual.

# %% [markdown]
# ## Switching and retrapping currents from sweeps
#
# A measured $I_\text{c}$ is the current at which the voltage first exceeds
# a criterion $V_\text{th}$ on an up-sweep, a switching current
# $I_\text{sw}$. {func}`~qpdk.models.jofet_measurement.switching_current`
# applies that criterion to any trace, so the model can be compared at the
# same criterion as the measurement. On the overdamped RSJ curve
# $\bar V = R_\text{n}\sqrt{I^2 - I_\text{c}^2}$ the criterion shifts the
# switching current to $\sqrt{I_\text{c}^2 + (V_\text{th}/R_\text{n})^2}$,
# and the slope well above $I_\text{c}$ approaches $R_\text{n}$.
#
# Below, synthetic up- and down-sweeps at three gate voltages are built from
# the fitted model plus white voltage noise, then reduced with the same
# functions that would be applied to measured traces. The RSJ mean voltage
# is single-valued in the current, so the down-sweep retraps at the switching
# current by construction: this checks the extraction, not the damping. With
# the fitted parameters the Stewart-McCumber parameter $\beta_\text{c}$ is
# not far below 1 near the Dirac point, so a real device there may show some
# hysteresis, with retrapping below switching.

# %% tags=["hide-input"]
rng = np.random.default_rng(1)
NOISE = 0.1e-6  # V
THRESHOLD = 1e-6  # V, ten times the noise
current = jnp.linspace(0.0, 4e-6, 4001)

fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
print(
    f"{'Vg (V)':>7}{'Ic (nA)':>10}{'Isw up (nA)':>13}{'Ir down (nA)':>14}"
    f"{'Rn (Ω)':>9}{'dV/dI (Ω)':>11}"
)
for vg_point in (-12.0, -6.0, 6.0):
    ic = jofet_critical_current(vg_point, fitted)
    rn = jofet_normal_resistance(vg_point, fitted)
    up = rsj_mean_voltage(current, ic, rn) + rng.normal(0.0, NOISE, current.size)
    down = rsj_mean_voltage(current[::-1], ic, rn) + rng.normal(
        0.0, NOISE, current.size
    )
    isw = switching_current(current, up, THRESHOLD)
    ir = retrapping_current(current[::-1], down, THRESHOLD)
    slope = resistive_slope(current, up, 3.5e-6, 4e-6)
    print(
        f"{vg_point:>7.0f}{1e9 * float(ic):>10.0f}{1e9 * float(isw):>13.0f}"
        f"{1e9 * float(ir):>14.0f}{float(rn):>9.1f}{float(slope):>11.1f}"
    )
    ax.plot(
        1e6 * current, 1e6 * up, lw=0.8, label=f"$V_\\mathrm{{g}}$ = {vg_point:.0f} V"
    )
ax.axhline(1e6 * THRESHOLD, color="0.5", ls="--", lw=0.8, label=r"$V_\mathrm{th}$")
ax.set_xlabel(r"Bias current $I$ (µA)")
ax.set_ylabel(r"Voltage $V$ (µV)")
ax.set_xlim(0, 2)
ax.set_ylim(-2, 30)
ax.legend()
fig.suptitle("Synthetic up-sweeps and the switching criterion")
show_plot()

# %% [markdown]
# The extracted $I_\text{sw}$ sits slightly above $I_\text{c}$ because of the
# criterion, and the slope over 3.5 µA to 4 µA overestimates $R_\text{n}$
# most where $I_\text{c}$ is largest, as $\mathrm{d}V/\mathrm{d}I =
# R_\text{n} I / \sqrt{I^2 - I_\text{c}^2}$ predicts. Extract the measured
# and modelled values with the same criterion and window.

# %% [markdown]
# ## Gate-pulse response
#
# A gate step moves a current-biased JoFET between operating points. Here the
# bias is 0.5 µA and the gate steps from the Dirac point, where
# $I_\text{c} < 0.5\,\text{µA}$ and the junction is resistive, to 0 V, where
# it is superconducting. The gate line is a single pole with time constant
# $\tau_\text{g}$, the junction follows the gate quasi-statically, and a
# coupling capacitance $C_\text{ft}$ adds a feedthrough term
# $R_\text{n} C_\text{ft}\, \mathrm{d}V_\text{g}/\mathrm{d}t$, all
# illustrative values. The edge time is passed explicitly:
# {func}`~qpdk.models.jofet_measurement.gate_pulse_metrics` refuses to assume
# a trigger origin, because a mismatch between the time axes of model and
# measurement would read as a delay. The noise is estimated from the samples
# before the edge; settling into a band narrower than three times the noise
# is reported as NaN.

# %% tags=["hide-input"]
TAU_GATE = 2e-9  # s
C_FEEDTHROUGH = 10e-18  # F
BIAS = 0.5e-6  # A
EDGE = 20e-9  # s
vg_off, vg_on = float(fitted.dirac_voltage), 0.0

t = jnp.linspace(0.0, 200e-9, 20001)
since_edge = jnp.clip(t - EDGE, 0.0)
vg_t = jnp.where(
    t >= EDGE,
    vg_on + (vg_off - vg_on) * jnp.exp(-since_edge / TAU_GATE),
    vg_off,
)
dvg_dt = jnp.where(
    t >= EDGE, (vg_on - vg_off) / TAU_GATE * jnp.exp(-since_edge / TAU_GATE), 0.0
)
rn_t = jofet_normal_resistance(vg_t, fitted)
v_t = (
    rsj_mean_voltage(BIAS, jofet_critical_current(vg_t, fitted), rn_t)
    + rn_t * C_FEEDTHROUGH * dvg_dt
    + rng.normal(0.0, NOISE, t.size)
)
pulse = gate_pulse_metrics(t, v_t, EDGE, tolerance=0.02)
print(
    f"step {1e6 * pulse.step:.1f} µV, noise {1e9 * pulse.noise:.0f} nV, "
    f"rise {1e9 * pulse.rise_time:.2f} ns, "
    f"settling {1e9 * pulse.settling_time:.2f} ns, "
    f"feedthrough {1e6 * pulse.feedthrough:.2f} µV"
)

fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
ax.plot(1e9 * (t - EDGE), 1e6 * v_t, lw=0.8)
ax.axvline(0.0, color="0.5", ls="--", lw=0.8, label="gate edge")
ax.set_xlim(-5, 25)
ax.set_xlabel("Time from gate edge (ns)")
ax.set_ylabel(r"Junction voltage (µV)")
ax.legend()
fig.suptitle("Junction voltage after a gate step")
show_plot()

# %% [markdown]
# The voltage drops only once $I_\text{c}$ has risen past the bias, so the
# rise time reflects where the bias sits on the $I_\text{c}(V_\text{g})$
# curve as well as $\tau_\text{g}$. The feedthrough spike at the edge points
# opposite to the step and lies outside the band between the initial and
# final voltage, so it is reported separately from the step. Compare it
# with the estimated noise before reading anything into it.
#
# ## References
#
# ```{bibliography}
# :filter: docname in docnames
# ```
