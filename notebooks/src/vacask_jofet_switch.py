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
# # Gated JoFET switch branch in VACASK
#
# ::::{admonition} Required extras
# :class: tip
#
# Needs `models` and the external
# [VACASK](https://codeberg.org/arpadbuermen/VACASK) simulator:
# `uv sync --extra models` (or `pip install "qpdk[models]"`). Install VACASK,
# put `vacask` on `PATH` or set `VACASK`; it compiles Verilog-A with the bundled
# `openvaf-r`, and Linux also needs `binutils`. See the
# {ref}`extras reference <notebook-extras>`.
# ::::
#
# One branch of a supercurrent multiplexer
# {cite:p}`paghiSupercurrentTimeDivision2024` is a single gated Josephson
# field-effect transistor (JoFET) in series with the signal path. The sample
# {func}`~qpdk.samples.jofet_switch_branch.jofet_switch_branch` lays it out with
# `signal_in` on the drain, `signal_out` on the source and a separate
# `gate_bias` feed. This notebook switches the gate between the on bias
# $V_\text{g} = 0$ and the off bias at the Dirac point, and asks four questions:
#
# 1. How far apart are the on and off states?
# 2. Can the extracted capacitances make the junction hysteretic, so that it
#    latches in the voltage state when the gate turns it back on?
# 3. How much of the gate edge feeds through to the output, and how fast does
#    the output settle?
# 4. Is the transient converged in the time step?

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
import os
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from matplotlib import font_manager, pyplot as plt

import qpdk.colormaps  # ruff: ignore[unused-import] - registers the style colormap
from qpdk.config import PATH
from qpdk.models.constants import e, ħ, π
from qpdk.models.jofet import (
    JofetParameters,
    jofet_critical_current,
    jofet_gate_capacitance,
    jofet_normal_resistance,
    stewart_mccumber,
)
from qpdk.simulation.vacask import Netlist, Vacask, VacaskError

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
# ## On and off states
#
# The model of {cite:t}`gamaethigeDeviceModelsJosephson2026` fixes the product
# $I_\text{c} R_\text{n}$, so the critical current is smallest where the
# resistance peaks, at the Dirac point $V_\text{Dir} = -12.5\,\text{V}$. That is
# the off bias. The on/off ratios of $I_\text{c}$ and of $R_\text{n}$ are then
# the same number.

# %% tags=["hide-input"]
P = JofetParameters()
V_ON, V_OFF = 0.0, P.dirac_voltage
ic_on, ic_off = (float(jofet_critical_current(v)) for v in (V_ON, V_OFF))
rn_on, rn_off = (float(jofet_normal_resistance(v)) for v in (V_ON, V_OFF))
print(
    f"on  (V_g = {V_ON:g} V):  I_c = {1e9 * ic_on:.1f} nA, R_n = {rn_on:.2f} Ω\n"
    f"off (V_g = {V_OFF:g} V): I_c = {1e9 * ic_off:.1f} nA, R_n = {rn_off:.2f} Ω\n"
    f"on/off I_c ratio = {ic_on / ic_off:.3f}, off/on R_n ratio = {rn_off / rn_on:.3f}"
)

# %% [markdown]
# ## Gate capacitance
#
# A Palace electrostatic extraction of the gated device, entered below as
# fixed values, gives $7.83\,\text{fF}$ from the gate to each metal contact
# with the graphene left out, and $26.23\,\text{fF}$ from the gate to the
# contacts and channel together with the channel replaced by an ideal
# conductor. The difference, $10.58\,\text{fF}$, is taken as the share that
# ends on the graphene sheet. This split is biased: without the graphene, field
# lines that would end on the sheet end on the contacts, so the metal share is
# overstated and the sheet share understated. A parallel-plate estimate of the
# gate over the channel alone gives about $13.6\,\text{fF}$; with that sheet
# share, $C_\text{gd}$ below would be about $0.3\,\text{fF}$ lower, so the
# split used here is slightly pessimistic. Only the sheet share is in series
# with the quantum capacitance $C_\text{q} L_\text{g} W$ of the graphene
# {cite:p}`fangCarrierStatisticsQuantum2007`
# ({func}`~qpdk.models.jofet.jofet_gate_capacitance`). The sheet couples to both
# ends of the channel, so half of it goes to the drain and half to the source:
#
# ```{math}
# C_\text{gd} = C_\text{gs} = C_\text{metal}
#     + \tfrac{1}{2}\left(\frac{1}{C_\text{sheet}}
#     + \frac{1}{C_\text{q} L_\text{g} W}\right)^{-1}.
# ```
#
# The $0.06\,\text{fF}$ drain-source capacitance is part of the junction
# capacitance $C_\text{j}$ of the model and is not added again.
# $C_\text{q}$ depends on the gate voltage, but the sheet term changes by only a
# few per cent over the swing, so the circuit uses fixed capacitors at the
# swing average.

# %% tags=["hide-input"]
C_METAL = 7.83e-15  # gate to each metal contact, F
C_SHEET = 10.58e-15  # gate to the graphene sheet (ideal conductor), F
vg_swing = jnp.linspace(V_OFF, V_ON, 241)
c_sheet = np.asarray(jofet_gate_capacitance(vg_swing, C_SHEET))
C_GD = C_GS = C_METAL + float(c_sheet.mean()) / 2
print(
    f"sheet in series with C_q: {1e15 * c_sheet.min():.2f} fF at the Dirac point "
    f"to {1e15 * c_sheet.max():.2f} fF at {V_ON:g} V "
    f"({100 * (c_sheet.max() / c_sheet.min() - 1):.1f} % spread)\n"
    f"C_gd = C_gs = {1e15 * C_GD:.2f} fF at the swing average"
)

# %% [markdown]
# ## Hysteresis and latching
#
# The Stewart-McCumber parameter
# $\beta_\text{c} = 2 e I_\text{c} R^2 C / \hbar$
# ({func}`~qpdk.models.jofet.stewart_mccumber`) measures how underdamped the
# junction is {cite:p}`stewartCurrentVoltageCharacteristicsJosephson1968,McCumber1968`.
# Above about 1 the current-voltage curve is hysteretic: once the off state has
# driven the junction into the voltage state, it stays there after the gate
# turns it back on, unless the current drops below the retrapping current,
# $I_\text{r} \approx 4 I_\text{c} / (\pi \sqrt{\beta_\text{c}})$ for
# $\beta_\text{c} \gg 1$. That is a
# latched switch.
#
# The gate capacitances add to $C_\text{j}$ through the series path
# drain-gate-source, $C = C_\text{j} + C_\text{gd} C_\text{gs} / (C_\text{gd} +
# C_\text{gs})$ when the gate node only connects the two. The gate drive
# and the load to ground take the circuit part of the way towards the other
# limit: with the source grounded hard, all of $C_\text{gd}$ would shunt the
# junction, which bounds $C$ from above. The resistance is $R_\text{n}$ alone, the
# pessimistic case; the source and load resistances in parallel only lower
# $\beta_\text{c}$.
#
# The same graphene-excluded extraction of the gate-access layout also couples
# each terminal to the grounded back gate. The row sums of its Maxwell matrix
# give $C_\text{d0} = C_\text{s0} = 46.05\,\text{fF}$ from each contact and its
# lead, and $C_\text{g0} = 9.02\,\text{fF}$ from the gate. With every external
# resistor open, these ground branches add about $C_\text{d0}/2$ in series
# across the junction. With the source and gate grounded hard, all of
# $C_\text{gd} + C_\text{d0}$ shunts it, the upper bound.

# %% tags=["hide-input"]
C_D0 = C_S0 = 46.05e-15  # each contact to the back gate, F
C_G0 = 9.02e-15  # gate to the back gate, F


def floating_capacitance(branches: dict[tuple[int, int], float]) -> float:
    """Capacitance between nodes 0 and 1 of a capacitor network, others floating."""
    n = 1 + max(max(pair) for pair in branches)
    laplacian = np.zeros((n, n))
    for (a, b), c in branches.items():
        laplacian[[a, b], [a, b]] += c
        laplacian[[a, b], [b, a]] -= c
    keep = [0, *range(2, n)]  # node 1 is the reference
    return float(1 / np.linalg.inv(laplacian[np.ix_(keep, keep)])[0, 0])


# Nodes: 0 drain, 1 source, 2 gate, 3 back gate.
C_LOADED = P.capacitance + C_GD * C_GS / (C_GD + C_GS)
C_BOUND = P.capacitance + C_GD
C_GROUND = floating_capacitance({
    (0, 1): P.capacitance,
    (0, 2): C_GD,
    (1, 2): C_GS,
    (0, 3): C_D0,
    (1, 3): C_S0,
    (2, 3): C_G0,
})
C_GROUND_BOUND = C_BOUND + C_D0
cases = {
    "device alone, C_j": P.capacitance,
    "with gate capacitance": C_LOADED,
    "source grounded (bound)": C_BOUND,
    "with ground branches": C_GROUND,
    "ground branches, bound": C_GROUND_BOUND,
}
print(f"{'case':26s} {'C (fF)':>8s} {'β_c on':>8s} {'β_c off':>8s}")
for name, c in cases.items():
    b_on = float(stewart_mccumber(ic_on, rn_on, c))
    b_off = float(stewart_mccumber(ic_off, rn_off, c))
    print(f"{name:26s} {1e15 * c:8.1f} {b_on:8.2f} {b_off:8.2f}")


def max_shunt_resistance(critical_current: float, capacitance: float) -> float:
    """Largest resistance across the junction that keeps β_c below 1, in Ω."""
    return float(np.sqrt(ħ / (2 * e * critical_current * capacitance)))


print(
    f"β_c < 1 at the ground-branch bound needs R < "
    f"{max_shunt_resistance(ic_off, C_GROUND_BOUND):.0f} Ω at the Dirac point "
    f"and R < {max_shunt_resistance(ic_on, C_GROUND_BOUND):.0f} Ω on"
)

# %% [markdown]
# Without the ground branches, $\beta_\text{c}$ stays below 1 in every case
# except the bound, about 1.01 at the Dirac point. The ground branches use up
# that margin: with $R_\text{n}$ alone, $\beta_\text{c}$ at the Dirac point is
# about 1.15 with every external resistor open and 1.42 at the bound, so the
# off state is hysteretic. The junction is in the voltage state there anyway.
# Latching depends on whether it is still hysteretic when the gate turns back
# on and $I_\text{c}$ climbs past the signal current. $I_\text{c} R_\text{n}$ is
# fixed, so $\beta_\text{c} \propto 1/I_\text{c}$ along the swing: at the
# crossing it is at most about 0.45, and at the on bias about 0.26. The source
# and load resistances damp the junction further. The section on ground
# branches below tests this in the transient.
#
# All of this covers the device and its drawn access leads only. Pads, wiring
# and a conducting substrate add capacitance at the picofarad scale, which
# would push $\beta_\text{c}$ well above 1. Three mitigations follow from the
# formula:
#
# - **Shunt** the junction with a resistor below the limit printed above. It
#   also shunts the off state, so it costs on/off contrast.
# - **Lower the load impedance.** The source and load resistances act in
#   parallel with $R_\text{n}$ at the plasma frequency, which damps the
#   junction, but only if they sit close to the device.
# - **Reset by bias.** Drop the signal current below $I_\text{r}$ for a moment
#   after the gate turns on, so the junction retraps.
#
# The last section of this notebook tests the shunt-free mitigation on a
# deliberately overloaded branch.

# %% [markdown]
# ## The switching transient
#
# The signal source drives a nominal $I_\text{on} = 0.5\,\mu\text{A}$ through a
# source resistance $R_\text{s} = 50\,\Omega$, the JoFET and a load $R_\text{L}$
# to the common ground. The gate source steps between $V_\text{on}$ and
# $V_\text{off}$ with a linear edge of duration $\tau$ through
# $R_\text{g} = 50\,\Omega$. $I_\text{on}$ lies between the off and on critical
# currents, so the junction carries a supercurrent when on and is in the voltage
# state when off.
#
# Each case runs twice, without and with $C_\text{gd}$ and $C_\text{gs}$.
# The gate turns off at $t_1 = 5\,\text{ns}$ and back on 10 ns after the edge
# ends. The output current is $I_\text{L} = V(\text{s}) / R_\text{L}$.

# %%
try:
    vacask = Vacask.find()
except VacaskError as error:
    print(error)
    raise SystemExit(
        "VACASK is not installed; skipping the rest of this notebook."
    ) from None
print(f"Using VACASK at {vacask.binary}")

# %% tags=["hide-input"]
I_ON = 0.5e-6
R_S, R_G = 50.0, 50.0
T_OFF, HOLD = 5e-9, 10e-9
LOADS = ["jofet.va", "capacitor.osdi", "resistor.osdi"]


class Case(NamedTuple):
    """One switch-branch circuit."""

    load: float  # R_L in Ω
    edge: float  # gate edge duration in s
    gate_caps: bool  # include C_gd and C_gs
    shunt_cap: float = 0.0  # extra capacitance across the junction, F
    reset: float = 0.0  # duration of the signal reset after the on edge, s
    ground_caps: bool = False  # include C_d0, C_s0 and C_g0 to the back gate

    @property
    def t_on(self) -> float:
        """Start of the on edge in s."""
        return T_OFF + self.edge + HOLD

    @property
    def t_end(self) -> float:
        """End of the on plateau in s."""
        return self.t_on + self.edge + HOLD


def case_lines(k: int, case: Case) -> list[str]:
    """VACASK instances of ``case`` with node suffix ``k``."""
    v_sig = I_ON * (R_S + case.load)
    if case.reset:
        t0 = case.t_on + case.edge
        wave = [0, v_sig, t0, v_sig, t0 + 50e-12, 0, t0 + case.reset, 0]
        wave += [t0 + case.reset + 50e-12, v_sig]
        sig = f'type="pwl" wave=[{", ".join(repr(x) for x in wave)}]'
    else:
        sig = f"dc={v_sig!r}"
    gate = [0, V_ON, T_OFF, V_ON, T_OFF + case.edge, V_OFF]
    gate += [case.t_on, V_OFF, case.t_on + case.edge, V_ON]
    lines = [
        f"vsig{k} (in{k} 0) vsource {sig}",
        f"rs{k} (in{k} d{k}) resistor r={R_S!r}",
        f"rl{k} (s{k} 0) resistor r={case.load!r}",
        f'vgate{k} (gs{k} 0) vsource type="pwl" wave=[{", ".join(repr(float(x)) for x in gate)}]',
        f"rg{k} (gs{k} g{k}) resistor r={R_G!r}",
        f"x{k} (d{k} s{k} g{k}) jofet",
    ]
    if case.gate_caps:
        lines += [
            f"cgd{k} (g{k} d{k}) capacitor c={C_GD!r}",
            f"cgs{k} (g{k} s{k}) capacitor c={C_GS!r}",
        ]
    if case.shunt_cap:
        lines.append(f"cx{k} (d{k} s{k}) capacitor c={case.shunt_cap!r}")
    if case.ground_caps:
        lines += [
            f"cd0{k} (d{k} 0) capacitor c={C_D0!r}",
            f"cs0{k} (s{k} 0) capacitor c={C_S0!r}",
            f"cg0{k} (g{k} 0) capacitor c={C_G0!r}",
        ]
    return lines


def simulate(cases: list[Case], max_step: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Run all cases in one VACASK transient.

    Returns:
        Time in s and load current in A for each case.
    """
    lines = ["model vsource vsource", "model resistor resistor"]
    lines += ["model capacitor capacitor", "model jofet jofet"]
    for k, case in enumerate(cases):
        lines += case_lines(k, case)
    stop = max(case.t_end for case in cases)
    netlist = Netlist(
        "JoFET switch branch",
        loads=LOADS,
        circuit="\n".join(lines),
        control=f"""
            options tolscale=1e-6 reltol=1e-6
            analysis tran1 tran stop={stop!r} step={max_step!r} maxstep={max_step!r} icmode="op"
        """,
    )
    tran = vacask.run(netlist)["tran1"]
    t = tran["time"].real
    return [(t, tran[f"s{k}"].real / case.load) for k, case in enumerate(cases)]


# %% [markdown]
# The settling time is that of the output averaged over the 1 ns that follow
# each instant, which removes the Josephson oscillation of the off state
# without smearing the edge into later times. It is the time after the end of
# an edge from which this average stays within 5 % of the swing
# $|I_\text{on} - I_\text{off}|$ of its final level, and NaN if it has not
# settled by the end of the plateau. Because the average looks 1 ns ahead, it
# can enter the band before the raw output does, so it measures the averaged
# observable, not the raw response. The feedthrough is the
# largest deviation of the raw output from its level before the edge, during
# the off edge and the 0.5 ns after it. Without gate capacitance that
# deviation is just the switching step, so the table leaves it out.

# %% tags=["hide-input"]
DT_GRID, WINDOW, LEVEL_WINDOW, TOL = 1e-12, 1e-9, 3e-9, 0.05
TAIL = 0.1e-9  # blanked after each edge in the plots, s


class Metrics(NamedTuple):
    """Levels, feedthrough and settling of one case.

    The settling times are of the forward 1 ns average, NaN if it never settles.
    """

    i_on: float
    i_off: float
    i_back: float
    feedthrough: float
    settle_off: float
    settle_on: float


def forward_mean(x: np.ndarray, n: int) -> np.ndarray:
    """Mean of ``x`` over the ``n`` samples starting at each sample."""
    total = np.concatenate([[0.0], np.cumsum(x)])
    end = np.minimum(np.arange(x.size) + n, x.size)
    return (total[end] - total[: x.size]) / (end - np.arange(x.size))


def plateau_average(case: Case, t: np.ndarray, i_load: np.ndarray, dt: float = 10e-12):
    """Forward 1 ns average of the load current, blank where it overlaps an edge.

    Returns:
        Time grid in s and the averaged current in A.
    """
    grid = np.arange(0.0, case.t_end, dt)
    smooth = forward_mean(np.interp(grid, t, i_load), round(WINDOW / dt))
    for start in (T_OFF, case.t_on):
        smooth[(grid > start - WINDOW) & (grid < start + case.edge + TAIL)] = np.nan
    smooth[grid > case.t_end - WINDOW] = np.nan
    return grid, smooth


def metrics(case: Case, t: np.ndarray, i_load: np.ndarray) -> Metrics:
    """Measure one case from its load current."""
    grid = np.arange(0.0, case.t_end, DT_GRID)
    i = np.interp(grid, t, i_load)
    smooth = forward_mean(i, round(WINDOW / DT_GRID))

    def level(t_stop: float) -> float:
        sel = (grid > t_stop - LEVEL_WINDOW) & (grid <= t_stop)
        return float(i[sel].mean())

    i_on, i_off, i_back = level(T_OFF), level(case.t_on), level(case.t_end)
    swing = abs(i_on - i_off)

    def settle(t_edge_end: float, t_stop: float, final: float) -> float:
        sel = (grid >= t_edge_end) & (grid <= t_stop - WINDOW)
        outside = np.flatnonzero(np.abs(smooth[sel] - final) > TOL * swing)
        if outside.size == 0:
            return 0.0
        if outside[-1] == np.count_nonzero(sel) - 1:
            return np.nan  # out of band at the last sample
        return (outside[-1] + 1) * DT_GRID

    edge = (grid >= T_OFF) & (grid <= T_OFF + case.edge + 0.5e-9)
    return Metrics(
        i_on=i_on,
        i_off=i_off,
        i_back=i_back,
        feedthrough=float(np.max(np.abs(i[edge] - i_on))),
        settle_off=settle(T_OFF + case.edge, case.t_on, i_off),
        settle_on=settle(case.t_on + case.edge, case.t_end, i_back),
    )


SWEEP = [
    Case(load, 1e-9, caps) for caps in (False, True) for load in (10.0, 50.0, 200.0)
]
SWEEP += [Case(50.0, edge, caps) for caps in (False, True) for edge in (0.1e-9, 10e-9)]
STEP_FINE, STEP_COARSE = 0.25e-12, 1e-12
runs = {step: simulate(SWEEP, step) for step in (STEP_FINE, STEP_COARSE)}
results = [metrics(c, *trace) for c, trace in zip(SWEEP, runs[STEP_FINE], strict=True)]

print(
    f"{'R_L':>5s} {'edge':>6s} {'C_g':>4s} {'I_on':>7s} {'I_off':>7s} {'on/off':>6s} "
    f"{'back':>5s} {'feedthr.':>9s} {'C_gs ΔV/τ':>9s} {'t_s off':>8s} {'t_s on':>7s}"
)
print(
    f"{'Ω':>5s} {'ns':>6s} {'':>4s} {'nA':>7s} {'nA':>7s} {'':>6s} {'':>5s} "
    f"{'µA':>9s} {'µA':>9s} {'ns':>8s} {'ns':>7s}"
)
for case, m in zip(SWEEP, results, strict=True):
    scale = C_GS * abs(V_OFF - V_ON) / case.edge if case.gate_caps else 0.0
    print(
        f"{case.load:5g} {1e9 * case.edge:6g} {'yes' if case.gate_caps else 'no':>4s} "
        f"{1e9 * m.i_on:7.1f} {1e9 * m.i_off:7.1f} {m.i_on / m.i_off:6.2f} "
        f"{'yes' if abs(m.i_back - m.i_on) < TOL * abs(m.i_on - m.i_off) else 'no':>5s} "
        f"{f'{1e6 * m.feedthrough:9.3f}' if case.gate_caps else '-':>9s} "
        f"{1e6 * scale:9.3f} "
        f"{1e9 * m.settle_off:8.2f} {1e9 * m.settle_on:7.2f}"
    )

# %% [markdown]
# The on/off ratio of the output current is well below the 5.5 of $I_\text{c}$.
# The off state is a resistive voltage divider, not an open switch: the
# junction in the voltage state still passes current through $R_\text{n}$ and
# its mean voltage $R_\text{n}\sqrt{I^2 - I_\text{c}^2}$ is only a fraction of
# the drive. A larger load makes the drive more like a voltage source and the
# contrast worse. Every case returns to its on level ("back"), so none of
# these circuits latches.
#
# The gate capacitance adds a feedthrough current of about
# $C_\text{gs}\,\Delta V_\text{g}/\tau$ for as long as the edge lasts. With a
# 0.1 ns edge it is about 3000 times the signal. A small load also collects
# the current that $C_\text{gd}$ injects into the drain, which passes the
# superconducting junction, so at $R_\text{L} = 10\,\Omega$ the spike exceeds
# $C_\text{gs}\,\Delta V_\text{g}/\tau$. Once the edge ends, the 1 ns forward
# average of the output is within the 5 % band after at most a few tens of
# picoseconds. That is the settling of the averaged observable; the raw output
# of the off state keeps its Josephson oscillation. On this measure the
# switching time is the edge itself, and a slower edge trades speed for less
# feedthrough.
#
# The left panel averages the output over the next 1 ns and leaves out the
# windows that overlap an edge or the 0.1 ns after it, where the feedthrough
# would swamp the signal.
# The right panel shows the raw feedthrough on a time axis that is linear for
# the first 0.1 ns and logarithmic after it.

# %% tags=["hide-input", "jofet-switch-transient"]
fig, (ax_load, ax_edge) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
for case, (t, i_load) in zip(SWEEP, runs[STEP_FINE], strict=True):
    if not case.gate_caps:
        continue
    if np.isclose(case.edge, 1e-9, atol=0):
        grid, smooth = plateau_average(case, t, i_load)
        ax_load.plot(
            1e9 * grid, 1e9 * smooth, label=rf"$R_\mathrm{{L}} = {case.load:g}\,\Omega$"
        )
    if np.isclose(case.load, 50.0, atol=0):
        shown = (t > T_OFF - 0.5e-9) & (t < T_OFF + case.edge + 0.5e-9)
        ax_edge.plot(
            1e9 * (t[shown] - T_OFF),
            1e6 * i_load[shown],
            lw=0.8,
            label=rf"τ = {1e9 * case.edge:g} ns",
        )
ax_load.axvspan(1e9 * T_OFF, 1e9 * SWEEP[0].t_on, color="0.9", label="gate off")
ax_load.set_xlabel("Time (ns)")
ax_load.set_ylabel(r"$I_\mathrm{L}$, next 1 ns average (nA)")
ax_load.set_title("Gate off and on, 1 ns edges")
ax_load.legend()
ax_edge.set_xscale("symlog", linthresh=0.1)
ax_edge.set_xlabel(r"Time after the off edge starts (ns)")
ax_edge.set_ylabel(r"$I_\mathrm{L}$ (µA)")
ax_edge.set_title(r"Feedthrough, $R_\mathrm{L} = 50\,\Omega$")
ax_edge.legend()
fig.suptitle("JoFET switch branch with the extracted gate capacitance")
show_plot()

# %% [markdown]
# ## Time-step convergence
#
# The same cases run again with a four times larger maximum time step. The
# levels and settling times should not move. The settling times are resolved
# to the 1 ps grid of the measurement.

# %% tags=["hide-input"]
coarse = [metrics(c, *trace) for c, trace in zip(SWEEP, runs[STEP_COARSE], strict=True)]
level_diff = max(
    max(abs(a.i_on - b.i_on), abs(a.i_off - b.i_off), abs(a.i_back - b.i_back))
    / abs(a.i_on - a.i_off)
    for a, b in zip(results, coarse, strict=True)
)
settle_diff = np.max([  # NaN if either run never settles
    [abs(a.settle_off - b.settle_off), abs(a.settle_on - b.settle_on)]
    for a, b in zip(results, coarse, strict=True)
])
feed_diff = max(
    abs(a.feedthrough - b.feedthrough) / a.feedthrough
    for a, b, c in zip(results, coarse, SWEEP, strict=True)
    if c.gate_caps
)
print(
    f"max steps {1e12 * STEP_FINE:g} ps and {1e12 * STEP_COARSE:g} ps:\n"
    f"  levels differ by at most {100 * level_diff:.2f} % of the swing\n"
    f"  settling times by at most {1e12 * settle_diff:.0f} ps\n"
    f"  feedthrough peaks by at most {100 * feed_diff:.2f} %\n"
    f"  time points: {runs[STEP_FINE][0][0].size} and {runs[STEP_COARSE][0][0].size}"
)

# %% [markdown]
# ## Ground branches
#
# The 1 ns cases with the gate capacitances run once more with $C_\text{d0}$,
# $C_\text{s0}$ and $C_\text{g0}$ to ground added. The table lists
# $\beta_\text{c}$ for the ground-branch bound $C_\text{j} + C_\text{gd} +
# C_\text{d0}$ at the Dirac point, first with $R_\text{n}$ alone and then with
# $R_\text{s} + R_\text{L}$ in parallel, and with $R_\text{n}$ alone at the gate
# bias where $I_\text{c}$ equals the signal current.

# %% tags=["hide-input"]
GROUNDED = [Case(load, 1e-9, True, ground_caps=True) for load in (10.0, 50.0, 200.0)]
grounded = [
    metrics(c, *trace)
    for c, trace in zip(GROUNDED, simulate(GROUNDED, STEP_FINE), strict=True)
]
r_at_on = ic_on * rn_on / I_ON  # R_n where I_c = I_on, from the fixed I_c R_n
beta_crossing = float(stewart_mccumber(I_ON, r_at_on, C_GROUND_BOUND))
print(
    f"{'R_L':>5s} {'β_c off':>8s} {'damped':>7s} {'at I_on':>8s} "
    f"{'I_on':>7s} {'I_off':>7s} {'back':>7s} {'latched':>8s}"
)
print(f"{'Ω':>5s} {'':>8s} {'':>7s} {'':>8s} {'nA':>7s} {'nA':>7s} {'nA':>7s} {'':>8s}")
for case, m in zip(GROUNDED, grounded, strict=True):
    r_damped = 1 / (1 / rn_off + 1 / (R_S + case.load))
    latched = abs(m.i_back - m.i_on) >= TOL * abs(m.i_on - m.i_off)
    print(
        f"{case.load:5g} {float(stewart_mccumber(ic_off, rn_off, C_GROUND_BOUND)):8.2f} "
        f"{float(stewart_mccumber(ic_off, r_damped, C_GROUND_BOUND)):7.2f} "
        f"{beta_crossing:8.2f} {1e9 * m.i_on:7.1f} {1e9 * m.i_off:7.1f} "
        f"{1e9 * m.i_back:7.1f} {'yes' if latched else 'no':>8s}"
    )

# %% [markdown]
# With the ground branches, $\beta_\text{c}$ at the Dirac point exceeds 1 with
# $R_\text{n}$ alone. With $R_\text{s} + R_\text{L}$ acting directly across the
# junction it drops to 0.13–0.60, and at the crossing it stays below 0.5
# even without them. Every case returns to its 500 nA on level. So the
# simulated network does not latch: the device with its extracted gate and
# ground capacitances, driven through these resistors. That does not extend to
# the device in a package. Capacitance added across the junction raises
# $\beta_\text{c}$ in proportion, and the next section shows what a large
# amount does.

# %% [markdown]
# ## An overloaded branch: latching and reset
#
# To test the latch analysis, add a hypothetical $C_\text{x} = 10\,\text{pF}$
# across the junction, the scale of a pair of large pads over a conducting
# substrate. The on-state $\beta_\text{c}$ is then far above 1. A second run
# drops the signal to zero for 2 ns after the gate turns on, the reset by bias.

# %% tags=["hide-input", "jofet-switch-latch"]
C_X = 10e-12
LATCH = [Case(50.0, 1e-9, True, C_X), Case(50.0, 1e-9, True, C_X, reset=2e-9)]
r_on_total = 1 / (1 / rn_on + 1 / (R_S + LATCH[0].load))
beta_x = float(stewart_mccumber(ic_on, r_on_total, C_LOADED + C_X))
i_retrap = 4 * ic_on / (π * np.sqrt(beta_x))
print(
    f"on state with C_x: β_c = {beta_x:.1f} with R_n ∥ (R_s + R_L), "
    f"asymptotic retrapping current ≈ {1e9 * i_retrap:.0f} nA < I_on = {1e9 * I_ON:.0f} nA"
)
fig, ax = plt.subplots(figsize=(6, 3.8), layout="constrained")
for case, (t, i_load), label in zip(
    LATCH,
    simulate(LATCH, STEP_FINE),
    ("constant signal", "2 ns signal reset"),
    strict=True,
):
    m = metrics(case, t, i_load)
    print(
        f"{label}: I_on = {1e9 * m.i_on:.0f} nA, I_off = {1e9 * m.i_off:.0f} nA, "
        f"after the gate turns on = {1e9 * m.i_back:.0f} nA"
    )
    grid, smooth = plateau_average(case, t, i_load)
    ax.plot(1e9 * grid, 1e9 * smooth, label=label)
ax.axvspan(1e9 * T_OFF, 1e9 * LATCH[0].t_on, color="0.9", label="gate off")
ax.set_xlabel("Time (ns)")
ax.set_ylabel(r"$I_\mathrm{L}$, next 1 ns average (nA)")
ax.set_title(r"Extra 10 pF across the junction, $R_\mathrm{L} = 50\,\Omega$")
ax.legend()
show_plot()

# %% [markdown]
# With an extra 10 pF across the junction, the branch stayed in the voltage
# state after the gate returned to its on bias. The mean output after the pulse
# was 407 nA, against 213 nA off and 500 nA on. A 2 ns signal reset restored
# the 500 nA on level. In the runs with only the extracted gate and ground
# capacitances, the branch returned to its on level after the gate pulse.
#
# The capacitors are linear and the drive is noise-free, so the thermal
# activation that rounds the switching and retrapping currents of a real
# junction is absent. The energy per transition is not computed here.
#
# ## References
#
# ```{bibliography}
# :filter: docname in docnames
# ```
