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
# # CPW parametric amplifiers: layout and circuit models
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
# A flux-pumped JPA uses a SQUID to modulate the resonance of a distributed
# resonator at twice its frequency
# {cite:p}`yamamotoFluxdrivenJosephsonParametric2008`. To simulate that in a
# circuit solver, represent the linear part as a subcircuit and solve the
# pumped nonlinear part with harmonic balance
# {cite:p}`kundertSimulationNonlinearCircuits1986,maasNonlinearMicrowaveRF2003`.
#
# This notebook uses the complete QPDK CPW amplifier layout. It compares two
# line models against SAX. It then uses them to measure resonance against flux,
# the single-mode threshold, gain against pump amplitude, and the higher-mode
# conversion that breaks the simple signal-idler balance. The
# {doc}`TWPA notebook <josephsoncircuits_twpa>`
# covers traveling-wave amplification. The
# {doc}`lumped companion <vacask_lumped_parametric_amplifier>`
# runs lumped Kerr and SQUID examples.
#
# The analyses differ in what they assume. AC linearizes the circuit around its
# DC operating point. ACSP returns S-parameters with the pump off. HB finds the
# nonlinear periodic pump. HBAC finds infinitesimal signal and idler waves
# around that pump. The {ref}`vacask-analysis-guide` in the lumped companion
# compares them in detail.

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
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import sax
from jax.typing import ArrayLike
from matplotlib import font_manager, pyplot as plt
from matplotlib.collections import PolyCollection
from sax.models import rf

import qpdk.colormaps  # ruff: ignore[unused-import] - registers the style colormap
from qpdk import PDK
from qpdk.cells.parametric_amplifier import cpw_jpa
from qpdk.config import PATH
from qpdk.models import models
from qpdk.models.capacitor import interdigital_capacitor_capacitance_analytical
from qpdk.models.constants import Φ_0
from qpdk.models.cpw import (
    cpw_ep_r_from_cross_section,
    get_cpw_dimensions,
    get_cpw_substrate_params,
)
from qpdk.models.junction import squid_junction
from qpdk.simulation.vacask import (
    Netlist,
    Vacask,
    VacaskError,
    cpw_tline_params,
    format_value,
    vector_fit,
    vector_fit_subckt,
)

# Agg suppresses notebook figure outputs in headless CI.
if "ipykernel" in sys.modules:
    from IPython import get_ipython
    from matplotlib_inline.backend_inline import set_matplotlib_formats

    if (ipython := get_ipython()) is not None:
        ipython.run_line_magic("matplotlib", "inline")
        set_matplotlib_formats("png", "svg")

jax.config.update("jax_enable_x64", True)
PDK.activate()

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

# %% [markdown]
# ## Finding VACASK
#
# {meth}`Vacask.find() <qpdk.simulation.vacask.Vacask.find>` checks the
# `VACASK`/`QPDK_VACASK` environment variables and `PATH`. The notebook stops
# if the binary is missing.

# %%
try:
    vacask = Vacask.find()
except VacaskError as error:
    print(error)
    raise SystemExit(
        "VACASK is not installed; skipping the rest of this notebook."
    ) from None
print("Found VACASK")

# %% [markdown]
# Every netlist uses `tolscale=1e-6 reltol=1e-6`. The default tolerances shift
# the gain by more than the differences resolved here. Port conventions:
#
# - A port is a Norton source $I_\text{s}$ in parallel with $R=50\,\Omega$.
#   So $V_\text{inc}=I_\text{s}R/2$ and $\Gamma=2V/(I_\text{s}R)-1$
#   {cite:p}`m.pozarMicrowaveEngineering2012`.
# - VACASK reports a `sine` source of amplitude $A$ as $-\text{j}A$, so the
#   incident HB phasor is $-\text{j}I_\text{s}R/2$.
# - `hbac` writes the response at $f_\text{s}+k f_\text{p}$ as `node;k`.

# %% tags=["hide-input"]
R_PORT = 50.0
I_SIG = 1e-9
OPTIONS = "options tolscale=1e-6 reltol=1e-6"
SMALL_SIGNAL = f"mag=1e-9 spur={{[0]}} smag=[{I_SIG}]"


def db(x: ArrayLike) -> jax.Array:
    r"""Power gain in dB of a wave amplitude ratio, :math:`20\log_{10}|A|`. See :cite:p:`m.pozarMicrowaveEngineering2012`."""
    return 20 * jnp.log10(jnp.abs(x))


def reflection(v: ArrayLike, source_current: float) -> jax.Array:
    r"""Reflection coefficient of a Norton port from its node voltage.

    Uses :math:`\Gamma=2V/(I_\text{s}R)-1`
    :cite:p:`m.pozarMicrowaveEngineering2012`.

    Returns:
        Complex reflected wave amplitude divided by the incident amplitude.
    """
    return 2 * jnp.asarray(v) / (source_current * R_PORT) - 1


def conversion(v: ArrayLike, source_current: float) -> jax.Array:
    r"""Conversion gain into a sideband other than the one driven.

    The sideband amplitude is :math:`2V/(I_\text{s}R)`, as in
    frequency-conversion analysis :cite:p:`maasNonlinearMicrowaveRF2003`.

    Returns:
        Complex sideband wave amplitude divided by the incident amplitude.
    """
    return 2 * jnp.asarray(v) / (source_current * R_PORT)


def show_plot() -> None:
    """Show the current figure with Outfit titles, as the docs config does."""
    fig = plt.gcf()
    for text in [ax.title for ax in fig.axes] + list(fig.texts):
        if text.get_text():
            text.set_fontfamily("Outfit")
            text.set_fontweight("bold")
    plt.show()


# %% [markdown]
# ## SQUID-terminated quarter-wave resonator
#
# Following {cite:t}`yamamotoFluxdrivenJosephsonParametric2008`, a 4680 µm CPW
# ($\lambda/4$ at 6.5 GHz) is shorted through the SQUID. It is coupled to the
# signal port by an interdigital capacitor. The pump
# modulates the SQUID flux at $f_\text{p}\approx2f_0$. A signal at
# $f_\text{s}$ is amplified with an idler at $f_\text{p}-f_\text{s}$. This is
# three-wave mixing.
#
# The symmetric SQUID is one junction with
# $I_\text{c,tot}\cos(\pi\Phi/\Phi_0)$. This neglects loop inductance, valid for
# $\beta_L=2L_\text{loop}I_\text{c}/\Phi_0\ll1$
# {cite:p}`tescheDcSQUIDNoise1977`. Its flux terminal is driven in units of
# $\Phi_0$.

# %% [markdown]
# (vacask-cpw-layout)=
# ## Complete amplifier layout
#
# The signal at `o1` passes through the interdigital capacitor into the meander. The line length includes the bends and the lead up to the SQUID pocket. The uniform CPW model omits bend discontinuities, coupling between adjacent runs and end-pad parasitics {cite:p}`simonsCoplanarWaveguideCircuits2001,ghioneAnalyticalFormulasCoplanar1984`.
#
# We estimate the series capacitance from the drawn finger dimensions and substrate permittivity {cite:p}`igrejaAnalyticalEvaluationInterdigital2004,gonzalezDesignFabricationInterdigital2015`. This gives 28.08 fF for the eight fingers. The available parallel-plate data do not describe this capacitor. A device prediction would need an extraction of the complete end structure.
#
# The shorted pump line at `o2` couples magnetically to the SQUID {cite:p}`pogorzalekHystereticFluxResponse2017`. We prescribe the flux at the loop. Converting that flux to power at `o2` requires the mutual inductance and pump-line transfer function.

# %% tags=["hide-input", "cpw-layout"]
layout = cpw_jpa()
info = layout.info
LINE_CROSS_SECTION = layout.settings["cross_section"]
LENGTH = float(info["length"])
C_COUPLING = float(
    interdigital_capacitor_capacitance_analytical(
        fingers=info["coupling_fingers"],
        finger_length=info["coupling_finger_length"],
        finger_gap=info["coupling_finger_gap"],
        thickness=info["coupling_thickness"],
        ep_r=cpw_ep_r_from_cross_section(LINE_CROSS_SECTION),
    )
)
width, gap = get_cpw_dimensions(LINE_CROSS_SECTION)
h_sub, t_metal, ep_r, _ = get_cpw_substrate_params()
z0_line, td_line = cpw_tline_params(LENGTH, cross_section=LINE_CROSS_SECTION)
fig = plt.figure(figsize=(9, 6), layout="constrained")
grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.15])
ax_layout = fig.add_subplot(grid[:, 0])
ax_cap = fig.add_subplot(grid[0, 1])
ax_loop = fig.add_subplot(grid[1, 1])
ax_values = fig.add_subplot(grid[:, 2])
polygons = layout.get_polygons_points(by="name")
for ax in (ax_layout, ax_cap, ax_loop):
    for layer_name, color in (
        ("M1_ETCH", "#d4e5ed"),
        ("M1_DRAW", "#186889"),
        ("JJ_PATCH", "#db6939"),
        ("JJ_AREA", "#812750"),
    ):
        ax.add_collection(
            PolyCollection(polygons[layer_name], facecolor=color, edgecolor="none")
        )
    ax.set_aspect("equal")
    ax.set_axis_off()
ax_layout.autoscale_view()
ax_layout.margins(0.06, 0.08)
for name, label, offset in (("o1", "Signal · o1", 14), ("o2", "Pump · o2", -14)):
    ax_layout.annotate(
        label,
        layout.ports[name].dcenter,
        xytext=(0, offset),
        textcoords="offset points",
        ha="center",
        va="center",
    )
ax_layout.set_title("CPW amplifier")
for ax, instance, title in (
    (ax_cap, "interdigital_capacitor", "Input capacitor"),
    (ax_loop, "squid_termination", "SQUID and pump"),
):
    ref = next(i for i in layout.insts if i.cell.function_name == instance)
    pad = 0.15 * ref.dxsize
    ax.set_xlim(ref.dxmin - pad, ref.dxmax + (30 if ax is ax_loop else pad))
    ax.set_ylim(ref.dymin - pad, ref.dymax + pad)
    ax.set_title(title)
ax_values.axis("off")
parameters = [
    ["Cross-section", LINE_CROSS_SECTION],
    ["Fingers", str(info["coupling_fingers"])],
    ["Coupling (fF)", f"{C_COUPLING * 1e15:.2f}"],
    ["Loop (µm²)", f"{info['squid_loop_area']:g}"],
    ["Pump gap (µm)", f"{info['pump_gap']:g}"],
    ["Length (µm)", f"{LENGTH:.3f}"],
    ["Strip width (µm)", f"{width:g}"],
    ["Gap (µm)", f"{gap:g}"],
    ["Impedance (Ω)", f"{z0_line:.3f}"],
    ["Delay (ps)", f"{td_line * 1e12:.3f}"],
]
parameter_table = ax_values.table(
    cellText=parameters, colLabels=["Parameter", "Value"], loc="center"
)
parameter_table.auto_set_font_size(False)
parameter_table.set_fontsize(10)
parameter_table.scale(1, 1.8)
for (row, col), cell in parameter_table.get_celld().items():
    cell.set_edgecolor("white")
    cell.set_facecolor("#186889" if row == 0 else ("#e6eff3" if row % 2 else "#f5f8fa"))
    cell.get_text().set_color("white" if row == 0 else "#153847")
    if col == 0:
        cell.get_text().set_horizontalalignment("left")
ax_values.set_title("Device parameters")
show_plot()


# %% [markdown]
# ## A distributed line and a rational fit
#
# - **Route A**: an ideal `tline_ideal` with $Z_0$ and delay from
#   {func}`~qpdk.simulation.vacask.cpw_tline_params`. This is exact for a
#   lossless TEM line.
# - **Route B**: a rational fit of any linear SAX model by
#   {func}`~qpdk.simulation.vacask.vector_fit` (vector fitting with passivity
#   enforcement {cite:p}`gustavsenRationalApproximationFrequency1999`),
#   emitted by {func}`~qpdk.simulation.vacask.vector_fit_subckt`.
#
# Both are compared with SAX after renormalizing to 50 Ω through ABCD matrices
# {cite:p}`m.pozarMicrowaveEngineering2012`. The loss tangent is zero, so all
# three describe the same lossless line.
#
# The line comparison and the fit check answer different questions. The CPW
# dispersion comes from the SAX coplanar-waveguide model
# {cite:p}`gopplCoplanarWaveguideResonators2008a`. The rational fit tests only
# how well Route B reproduces that model.


# %% tags=["hide-input"]
def s_to_abcd(s: jax.Array, z0: float) -> jax.Array:
    """ABCD matrices of two-port S-matrices ``(..., 2, 2)`` referenced to ``z0``.

    Standard S-to-ABCD conversion :cite:p:`m.pozarMicrowaveEngineering2012`.

    Returns:
        ABCD matrices with the same leading axes as the input.
    """
    s11, s12, s21, s22 = s[..., 0, 0], s[..., 0, 1], s[..., 1, 0], s[..., 1, 1]
    a = ((1 + s11) * (1 - s22) + s12 * s21) / (2 * s21)
    b = z0 * ((1 + s11) * (1 + s22) - s12 * s21) / (2 * s21)
    c = ((1 - s11) * (1 - s22) - s12 * s21) / (2 * s21 * z0)
    d = ((1 - s11) * (1 + s22) + s12 * s21) / (2 * s21)
    return jnp.stack([jnp.stack([a, b], -1), jnp.stack([c, d], -1)], -2)


def abcd_to_s(abcd: jax.Array, z0: float) -> jax.Array:
    """Two-port S-matrices of ABCD matrices, referenced to ``z0``.

    Standard ABCD-to-S conversion :cite:p:`m.pozarMicrowaveEngineering2012`.

    Returns:
        Two-port S-matrices with the same leading axes as the input.
    """
    a, b, c, d = abcd[..., 0, 0], abcd[..., 0, 1], abcd[..., 1, 0], abcd[..., 1, 1]
    den = a + b / z0 + c * z0 + d
    s11 = (a + b / z0 - c * z0 - d) / den
    s12 = 2 * (a * d - b * c) / den
    s22 = (-a + b / z0 - c * z0 + d) / den
    return jnp.stack([jnp.stack([s11, s12], -1), jnp.stack([2 / den, s22], -1)], -2)


def coupled_line_abcd(f: jax.Array) -> jax.Array:
    """ABCD matrix of the coupling capacitor followed by the CPW.

    The line is the SAX coplanar-waveguide model
    :cite:p:`gopplCoplanarWaveguideResonators2008a`. The coupling capacitor is
    a series impedance.

    Returns:
        ABCD matrices of the series coupling capacitor and line.
    """
    line = rf.coplanar_waveguide(
        f=f,
        length=LENGTH,
        width=width,
        gap=gap,
        thickness=t_metal,
        substrate_thickness=h_sub,
        ep_r=ep_r,
        tand=0.0,
    )
    s = jnp.stack(
        [
            jnp.stack([line["o1", "o1"], line["o1", "o2"]], -1),
            jnp.stack([line["o2", "o1"], line["o2", "o2"]], -1),
        ],
        -2,
    )
    one, zero = jnp.ones_like(f), jnp.zeros_like(f)
    z_cap = 1 / (2j * jnp.pi * f * C_COUPLING)
    abcd_cap = jnp.stack([jnp.stack([one, z_cap], -1), jnp.stack([zero, one], -1)], -2)
    return abcd_cap @ s_to_abcd(s, z0_line)


def coupled_line_sdict(f: jax.Array) -> dict:
    """50 Ω S-parameters of the coupling capacitor followed by the CPW."""
    s = abcd_to_s(coupled_line_abcd(f), R_PORT)
    return {(f"o{i + 1}", f"o{j + 1}"): s[:, i, j] for i in range(2) for j in range(2)}


f_fit = jnp.linspace(10e6, 70e9, 3500)
start = time.perf_counter()
fit = vector_fit(coupled_line_sdict(f_fit), f_fit, ports=["o1", "o2"])
reference_fit = coupled_line_sdict(f_fit)
fit_error = max(
    jnp.max(jnp.abs(fit.get_model_response(i, j, f_fit) - reference_fit[pi, pj]))
    for i, pi in enumerate(("o1", "o2"))
    for j, pj in enumerate(("o1", "o2"))
)
pole_count = 0 if fit.poles is None else len(fit.poles)
print(
    f"rational fit: {pole_count} poles, max |ΔS| = {fit_error:.1e}, "
    f"{time.perf_counter() - start:.1f} s"
)

# %% [markdown]
# Route A is a hand-written subcircuit. Route B is generated. Both have
# terminals `p1` (port side) and `p2` (far end of the line).
#
# The check uses ACSP. It gives the cold multiport S-parameters at the fixed DC
# bias with small port excitations. No pump is solved.

# %%
ROUTE_A = f"""
    subckt ccline (p1 p2)
      cc (p1 1) capacitor c={C_COUPLING}
      t1 (1 0 p2 0) tline_ideal z0={z0_line} td={td_line}
    ends
"""
ROUTE_B = vector_fit_subckt(fit, "ccline")
print("\n".join(ROUTE_B.splitlines()[:12]), "\n...")

# %% tags=["hide-input", "cpw-passive"]
f_check = jnp.linspace(1e9, 20e9, 1901)
LINE_LOADS = ["capacitor.osdi", "resistor.osdi", "tline_ideal.osdi"]
ports = ["vp1", "rp1", "vp2", "rp2"]


def two_port_netlist(route: str) -> Netlist:
    """S-parameters of the coupled line, Route A or Route B."""
    return Netlist(
        f"Coupled CPW, Route {route}",
        loads=LINE_LOADS,
        subckts=[ROUTE_A if route == "A" else ROUTE_B],
        circuit=f"""
            model vsource vsource
            model resistor resistor
            model capacitor capacitor
            model tline_ideal tline_ideal

            x1 (1 2) ccline
            vp1 (a1 0) vsource dc=0
            rp1 (a1 1) resistor r={R_PORT}
            vp2 (a2 0) vsource dc=0
            rp2 (a2 2) resistor r={R_PORT}
        """,
        control=f"""
            {OPTIONS}
            analysis sp acsp ports={format_value(ports)} values={format_value(f_check)}
        """,
    )


results = {route: vacask.run(two_port_netlist(route))["sp"] for route in "AB"}
reference = coupled_line_sdict(f_check)
for key, (i, j) in {"s(1,1)": (0, 0), "s(2,1)": (1, 0), "s(2,2)": (1, 1)}.items():
    ref = reference[f"o{i + 1}", f"o{j + 1}"]
    errors = {
        route: jnp.max(jnp.abs(jnp.asarray(results[route][key]) - ref))
        for route in "AB"
    }
    print(
        f"{key}: Route A max|ΔS| = {errors['A']:.1e}, "
        f"Route B max|ΔS| = {errors['B']:.1e}"
    )

fig, (ax, ax_err) = plt.subplots(1, 2, figsize=(10, 4))
ax.plot(f_check / 1e9, db(reference["o2", "o1"]), label="SAX")
ax.plot(f_check / 1e9, db(results["A"]["s(2,1)"]), "--", label="Route A (tline_ideal)")
ax.plot(f_check / 1e9, db(results["B"]["s(2,1)"]), ":", label="Route B (rational fit)")
ax.set_xlabel("Frequency (GHz)")
ax.set_ylabel(r"$|S_{21}|$ (dB)")
ax.legend()
for route in "AB":
    error = jnp.abs(jnp.asarray(results[route]["s(2,1)"]) - reference["o2", "o1"])
    ax_err.semilogy(f_check / 1e9, error, label=f"Route {route}")
ax_err.set_xlabel("Frequency (GHz)")
ax_err.set_ylabel(r"$|S_{21} - S_{21}^\text{SAX}|$")
ax_err.legend()
fig.tight_layout()
show_plot()

# %% [markdown]
# Route A matches SAX to rounding error. Route B differs by about $10^{-3}$.
# That is acceptable for linear S-parameters, but not for a high-Q resonator.
#
# ## Resonance versus flux
#
# We assume a total critical current of 4.8 µA and a junction pair capacitance of 10 fF, following the QPDK SQUID termination defaults. These require process calibration. A 1 GΩ shunt approximates the lossless limit. The resonance is the peak of the
# reflection group delay, $\tau=-\text{d}\arg\Gamma/\text{d}\omega$
# {cite:p}`m.pozarMicrowaveEngineering2012`. For a lossless, overcoupled
# one-port resonator $\tau_\text{peak}=4/\kappa$, so the width
# $4/(2\pi\tau_\text{peak})$ is the linewidth only in that case
# {cite:p}`gopplCoplanarWaveguideResonators2008a`. We compare two connections of the linearized SQUID {cite:p}`tescheDcSQUIDNoise1977`.
#
# In the layout netlist, SAX connects the CPW waves directly to the SQUID model. Their reference impedances differ slightly. The line uses its characteristic impedance of 49.31 Ω and the SQUID uses 50 Ω. To compare with the physical circuit in VACASK, recover the series impedance $Z_\mathrm{s}=2R_0 S_{11}/(1-S_{11})$ at $R_0=50$ Ω and terminate the line ABCD matrix with it {cite:p}`m.pozarMicrowaveEngineering2012`. The termination lead is already part of the total length.
#
# AC linearizes the circuit around its DC operating point. With zero pump, it
# gives the unpumped resonance.

# %% tags=["hide-input", "cpw-flux"]
IC_SQUID = 4.8e-6
C_SQUID = 10e-15
R_SQUID = 1e9


def cpw_jpa_netlist(
    control: str,
    *,
    route: str = "A",
    flux: float = 0.3,
    pump: float = 0.0,
    f_pump: float = 1e9,
) -> Netlist:
    """Quarter-wave CPW JPA netlist using Route A or Route B for the line."""
    return Netlist(
        "Quarter-wave CPW JPA",
        loads=[*LINE_LOADS, "squid.va"],
        subckts=[ROUTE_A if route == "A" else ROUTE_B],
        circuit=f"""
            model isource isource
            model vsource vsource
            model resistor resistor
            model capacitor capacitor
            model tline_ideal tline_ideal
            model squid squid

            iin (0 in) isource dc=0 {SMALL_SIGNAL}
            rport (in 0) resistor r={R_PORT}
            x1 (in 2) ccline
            s1 (2 0 fl) squid ic_tot={IC_SQUID} c={C_SQUID} r={R_SQUID}
            vfl (fl 0) vsource type="sine" sinedc={flux} ampl={pump} freq={f_pump}
        """,
        control=f"{OPTIONS}\n{control}",
    )


def resonance(f: jax.Array, gamma: jax.Array) -> tuple[jax.Array, jax.Array]:
    r"""Peak-delay frequency and 4/(2π tau).

    Group delay is :math:`-\text{d}\arg\Gamma/\text{d}\omega`
    :cite:p:`m.pozarMicrowaveEngineering2012`. The second value is a linewidth
    only for a lossless one-port resonator
    :cite:p:`gopplCoplanarWaveguideResonators2008a`.

    Returns:
        Peak-delay frequency and effective delay width, both in Hz.

    Raises:
        ValueError: If no positive delay peak lies inside the frequency window.
    """
    grad = jnp.gradient(jnp.unwrap(jnp.angle(gamma)), 2 * jnp.pi * f)
    tau = -jnp.asarray(grad[0] if isinstance(grad, list) else grad)
    k = int(tau.argmax())
    if k in {0, len(f) - 1} or not 0 < tau[k] < jnp.inf:
        raise ValueError("Check the frequency window for the resonance peak")
    return f[k], 4 / tau[k] / (2 * jnp.pi)


# The pump short and the SQUID placement port have no signal connection.
circuit, _ = sax.circuit(layout.get_netlist(on_dangling_port="ignore"), models=models)


def squid_settings(flux: float) -> dict[str, float]:
    """Return the SQUID parameters at a bias in flux quanta."""
    return dict(
        ic_tot=IC_SQUID, capacitance=C_SQUID, resistance=R_SQUID, flux=flux * Φ_0
    )


def terminated_reflection(f: jax.Array, flux: float) -> jax.Array:
    """Return the reflection at the 50 Ω signal port."""
    abcd = coupled_line_abcd(f)
    s11 = squid_junction(f=f, **squid_settings(flux))["o1", "o1"]
    z_load = 2 * R_PORT * s11 / (1 - s11)
    z_in = (abcd[:, 0, 0] * z_load + abcd[:, 0, 1]) / (
        abcd[:, 1, 0] * z_load + abcd[:, 1, 1]
    )
    return (z_in - R_PORT) / (z_in + R_PORT)


fluxes = [0.0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4]
ac = vacask.run(
    cpw_jpa_netlist(f"""
        sweep flux instance="vfl" parameter="sinedc" values={format_value(fluxes)}
        analysis ac1 ac from=5.4e9 to=6.2e9 mode="lin" points=160001
    """)
)["ac1"]
f_grid = jnp.linspace(5.4e9, 6.2e9, 160001)
f_res = jnp.array([
    resonance(jnp.asarray(g["frequency"].real), reflection(g["in"], I_SIG))[0]
    for g in ac.split("flux")
])
f_sax = jnp.array([
    resonance(f_grid, terminated_reflection(f_grid, flux))[0] for flux in fluxes
])
f_direct = jnp.array([
    resonance(
        f_grid, circuit(f=f_grid, squid_termination=squid_settings(flux))["o1", "o1"]
    )[0]
    for flux in fluxes
])
for flux, f0, f0_sax in zip(fluxes, f_res, f_sax, strict=True):
    print(
        f"Φ = {flux:.2f} Φ0: VACASK {f0 / 1e9:.5f} GHz, SAX + ABCD {f0_sax / 1e9:.5f} GHz"
    )
if not jnp.allclose(f_res, f_sax, rtol=0, atol=1e4):
    raise ValueError("The resonance estimates differ by more than two 5 kHz grid steps")

fig, (ax, ax_error) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
ax.plot(fluxes, f_sax / 1e9, "-", label="SAX + ABCD")
ax.plot(fluxes, f_res / 1e9, "o", label="VACASK")
ax.set_ylabel(r"$f_0$ (GHz)")
ax_error.plot(fluxes, (f_direct - f_res) / 1e6, "o-", label="Direct SAX netlist")
ax_error.plot(fluxes, (f_sax - f_res) / 1e6, "s-", label="SAX + ABCD")
ax_error.set_ylabel(r"$f_0 - f_0^\mathrm{VACASK}$ (MHz)")
for panel in (ax, ax_error):
    panel.set_xlabel(r"Flux bias ($\Phi_0$)")
    panel.margins(x=0.05)
    panel.legend()
show_plot()

# %% [markdown]
# The direct connection shifts the resonance by 2.8 to 7.7 MHz over this sweep. With consistent references, the two solvers agree within two frequency steps. Both use the same uniform line and capacitor estimate, so this checks circuit assembly. Fabrication accuracy remains unverified.
#
# ## Operating point and the single-mode threshold
#
# For $\omega_0(t)=\omega_0+\delta\omega\cos(2\omega_0t)$, single-mode theory
# {cite:p}`royIntroductionParametricAmplification2016` gives the threshold
# $\delta\omega=\kappa$ and the center gain
#
# ```{math}
# :label: eq:vacask-3wm-gain
# G_0 = \left(\frac{1 + r^2}{1 - r^2}\right)^2,
# \qquad r = \frac{\delta\omega}{\kappa}
#       = \frac{|\text{d}f_0/\text{d}\Phi|\,\Phi_\text{p}}{\kappa / 2\pi}.
# ```
#
# We measure $f_0$, $\kappa$ and $\text{d}f_0/\text{d}\Phi$ at
# $\Phi=0.3\,\Phi_0$ from AC sweeps. These runs have no pump, so the delay gives
# the unpumped linewidth.

# %%
FLUX_BIAS = 0.3
operating_fluxes = [FLUX_BIAS - 1e-3, FLUX_BIAS, FLUX_BIAS + 1e-3]
ac = vacask.run(
    cpw_jpa_netlist(f"""
        sweep flux instance="vfl" parameter="sinedc" values={format_value(operating_fluxes)}
        analysis ac1 ac from=5.85e9 to=6.0e9 mode="lin" points=150001
    """)
)["ac1"]
operating = [
    resonance(jnp.asarray(g["frequency"].real), reflection(g["in"], I_SIG))
    for g in ac.split("flux")
]
(f_lo, _), (F0, KAPPA), (f_hi, _) = (tuple(map(float, x)) for x in operating)
DF_DPHI = (f_hi - f_lo) / 2e-3
PUMP_THRESHOLD = KAPPA / abs(DF_DPHI)
print(f"f0 = {F0 / 1e9:.6f} GHz, κ/2π = {KAPPA / 1e6:.3f} MHz, Q = {F0 / KAPPA:.0f}")
print(f"df0/dΦ = {DF_DPHI / 1e9:.4f} GHz/Φ0")
print(f"single-mode threshold Φp = {PUMP_THRESHOLD:.5f} Φ0")

# %% [markdown]
# ## Gain versus pump amplitude
#
# Pump at $f_\text{p}=2f_0$ below threshold and compare with
# Eq. {eq}`eq:vacask-3wm-gain`.
#
# `hbac` first solves the pump state, then finds the infinitesimal signal and
# idler around it. By default it also solves the pump HB, so no separate HB run
# is needed. See the {ref}`vacask-analysis-guide`.
#
# At $f_\text{s}=f_\text{p}/2$ the signal and idler share one frequency and the
# gain depends on the signal phase. The sweep skips that point, so each curve
# is the phase-preserving gain of a slightly detuned signal.

# %% tags=["hide-input", "cpw-gain"]
F_PUMP_CPW = 2 * F0
ratios = jnp.array([0.3, 0.5, 0.7, 0.8, 0.9])
# The 1.0013 keeps the 200-point grid off the degenerate point f_s = F0.
plot = vacask.run(
    cpw_jpa_netlist(
        f"""
        sweep pump instance="vfl" parameter="ampl" \\
            values={format_value(ratios * PUMP_THRESHOLD)}
        analysis hbac1 hbac freq=[{F_PUMP_CPW}] nharm=5 outspur={{[0],[-1]}} \\
            from={F0 - 1.0013 * KAPPA} to={F0 + 1.0013 * KAPPA} mode="lin" points=200
        """,
        f_pump=F_PUMP_CPW,
    )
)["hbac1"]

fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
for group, r in zip(plot.split("pump"), ratios, strict=True):
    detuning = (jnp.asarray(group["frequency"].real) - F0) / KAPPA
    gain = db(reflection(group["in;0"], I_SIG))
    idler = db(conversion(group["in;-1"], I_SIG))
    k = jnp.argmin(jnp.abs(detuning))
    analytic = 20 * jnp.log10((1 + r**2) / (1 - r**2))
    print(
        f"r = {r:.1f}: peak gain {gain.max():5.2f} dB (single-mode {analytic:5.2f} dB), "
        f"|S_ss|² - |S_is|² = {10 ** (gain[k] / 10) - 10 ** (idler[k] / 10):.3f}"
    )
    (line,) = ax.plot(detuning, gain, label=f"{r:.1f}")
    ax.axhline(float(analytic), color=line.get_color(), ls=":", lw=1)
ax.set_xlabel(r"Signal detuning $(f_\text{s} - f_0)/(\kappa/2\pi)$")
ax.set_ylabel("Signal gain (dB)")
ax.legend(
    title=r"$\Phi_\text{p}$ / threshold", loc="center left", bbox_to_anchor=(1, 0.5)
)
ax.set_title("VACASK gain (solid) and single-mode peak (dotted)")
show_plot()

# %% [markdown]
# The CPW JPA gives less gain than Eq. {eq}`eq:vacask-3wm-gain`, and the
# two-mode balance $|S_\text{ss}|^2-|S_\text{is}|^2$ falls below 1. Photons
# leave through other sidebands. A quarter-wave line has modes near
# $(2n+1)f_0$, spaced by $2f_0=f_\text{p}$. Every sideband
# $|f_\text{s}+k f_\text{p}|$ then lands near a mode. For $k=+1$ and $k=-2$ that
# is the $3\lambda/4$ mode, and for $k=+2$ and $k=-3$ the $5\lambda/4$ mode. The
# pump couples the signal to these modes by frequency conversion ($k>0$) and by
# further amplification ($k<0$). The SQUID's lumped inductance shifts the
# higher modes slightly away from the odd harmonics, which limits this
# conversion without removing it. A single-mode model cannot capture this.
# {cite:t}`wustmannNondegenerateParametricResonance2017` analyse such intermode
# processes.
#
# A lossless pumped circuit conserves photons. That is the Manley-Rowe relation
# {cite:p}`manleyGeneralPropertiesNonlinear1956`:
#
# ```{math}
# :label: eq:vacask-manley-rowe
# \sum_k \operatorname{sign}(f_k)\,|S_{k0}|^2\,\frac{f_\text{s}}{|f_k|} = 1,
# \qquad f_k = f_\text{s} + k f_\text{p}.
# ```
#
# Negative-frequency sidebands enter with a minus sign because they are
# amplified, not converted {cite:p}`clerkIntroductionQuantumNoise2010`. The next
# cell locates the $3\lambda/4$ mode and evaluates the sum over every sideband
# that `hbac` retains.

# %% tags=["hide-input", "cpw-photon-balance"]
ac = vacask.run(
    cpw_jpa_netlist('analysis ac1 ac from=12e9 to=22e9 mode="lin" points=100001')
)["ac1"]
f_ac = jnp.asarray(ac["frequency"].real)
v_mode = jnp.abs(jnp.asarray(ac["2"]))
peaks = jnp.flatnonzero((v_mode[1:-1] > v_mode[:-2]) & (v_mode[1:-1] > v_mode[2:])) + 1
print(
    "modes between 12 and 22 GHz:", ", ".join(f"{f_ac[p] / 1e9:.3f} GHz" for p in peaks)
)
print(f"f_s + f_p at f_s = f_0: {(F0 + F_PUMP_CPW) / 1e9:.3f} GHz")

NHARM = 5
sidebands = list(range(-NHARM, NHARM + 1))
f_signal = F0 + 0.01 * KAPPA
photon_flux = {}
for r in (0.5, 0.9):
    group = vacask.run(
        cpw_jpa_netlist(
            f"""
            analysis hbac1 hbac freq=[{F_PUMP_CPW}] nharm={NHARM} \\
                outspur={format_value([[k] for k in sidebands])} values=[{f_signal}]
            """,
            pump=r * PUMP_THRESHOLD,
            f_pump=F_PUMP_CPW,
        )
    )["hbac1"]
    photons = []
    for k in sidebands:
        f_k = f_signal + k * F_PUMP_CPW
        amplitude = (reflection if k == 0 else conversion)(group[f"in;{k}"][0], I_SIG)
        photons.append(jnp.sign(f_k) * jnp.abs(amplitude) ** 2 * f_signal / abs(f_k))
    photon_flux[r] = jnp.array(photons)
    parts = ", ".join(
        f"{k:+d}: {p:+.4f}"
        for k, p in zip(sidebands, photons, strict=True)
        if abs(p) > 1e-4
    )
    print(f"r = {r}: {parts}; sum = {photon_flux[r].sum():.6f}")

refined = vacask.run(
    cpw_jpa_netlist(
        f"""
        analysis hbac1 hbac freq=[{F_PUMP_CPW}] nharm={NHARM + 4} \\
            outspur={{[0]}} values=[{f_signal}]
        """,
        pump=0.9 * PUMP_THRESHOLD,
        f_pump=F_PUMP_CPW,
    )
)["hbac1"]
basis_change = jnp.abs(
    reflection(refined["in;0"][0], I_SIG) - reflection(group["in;0"][0], I_SIG)
)
print(f"r = 0.9, nharm {NHARM} -> {NHARM + 4}: |ΔS_ss| = {basis_change:.1e}")

if not basis_change < 1e-5 or not all(
    abs(values.sum() - 1) < 1e-5 for values in photon_flux.values()
):
    raise ValueError("Check the harmonic truncation and photon balance")

fig, (ax_modes, ax_bars) = plt.subplots(1, 2, figsize=(10, 4))
ax_modes.semilogy(f_ac / 1e9, v_mode)
ax_modes.axvline((F0 + F_PUMP_CPW) / 1e9, color="gray", ls=":")
ax_modes.annotate(
    r"$f_0 + f_\text{p}$",
    ((F0 + F_PUMP_CPW) / 1e9, 0.92),
    xytext=(8, 0),
    textcoords="offset points",
    xycoords=("data", "axes fraction"),
)
ax_modes.set_xlabel("Frequency (GHz)")
ax_modes.set_ylabel(r"$|V_\text{SQUID}|$ for 1 nA drive (V)")
x = jnp.arange(len(sidebands))
for offset, (r, photons) in zip((-0.2, 0.2), photon_flux.items(), strict=True):
    ax_bars.bar(x + offset, photons, width=0.4, label=f"r = {r}")
ax_bars.set_xticks(x, [f"{k:+d}" for k in sidebands])
ax_bars.axhline(0, color="black", lw=0.8)
ax_bars.set_xlabel("Sideband $k$")
ax_bars.set_ylabel("Weighted photon flux")
ax_bars.legend()
fig.tight_layout()
show_plot()

# %% [markdown]
# At $r=0.9$, the signal and idler alone give about $-0.32$ in the photon sum. The two sidebands near the $3\lambda/4$ mode supply most of the difference. Including all retained sidebands brings the sum back to unity within $10^{-5}$ at both drives. Increasing the harmonic order from 5 to 9 changes the complex signal reflection by less than $10^{-5}$ at the checked frequency.
#
# ```{warning}
# `hbac` linearizes around the pumped state whether or not it is stable. Above
# threshold that state is unstable and the reported gain is not physical.
# ```
#
# ## Route B with the SQUID attached
#
# The rational subcircuit contains only linear elements, so it works in
# harmonic balance. Its residual fit error appears as loss at the high-Q
# resonance.

# %% tags=["cpw-fit-residual"]
fig, ax = plt.subplots()
for route in "AB":
    ac = vacask.run(
        cpw_jpa_netlist(
            'analysis ac1 ac from=5.85e9 to=6.0e9 mode="lin" points=150001',
            route=route,
        )
    )["ac1"]
    f = jnp.asarray(ac["frequency"].real)
    gamma = reflection(ac["in"], I_SIG)
    f0, delay_width = resonance(f, gamma)
    metric = "κ/2π" if route == "A" else "4/(2π τ_peak)"
    print(
        f"Route {route}: f0 = {f0 / 1e9:.5f} GHz, {metric} = {delay_width / 1e6:.2f} MHz, "
        f"min |Γ| = {jnp.abs(gamma).min():.3f}"
    )
    ax.plot(f / 1e9, jnp.abs(gamma), label=f"Route {route}")
ax.set_xlabel("Frequency (GHz)")
ax.set_ylabel(r"$|\Gamma|$")
ax.legend()
show_plot()

# %% [markdown]
# The dip in Route B shows how a small fit residual can introduce loss near resonance. Its delay width cannot be interpreted as a lossless linewidth. Use Route A or tighten the fit around resonance before inferring $Q$.
#
# ## Limitations
#
# - **Classical.** HB gives classical gain and conversion. It does not give
#   added noise or squeezing ({cite:t}`clerkIntroductionQuantumNoise2010`;
#   {cite:t}`royIntroductionParametricAmplification2016`). The junction shunt
#   conductance is noiseless.
# - **Threshold and stability.** The single-mode threshold comes from AC scans.
#   It assumes a purely phase-modulated resonance. `hbac` linearizes around the
#   pumped state whether or not it is stable. Above threshold the reported gain
#   is not physical.
# - **Route B fit loss.** A $10^{-3}$ rational fit adds appreciable loss in this
#   $Q\approx293$ resonator. Its group delay cannot be read as a lossless
#   linewidth. The fit covers 10 MHz to 70 GHz.
# - **Multimode gain.** Eq. {eq}`eq:vacask-3wm-gain` ignores the higher line
#   modes, so it overestimates the gain of this resonator. Its threshold is
#   also only an estimate. A design that needs single-mode behaviour should
#   detune the $3\lambda/4$ mode from $3f_0$, for example with a larger
#   SQUID participation or a stepped-impedance line.
# - **Junction and SQUID models.** RCSJ keeps only the first Josephson harmonic
#   {cite:p}`McCumber1968,tinkhamIntroductionSuperconductivity2015`; real
#   junctions show higher ones
#   {cite:p}`willschObservationJosephsonHarmonics2024`. The SQUID model
#   neglects loop inductance and asymmetry.
#
# ## References
#
# ```{bibliography}
# :filter: docname in docnames
# ```
