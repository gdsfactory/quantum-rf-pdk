# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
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
#   "meshio>=5.3",
#   "jinja2>=3.1",
# ]
# ///

# %% [markdown]
# # Electrothermal Hotspot Dynamics in a QPDK SNSPD
#
# A superconducting nanowire single-photon detector (SNSPD) counts photons with a
# current-biased superconducting nanowire. An absorbed photon creates a short
# resistive region, and Joule heating expands it. The growing resistance diverts
# current into the readout circuit and the wire cools back to the superconducting
# state. The same feedback can lock the wire in a resistive state, the latching
# regime described by [Kerman et al., Phys. Rev. B 79, 100509 (2009)](https://doi.org/10.1103/PhysRevB.79.100509)
# and [Annunziata et al., J. Appl. Phys. 108, 084507 (2010)](https://doi.org/10.1063/1.3498809).
#
# This notebook reduces the QPDK `snspd` meander to a one-dimensional wire and
# solves the coupled heat and current equations with `SuperconductingThermoElectricSolver`
# in ElmerFEM. It compares a heat pulse that heals with one that grows into a
# normal domain and checks the reduced hotspot predictions of
# [Kerman et al. (2009)](https://doi.org/10.1103/PhysRevB.79.100509): the steady
# latching current, the normal-front velocity and the sheet-resistance estimate of
# the hotspot resistance. The turn-on dynamics of the same model are discussed by
# [Nicolich et al., Phys. Rev. Applied 12, 034020 (2019)](https://doi.org/10.1103/PhysRevApplied.12.034020).
#
# The simulation resolves the temperature and potential along the wire. It omits
# photon absorption, the non-equilibrium quasiparticle cascade, kinetic inductance
# and the external readout load. The material parameters are representative values
# for thin NbN and NbTiN films, not calibrated QPDK process data.
#
# ::::{admonition} Required extras
# :class: tip
#
# Install the `models` extra, [meshio](https://github.com/nschloe/meshio) and Jinja2.
# Jinja2 is in the docs environment; the Colab and PEP 723 cells install it explicitly:
#
# ```bash
# uv add "qpdk[models]" meshio "jinja2>=3.1"
# # or with pip:
# pip install "qpdk[models]" meshio "jinja2>=3.1"
# ```
#
# Elmer is external. `SuperconductingThermoElectricSolver` is added in
# [ElmerCSC/elmerfem#1066](https://github.com/ElmerCSC/elmerfem/pull/1066) and is not
# in a released build yet. Build branch `research/superconducting-electrothermal-final`
# at commit `dd0535c5` with the usual Elmer CMake instructions. Then install it, or
# point `ELMER_HOME` at `build/fem/src` and `ELMER_LIB` at `build/fem/src/modules`,
# and put `ElmerSolver` on your `PATH`.
# ::::
#
# ```{warning}
# The saved outputs come from a real Elmer run, so the documentation build does not
# execute the solver. Set `QPDK_RUN_SNSPD_SOLVE=1` before starting the kernel to
# rerun the solves. Without the flag the notebook loads the stored arrays from
# `notebooks/data/snspd_electrothermal/results.npz`.
# ```
# %% [markdown]
# ## Setup and imports

# %% tags=["hide-input", "hide-output"]
import sys

if "google.colab" in sys.modules:
    import subprocess

    print("Running in Google Colab. Installing QPDK...")
    subprocess.check_call([
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "qpdk[models] @ git+https://github.com/gdsfactory/quantum-rf-pdk.git",
        "meshio>=5.3",
        "jinja2>=3.1",
    ])

# %% tags=["hide-input", "hide-output"]
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("module://matplotlib_inline.backend_inline")
import matplotlib.pyplot as plt
import meshio
import numpy as np
from jinja2 import Template
from matplotlib import font_manager

from qpdk import PDK
from qpdk.cells.snspd import snspd
from qpdk.colormaps import QPDK
from qpdk.config import PATH
from qpdk.tech import LAYER, get_layer_stack

PDK.activate()

if "google.colab" in sys.modules:
    REPO_ROOT = Path.cwd()
elif (PATH.repo / "notebooks").is_dir():
    REPO_ROOT = PATH.repo
elif "__file__" in globals():
    REPO_ROOT = Path(__file__).resolve().parents[2]
else:
    REPO_ROOT = PATH.repo

for style_source in (REPO_ROOT / "docs" / "qpdk.mplstyle", "qpdk"):
    try:
        plt.style.use(style_source)
        break
    except OSError:
        continue
plt.rcParams["image.cmap"] = QPDK.name

for font_path in (REPO_ROOT / "build" / "docs-fonts").glob("*"):
    if font_path.suffix.lower() in {".otf", ".ttf"}:
        font_manager.fontManager.addfont(str(font_path))

installed_fonts = {font.name for font in font_manager.fontManager.ttflist}
plt.rcParams["font.sans-serif"] = [
    name
    for name in ("Inter", "Outfit", "DejaVu Sans", "Helvetica", "Arial")
    if name in installed_fonts
] + ["sans-serif"]

RUN_SOLVE = os.environ.get("QPDK_RUN_SNSPD_SOLVE") == "1"
SNSPD_DATA = REPO_ROOT / "notebooks" / "data" / "snspd_electrothermal"
RESULTS_PATH = SNSPD_DATA / "results.npz"
SIF_TEMPLATE_PATH = SNSPD_DATA / "base.sif.j2"

if "google.colab" in sys.modules and not RUN_SOLVE and not RESULTS_PATH.exists():
    import hashlib

    import requests

    archive_url = (
        "https://media.githubusercontent.com/media/gdsfactory/quantum-rf-pdk/"
        "66cb5879b9ca9b6d6e5a73da260c0bc05d7f1e23/"
        "notebooks/data/snspd_electrothermal/results.npz"
    )
    response = requests.get(archive_url, timeout=60)
    response.raise_for_status()
    expected_hash = "2960f857848f8d04296334ff87ee46f73b6f6ecc35d9bb402cee0dd0508a987f"
    if hashlib.sha256(response.content).hexdigest() != expected_hash:
        raise ValueError("Unexpected SNSPD results archive")
    SNSPD_DATA.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_bytes(response.content)

# %% [markdown]
# ## QPDK SNSPD layout
#
# The default QPDK `snspd` cell builds a 15-turn NbTiN meander in a 10 µm × 8 µm
# box with 0.2 µm wire width and 0.6 µm pitch. The cell reports 750 squares from the
# straight runs; the drawn polygon area of 34.97 µm² gives a 174.9 µm centreline
# length, or about 874 squares with the rounded hairpins. The model below treats the
# meander as a straight wire of the same cross-section and length and ignores the
# turns. The resistance calculation uses the 874-square centreline length, which
# counts each bend at full width.
# %% tags=["hide-input"]
WIRE_WIDTH_UM = 0.2
WIRE_PITCH_UM = 0.6
SNSPD_SIZE_UM = (10.0, 8.0)

component = snspd(
    wire_width=WIRE_WIDTH_UM,
    wire_pitch=WIRE_PITCH_UM,
    size=SNSPD_SIZE_UM,
)
wire_polygons = component.get_polygons(by="name", layers=[LAYER.NbTiN])["NbTiN"]
if len(wire_polygons) != 1:
    raise RuntimeError(f"Expected one NbTiN polygon, found {len(wire_polygons)}")
wire_polygon = wire_polygons[0].to_dtype(component.kcl.dbu)
vertices = np.array([(point.x, point.y) for point in wire_polygon.each_point_hull()])
polygon_area_um2 = abs(
    0.5
    * np.sum(
        vertices[:, 0] * np.roll(vertices[:, 1], -1)
        - np.roll(vertices[:, 0], -1) * vertices[:, 1]
    )
)
wire_length_um = polygon_area_um2 / WIRE_WIDTH_UM
wire_squares = wire_length_um / WIRE_WIDTH_UM
film_thickness_um = get_layer_stack()["NbTiN"].thickness

print(f"SNSPD box: {component.info['xsize']:.1f} x {component.info['ysize']:.1f} um")
num_meanders = round(
    component.info["num_squares"] * WIRE_WIDTH_UM / component.info["xsize"]
)
print(f"Meanders: {num_meanders}")
print(f"Cell num_squares (straight runs): {component.info['num_squares']}")
print(f"Polygon area: {polygon_area_um2:.2f} um^2")
print(f"Centreline length: {wire_length_um:.1f} um ({wire_squares:.1f} squares)")
print(f"NbTiN film thickness: {film_thickness_um * 1e3:.0f} nm")

metal_color = plt.rcParams["axes.prop_cycle"].by_key()["color"][0]
_, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(10.0, 4.2), layout="constrained")

for axis in (ax_full, ax_zoom):
    axis.fill(vertices[:, 0], vertices[:, 1], facecolor=metal_color, edgecolor="none")
    axis.set_aspect("equal")
    axis.set_xlabel("x (µm)")
    axis.set_ylabel("y (µm)")

ax_full.set_title("QPDK SNSPD meander")
for port in component.ports:
    px, py = port.center
    ax_full.plot(px, py, "o", color="0.15", markersize=4)
    ax_full.annotate(
        port.name,
        (px, py),
        xytext=(4, 4),
        textcoords="offset points",
        fontsize=9,
        color="0.15",
    )
ax_full.set_xlim(vertices[:, 0].min() - 0.5, vertices[:, 0].max() + 0.5)
ax_full.set_ylim(vertices[:, 1].min() - 0.5, vertices[:, 1].max() + 0.5)

ax_zoom.set_title("Wire width and pitch")
ax_zoom.set_xlim(-2.6, 0.6)
ax_zoom.set_ylim(-1.45, 0.25)
arrow_style = {
    "arrowstyle": "<->",
    "color": "white",
    "lw": 1.2,
    "shrinkA": 0,
    "shrinkB": 0,
}
ax_zoom.annotate("", xy=(0.05, 0.1), xytext=(0.05, -0.1), arrowprops=arrow_style)
ax_zoom.text(0.12, 0.0, "$w = 0.2\\,\\mu$m", color="white", va="center", fontsize=9)
pitch_arrow_style = {**arrow_style, "color": "0.2"}
ax_zoom.annotate("", xy=(0.05, 0.0), xytext=(0.05, -0.6), arrowprops=pitch_arrow_style)
ax_zoom.text(0.12, -0.3, "$p = 0.6\\,\\mu$m", color="0.15", va="center", fontsize=9)
plt.show()

# %% [markdown]
# ## Electrothermal model
#
# ![Schematic of a current-biased superconducting wire with a normal hotspot between superconducting arms, showing Joule heating and substrate cooling](figures/snspd-electrothermal-model.svg)
#
# The wire runs along $x$ from $0$ to $L$. The potential $V(x,t)$ and temperature
# $T(x,t)$ solve
#
# $$
# \nabla\cdot\bigl(\sigma(T)\nabla V\bigr) = 0,
# \qquad
# c_v \frac{\partial T}{\partial t} - \nabla\cdot(k\nabla T)
# = \sigma(T)|\nabla V|^2 - h_v (T - T_b).
# $$
#
# The normal fraction and conductivity are
#
# $$
# f_n(T) = \frac{1}{2}\left[1 + \tanh\left(\frac{T - T_c}{w_T}\right)\right],
# \qquad
# \sigma(T) = \left[\frac{1 - f_n(T)}{\sigma_s} + \frac{f_n(T)}{\sigma_n}\right]^{-1}.
# $$
#
# The second expression interpolates resistivity linearly, which is equivalent to
# harmonic conductivity and places the 50 % Joule-heating point at $T_c$ for high
# conductivity contrast. The solver selects it with `Conductivity Interpolation =
# Resistivity`. The default linear-conductivity interpolation instead shifts the
# midpoint by $(w_T/2)\ln(\sigma_s/\sigma_n - 2)$, which is 0.69 K for the
# parameters here and would move the effective transition well above $T_c$.
#
# The smooth fraction replaces the sharp boundary of the moving-front model. Substrate
# cooling is $h_v (T-T_b)$, with $h_v = g_{\text{sub}} / t$ for a film of thickness
# $t$. The ends sit at the bath temperature, $T(0,t)=T(L,t)=T_b$. The left end is
# grounded, $V(0,t)=0$, and the bias current enters as flux
# $\sigma\,\partial V/\partial x = I_b/A$ at $x=L$. A Gaussian temperature pulse at
# the centre seeds the hotspot:
#
# $$
# T(x,0) = T_b + \Delta T_{\text{seed}}
# \exp\left[-\left(\frac{x-L/2}{s_{\text{seed}}}\right)^2\right].
# $$
#
# | Parameter | Value | Role |
# | --- | --- | --- |
# | $w$, $t$ | 0.2 µm, 15 nm | QPDK `snspd` width and NbTiN layer thickness |
# | $L$, $A$ | 174.9 µm, 3.0 × 10⁻¹⁵ m² | polygon centreline and $w t$ |
# | $T_c$, $T_b$ | 12 K, 2 K | critical and bath temperatures |
# | $w_T$ | 0.2 K | smooth normal-fraction width |
# | $R_\square$ | 500 Ω/□ | representative NbN sheet resistance (Kerman et al. 2009) |
# | $\sigma_s/\sigma_n$ | 1000 | finite superconducting conductivity ratio |
# | $k$ | 0.5 W/(m K) | thermal conductivity |
# | $c_v$ | 5.0 × 10³ J/(m³ K) | volumetric heat capacity |
# | $g_{\text{sub}}$ | 10⁴ W/(m² K) | film-substrate thermal conductance |
# | $\Delta T_{\text{seed}}$, $s_{\text{seed}}$ | 20 K, 0.5 µm | initial heat pulse |
# | $I_b$ | 4–8 µA | bias current range |
#
# The solver evaluates $k$, $c_v$ and $h_v$ as constant scalars. Its Newton tangent
# includes the derivative of the tanh conductivity, but no derivatives of other
# temperature-dependent material keywords; those derivatives do not enter this
# model. NbTiN and NbN films differ in sheet resistance and critical temperature
# (Yang et al. 2018), so the values are representative, not calibrated QPDK process
# data. The finite $\sigma_s$ keeps the superconducting branch nearly lossless and
# leaves a small background resistance; the results subtract its $I_b R_s$ voltage.
# There is no separate depairing critical current, kinetic inductance or readout
# circuit.
# %% tags=["hide-input"]
WIRE_WIDTH = WIRE_WIDTH_UM * 1e-6
FILM_THICKNESS = film_thickness_um * 1e-6
WIRE_LENGTH = wire_length_um * 1e-6
CROSS_SECTION = WIRE_WIDTH * FILM_THICKNESS

SHEET_RESISTANCE = 500.0
RHO_N = SHEET_RESISTANCE * FILM_THICKNESS
SIGMA_N = 1.0 / RHO_N
SIGMA_RATIO = 1000.0
SIGMA_S = SIGMA_RATIO * SIGMA_N

CRITICAL_TEMPERATURE = 12.0
BATH_TEMPERATURE = 2.0
TRANSITION_WIDTH = 0.2
THERMAL_CONDUCTIVITY = 0.5
HEAT_CAPACITY_VOLUME = 5.0e3
DENSITY = 6000.0
HEAT_CAPACITY_MASS = HEAT_CAPACITY_VOLUME / DENSITY
SUBSTRATE_CONDUCTANCE = 1.0e4
HVOL = SUBSTRATE_CONDUCTANCE / FILM_THICKNESS

SEED_AMPLITUDE = 20.0
SEED_WIDTH = 0.5e-6

HEAT_TRANSFER_PER_LENGTH = HVOL * CROSS_SECTION
HEAT_CAPACITY_PER_LENGTH = HEAT_CAPACITY_VOLUME * CROSS_SECTION
RESISTANCE_PER_LENGTH = RHO_N / CROSS_SECTION
LATCHING_CURRENT = np.sqrt(
    2.0
    * HEAT_TRANSFER_PER_LENGTH
    * (CRITICAL_TEMPERATURE - BATH_TEMPERATURE)
    / RESISTANCE_PER_LENGTH
)
CHARACTERISTIC_SPEED = (
    np.sqrt(CROSS_SECTION * THERMAL_CONDUCTIVITY * HEAT_TRANSFER_PER_LENGTH)
    / HEAT_CAPACITY_PER_LENGTH
)
THERMAL_HEALING_LENGTH = np.sqrt(THERMAL_CONDUCTIVITY / HVOL)
COOLING_TIME = HEAT_CAPACITY_VOLUME / HVOL
NORMAL_RESISTANCE = SHEET_RESISTANCE * wire_squares
RESIDUAL_RESISTANCE = NORMAL_RESISTANCE / SIGMA_RATIO


@dataclass(frozen=True)
class WireParams:
    """Material, geometry, and boundary parameters for the 1-D wire model."""

    width: float
    thickness: float
    length: float
    sheet_resistance: float
    critical_temperature: float
    bath_temperature: float
    transition_width: float
    thermal_conductivity: float
    heat_capacity_volume: float
    substrate_conductance: float
    seed_amplitude: float = 20.0
    seed_width: float = 0.5e-6
    density: float = 6000.0
    sigma_ratio: float = 1000.0

    @property
    def cross_section(self) -> float:
        """Wire cross-sectional area in square metres."""
        return self.width * self.thickness

    @property
    def sigma_n(self) -> float:
        """Normal-state conductivity in siemens per metre."""
        return 1.0 / (self.sheet_resistance * self.thickness)

    @property
    def sigma_s(self) -> float:
        """Superconducting-branch conductivity in siemens per metre."""
        return self.sigma_ratio * self.sigma_n

    @property
    def heat_capacity_mass(self) -> float:
        """Specific heat capacity in joules per kilogram kelvin."""
        return self.heat_capacity_volume / self.density

    @property
    def hvol(self) -> float:
        """Volumetric substrate heat-transfer coefficient."""
        return self.substrate_conductance / self.thickness

    @property
    def heat_transfer_per_length(self) -> float:
        """Substrate heat transfer per unit wire length."""
        return self.hvol * self.cross_section

    @property
    def resistance_per_length(self) -> float:
        """Normal-state resistance per unit wire length."""
        return self.sheet_resistance / self.width

    @property
    def latching_current(self) -> float:
        """Linearized steady latching current in amperes."""
        return float(
            np.sqrt(
                2.0
                * self.heat_transfer_per_length
                * (self.critical_temperature - self.bath_temperature)
                / self.resistance_per_length
            )
        )


QPDK_PARAMS = WireParams(
    width=WIRE_WIDTH,
    thickness=FILM_THICKNESS,
    length=WIRE_LENGTH,
    sheet_resistance=SHEET_RESISTANCE,
    critical_temperature=CRITICAL_TEMPERATURE,
    bath_temperature=BATH_TEMPERATURE,
    transition_width=TRANSITION_WIDTH,
    thermal_conductivity=THERMAL_CONDUCTIVITY,
    heat_capacity_volume=HEAT_CAPACITY_VOLUME,
    substrate_conductance=SUBSTRATE_CONDUCTANCE,
    seed_amplitude=SEED_AMPLITUDE,
    seed_width=SEED_WIDTH,
    density=DENSITY,
    sigma_ratio=SIGMA_RATIO,
)

print(f"Length L: {WIRE_LENGTH * 1e6:.1f} um ({wire_squares:.1f} squares)")
print(f"Cross-section A: {CROSS_SECTION:.3e} m^2")
print(f"Normal resistance R_n: {NORMAL_RESISTANCE / 1e3:.1f} kOhm")
print(f"Residual superconducting-branch resistance: {RESIDUAL_RESISTANCE:.1f} Ohm")
print(f"Volumetric substrate cooling h_v: {HVOL:.3e} W/(m^3 K)")
print(f"Latching current I_ss: {LATCHING_CURRENT * 1e6:.2f} uA")
print(f"Characteristic front speed v0: {CHARACTERISTIC_SPEED:.1f} m/s")
print(f"Thermal healing length: {THERMAL_HEALING_LENGTH * 1e6:.2f} um")
print(f"Cooling time c_v/h_v: {COOLING_TIME * 1e9:.2f} ns")


# %% [markdown]
# ## Elmer model and solver driver
#
# The wire uses linear 1-D elements on a mesh graded toward the centre, with 5 nm
# spacing at the hotspot start and 0.4 µm at the ends. Time integration is
# first-order backward Euler with a 0.1 ns step. The solver assembles the coupled
# temperature-potential system and iterates its Newton loop until the relative
# solution change is below $10^{-8}$.
#
# The helpers below write the Elmer mesh and render the input file from a Jinja2
# template, run `ElmerSolver`, and read the VTU output with `meshio`. Without
# `QPDK_RUN_SNSPD_SOLVE=1`, the notebook loads the stored results instead of
# launching the solver.
# %% tags=["hide-input"]
def graded_mesh(length, n_elements=2000, beta=5.0):
    """Return node coordinates graded toward the wire centre."""
    s = np.linspace(-1.0, 1.0, n_elements + 1)
    return 0.5 * length * (1.0 + np.sinh(beta * s) / np.sinh(beta))


def write_line_mesh(directory, x):
    """Write a homogeneous 1-D Elmer mesh with boundary ids 1 and 2 at the ends."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    n_nodes = len(x)
    n_elements = n_nodes - 1
    (directory / "mesh.header").write_text(
        f"{n_nodes} {n_elements} 2\n2\n101 2\n202 {n_elements}\n", encoding="utf-8"
    )
    with (directory / "mesh.nodes").open("w", encoding="utf-8") as handle:
        for index, coordinate in enumerate(x, start=1):
            handle.write(f"{index} -1 {coordinate:.16e} 0.0 0.0\n")
    with (directory / "mesh.elements").open("w", encoding="utf-8") as handle:
        for index in range(1, n_elements + 1):
            handle.write(f"{index} 1 202 {index} {index + 1}\n")
    with (directory / "mesh.boundary").open("w", encoding="utf-8") as handle:
        handle.write(f"1 1 1 0 101 1\n2 2 {n_elements} 0 101 {n_nodes}\n")


def make_sif(
    current,
    n_steps,
    dt,
    output_interval,
    seed_width,
    params=QPDK_PARAMS,
    nonlinear_relaxation=1.0,
):
    """Return the Elmer input file for a transient electrothermal solve."""
    current_density = current / params.cross_section
    seed_expression = (
        f"{params.bath_temperature} + {params.seed_amplitude}*"
        f"exp(-((tx - {params.length / 2.0})/{seed_width})^2)"
    )
    template = Template(SIF_TEMPLATE_PATH.read_text(encoding="utf-8"))
    return template.render(
        params=params,
        n_steps=n_steps,
        dt=dt,
        output_interval=output_interval,
        current_density=current_density,
        seed_expression=seed_expression,
        matc_keyword="MATC",  # codespell:ignore
        nonlinear_relaxation=nonlinear_relaxation,
    )


def run_transient(
    current,
    *,
    duration,
    dt,
    output_interval,
    n_elements=2000,
    seed_width=None,
    params=QPDK_PARAMS,
    nonlinear_relaxation=1.0,
) -> dict[str, np.ndarray]:
    """Run one Elmer transient and return its sampled fields."""
    if seed_width is None:
        seed_width = params.seed_width
    elmer = None
    elmer_home = os.environ.get("ELMER_HOME")
    if elmer_home:
        candidate = Path(elmer_home) / "bin" / "ElmerSolver"
        if candidate.is_file():
            elmer = str(candidate)
    if elmer is None:
        elmer = shutil.which("ElmerSolver")
    if elmer is None:
        raise RuntimeError(
            "ElmerSolver was not found. Set ELMER_HOME to an Elmer installation "
            "with the SuperconductingThermoElectricSolver module, or leave "
            "QPDK_RUN_SNSPD_SOLVE unset."
        )
    n_steps = round(duration / dt)
    with tempfile.TemporaryDirectory(prefix="qpdk_snspd_") as tmp:
        root = Path(tmp)
        x = graded_mesh(params.length, n_elements)
        write_line_mesh(root / "line", x)
        (root / "case.sif").write_text(
            make_sif(
                current,
                n_steps,
                dt,
                output_interval,
                seed_width,
                params=params,
                nonlinear_relaxation=nonlinear_relaxation,
            ),
            encoding="utf-8",
        )
        completed = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            [elmer, "case.sif"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        log = completed.stdout + completed.stderr
        lower_log = log.lower()
        if (
            completed.returncode != 0
            or "nonlinear iteration did not converge" in lower_log
            or "nonlinear iteration diverged" in lower_log
            or "unknown keyword" in lower_log
        ):
            raise RuntimeError(f"Elmer solve failed:\n{log[-3000:]}")
        files = sorted(
            (root / "line").glob("case_t*.vtu"),
            key=lambda path: int(path.stem.rsplit("_t", 1)[1]),
        )
        steps = [
            1 + index * output_interval
            for index in range((n_steps - 1) // output_interval + 1)
        ]
        if steps[-1] != n_steps:
            steps.append(n_steps)
        if len(files) != len(steps):
            raise RuntimeError(f"Expected {len(steps)} output files, got {len(files)}")
        temperatures = []
        potentials = []
        x_output = None
        for path in files:
            mesh = meshio.read(path)
            if x_output is None:
                x_output = np.asarray(mesh.points[:, 0], dtype=float)
            temperatures.append(mesh.point_data["temperature"][:, 0])
            potentials.append(mesh.point_data["potential"][:, 0])
        if x_output is None:
            raise RuntimeError("No VTU output files were written")
        return {
            "x": x_output,
            "t": np.asarray(steps, dtype=float) * dt,
            "T": np.asarray(temperatures),
            "V": np.asarray(potentials),
        }


def normal_fraction(
    temperature,
    critical_temperature=CRITICAL_TEMPERATURE,
    transition_width=TRANSITION_WIDTH,
):
    """Return the smooth normal fraction at a temperature or temperature array."""
    return 0.5 * (
        1.0 + np.tanh((temperature - critical_temperature) / transition_width)
    )


def tc_width(x, temperature, critical_temperature=CRITICAL_TEMPERATURE):
    """Return the width above Tc, the full length if all normal, or NaN if all below."""
    if np.all(temperature > critical_temperature):
        return float(x[-1] - x[0])
    crossings = np.where(np.diff(np.sign(temperature - critical_temperature)) != 0)[0]
    if len(crossings) < 2:
        return np.nan
    denominator = temperature[crossings + 1] - temperature[crossings]
    if np.any(np.abs(denominator) < np.finfo(float).tiny):
        return np.nan
    crossing_x = (
        x[crossings]
        + (critical_temperature - temperature[crossings])
        * (x[crossings + 1] - x[crossings])
        / denominator
    )
    return float(crossing_x.max() - crossing_x.min())


def energy_balance(run, params=QPDK_PARAMS):
    """Return integrated power terms and thermal energy for one transient run."""
    x = run["x"]
    dx = np.diff(x)
    power_joule = []
    power_substrate = []
    power_ends = []
    thermal_energy = []
    for temperature, potential in zip(run["T"], run["V"], strict=True):
        temperature_mid = 0.5 * (temperature[:-1] + temperature[1:])
        fraction = normal_fraction(
            temperature_mid, params.critical_temperature, params.transition_width
        )
        sigma = 1.0 / ((1.0 - fraction) / params.sigma_s + fraction / params.sigma_n)
        gradient_v = np.diff(potential) / dx
        power_joule.append(params.cross_section * np.sum(sigma * gradient_v**2 * dx))
        power_substrate.append(
            params.cross_section
            * params.hvol
            * np.trapezoid(temperature - params.bath_temperature, x)
        )
        gradient_left = (temperature[1] - temperature[0]) / dx[0]
        gradient_right = (temperature[-1] - temperature[-2]) / dx[-1]
        power_ends.append(
            params.cross_section
            * params.thermal_conductivity
            * (gradient_right - gradient_left)
        )
        thermal_energy.append(
            params.cross_section
            * params.heat_capacity_volume
            * np.trapezoid(temperature - params.bath_temperature, x)
        )
    power_joule = np.asarray(power_joule)
    power_substrate = np.asarray(power_substrate)
    power_ends = np.asarray(power_ends)
    thermal_energy = np.asarray(thermal_energy)
    d_energy_dt = np.gradient(thermal_energy, run["t"])
    t_end = run["t"][-1]
    mask = (run["t"] >= 1e-9) & (run["t"] <= t_end - 1e-9)
    residual = (
        np.max(
            np.abs(
                d_energy_dt[mask]
                - (power_joule[mask] - power_substrate[mask] + power_ends[mask])
            )
        )
        / power_joule.max()
    )
    return {
        "Pj": power_joule,
        "Psub": power_substrate,
        "Pend": power_ends,
        "Eth": thermal_energy,
        "residual_rel": residual,
    }


# Literature benchmark: NbN nanowire SPF054_DC from Dane et al. (2022).
DANE_BATH_TEMPERATURES = np.array([3.0, 4.0, 5.0, 6.0, 7.0])
DANE_MEASURED_I_HS_UA = np.array([3.75, 3.57, 3.28, 2.94, 2.10])
DANE_MEASURED_I_HS_ERR_UA = 0.05
DANE_BETA_FIT = 109.0
DANE_BETA_AMM = 163.0


def linearized_substrate_conductance(
    beta: float, critical_temperature: float, bath_temperature: float
) -> float:
    """Return g_sub that matches the beta threshold, not the full cooling curve."""
    return (
        0.5
        * beta
        * (critical_temperature + bath_temperature)
        * (critical_temperature**2 + bath_temperature**2)
    )


def dane_wire_params(
    bath_temperature: float, beta: float, *, transition_width: float = 0.2
) -> WireParams:
    """Return the parameters of the SPF054_DC nanowire at one bath temperature.

    The initial heat pulse spans the whole wire so the retrapping threshold is
    measured from a fully normal state rather than a finite critical nucleus.
    """
    critical_temperature = 7.7
    length = 6e-6
    return WireParams(
        width=200e-9,
        thickness=5e-9,
        length=length,
        sheet_resistance=1108.0,
        critical_temperature=critical_temperature,
        bath_temperature=bath_temperature,
        transition_width=transition_width,
        thermal_conductivity=0.5,
        heat_capacity_volume=5.0e3,
        substrate_conductance=linearized_substrate_conductance(
            beta, critical_temperature, bath_temperature
        ),
        seed_amplitude=20.0,
        seed_width=2.0 * length,
    )


def dane_analytic_threshold_ua(bath_temperature: float, beta: float) -> float:
    """Return the linearized latching threshold of the SPF054_DC wire in uA."""
    return dane_wire_params(bath_temperature, beta).latching_current * 1e6


def dane_analytic_curve_ua(bath_temperatures: np.ndarray, beta: float) -> np.ndarray:
    """Return the analytic threshold curve in uA over an array of bath temperatures."""
    return np.array([
        dane_analytic_threshold_ua(float(tb), beta) for tb in bath_temperatures
    ])


def dane_latched(
    current_ua: float,
    params: WireParams,
    *,
    n_elements: int,
    duration: float,
    dt: float,
    output_interval: float,
) -> bool:
    """Classify a run as latched when the normal-domain width stops shrinking."""
    run = run_transient(
        current_ua * 1e-6,
        duration=duration,
        dt=dt,
        output_interval=max(1, round(output_interval / dt)),
        n_elements=n_elements,
        params=params,
        nonlinear_relaxation=0.5,
    )
    widths = np.array([
        tc_width(run["x"], temperature, params.critical_temperature)
        for temperature in run["T"]
    ])
    if len(widths) < 2 or not np.isfinite(widths[-1]):
        return False
    if not np.isfinite(widths[-2]):
        return False
    return bool(widths[-1] >= 0.98 * widths[-2])


def dane_simulated_threshold_ua(
    bath_temperature: float,
    beta: float,
    *,
    n_elements: int = 2400,
    duration: float = 10e-9,
    dt: float = 2e-11,
    output_interval: float = 2e-9,
    tol: float = 0.005,
) -> tuple[float, float]:
    """Find a bracket-verified Elmer latching threshold and its final width."""
    params = dane_wire_params(bath_temperature, beta)
    i_ss = params.latching_current * 1e6
    cache: dict[float, bool] = {}

    def latched(current: float) -> bool:
        key = round(current, 6)
        if key not in cache:
            cache[key] = dane_latched(
                current,
                params,
                n_elements=n_elements,
                duration=duration,
                dt=dt,
                output_interval=output_interval,
            )
        return cache[key]

    lo, hi = 0.8 * i_ss, 1.2 * i_ss
    while latched(lo):
        hi = lo
        lo *= 0.75
        if lo <= 0.0:
            raise RuntimeError("Could not find a healing lower bracket")
    while not latched(hi):
        lo = hi
        hi *= 1.07
        if hi > 2.5 * i_ss:
            raise RuntimeError("Could not find a latching upper bracket")
    for _ in range(14):
        if hi - lo <= tol:
            break
        mid = 0.5 * (lo + hi)
        if latched(mid):
            hi = mid
        else:
            lo = mid
    if hi - lo > tol:
        raise RuntimeError("Bisection did not reach the requested tolerance")
    return 0.5 * (lo + hi), hi - lo


def simulate_literature_benchmark() -> dict[str, np.ndarray]:
    """Run the Dane et al. (2022) hotspot-current comparison cases."""
    thresholds = [
        dane_simulated_threshold_ua(tb, DANE_BETA_FIT) for tb in DANE_BATH_TEMPERATURES
    ]
    fit_sim = np.array([value for value, _ in thresholds])
    fit_bracket = np.array([width for _, width in thresholds])
    return {
        "dane_Tb_K": DANE_BATH_TEMPERATURES,
        "dane_measured_ihs_uA": DANE_MEASURED_I_HS_UA,
        "dane_measured_ihs_err_uA": np.full(
            DANE_MEASURED_I_HS_UA.shape, DANE_MEASURED_I_HS_ERR_UA
        ),
        "dane_sim_fit_ihs_uA": fit_sim,
        "dane_sim_fit_bracket_uA": fit_bracket,
    }


def simulate_all() -> dict[str, np.ndarray]:
    """Run every solver case used in the notebook and return the result arrays."""
    bias_uA = np.array([4.0, 5.0, 6.0, 7.0, 8.0])
    t_main = None
    v_excess = []
    temperature_max = []
    widths = []
    temperature_heal = temperature_latch = None
    time_heal = time_latch = None
    for bias in bias_uA:
        current = bias * 1e-6
        run = run_transient(current, duration=15e-9, dt=1e-10, output_interval=5)
        if t_main is None:
            t_main = run["t"]
        v_excess.append(run["V"][:, -1] - current * RESIDUAL_RESISTANCE)
        temperature_max.append(run["T"].max(axis=1))
        widths.append(
            np.array([tc_width(run["x"], temperature) for temperature in run["T"]])
        )
        if np.isclose(bias, 5.0):
            temperature_heal = run["T"].copy()
            time_heal = run["t"].copy()
        if np.isclose(bias, 8.0):
            temperature_latch = run["T"].copy()
            time_latch = run["t"].copy()

    run_energy = run_transient(6e-6, duration=12e-9, dt=1e-10, output_interval=5)
    energy = energy_balance(run_energy)

    current = 1e-6
    run = run_transient(current, duration=50e-9, dt=1e-10, output_interval=10)
    thermal_energy_relax = np.asarray(
        np.trapezoid(run["T"] - BATH_TEMPERATURE, run["x"], axis=1)
        * HEAT_CAPACITY_VOLUME
        * CROSS_SECTION
    )
    time_relax = run["t"].copy()
    temperature_bg = BATH_TEMPERATURE + current**2 * RESIDUAL_RESISTANCE / (
        SUBSTRATE_CONDUCTANCE * WIRE_WIDTH * WIRE_LENGTH
    )
    energy_bg = (
        HEAT_CAPACITY_VOLUME
        * CROSS_SECTION
        * WIRE_LENGTH
        * (temperature_bg - BATH_TEMPERATURE)
    )
    mask = (run["t"] > 10e-9) & (run["t"] < 30e-9)
    slope = np.polyfit(
        run["t"][mask], np.log(thermal_energy_relax[mask] - energy_bg), 1
    )[0]
    tau_fit = -1.0 / slope

    current = 8e-6
    t_end = 9e-9
    dt = 1e-10
    mesh_nodes = []
    mesh_width = []
    mesh_voltage = []
    for n_elements in (1500, 2000, 3000):
        run = run_transient(
            current,
            duration=t_end,
            dt=dt,
            output_interval=round(t_end / dt),
            n_elements=n_elements,
        )
        mesh_nodes.append(len(run["x"]))
        mesh_width.append(tc_width(run["x"], run["T"][-1]))
        mesh_voltage.append(run["V"][-1][-1])

    dt_ns = []
    dt_width = []
    dt_voltage = []
    for dt_value in (1e-10, 5e-11):
        n_steps = round(t_end / dt_value)
        run = run_transient(
            current,
            duration=t_end,
            dt=dt_value,
            output_interval=n_steps,
        )
        dt_ns.append(dt_value * 1e9)
        dt_width.append(tc_width(run["x"], run["T"][-1]))
        dt_voltage.append(run["V"][-1][-1])

    seed_um = np.array([0.5, 1.0, 2.0])
    scan_bias = np.array([4.0, 5.0, 6.0, 7.0])
    width_initial = np.full((len(seed_um), len(scan_bias)), np.nan)
    width_final = np.full_like(width_initial, np.nan)
    for row, seed in enumerate(seed_um):
        for column, bias in enumerate(scan_bias):
            run = run_transient(
                bias * 1e-6,
                duration=15e-9,
                dt=5e-11,
                output_interval=300,
                n_elements=1500,
                seed_width=seed * 1e-6,
            )
            width_initial[row, column] = tc_width(run["x"], run["T"][0])
            width_final[row, column] = tc_width(run["x"], run["T"][-1])

    if (
        t_main is None
        or time_heal is None
        or time_latch is None
        or temperature_heal is None
        or temperature_latch is None
    ):
        raise RuntimeError("Required bias runs were not sampled")
    literature = simulate_literature_benchmark()
    return {
        **literature,
        "t_main_ns": t_main * 1e9,
        "bias_uA": bias_uA,
        "Vex_all": np.asarray(v_excess),
        "Tmax_all": np.asarray(temperature_max),
        "width_all_nm": np.asarray(widths) * 1e9,
        "x": run_energy["x"],
        "t_heal_ns": time_heal * 1e9,
        "T_heal": temperature_heal,
        "t_latch_ns": time_latch * 1e9,
        "T_latch": temperature_latch,
        "t_energy_ns": run_energy["t"] * 1e9,
        "Pj": energy["Pj"],
        "Psub": energy["Psub"],
        "Pend": energy["Pend"],
        "Eth": energy["Eth"],
        "energy_residual_rel": np.array(energy["residual_rel"]),
        "t_relax_ns": time_relax * 1e9,
        "E_relax": thermal_energy_relax,
        "E_bg": np.array(energy_bg),
        "tau_fit_ns": np.array(tau_fit * 1e9),
        "mesh_nodes": np.asarray(mesh_nodes),
        "mesh_width_nm": np.asarray(mesh_width) * 1e9,
        "mesh_Vright": np.asarray(mesh_voltage),
        "dt_ns": np.asarray(dt_ns),
        "dt_width_nm": np.asarray(dt_width) * 1e9,
        "dt_Vright": np.asarray(dt_voltage),
        "scan_seed_um": seed_um,
        "scan_I_uA": scan_bias,
        "scan_w0_nm": width_initial * 1e9,
        "scan_w1_nm": width_final * 1e9,
    }


if RUN_SOLVE:
    started = time.perf_counter()
    print("Running the Elmer electrothermal cases...")
    results = simulate_all()
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(RESULTS_PATH, **results)  # pyrefly: ignore[bad-argument-type]
    print(f"Elmer solves finished in {time.perf_counter() - started:.0f} s")
    print(f"Saved Elmer results to {RESULTS_PATH.relative_to(REPO_ROOT)}")
else:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"Saved results not found at {RESULTS_PATH}. Set QPDK_RUN_SNSPD_SOLVE=1 "
            "to run the Elmer solves."
        )
    with np.load(RESULTS_PATH) as archive:
        results = {key: archive[key] for key in archive.files}
    print(f"Loaded saved Elmer results from {RESULTS_PATH.relative_to(REPO_ROOT)}")

# %% [markdown]
# ## Hotspot dynamics: healing and latching
#
# The sweep uses harmonic conductivity (linear resistivity), so the 50 % Joule point
# sits at $T_c$ and the analytic steady current is $I_{ss} = 4.0$ µA. The 4 and 5 µA
# pulses cool back to the superconducting state within 15 ns, while 6 µA and above
# expand and latch. A finite seed must survive diffusion before a normal domain can
# expand, so the 0.5 µm seed needs a bias above $I_{ss}$ to latch; the seed scan below
# shows the dependence on seed width. The temperature column gives the maximum over
# saved outputs, which start 0.1 ns after the initial 22 K peak. The 8 µA case stays
# well resolved; the mesh and time-step checks below quantify the discretization
# error.
# %% tags=["hide-input"]
t_main = results["t_main_ns"]
bias_values = results["bias_uA"]
width_um = results["width_all_nm"] / 1e3
resistance_kohm = results["Vex_all"] / (bias_values[:, None] * 1e-6) / 1e3

print(
    f"{'I_b (uA)':>9} {'Tmax saved (K)':>16} {'w(15 ns) (um)':>14} {'R_hs(15 ns) (kOhm)':>20} {'outcome':>8}"
)
for index, bias in enumerate(bias_values):
    final_width = width_um[index, -1]
    final_resistance = resistance_kohm[index, -1]
    if np.isfinite(final_width):
        outcome = "latches"
        width_text = f"{final_width:.2f}"
        resistance_text = f"{final_resistance:.1f}"
    else:
        outcome = "heals"
        width_text = "--"
        resistance_text = "--"
    print(
        f"{bias:9.0f} {results['Tmax_all'][index].max():16.1f} "
        f"{width_text:>14} {resistance_text:>20} {outcome:>8}"
    )

colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
bias_colors = {bias: colors[index] for index, bias in enumerate(bias_values)}
x_um = results["x"] * 1e6
x_center_um = WIRE_LENGTH * 0.5 * 1e6
x_relative = x_um - x_center_um

fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), layout="constrained", dpi=200)

for axis, key, time_key, window, vmax, title in (
    (axes[0, 0], "T_heal", "t_heal_ns", 1.6, 22.0, "5 µA: heat pulse heals"),
    (axes[0, 1], "T_latch", "t_latch_ns", 4.5, 65.0, "8 µA: normal domain grows"),
):
    temperature = results[key]
    time_ns = results[time_key]
    mask = np.abs(x_relative) <= window
    image = axis.pcolormesh(
        x_relative[mask],
        time_ns,
        temperature[:, mask],
        shading="nearest",
        cmap="inferno",
        vmin=BATH_TEMPERATURE,
        vmax=vmax,
        rasterized=True,
    )
    axis.contour(
        x_relative[mask],
        time_ns,
        temperature[:, mask],
        levels=[CRITICAL_TEMPERATURE],
        colors="cyan",
        linewidths=1.0,
        linestyles="--",
    )
    axis.set_title(title)
    axis.set_xlabel("x - L/2 (µm)")
    axis.set_ylabel("time (ns)")
    axis.set_xlim(-window, window)
    colorbar = fig.colorbar(image, ax=axis)
    colorbar.set_label("temperature (K)")

axis_width = axes[1, 0]
for index, bias in enumerate(bias_values):
    axis_width.plot(
        t_main,
        width_um[index],
        marker="o",
        markevery=4,
        markersize=3,
        linewidth=1.4,
        color=bias_colors[bias],
        label=f"{bias:.0f} µA",
    )
axis_width.set_title("Normal-domain width")
axis_width.set_xlabel("time (ns)")
axis_width.set_ylabel("width (µm)")
axis_width.set_xlim(0.0, 15.2)
axis_width.set_ylim(0.0, 8.5)
axis_width.legend(title="$I_b$", ncols=2)

axis_resistance = axes[1, 1]
for index, bias in enumerate(bias_values):
    resistance = np.where(resistance_kohm[index] > 1e-3, resistance_kohm[index], np.nan)
    axis_resistance.plot(
        t_main,
        resistance,
        linewidth=1.4,
        color=bias_colors[bias],
        label=f"{bias:.0f} µA",
    )
axis_resistance.set_yscale("log")
axis_resistance.set_ylim(0.05, 30.0)
axis_resistance.set_xlim(0.0, 15.2)
axis_resistance.set_title("Hotspot resistance")
axis_resistance.set_xlabel("time (ns)")
axis_resistance.set_ylabel("excess resistance (kΩ)")

plt.show()

# %% [markdown]
# The two heat maps show the same initial pulse and the same wire, with the bias
# current as the only control parameter. At 5 µA the temperature peak decays and the
# dashed $T_c$ contour shrinks until the normal island disappears. At 8 µA Joule
# heating sustains the normal domain and its two fronts move outward. The resistance
# panel shows the detector signal: the sub-threshold pulses reach about 2 kΩ and then
# fall back to zero, while the latching cases climb towards 10–20 kΩ. The resistance
# values agree with the sheet-resistance estimate $R_{\text{hs}} \approx R_\square
# \times (\text{normal width}/w)$. The median relative difference ranges from 0.15 %
# to 0.17 % for the growing domains at 6, 7 and 8 µA.
#
# The dashed cyan contour in the latching heat map is the $T = T_c$ isotherm. The heat pulse
# seed is broader than the sub-100 nm nucleus that a photon can create; resolving
# such a nucleus in a continuum heat equation would require a much finer mesh and a
# non-thermal model of the initial absorption. The moving-front speed below still
# agrees with the sharp-interface model, and $I_{ss}$ sets the scale for the latching
# threshold.

# %% [markdown]
# ## Spatial profiles, energy budget, and moving-front speed
#
# The next figure examines the 8 µA case and the reduced theory. Temperature profiles
# show a hot normal core bounded by fronts near $T_c$. The energy budget at 6 µA
# compares integrated Joule heating, substrate cooling and the rate of change of
# stored thermal energy. The low-bias cooling time comes from the thermal-energy
# decay after subtracting the small background from finite $\sigma_s$. The last
# panel compares the measured front speed with the steady-state expression of
# Kerman et al. (2009),
#
# $$
# v_{\text{ns}} = v_0 \frac{\alpha - 2}{\sqrt{\alpha - 1}},
# \qquad
# \alpha = 2 \left(\frac{I_b}{I_{ss}}\right)^2,
# $$
#
# where $v_0 = \sqrt{A k h}/c$ and
# $I_{ss}^2 = 2 h (T_c - T_b)/\rho_n$ use per-length heat transfer $h$, heat
# capacity $c$ and normal resistance $\rho_n$.
# %% tags=["hide-input"]
fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), layout="constrained")

# (a) Temperature profiles at selected times for the 8 uA run.
axis_profiles = axes[0, 0]
time_latch = results["t_latch_ns"]
temperature_latch = results["T_latch"]
target_times = [0.1, 3.1, 6.1, 9.1, 12.1, 15.0]
profile_indices = [int(np.argmin(np.abs(time_latch - value))) for value in target_times]
profile_cmap = plt.get_cmap("viridis")
profile_norm = plt.Normalize(min(target_times), max(target_times))
window = 4.5
profile_mask = np.abs(x_relative) <= window
for index in profile_indices:
    axis_profiles.plot(
        x_relative[profile_mask],
        temperature_latch[index, profile_mask],
        linewidth=1.5,
        color=profile_cmap(profile_norm(time_latch[index])),
    )
axis_profiles.axhline(CRITICAL_TEMPERATURE, color="0.35", linestyle="--", linewidth=0.9)
axis_profiles.text(-window + 0.15, CRITICAL_TEMPERATURE + 1.5, "$T_c$", color="0.25")
axis_profiles.set_title("Temperature profiles at 8 µA")
axis_profiles.set_xlabel("x - L/2 (µm)")
axis_profiles.set_ylabel("temperature (K)")
axis_profiles.set_xlim(-window, window)
axis_profiles.set_ylim(0.0, 68.0)
profile_mappable = plt.cm.ScalarMappable(cmap=profile_cmap, norm=profile_norm)
profile_mappable.set_array([])
colorbar = fig.colorbar(profile_mappable, ax=axis_profiles)
colorbar.set_label("time (ns)")

# (b) Power balance at 6 uA.
axis_balance = axes[0, 1]
time_energy = results["t_energy_ns"]
d_energy_dt = np.gradient(results["Eth"], time_energy * 1e-9)
axis_balance.plot(time_energy, results["Pj"] * 1e9, label="Joule heating")
axis_balance.plot(time_energy, results["Psub"] * 1e9, label="substrate loss")
axis_balance.plot(time_energy, d_energy_dt * 1e9, label="dE/dt")
axis_balance.plot(
    time_energy,
    (results["Pj"] - results["Psub"] + results["Pend"]) * 1e9,
    linestyle="none",
    marker="o",
    markersize=3,
    label="net power",
)
axis_balance.set_title("Energy budget at 6 µA")
axis_balance.set_xlabel("time (ns)")
axis_balance.set_ylabel("power (nW)")
axis_balance.set_xlim(0.0, 12.2)
axis_balance.legend(loc="lower right")

# (c) Relaxation decay at 1 uA.
axis_relax = axes[1, 0]
time_relax = results["t_relax_ns"]
energy_decay = results["E_relax"] - results["E_bg"]
axis_relax.semilogy(time_relax, energy_decay * 1e18, linewidth=1.4)
mask = (time_relax > 10.0) & (time_relax < 30.0)
slope = np.polyfit(time_relax[mask], np.log(energy_decay[mask]), 1)[0]
fit_line = np.exp(
    np.polyval(np.polyfit(time_relax[mask], np.log(energy_decay[mask]), 1), time_relax)
)
axis_relax.semilogy(
    time_relax, fit_line * 1e18, linestyle="--", linewidth=1.0, color="0.35"
)
axis_relax.set_title("Cooling at 1 µA")
axis_relax.set_xlabel("time (ns)")
axis_relax.set_ylabel("thermal energy above background (aJ)")
axis_relax.text(
    0.03,
    0.08,
    f"fitted $\\tau = {-1.0 / slope:.2f}$ ns\n$c_v/h_v = {COOLING_TIME * 1e9:.2f}$ ns",
    transform=axis_relax.transAxes,
    fontsize=9,
)

# (d) Measured front velocity against Kerman et al. (2009).
axis_velocity = axes[1, 1]
bias_grid = np.linspace(LATCHING_CURRENT * 1e6, 8.5, 200)
alpha = 2.0 * (bias_grid * 1e-6 / LATCHING_CURRENT) ** 2
velocity_model = CHARACTERISTIC_SPEED * (alpha - 2.0) / np.sqrt(alpha - 1.0)
axis_velocity.plot(
    bias_grid, velocity_model, color="0.35", linewidth=1.3, label="Kerman model"
)
axis_velocity.axvline(
    LATCHING_CURRENT * 1e6, color="0.65", linestyle=":", linewidth=1.0
)
measured_bias = []
measured_velocity = []
for index, bias in enumerate(bias_values):
    if bias < 6.0:
        continue
    width_trace = results["width_all_nm"][index]
    mask = (t_main >= 11.0) & (t_main <= 14.6) & np.isfinite(width_trace)
    if mask.sum() < 2:
        continue
    slope_width = np.polyfit(t_main[mask], width_trace[mask], 1)[0]
    measured_bias.append(bias)
    measured_velocity.append(slope_width * 0.5)
axis_velocity.plot(
    measured_bias,
    measured_velocity,
    linestyle="none",
    marker="o",
    markersize=6,
    color=colors[0],
    label="Elmer FEM",
)
axis_velocity.set_title("Normal-front speed")
axis_velocity.set_xlabel("bias current (µA)")
axis_velocity.set_ylabel("front speed (m/s)")
axis_velocity.set_xlim(3.8, 8.6)
axis_velocity.set_ylim(0.0, 290.0)
axis_velocity.legend(loc="upper left")
for bias, velocity in zip(measured_bias, measured_velocity, strict=True):
    axis_velocity.annotate(
        f"{velocity:.0f}",
        (bias, velocity),
        xytext=(-2, 6),
        textcoords="offset points",
        fontsize=8,
        ha="center",
    )

plt.show()

# %% [markdown]
# ## Numerical checks
#
# The mesh ladder refines the whole graded mesh without changing its grading, and
# the time-step ladder uses 0.1 and 0.05 ns. The 0.7% time-step difference implies
# a first-order Richardson error of about 1.4% at 0.1 ns. The energy residual is the
# largest interior mismatch between $dE/dt$ and the integrated Joule, substrate and
# boundary terms, divided by peak Joule power. The cooling fit uses 10–30 ns, and
# front speeds use 11–14.6 ns of each growing run after the initial profile settles.
# The Dane threshold calculation below uses a separate 2400-element graded mesh
# and a 0.02 ns time step.
# %% tags=["hide-input"]
print(f"{'mesh nodes':>10} {'width (nm)':>12} {'V_excess (mV)':>15}")
for index, nodes in enumerate(results["mesh_nodes"]):
    v_excess_mv = (results["mesh_Vright"][index] - 8e-6 * RESIDUAL_RESISTANCE) * 1e3
    print(f"{nodes:10.0f} {results['mesh_width_nm'][index]:12.1f} {v_excess_mv:15.2f}")

print(f"{'dt (ns)':>8} {'width (nm)':>12} {'V_excess (mV)':>15}")
for index, dt_value in enumerate(results["dt_ns"]):
    v_excess_mv = (results["dt_Vright"][index] - 8e-6 * RESIDUAL_RESISTANCE) * 1e3
    print(f"{dt_value:8.2f} {results['dt_width_nm'][index]:12.1f} {v_excess_mv:15.2f}")

print(
    "Mesh change "
    f"{int(results['mesh_nodes'][0])} -> {int(results['mesh_nodes'][-1])} nodes: "
    f"{100 * abs(results['mesh_width_nm'][-1] / results['mesh_width_nm'][0] - 1):.2f} % in width"
)
print(
    "Time-step change 0.1 -> 0.05 ns: "
    f"{100 * abs(results['dt_width_nm'][-1] / results['dt_width_nm'][0] - 1):.2f} % in width"
)
print(
    f"Cooling-time fit: {float(np.asarray(results['tau_fit_ns'])):.2f} ns "
    f"(c_v/h_v = {COOLING_TIME * 1e9:.2f} ns)"
)
print(
    f"Energy-budget residual: {float(np.asarray(results['energy_residual_rel'])) * 100:.2f} % of peak Joule power"
)

for index, bias in enumerate(bias_values):
    if bias < 6.0:
        continue
    width_trace = results["width_all_nm"][index] * 1e-9
    resistance_trace = results["Vex_all"][index] / (bias * 1e-6)
    mask = np.isfinite(width_trace) & (t_main > 1.0)
    resistance_from_width = SHEET_RESISTANCE * width_trace[mask] / WIRE_WIDTH
    relative_difference = (
        np.abs(resistance_trace[mask] - resistance_from_width) / resistance_from_width
    )
    print(
        f"I_b = {bias:.0f} uA: median R_hs difference from sheet-square estimate = "
        f"{100 * np.median(relative_difference):.1f} % "
        f"(max {100 * np.max(relative_difference):.1f} %)"
    )

measured_velocity = []
for index, bias in enumerate(bias_values):
    if bias < 6.0:
        continue
    width_trace = results["width_all_nm"][index]
    mask = (t_main >= 11.0) & (t_main <= 14.6) & np.isfinite(width_trace)
    if mask.sum() < 2:
        print(f"I_b = {bias:.0f} uA: too few finite widths for a front-speed fit")
        continue
    measured_velocity.append(np.polyfit(t_main[mask], width_trace[mask], 1)[0] * 0.5)
    alpha_value = 2.0 * (bias / (LATCHING_CURRENT * 1e6)) ** 2
    model_velocity = (
        CHARACTERISTIC_SPEED * (alpha_value - 2.0) / np.sqrt(alpha_value - 1.0)
    )
    print(
        f"I_b = {bias:.0f} uA: FEM front speed {measured_velocity[-1]:.0f} m/s, "
        f"Kerman {model_velocity:.0f} m/s"
    )

# %% [markdown]
# ## Nucleation threshold and seed width
#
# The sharp-interface steady current $I_{ss} = 4.0$ µA is where a long normal domain
# neither grows nor shrinks. A finite seed must survive diffusion before that front
# exists, so a tiny hotspot needs a larger current to latch. The scan starts seeds of
# three widths at 4–7 µA and measures normal-domain width at 15 ns relative to the
# width after the first 0.05 ns step. Values above one grow; values below one shrink.
# Open circles mark pulses that healed before 15 ns.
# %% tags=["hide-input"]
growth = results["scan_w1_nm"] / results["scan_w0_nm"]
scan_bias = results["scan_I_uA"]
scan_seeds = results["scan_seed_um"]
seed_colors = [colors[0], colors[2], colors[4]]

fig, axis = plt.subplots(figsize=(6.8, 4.4), layout="constrained")
for row, seed in enumerate(scan_seeds):
    ratio = growth[row]
    healed = ~np.isfinite(ratio)
    growing = np.isfinite(ratio)
    axis.plot(
        scan_bias[growing],
        ratio[growing],
        marker="o",
        markersize=6,
        linewidth=1.4,
        color=seed_colors[row],
        label=f"seed width {seed:.1f} µm",
    )
    if healed.any():
        axis.plot(
            scan_bias[healed],
            np.zeros(int(healed.sum())),
            linestyle="none",
            marker="o",
            markersize=6,
            markerfacecolor="white",
            markeredgecolor=seed_colors[row],
            markeredgewidth=1.3,
        )
axis.axhline(1.0, color="0.35", linestyle="--", linewidth=0.9)
axis.axvline(LATCHING_CURRENT * 1e6, color="0.55", linestyle=":", linewidth=1.0)
axis.text(
    LATCHING_CURRENT * 1e6 + 0.08,
    0.25,
    "$I_{ss}$",
    color="0.35",
    fontsize=9,
)
axis.set_title("Hotspot growth versus bias and seed width")
axis.set_xlabel("bias current (µA)")
axis.set_ylabel("width(15 ns) / width(0.05 ns)")
axis.set_xlim(3.6, 7.4)
axis.set_ylim(-0.2, 8.0)
axis.legend(loc="upper left")

plt.show()

print(
    f"{'seed (um)':>9} {'I_b (uA)':>9} {'w0 (nm)':>9} {'w15 (nm)':>9} {'ratio':>7} {'outcome':>9}"
)
for row, seed in enumerate(scan_seeds):
    for column, bias in enumerate(scan_bias):
        ratio = growth[row, column]
        width_final = results["scan_w1_nm"][row, column]
        outcome = (
            "heals"
            if not np.isfinite(ratio)
            else ("grows" if ratio > 1.0 else "shrinks")
        )
        final_text = "--" if not np.isfinite(width_final) else f"{width_final:.0f}"
        ratio_text = "--" if not np.isfinite(ratio) else f"{ratio:.2f}"
        print(
            f"{seed:9.1f} {bias:9.0f} {results['scan_w0_nm'][row, column]:9.0f} "
            f"{final_text:>9} {ratio_text:>7} {outcome:>9}"
        )

# %% [markdown]
# ## Comparison with measured hotspot currents
#
# [Dane et al., Nat. Commun. 13, 5429 (2022)](https://doi.org/10.1038/s41467-022-32719-w)
# measured dc self-heating hotspot currents $I_{\text{hs}}(T_b)$ for NbN nanowires
# on several substrates. Sample `SPF054_DC` is a 6 µm × 200 nm × 5 nm NbN wire with
# $R_\square = 1108\,\Omega$ at 12 K, $T_c = 7.7$ K and fitted phonon-cooling
# coefficient $\beta = 109$ W m⁻² K⁻⁴. Table S6 also gives an independent
# boundary-model estimate, $\beta_{\text{AMM}} = 163$ W m⁻² K⁻⁴. Dane et al. fitted
# $\beta_{\text{fit}}$ to these five measured points with the same linearized
# threshold formula, so the solid $\beta_{\text{fit}}$ curve is a calibration check
# rather than independent validation; the $\beta_{\text{AMM}}$ curve is the
# independent estimate.
#
# Dane et al. use phonon blackbody cooling $\beta (T^4 - T_b^4)$; this solver uses
# linear cooling $h_v (T-T_b)$. At each bath temperature we set
# $g_{\text{sub}} = \frac{1}{2}\beta (T_c + T_b)(T_c^2 + T_b^2)$ so that the
# linear threshold $I_{ss}^2 = 2 g_{\text{sub}} w^2 (T_c - T_b) / R_\square$
# equals $\beta w^2 (T_c^4 - T_b^4) / R_\square$. Measured markers are digitized
# from Supplementary Fig. S3 with estimated uncertainty 0.05 µA. Filled markers are
# Elmer transient thresholds for $\beta_{\text{fit}}$ with the assumed scalar
# properties ($k = 0.5$ W/(m K), $c_v = 5.0 \times 10^3$ J/(m³ K), density
# 6000 kg/m³, $\sigma_s/\sigma_n = 1000$), a 0.2 K transition width and a fully
# normal initial wire. Each threshold is found by bisection on a 2400-element graded mesh
# with a 0.02 ns time step and a 10 ns horizon. A run counts as latched when the
# normal-domain width does not shrink between the final two saved outputs 2 ns
# apart. The 0.98 width ratio counts a domain as latched even if its fronts still
# recede slowly, which introduces a bias of order 1–2 % near the boundary.
# The bisection bracket is checked on both sides and resolves to better than 0.005 µA.
# The archive contains the final thresholds and bisection brackets. The brackets
# measure the search resolution only. They do not bound mesh or time-step error.
# %% tags=["hide-input"]
dane_Tb = results["dane_Tb_K"]
dane_measured = results["dane_measured_ihs_uA"]
dane_measured_err = results["dane_measured_ihs_err_uA"]
dane_sim_fit = results["dane_sim_fit_ihs_uA"]
dane_sim_bracket = results["dane_sim_fit_bracket_uA"]
dane_analytic_fit = dane_analytic_curve_ua(dane_Tb, DANE_BETA_FIT)
dane_analytic_amm = dane_analytic_curve_ua(dane_Tb, DANE_BETA_AMM)

tb_grid = np.linspace(3.0, 7.0, 200)
fit_curve = dane_analytic_curve_ua(tb_grid, DANE_BETA_FIT)
amm_curve = dane_analytic_curve_ua(tb_grid, DANE_BETA_AMM)

fig, axis = plt.subplots(figsize=(6.8, 4.4), layout="constrained")
axis.errorbar(
    dane_Tb,
    dane_measured,
    yerr=dane_measured_err,
    linestyle="none",
    marker="x",
    markersize=7,
    color="0.15",
    label="Dane et al. measurement",
)
axis.plot(
    tb_grid,
    fit_curve,
    color=colors[0],
    linewidth=1.5,
    label=r"analytic, $\beta_{\mathrm{fit}}=109$",
)
axis.plot(
    tb_grid,
    amm_curve,
    color=colors[2],
    linewidth=1.5,
    linestyle="--",
    label=r"analytic, $\beta_{\mathrm{AMM}}=163$",
)
axis.errorbar(
    dane_Tb,
    dane_sim_fit,
    yerr=0.5 * dane_sim_bracket,
    linestyle="none",
    marker="o",
    markersize=6,
    capsize=3,
    color=colors[0],
    label=r"Elmer, $\beta_{\text{fit}}$",
)
axis.set_title("Hotspot current of NbN sample SPF054_DC")
axis.set_xlabel("bath temperature (K)")
axis.set_ylabel(r"$I_{\mathrm{hs}}$ (µA)")
axis.set_xlim(2.8, 7.2)
axis.set_ylim(1.8, 5.0)
axis.legend(loc="upper right", fontsize=8)
plt.show()

print(
    f"{'Tb (K)':>7} {'measured':>9} {'analytic fit':>13} {'Elmer fit':>10} "
    f"{'analytic AMM':>13} {'Elmer-meas':>11}"
)
for index in range(len(dane_Tb)):
    error_percent = 100.0 * (dane_sim_fit[index] / dane_measured[index] - 1.0)
    print(
        f"{dane_Tb[index]:7.1f} {dane_measured[index]:9.2f} "
        f"{dane_analytic_fit[index]:13.2f} {dane_sim_fit[index]:10.2f} "
        f"{dane_analytic_amm[index]:13.2f} {error_percent:+10.1f}%"
    )
print(
    "Elmer beta_fit relative error to measurement: "
    + ", ".join(
        f"{100.0 * (sim / measured - 1.0):+.1f}%"
        for sim, measured in zip(dane_sim_fit, dane_measured, strict=True)
    )
)

# %% [markdown]
# The fitted $\beta_{\text{fit}}$ curve reproduces the measurements by construction,
# because $\beta_{\text{fit}}$ was fitted to them. It is a calibration check, not
# independent validation. The independent boundary-model curve with
# $\beta_{\text{AMM}}$ lies above the measured points. The Elmer transient thresholds
# use harmonic conductivity (linear resistivity), which puts the 50 % Joule point at
# $T_c$ and makes the solver reproduce the sharp-interface $\beta_{\text{fit}}$
# curve. The Elmer thresholds lie within 0.9 % of the analytic curve and within
# 2.9 % of the measured values over 3–7 K. This comparison tests the hotspot energy
# balance and the transition law of the solver rather than the QPDK NbTiN device,
# whose geometry and sheet resistance differ from sample `SPF054_DC`.

# %% [markdown]
# ## Native quartic radiation
#
# The solver can also apply quartic phonon radiation directly with
# `Substrate Radiation Coefficient` set to $\beta_v = \beta/t$. For a sharp
# transition with areal cooling $\beta(T^4 - T_b^4)$, the stationary front obeys
# the equal-area condition
#
# $$
# \frac{I^2 R_\square}{w}(T_M-T_c)
# = \beta w \int_{T_b}^{T_M} (T^4-T_b^4)\,dT .
# $$
#
# Minimizing over the core temperature $T_M> T_c$ gives
# $4T_M^5-5T_cT_M^4+5T_b^4T_c-4T_b^5=0$ and
# $I_q^2=\beta w^2 [\int_{T_b}^{T_M}(T^4-T_b^4)\,dT]/[R_\square(T_M-T_c)]$.
# For `SPF054_DC` with $\beta=109$ W m$^{-2}$ K$^{-4}$, this gives 5.71, 5.50,
# 5.10, 4.38 and 3.03 µA at 3–7 K. These values are higher than the DSM fit in
# Eq. (2) of Dane et al., which balances the core Joule power without the
# normal-domain conduction term. The comparison above therefore uses the
# linearized conductance that matches Eq. (2).

# %% [markdown]
# ## Limits and connection to the readout circuit
#
# The analytic sharp-interface current is $I_{ss} = 4.0$ µA. The growth threshold
# of a finite seed lies above it and depends on the seed width, as the scan above
# shows. We did not run a separate sensitivity study of $w_T$ or $\sigma_s$, so
# absolute threshold currents should be read as model dependent. What the model
# reproduces is the mechanism: a local heat pulse can heal or expand depending on
# the bias, and the growing normal domain follows the Kerman moving-front speed to
# within about 1.5 %.
#
# A real SNSPD is read out through a bias tee and a load resistance $R_L$ (often
# 50 Ω). When the hotspot resistance becomes comparable to $R_L$, the load diverts
# current and lets the wire cool. Speeding up that current diversion, by making the
# kinetic inductance smaller or the load resistance larger, stabilizes the
# electrothermal feedback and produces latching (Kerman et al. 2009). The QPDK
# nanowire model uses an example kinetic sheet inductance of 40 pH/□; for the 874
# squares here that would be about 35 nH and a reset time $L_k/R_L \approx 0.7$ ns,
# much shorter than the 7.5 ns cooling time. A readout circuit coupled to the
# electrothermal field is the natural next extension of this model; the solver
# currently holds the bias current fixed and does not include kinetic inductance.

# %% [markdown]
# ## References
#
# - A. J. Kerman, J. K. W. Yang, R. J. Molnar, E. A. Dauler, and K. K. Berggren,
#   "Electrothermal feedback in superconducting nanowire single-photon detectors,"
#   *Physical Review B* **79**, 100509 (2009),
#   [doi:10.1103/PhysRevB.79.100509](https://doi.org/10.1103/PhysRevB.79.100509),
#   [arXiv:0812.0290](https://arxiv.org/abs/0812.0290).
# - K. L. Nicolich et al., "Universal model for the turn-on dynamics of
#   superconducting nanowire single-photon detectors," *Physical Review Applied*
#   **12**, 034020 (2019),
#   [doi:10.1103/PhysRevApplied.12.034020](https://doi.org/10.1103/PhysRevApplied.12.034020),
#   [arXiv:1811.01067](https://arxiv.org/abs/1811.01067).
# - A. J. Annunziata et al., "Reset dynamics and latching in niobium superconducting
#   nanowire single-photon detectors," *Journal of Applied Physics* **108**, 084507
#   (2010), [doi:10.1063/1.3498809](https://doi.org/10.1063/1.3498809),
#   [arXiv:1008.0895](https://arxiv.org/abs/1008.0895).
# - X. Yang et al., "Comparison of superconducting nanowire single-photon detectors
#   made of NbTiN and NbN thin films," *IEEE Transactions on Applied
#   Superconductivity* **28**, 1–6 (2018),
#   [doi:10.1109/TASC.2017.2776288](https://doi.org/10.1109/TASC.2017.2776288).
# - A. Dane et al., "Self-heating hotspots in superconducting nanowires cooled by
#   phonon black-body radiation," *Nature Communications* **13**, 5429 (2022),
#   [doi:10.1038/s41467-022-32719-w](https://doi.org/10.1038/s41467-022-32719-w),
#   [arXiv:2104.04652](https://arxiv.org/abs/2104.04652).
