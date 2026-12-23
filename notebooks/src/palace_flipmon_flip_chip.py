# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
# ---

# %% [raw] tags=["remove-cell"]
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "qpdk[models] @ git+https://github.com/gdsfactory/quantum-rf-pdk.git",
#   "gsim @ git+https://github.com/nikosavola/gsim.git@946c3973b6311f0a4a3cf3bd601336ad7a186dfb",
# ]
# ///

# %% [markdown]
# # Palace Flip-Chip Simulation of a Flipmon Qubit
#
# This notebook demonstrates a two-chip (flip-chip) FEM simulation of a
# **flipmon**: a circular transmon whose shunt capacitor is a vacuum-gap
# parallel-plate capacitor formed by flipping a second chip on top of the
# qubit chip {cite:p}`liVacuumgapTransmonQubits2021`. It extends the
# {doc}`palace_eigenmode_qubit_resonator` notebook from a single chip to a
# two-chip stack: two metal levels, two sapphire substrates, and conducting
# indium bumps bridging the inter-chip gap, all driven through
# [gsim](https://doplaydo.github.io/gsim-legacy/) and solved with
# [Palace](https://awslabs.github.io/palace/).
#
# The flipmon topology, as drawn by {func}`~qpdk.cells.flipmon_with_bbox`:
#
# - The **bottom chip** (metal level M1) carries the inner circular pad, the
#   outer ring, and the Josephson junction between them.
# - The **top chip** (metal level M2, flipped so its metal faces down) carries
#   the top circle, galvanically connected to the inner pad through a central
#   indium bump.
# - The qubit island is the inner pad + top circle node. The shunt
#   capacitance is the vacuum gap between the top circle and the outer ring,
#   which is the junction's counter-electrode.
#
# The workflow runs from layout to a qubit mode and its field:
#
# ````{only} html
# ```{mermaid}
# flowchart TB
#     A["Flip-chip layout<br>(qpdk cells)"]
#     B["FEM regions<br>(two metal levels + bumps)"]
#     C["Two-chip layer stack"]
#     D["Analytical estimate<br>(vacuum-gap capacitor)"]
#     E["Mesh and eigenmode solve"]
#     F["Compare with the paper<br>(frequency, capacitance, participation)"]
#     A --> B --> C --> E --> F
#     D --> F
# ```
# ````
#
# Li et al. used a 5 µm gap, sapphire chips, tantalum electrodes, and indium
# bumps 20 to 50 µm across. Their simulated vacuum-gap electric-energy
# participation was 53.2% {cite:p}`liVacuumgapTransmonQubits2021`. We use the
# reported gap and materials and a 30 µm bump. The paper does not specify the
# capacitor-pad radii or junction inductance, so those remain model choices.
#
# ::::{admonition} Required extras
# :class: tip
#
# From a checkout, use Python 3.12 and install the `palace` dependency group:
#
# ```bash
# uv sync --python 3.12 --extra models --group palace
# ```
#
# The simulation cells additionally need the [Palace](https://awslabs.github.io/palace/)
# solver itself, which is external to qpdk; the cells that invoke it are fenced,
# and the Palace results are embedded below so the analysis runs anywhere.
#
# The standalone script and Colab setup also install the pinned gsim revision.
# See the {ref}`extras reference <notebook-extras>` for what each extra installs.
# ::::
#
# The results shown below were produced with Palace on an HPC cluster; the
# solver data is embedded in hidden cells so the rendered docs show the
# analysis, not the raw tables.

# %% tags=["hide-input", "hide-output"]
import os
import sys
from pathlib import Path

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
        "gsim @ git+https://github.com/nikosavola/gsim.git@946c3973b6311f0a4a3cf3bd601336ad7a186dfb",
    ])

# %% tags=["hide-input", "hide-output"]
import gdsfactory as gf
import jax.numpy as jnp
import matplotlib.pyplot as plt
import matplotlib_inline
import numpy as np
from gdsfactory._gdsf import kernel
from matplotlib import font_manager
from matplotlib.colors import LogNorm
from scipy.ndimage import gaussian_filter

import qpdk.colormaps  # ruff: ignore[unused-import] - registers the style colormap
from qpdk import PDK, logger
from qpdk.cells import flipmon_with_bbox
from qpdk.config import PATH
from qpdk.models.constants import e, h, ε_0
from qpdk.simulation import FLIP_CHIP_FEM_LAYERS, to_flip_chip_regions
from qpdk.tech import LAYER

PDK.activate()

for style in (PATH.repo / "docs" / "qpdk.mplstyle", "qpdk"):
    try:
        plt.style.use(style)
    except OSError:
        continue
    break

for font_path in (PATH.repo / "build" / "docs-fonts").glob("*"):
    if font_path.suffix.lower() in {".otf", ".ttf"}:
        font_manager.fontManager.addfont(str(font_path))

installed_fonts = {font.name for font in font_manager.fontManager.ttflist}
plt.rcParams["font.sans-serif"] = [
    name
    for name in ("Inter", "Outfit", "DejaVu Sans", "Helvetica", "Arial")
    if name in installed_fonts
] + ["sans-serif"]
matplotlib_inline.backend_inline.set_matplotlib_formats("png")

# %% [markdown]
# ## Simulation layout
#
# The device under test is the {func}`~qpdk.cells.flipmon_with_bbox` cell: the
# flipmon inside its etched bounding circles. The cell draws both metal levels
# subtractively: each level's etched bounding circle removes everything inside
# it except the drawn pads, so the surrounding ground plane and the isolated
# pads come out of the same mask.
#
# Two additions make the standalone layout a well-posed simulation, and the
# wrapper below adds both:
#
# - **Corner ground bumps.** Four indium bumps tie the two ground planes
#   together, as on the paper's assembled chip.
# - **Junction lead tabs.** The lumped junction port must span the 20 µm gap
#   between the inner circle and the outer ring as a rectangle. Both facing
#   edges are circular arcs, so a rectangle clipped by them is no longer
#   rectangular, and Palace rejects non-rectangular lumped port surfaces. Two
#   small M1 lead tabs straighten the facing edges, narrowing the local lead
#   gap to 12 µm the way real junction leads approach each other. The port
#   rectangle must then exactly abut the tab edges: a port rectangle that
#   overhangs the thin tabs makes the meshing pipeline's boolean cuts delete
#   them, which leaves the port electrically orphaned (verified below).
#
# A ``SIM_AREA`` rectangle around the device bounds the simulation domain on
# both chips.

# %%
BUMP_DIAMETER = 30.0  # µm, within the paper's reported 20 to 50 µm range
BUMP_RADIUS = BUMP_DIAMETER / 2


def _bump(x: float, y: float) -> list[tuple[float, float]]:
    """Return a circular bump polygon of the standard radius at (x, y)."""
    angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    return [
        (x + BUMP_RADIUS * np.cos(angle), y + BUMP_RADIUS * np.sin(angle))
        for angle in angles
    ]


@gf.cell
def sim_component() -> gf.Component:
    """Flipmon with corner ground bumps, lead tabs and a simulation area."""
    c = gf.Component()
    ref = c << flipmon_with_bbox(bump_diameter=BUMP_DIAMETER)
    c.add_ports(ref.ports)
    # Tie the two chips' ground planes into a single ground node.
    for x, y in ((-150, -150), (150, -150), (-150, 150), (150, 150)):
        c.add_polygon(_bump(x, y), layer=LAYER.IND)
    # Junction lead tabs: straight metal edges across the junction gap so the
    # lumped port spans a rectangular lead gap instead of curved circle arcs.
    half_width = ref.ports["junction"].width / 2
    c.add_rectangle(LAYER.M1_DRAW, 52.0, -half_width, 60.0, half_width)
    c.add_rectangle(LAYER.M1_DRAW, 72.0, -half_width, 80.0, half_width)
    bbox = c.bbox()
    c.add_rectangle(
        LAYER.SIM_AREA,
        bbox.left - 100,
        bbox.bottom - 100,
        bbox.right + 100,
        bbox.top + 100,
    )
    return c


layout_c = sim_component()
logger.info(f"simulation area: {layout_c.bbox()}")
for port in layout_c.ports:
    logger.info(
        f"port {port.name}: ({port.center[0]:.1f}, {port.center[1]:.1f}) µm,"
        f" orientation {port.orientation:.0f}°"
    )

# %% [markdown]
# ## From etch layers to flip-chip regions
#
# {func}`~qpdk.simulation.to_flip_chip_regions` applies the subtractive
# convention on both metal levels (conductor is ``SIM_AREA - ETCH + DRAW``,
# matching the flip-chip layer stack) and copies the indium bump layer to its
# own region. The result carries six regions: two sapphire substrates, the two
# zero-thickness metal sheets, the vacuum gap, and the bumps.


# %%
def _layer_region(component: gf.Component, layer: tuple[int, int]) -> kernel.Region:
    """Return a flattened layer's geometry as a merged kernel region."""
    dbu = float(component.kcl.dbu)
    region = kernel.Region()
    polygons = component.get_polygons(by="tuple", layers=[layer]).get(layer, [])
    for polygon in polygons:
        points = [(round(float(x) / dbu), round(float(y) / dbu)) for x, y in polygon]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        region.insert(kernel.Polygon(points))
    return region.merged()


def _box_region(
    x0: float, y0: float, x1: float, y1: float, dbu: float
) -> kernel.Region:
    """Return a box region from micrometre bounds."""
    px0, py0, px1, py1 = (round(value / dbu) for value in (x0, y0, x1, y1))
    return kernel.Region([
        kernel.Polygon([(px0, py0), (px1, py0), (px1, py1), (px0, py1)])
    ])


regions = to_flip_chip_regions(layout_c)
for name, (lnum, ldt) in FLIP_CHIP_FEM_LAYERS.items():
    region = _layer_region(regions, (lnum, ldt))
    logger.info(
        f"{name:>14} ({lnum},{ldt}): {len(region)} polygons,"
        f" {region.area() / 1e6:.0f} µm²"
    )

# %% [markdown]
# The region counts are the circuit topology made visible. M1 splits into the
# ground plane, the isolated outer ring and the isolated inner circle; M2 into
# the top ground plane and the isolated top circle. Each of the five bumps
# overlaps conductor on both chips, so they connect what they must connect:
# the one at the center joins the inner circle to the top circle (the qubit
# island); the four at the corners join the ground planes.

# %%
m1 = _layer_region(regions, FLIP_CHIP_FEM_LAYERS["M1"])
m2 = _layer_region(regions, FLIP_CHIP_FEM_LAYERS["M2"])
bumps = _layer_region(regions, FLIP_CHIP_FEM_LAYERS["BUMP"])
assert (bumps - m1).is_empty(), "a bump does not land on the bottom-chip metal"
assert (bumps - m2).is_empty(), "a bump does not land on the top-chip metal"

# %% [markdown]
# The same subtractive-to-positive conversion as the single-chip case, applied
# once per metal level; see {ref}`subtractive-to-positive` for the rule and
# {doc}`palace_eigenmode_qubit_resonator` for the walkthrough.

# %% [markdown]
# ## Analytical qubit estimate
#
# The vacuum-gap capacitor gives a first estimate of the qubit frequency
# before any mesh is built. Treat the top circle and the outer ring as
# parallel plates across the inter-chip gap $g$; the overlapping area is the
# annulus between the ring's inner edge (radius 80 µm) and the top circle's
# edge (radius 110 µm):
#
# ```{math}
# C_\text{vac} = \frac{\varepsilon_0 \pi (r_\text{top}^2 - r_\text{ring,in}^2)}{g}
# ```
#
# The qubit island also sees fringing fields at the plate edges, the substrate
# beneath both chips, and the small M1-level capacitance across the junction
# gap, so $C_\Sigma > C_\text{vac}$ and the parallel-plate value
# bounds the qubit frequency from above. Deep in the transmon regime the
# linearized mode sits at
# $f_q \approx 1 / (2\pi\sqrt{L_\text{J} C_\Sigma})$
# {cite:p}`kochChargeinsensitiveQubitDesign2007a,krantzQuantumEngineersGuide2019`.

# %%
BUMP_THICKNESS = 5.0  # µm, paper's nominal inter-chip gap
TOP_CIRCLE_RADIUS = 110.0  # µm
RING_INNER_RADIUS = 80.0  # µm
L_J = 8e-9  # H, linearized junction inductance

c_vac = (
    ε_0
    * jnp.pi
    * (TOP_CIRCLE_RADIUS**2 - RING_INNER_RADIUS**2)
    * 1e-12
    / (BUMP_THICKNESS * 1e-6)
)
f_q_upper = 1 / (2 * jnp.pi * jnp.sqrt(L_J * c_vac))
logger.info(f"parallel-plate vacuum capacitance: {c_vac * 1e15:.2f} fF")
logger.info(f"qubit frequency upper bound: {f_q_upper / 1e9:.2f} GHz")

# %% [markdown]
# ## Simulation setup with gsim
#
# gsim turns the converted layout into a 3-D model: `flip_chip_stack` assigns
# each region a material and a z-extent, and the simulation classes configure
# the ports. The `palace` dependency group installs the pinned gsim version;
# only the Palace solver itself stays external. The same geometry and stack
# feed the saved eigenmode solve below.
#
# The 5 µm vacuum gap and sapphire substrates follow the paper. We retain
# 500 µm substrate thickness as a model assumption; the paper does not give
# the wafer thickness. Gsim's sapphire microwave permittivity is anisotropic
# (9.3 in-plane, 11.5 out-of-plane). The paper's 120 nm tantalum films are
# represented as zero-thickness PEC sheets, while the indium bumps bridge the
# two metal levels as conductive vias.
#
# The junction port points radially across the lead gap; `resistance=0.0`
# keeps the linearized junction purely reactive.

# %%
from gsim.common.stack.materials import MATERIALS_DB  # pyrefly: ignore[missing-import]

from qpdk.simulation import flip_chip_stack

stack = flip_chip_stack(substrate_thickness=500.0, bump_thickness=BUMP_THICKNESS)
for name in ("SUBSTRATE", "SUBSTRATE_TOP"):
    stack.layers[name].material = "sapphire"
stack.materials["sapphire"] = MATERIALS_DB["sapphire"].to_dict()
junction_port = regions.ports["junction"]
updated_junction = gf.Port(
    name=junction_port.name,
    port=junction_port,
    center=(66.0, 0.0),
    orientation=0.0,
)
other_ports = [port for port in regions.ports if port.name != "junction"]
regions.clear_ports()
for port in other_ports:
    regions.add_port(name=port.name, port=port)
regions.add_port(name=updated_junction.name, port=updated_junction)

# %% [markdown]
# ### Mesh checks
#
# Gsim validates the mesh groups and Palace's rectangular port geometry.

# %%
import json

from gsim.palace import EigenmodeSim, resolve_physical_groups  # pyrefly: ignore[missing-import]

sim = EigenmodeSim()
sim.set_geometry(regions)
sim.set_stack(stack)
sim.set_numerical(order=1, solver_type="MUMPS")
# Exactly abut the 12 um lead gap: center the port on the gap and size the
# rectangle to it. An overhanging rectangle makes the boolean pipeline eat
# the lead tabs and orphan the port (see the port connectivity check).
sim.add_port("junction", layer="M1", length=12.0, inductance=L_J, resistance=0.0)
sim.set_eigenmode(target=4.8e9, num_modes=1, save=1)

SIM_DIR = Path("build/sim_palace_flipmon")
sim.set_output_dir(SIM_DIR)
if os.environ.get("QPDK_BUILD_FLIPMON") == "1":
    sim.mesh(preset="coarse", refined_mesh_size=0.5, auto_size=False)
    sim.write_config()
    sim.print_mesh_stats()
    sim.validate_mesh()
    config_path = SIM_DIR / "config.json"
    linear_config = json.loads(config_path.read_text())
    linear_config["Solver"]["Linear"]["MaxIts"] = 10
    linear_config["Solver"]["Linear"]["ColumnOrdering"] = "ParMETIS"
    linear_config["Solver"]["Eigenmode"]["Tol"] = 1e-3
    linear_config["Domains"]["Postprocessing"]["Energy"] = [
        {"Index": index, "Attributes": resolve_physical_groups(SIM_DIR, [name])}
        for index, name in enumerate(("VACUUM", "SUBSTRATE", "SUBSTRATE_TOP"), 1)
    ]
    config_path.write_text(json.dumps(linear_config, indent=2) + "\n")


# %% [markdown]
# ### Simulation-area mesh
#
# These views cut the tetrahedral grid saved with the Palace eigenmode at
# $y=0$. The full section shows both 500 µm sapphire substrates and the
# simulation boundary. The detail resolves the 5 µm inter-chip gap and the
# junction leads. Both axes use the same physical scale within each panel.
# The mesh and fields below come from the same saved solution.

# %%
field_path = SIM_DIR / "output/palace/paraview/eigenmode/Cycle000001/data.pvtu"
field = None
if field_path.exists():
    import pyvista as pv

    field = pv.read(field_path)
    assert isinstance(field, pv.DataSet)
    section = field.slice(normal=(0, 1, 0), origin=(0, 0, BUMP_THICKNESS / 2))
    section = section.triangulate()
    assert isinstance(section, pv.PolyData)
    triangles = section.faces.reshape(-1, 4)[:, 1:]
    fig, axes = plt.subplots(1, 2, figsize=(9, 5.5), constrained_layout=True)
    for ax, limits, title in zip(
        axes,
        [
            ((field.bounds[0], field.bounds[1]), (field.bounds[4], field.bounds[5])),
            ((45, 145), (-15, 20)),
        ],
        ["Full simulation area", "Junction and capacitor detail"],
        strict=True,
    ):
        ax.axhspan(0, BUMP_THICKNESS, color="darkorange", alpha=0.15)
        ax.triplot(
            section.points[:, 0],
            section.points[:, 2],
            triangles,
            color="0.35",
            linewidth=0.3,
        )
        ax.set(xlim=limits[0], ylim=limits[1], xlabel="x (µm)", ylabel="z (µm)")
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.grid(False)
    axes[0].text(0, -250, "bottom sapphire", ha="center")
    axes[0].text(0, 255, "top sapphire", ha="center")
    axes[1].set_yticks([-10, 0, 5, 15])
    plt.show()
    plt.close(fig)
else:
    logger.info("Palace field files are needed to regenerate the mesh sections")


# %% [markdown]
# ## Solved qubit mode
#
# Palace identifies mode 1 by its junction inductive-energy participation.
# These values are from the saved first-order, 0.5 µm near-metal solve. Domain
# electric energies come from the same eigenmode; the vacuum domain is the
# 5 µm gap between the chips.

# %% tags=["hide-input"]
eig_f_ghz = np.array([4.992234097306])
eig_q = np.array([2.399143492573e4])
junction_epr = np.array([9.986240702180e-1])
electric_epr = np.array([4.206340280329e-1, 3.613594798709e-1, 2.180064920960e-1])
paper_electric_epr = np.array([0.532, 0.363, 0.105])
coarse_f_ghz = 4.983677803996
logger.info(
    f"mode 1: {eig_f_ghz[0]:.4f} GHz, junction participation "
    f"{junction_epr[0]:.4f}, vacuum-gap electric participation "
    f"{electric_epr[0]:.1%}"
)
logger.info(
    f"0.70 to 0.50 µm mesh shift: {(eig_f_ghz[0] - coarse_f_ghz) * 1e3:.1f} MHz"
)

# %% [markdown]
# ### Comparison with Li et al.
#
# The Palace frequency is the linearized LC mode. We estimate the transmon
# transition by subtracting $E_\text{C}/h$, with
# $E_\text{C}=e^2/(2C_\Sigma)$ and
# $C_\Sigma=[(2\pi f_\text{lin})^2 L_\text{J}]^{-1}$.
# The subtraction is a scale check, not a fitted junction model.

# %%
f_q = float(eig_f_ghz[0])
c_sigma = 1 / (2 * jnp.pi * f_q * 1e9) ** 2 / L_J
charging_ghz = e**2 / (2 * h * c_sigma) / 1e9
estimated_transition_ghz = f_q - charging_ghz
paper_fq_ghz = np.array([
    4.800,
    4.853,
    4.642,
    4.823,
    4.720,
    4.608,
    4.965,
    4.732,
    4.986,
    4.978,
    4.857,
    4.951,
])
logger.info(
    f"C_sigma = {c_sigma * 1e15:.1f} fF, E_C/h = {charging_ghz * 1e3:.0f} MHz, "
    f"estimated f_01 = {estimated_transition_ghz:.3f} GHz"
)

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.5), constrained_layout=True)
axes[0].scatter(paper_fq_ghz, np.zeros_like(paper_fq_ghz), label="Li et al., measured")
axes[0].scatter([estimated_transition_ghz], [1], s=75, label="Estimated transition")
axes[0].scatter([f_q], [2], s=75, label="Palace linear mode")
axes[0].set_yticks([0, 1, 2], [r"paper $f_{01}$", r"model $f_{01}$", "linear mode"])
axes[0].set_xlim(4.5, 5.1)
axes[0].set_ylim(-0.4, 2.4)
axes[0].set_xlabel("frequency (GHz)")
axes[0].legend(loc="upper left")
positions = np.arange(3)
axes[1].bar(positions - 0.18, electric_epr * 100, width=0.36, label="This model")
axes[1].bar(positions + 0.18, paper_electric_epr * 100, width=0.36, label="Li et al.")
axes[1].set_xticks(positions, ["vacuum gap", "bottom sapphire", "top sapphire"])
axes[1].set_ylabel("electric-energy participation (%)")
axes[1].set_ylim(0, 65)
axes[1].tick_params(axis="x", labelrotation=15)
axes[1].legend()
plt.show()
plt.close(fig)

# %% [markdown]
# | Quantity | Li et al. | This model |
# | --- | ---: | ---: |
# | Chip gap | $5\pm0.4\,\text{µm}$ measured | $5\,\text{µm}$ |
# | Substrates | Sapphire | Sapphire |
# | Indium bump diameter | $20$ to $50\,\text{µm}$ | $30\,\text{µm}$ |
# | Qubit $f_{01}$ | $4.608$ to $4.986\,\text{GHz}$ measured | $4.840\,\text{GHz}$ estimated from a $4.992\,\text{GHz}$ linear mode |
# | $C_\Sigma$ | $78$ to $88\,\text{fF}$ inferred from anharmonicity | $127.0\,\text{fF}$ inferred with $L_\text{J}=8\,\text{nH}$ |
# | Vacuum-gap electric-energy participation | $53.2\%$ simulated | $42.1\%$ simulated |
# | Bottom-sapphire electric-energy participation | $36.3\%$ simulated | $36.1\%$ simulated |
# | Top-sapphire electric-energy participation | $10.5\%$ simulated | $21.8\%$ simulated |
#
# The gap, substrate, and bump size follow the paper. Its pad radii and
# junction inductance are not specified. The bottom-sapphire share agrees,
# while the model has less energy in the gap and more in the top substrate.
# The raw eigenmode $Q$ uses the stack's bulk sapphire loss and does not predict the
# measured $T_1$. The inductive junction participation and electric vacuum
# participation are different quantities.

# %% [markdown]
# ### Electric field in the gap
#
# The saved image samples Palace's mode-1 field halfway across the vacuum
# gap, at $z=2.5\,\text{µm}$. Palace exports electric field values local to
# each mesh element; a planar cut can therefore show small facets. Sampling
# onto a regular grid and filtering over 0.4 µm reduces those seams without
# changing the solved field. The PNG is embedded in the notebook output.

# %%
if field is not None:
    import pyvista as pv

    x = np.linspace(-170, 170, 850)
    y = np.linspace(-170, 170, 850)
    grid_x, grid_y = np.meshgrid(x, y)
    points = np.column_stack((
        grid_x.ravel(),
        grid_y.ravel(),
        np.full(grid_x.size, 2.5),
    ))
    sampled = pv.PolyData(points).sample(field)
    valid = np.asarray(sampled.point_data["vtkValidPointMask"], dtype=bool).reshape(
        grid_x.shape
    )
    e_real = np.asarray(sampled.point_data["E_real"], dtype=float)
    e_imag = np.asarray(sampled.point_data["E_imag"], dtype=float)
    magnitude = np.sqrt(np.sum(e_real**2 + e_imag**2, axis=1)).reshape(grid_x.shape)
    positive = magnitude[valid & (magnitude > 0)]
    vmax = float(np.percentile(positive, 99.5))
    vmin = max(vmax / 150, float(np.percentile(positive, 25)))
    sigma = 0.4 / (x[1] - x[0])
    weights = valid.astype(float)
    log_field = np.log(np.where(valid, np.maximum(magnitude, vmin), vmin))
    shown = np.where(
        valid,
        np.exp(
            gaussian_filter(log_field * weights, sigma)
            / np.maximum(gaussian_filter(weights, sigma), 1e-12)
        ),
        np.nan,
    )
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("0.94")
    fig, ax = plt.subplots(figsize=(6.5, 5.7))
    image = ax.imshow(
        shown,
        origin="lower",
        extent=(-170, 170, -170, 170),
        cmap=cmap,
        norm=LogNorm(vmin=vmin, vmax=vmax),
        interpolation="none",
    )
    ax.grid(False)
    ax.set_aspect("equal")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_title(f"Flipmon mode: {f_q:.3f} GHz")
    fig.colorbar(image, ax=ax, label=r"$|\mathbf{E}|$ (V/m)")
    plt.show()
    plt.close(fig)
else:
    logger.info("Palace field files are needed to regenerate the embedded plot")

# %% [markdown]
# ### Vertical electric-field section
#
# The $y=0$ section shows the field across both chip surfaces. The lower panel
# zooms in on the junction and the overlap between the outer ring and top pad.
# Black lines are the actual metal intersections, and gray marks the central
# indium bump. The bottom metal is at $z=0$ and the top metal at
# $z=5\,\text{µm}$.
#
# These samples are unsmoothed so the normal-field jump between sapphire and
# vacuum remains visible. Both panels share one color scale. Eigenmode field
# amplitudes have arbitrary normalization, not a specified drive voltage.

# %%
if field is not None:
    import pyvista as pv

    x = np.linspace(-230, 230, 1151)
    # Avoid sampling exactly on the zero-thickness metal planes.
    z = np.arange(-400, 451) * 0.1 + 0.025
    grid_x, grid_z = np.meshgrid(x, z)
    points = np.column_stack((grid_x.ravel(), np.zeros(grid_x.size), grid_z.ravel()))
    points = np.asarray(points, dtype=np.float64)
    sampled = pv.PolyData(points).sample(field)
    valid = np.asarray(sampled.point_data["vtkValidPointMask"], dtype=bool).reshape(
        grid_x.shape
    )
    e_real = np.asarray(sampled.point_data["E_real"], dtype=float)
    e_imag = np.asarray(sampled.point_data["E_imag"], dtype=float)
    magnitude = np.sqrt(np.sum(e_real**2 + e_imag**2, axis=1)).reshape(grid_x.shape)
    positive = magnitude[valid & (magnitude > 0)]
    vmax = float(np.percentile(positive, 99.5))
    norm = LogNorm(vmin=vmax / 1000, vmax=vmax)
    cut = _box_region(-270, -0.001, 270, 0.001, regions.kcl.dbu)
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("0.94")
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.8), constrained_layout=True)
    for ax, limits, title in zip(
        axes,
        [((-230, 230), (-40, 45)), ((45, 145), (-12, 17))],
        ["Chip surfaces at y = 0", "Junction and capacitor detail"],
        strict=True,
    ):
        ax.pcolormesh(
            x,
            z,
            np.ma.array(magnitude, mask=~valid),
            cmap=cmap,
            norm=norm,
            shading="nearest",
            rasterized=True,
        )
        for metal, height in ((m1, 0), (m2, BUMP_THICKNESS)):
            for polygon in metal & cut:
                bounds = polygon.bounding_box()
                ax.hlines(
                    height,
                    bounds.left * regions.kcl.dbu,
                    bounds.right * regions.kcl.dbu,
                    color="black",
                    linewidth=1.2,
                )
        for polygon in bumps & cut:
            bounds = polygon.bounding_box()
            ax.fill_between(
                [
                    bounds.left * regions.kcl.dbu,
                    bounds.right * regions.kcl.dbu,
                ],
                0,
                BUMP_THICKNESS,
                color="0.6",
                zorder=3,
            )
        ax.set(xlim=limits[0], ylim=limits[1], xlabel="x (µm)", ylabel="z (µm)")
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.grid(False)
    axes[0].set_yticks([-40, 0, 40])
    axes[1].set_yticks([-10, 0, 5, 15])
    fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=axes,
        label=r"$|\mathbf{E}|$ (V/m)",
    )
    plt.show()
    plt.close(fig)
else:
    logger.info("Palace field files are needed to regenerate the vertical section")

# %% [markdown]
# ## Summary
#
# The 5 µm sapphire stack produces a junction mode near the paper's measured
# band. The 0.70 to 0.50 µm mesh change moves its linear frequency by 8.6 MHz.
# Its vacuum-gap participation is lower than the paper's FEM value, which is
# useful evidence that the unspecified pad geometry still matters.
#
# The mesh sections, field slices and participation plot use the saved Palace
# solution. A surface-loss model and a device-specific junction are needed to
# compare lifetimes.

# %% [markdown]
# ## References
#
# ```{bibliography}
# :filter: docname in docnames
# ```
