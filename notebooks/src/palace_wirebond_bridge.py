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
#   "gsim @ git+https://github.com/doplaydo/gsim-legacy.git@f2aed1af2393c2545cc20ba22f8a9f308e6e84b1",
# ]
# ///

# %% [markdown]
# # Palace Simulation of a Wirebonded CPW Bridge
#
# Wirebonds connect a chip to its package or tie separate ground planes
# together. In a 3-D electromagnetic model each wire is a loop that rises
# above the surface and lands on a pad, so its inductance depends on the loop
# shape and on the return path. This notebook builds a **CPW-to-CPW bridge**
# with three wirebonds in [gsim](https://doplaydo.github.io/gsim-legacy/) and
# [Palace](https://awslabs.github.io/palace/) and plots $S_{11}$ and $S_{21}$
# up to 30 GHz.
#
# Two wide coplanar waveguides face each other across a 150 µm etched lane.
# The lane cuts the centre conductor and both ground planes. One signal
# wirebond restores the transmission path, and two ground wirebonds tie the
# ground halves together so the return current stays continuous.
#
# ````{only} html
# ```{mermaid}
# flowchart TB
#     A["Layout<br>(two wide CPW pads, 150 µm lane)"]
#     B["FEM regions<br>(M1_ETCH mask to conductor)"]
#     C["Silicon / niobium / vacuum stack"]
#     D["Three wirebonds<br>(low profile, 25 µm diameter)"]
#     E["Driven setup and mesh<br>(gsim, Gmsh)"]
#     F["Palace solve<br>(saved result or local binary)"]
#     G["|S11| and |S21| up to 30 GHz"]
#     A --> B --> C --> D --> E --> F --> G
# ```
# ````
#
# ::::{admonition} Required extras
# :class: tip
#
# This notebook needs the `models` extra:
#
# ```bash
# uv add "qpdk[models]"
# # or, from a checkout of this repository:
# uv sync --python 3.12 --extra models --group palace
# # or with pip:
# pip install "qpdk[models]"
# ```
#
# The layout, stack, mesh and configuration cells also need
# [gsim](https://doplaydo.github.io/gsim-legacy/) with its 3-D wirebond API.
# The version pinned in this repository does not have that API yet. Run the
# notebook in Google Colab or another environment that installs the gsim commit
# recorded in the script metadata below. The repository environment will
# support it once gsim merges the wirebond API.
#
# See the {ref}`extras reference <notebook-extras>` for what each extra installs.
# ::::
#
# ```{warning}
# The Palace solve needs the Palace binary, so the docs build does not run it.
# Set `QPDK_RUN_WIREBOND_SOLVE=1` before starting the kernel and have `palace`
# on `PATH` (or `QPDK_PALACE_SIF` pointing to an Apptainer image). Without the
# flag, the notebook plots the saved Palace response embedded below.
# ```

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
        "gsim @ git+https://github.com/doplaydo/gsim-legacy.git@f2aed1af2393c2545cc20ba22f8a9f308e6e84b1",
    ])

# %% tags=["hide-input", "hide-output"]
import io
import os
from pathlib import Path

import gdsfactory as gf
import matplotlib.pyplot as plt
import matplotlib_inline
import numpy as np
from gsim.palace import DrivenSim, load_sparams
from matplotlib import font_manager

import qpdk.colormaps  # ruff: ignore[unused-import]
from qpdk import PDK, logger
from qpdk.cells import straight
from qpdk.config import PATH
from qpdk.simulation import single_chip_stack, to_fem_regions
from qpdk.simulation.palace_run import solve, verify_port_connectivity
from qpdk.tech import LAYER, launcher_cross_section_big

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

# Keep figures raster: a 3-D preview as SVG is large for no visual gain.
matplotlib_inline.backend_inline.set_matplotlib_formats("png")

# %% [markdown]
# ## Simulation layout
#
# The two pads use the wide end of the QPDK launcher cross-section,
# {func}`~qpdk.tech.launcher_cross_section_big`: a 200 µm centre conductor with
# 110 µm gaps. The width leaves clearance for a 25 µm wirebond and keeps the
# mesh small. A full launcher with its 10/6 µm taper would need much finer
# elements at the ports. Etch caps behind the ports isolate the centre
# conductor from the ground plane at the simulation ends.
#
# The three wirebonds are low-profile loops 80 µm above the pads, with the
# default equal-area hexagonal cross-section. Their anchors sit 50 µm inside
# the lane edges, well inside each pad.
#
# ```{note}
# gsim builds each wirebond in Gmsh's OpenCASCADE kernel as a tangent-filleted
# tube swept along the loop centerline. For a PEC run the wirebond is a
# one-sided surface: Palace sees the outer skin as a perfect conductor and the
# interior is not meshed as a material domain.
# ```

# %%
CPW_WIDTH = 200.0  # µm, launcher big-end centre conductor
CPW_GAP = 110.0  # µm, launcher big-end gap
PAD_LENGTH = 200.0  # µm, straight pad length on each side
GAP = 150.0  # µm, etched lane between the pads
ANCHOR_INSET = 50.0  # µm, wirebond anchor distance from the lane edge
GROUND_Y = 260.0  # µm, ground wirebond anchors outside the slots
WIRE_HEIGHT = 80.0  # µm, loop apex above the pads
WIRE_DIAMETER = 25.0  # µm


def wirebonded_bridge() -> gf.Component:
    """Return two wide CPW pads across a lane, with ports for FEM."""
    c = gf.Component()
    left = c << straight(length=PAD_LENGTH, cross_section=launcher_cross_section_big)
    left.dmove((-(GAP / 2.0 + PAD_LENGTH), 0.0))
    right = c << straight(length=PAD_LENGTH, cross_section=launcher_cross_section_big)
    right.dmove((GAP / 2.0, 0.0))
    c.add_port("left_feed", port=left.ports["o1"])
    c.add_port("right_feed", port=right.ports["o2"])

    # Etch caps behind the ports isolate the centre conductor from the ground
    # plane at the simulation ends.
    cap_length = 60.0
    cap_width = CPW_WIDTH + 2.0 * CPW_GAP
    for px in (-(GAP / 2.0 + PAD_LENGTH), GAP / 2.0 + PAD_LENGTH):
        cap = gf.components.rectangle(
            size=(cap_length, cap_width), layer=LAYER.M1_ETCH, centered=True
        )
        c.add_ref(cap).dmove((
            px - cap_length / 2.0 if px < 0 else px + cap_length / 2.0,
            0.0,
        ))

    bb = c.bbox()
    sim_area = gf.components.rectangle(
        size=(bb.width() + 300.0, bb.height() + 600.0),
        layer=LAYER.SIM_AREA,
        centered=True,
    )
    c.add_ref(sim_area).dmove(((bb.left + bb.right) / 2, (bb.bottom + bb.top) / 2))
    lane = gf.components.rectangle(
        size=(GAP, bb.height() + 600.0),
        layer=LAYER.M1_ETCH,
        centered=True,
    )
    c.add_ref(lane).dmove((0.0, (bb.bottom + bb.top) / 2))
    return c


component = wirebonded_bridge()
logger.info(f"ports: {[port.name for port in component.ports]}")
logger.info(
    f"simulation footprint {component.dbbox().width():.0f} × "
    f"{component.dbbox().height():.0f} µm"
)

# %% [markdown]
# ## From etch layers to FEM regions
#
# {func}`~qpdk.simulation.to_fem_regions` converts the subtractive QPDK masks
# into positive conductor, substrate and vacuum regions. The layer stack is
# the single-chip silicon stack: 500 µm of silicon below the 100 nm niobium
# sheet (treated as a PEC here) and 500 µm of vacuum above.

# %%
regions = to_fem_regions(component)
stack = single_chip_stack(substrate_thickness=500.0, vacuum_thickness=500.0)
stack.dielectrics = [
    {
        "name": layer.name.lower(),
        "zmin": layer.zmin,
        "zmax": layer.zmax,
        "material": layer.material,
    }
    for layer in stack.layers.values()
    if layer.layer_type == "dielectric"
]

# %% [markdown]
# ## Layer stack and driven setup
#
# `gsim.palace.DrivenSim` takes the converted regions and the stack. Each end
# of the bridge gets a lumped CPW port matching the pad cross-section. The
# driven sweep runs from 1 to 30 GHz with 13 output samples and Palace's
# adaptive frequency sampling. PEC outer walls (`absorbing_boundary=False`)
# keep the model lossless, so $|S_{11}|^2 + |S_{21}|^2$ checks the power
# balance. The wirebond calls below select the low-profile loop, 80 µm loop
# height, 25 µm diameter and a 12 µm mesh target on the wire surface.

# %%
SIM_DIR = Path("build/sim_palace_wirebond_bridge")
sim = DrivenSim(absorbing_boundary=False)
sim.set_geometry(regions)
sim.set_stack(stack)
sim.set_solver(order=1)
for name, excited in (("left_feed", True), ("right_feed", False)):
    sim.add_cpw_port(
        name,
        layer="SUPERCONDUCTOR",
        s_width=CPW_WIDTH,
        gap_width=CPW_GAP,
        length=5.0,
        excited=excited,
    )
sim.set_driven(fmin=1e9, fmax=30e9, num_points=13)
sim.set_output_dir(SIM_DIR)

x0 = -GAP / 2.0 - ANCHOR_INSET
x1 = GAP / 2.0 + ANCHOR_INSET
WIRE_PATHS = {
    "signal": 0.0,
    "ground_top": GROUND_Y,
    "ground_bottom": -GROUND_Y,
}
for name, y in WIRE_PATHS.items():
    sim.add_wirebond(  # pyrefly: ignore[missing-attribute]  # gsim-legacy#583
        (x0, y),
        (x1, y),
        start_layer="SUPERCONDUCTOR",
        end_layer="SUPERCONDUCTOR",
        height=WIRE_HEIGHT,
        profile="low",
        diameter=WIRE_DIAMETER,
        material="qpdk-niobium",
        conductor_model="pec",
        mesh_size=12.0,
        name=name,
    )

validation = sim.validate_config()
assert validation.valid, validation.errors

# %% [markdown]
# ### 3-D preview
#
# The preview uses the same centreline, fillet and cross-section as the mesh
# and does not run Gmsh. Use it to check the loop shape, landing and anchor
# placement before meshing.

# %%
SIM_DIR.mkdir(exist_ok=True)
sim.plot_wirebonds_3d(  # pyrefly: ignore[missing-attribute]  # gsim-legacy#583
    output=SIM_DIR / "wirebond_preview.png",
    mode="static",
    show_dielectrics=True,
    bend_resolution=4,
)

# %% [markdown]
# ## Mesh and mesh checks
#
# The mesh is refined to 25 µm near the metal and capped at 150 µm in the
# bulk. The wirebond surfaces get a 12 µm target so the hexagonal skin is
# resolved. This gives about four elements across the 110 µm gap. It is a
# demonstration mesh without a convergence study: refine the near-metal size
# and use second-order elements for quantitative design.
#
# The port check confirms that both CPW ports share mesh nodes with the
# conductor. The wirebond check confirms that each wirebond shares nodes with
# the conductor at both of its landing anchors, so each bridge connects where
# it is meant to land instead of floating above the pad or landing on the
# wrong conductor. The mesh has 13,288 nodes and 80,833 elements.

# %%
sim.mesh(refined_mesh_size=25.0, max_mesh_size=150.0, verbose=False)
config_path = sim.write_config()
shared_nodes = verify_port_connectivity(SIM_DIR)
logger.info(f"config: {config_path}")
logger.info(f"nodes shared between each port and the conductor: {shared_nodes}")

# %%
import gmsh

gmsh.initialize()
try:
    gmsh.open(str(SIM_DIR / "palace.msh"))
    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    node_xyz = {
        int(tag): xyz
        for tag, xyz in zip(node_tags, np.asarray(node_coords).reshape(-1, 3))
    }
    element_types, element_tags, _ = gmsh.model.mesh.getElements()
    logger.info(
        f"palace.msh: {len(node_tags)} nodes, "
        f"{sum(len(tags) for tags in element_tags)} elements"
    )
    surface_groups = {
        gmsh.model.getPhysicalName(2, tag): tag
        for dim, tag in gmsh.model.getPhysicalGroups(2)
    }

    def group_nodes(tag: int) -> set[int]:
        """Return the mesh node ids of one physical surface group."""
        nodes: set[int] = set()
        for entity in gmsh.model.getEntitiesForPhysicalGroup(2, tag):
            _, _, element_nodes = gmsh.model.mesh.getElements(2, int(entity))
            for block in element_nodes:
                nodes.update(int(node) for node in block)
        return nodes

    conductor_nodes = group_nodes(surface_groups["SUPERCONDUCTOR_pec"])
    for name, y in WIRE_PATHS.items():
        group = f"wirebond_{name}"
        assert group in surface_groups, f"missing wirebond group {group}"
        shared = group_nodes(surface_groups[group]) & conductor_nodes
        for ax in (x0, x1):
            landing = [
                node
                for node in shared
                if np.hypot(node_xyz[node][0] - ax, node_xyz[node][1] - y)
                < WIRE_DIAMETER
            ]
            assert landing, f"{group} misses the conductor at ({ax:.0f}, {y:.0f}) µm"
            logger.info(
                f"{group}: {len(landing)} shared nodes at ({ax:.0f}, {y:.0f}) µm"
            )
finally:
    gmsh.finalize()

# %% [markdown]
# ## Running Palace
#
# The saved response below comes from a Palace v0.18.0 driven run on this mesh
# with gsim at commit `f2aed1a`: 1 to 30 GHz, 13 output samples, adaptive
# frequency sampling. $|S_{21}|$ stays near 0 dB at low frequency and falls to
# -0.19 dB at 30 GHz, while $|S_{11}|$ rises from -55 dB to -14 dB. The
# reflection grows with frequency as the wirebond loops and the pad transition
# add reactance. With PEC conductors and outer walls the model has no
# absorption: $|S_{11}|^2 + |S_{21}|^2$ stays between 0.998 and 1.000, so the
# remaining 0.2 % is numerical error. The two ground wirebonds keep the return
# path continuous across the lane; without them the ground-plane discontinuity
# would launch a slotline mode and spoil the transmission.

# %%
SAVED_PORT_S_CSV = """\
frequency_ghz,s11_db,s11_deg,s21_db,s21_deg
1.00000000e+00,-5.540744720238e+01,+8.717253842267e+01,-2.003092770406e-05,-2.804338308681e+00
3.41666667e+00,-4.444402756869e+01,+8.033170136413e+01,-2.399387624315e-04,-9.586925246686e+00
5.83333333e+00,-3.921650722811e+01,+7.347991212425e+01,-7.632947895939e-04,-1.638754305358e+01
8.25000000e+00,-3.538711235613e+01,+6.660648311294e+01,-1.743546831575e-03,-2.321959382063e+01
1.06666667e+01,-3.216112286448e+01,+5.969741339607e+01,-3.460365478596e-03,-3.009748337601e+01
1.30833333e+01,-2.927568735657e+01,+5.273570679304e+01,-6.378715996759e-03,-3.703700941304e+01
1.55000000e+01,-2.662366399545e+01,+4.570192182299e+01,-1.123150354682e-02,-4.405571930699e+01
1.79166667e+01,-2.415471274361e+01,+3.857451458828e+01,-1.912897441592e-02,-5.117322689336e+01
2.03333333e+01,-2.184139070627e+01,+3.132989959311e+01,-3.169928197406e-02,-5.841147857939e+01
2.27500000e+01,-1.966618292644e+01,+2.394232817869e+01,-5.126636760945e-02,-6.579496627119e+01
2.51666667e+01,-1.761632901620e+01,+1.638368168631e+01,-8.107433340111e-02,-7.335090713339e+01
2.75833333e+01,-1.568170277738e+01,+8.623178682708e+00,-1.255739340786e-01,-8.110946889482e+01
3.00000000e+01,-1.385384053234e+01,+6.268160955698e-01,-1.908024654915e-01,-8.910425976891e+01
"""


def phasor(db: np.ndarray, deg: np.ndarray) -> np.ndarray:
    """Convert a Palace dB and degree pair to complex S-parameters."""
    return 10 ** (db / 20) * np.exp(1j * np.deg2rad(deg))


RUN_SOLVE = os.environ.get("QPDK_RUN_WIREBOND_SOLVE") == "1"
RANKS = int(os.environ.get("QPDK_SOLVER_CORES") or 4)

if RUN_SOLVE:
    solve(SIM_DIR, ranks=RANKS)
    sparams = load_sparams(SIM_DIR)
    f = np.asarray(sparams.freq)
    s11 = np.asarray(sparams["left_feed", "left_feed"].complex)
    s21 = np.asarray(sparams["right_feed", "left_feed"].complex)
else:
    saved = np.loadtxt(io.StringIO(SAVED_PORT_S_CSV), delimiter=",", skiprows=1)
    f = saved[:, 0]
    s11 = phasor(saved[:, 1], saved[:, 2])
    s21 = phasor(saved[:, 3], saved[:, 4])

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(f, 20 * np.log10(np.abs(s11)), marker="o", markersize=3, label=r"$|S_{11}|$")
ax.plot(f, 20 * np.log10(np.abs(s21)), marker="o", markersize=3, label=r"$|S_{21}|$")
ax.set_xlabel("frequency (GHz)")
ax.set_ylabel("magnitude (dB)")
ax.set_xlim(f.min(), f.max())
ax.legend()
plt.show()
plt.close(fig)

power = np.abs(s11) ** 2 + np.abs(s21) ** 2
logger.info(
    f"|S21| at {f[0]:g} GHz: {20 * np.log10(np.abs(s21[0])):.2f} dB; "
    f"at {f[-1]:g} GHz: {20 * np.log10(np.abs(s21[-1])):.2f} dB"
)
logger.info(f"power balance |S11|^2 + |S21|^2: {power.min():.5f} to {power.max():.5f}")
assert np.allclose(power, 1.0, atol=0.01), power

# %% [markdown]
# ## Summary
#
# - The layout bridges a 150 µm etched lane between two wide QPDK CPW pads
#   with one signal wirebond and two ground wirebonds.
# - gsim builds the wirebonds as filleted, swept hexagonal tubes in Gmsh's
#   OpenCASCADE kernel and exposes each wirebond as a surface group in the
#   Palace mesh.
# - The mesh checks confirm that the ports and all three wirebonds share nodes
#   with the conductor, so the bridges are connected in the FEM model.
# - In Palace, $|S_{21}|$ stays near 0 dB at low frequency and rolls off to
#   -0.19 dB at 30 GHz while $|S_{11}|$ rises to -14 dB, as expected from the
#   reactance the wirebonds and pad transition add. The power sum stays at 1
#   within 0.2 %, so the PEC model is lossless.
#
# Natural next steps: run a mesh convergence study with second-order elements,
# sweep the wire diameter and loop height, and add a superconducting surface
# impedance or kinetic inductance model for the niobium sheet.
