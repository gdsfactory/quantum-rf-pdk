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
#   "scipy",
# ]
# ///

# %% [markdown]
# # Quasiparticle Diffusion and Trapping in a QPDK Transmon Pad
#
# Nonequilibrium quasiparticles in superconducting films diffuse, recombine in
# pairs, and are removed at surfaces or localized traps. In superconducting qubits
# the surviving quasiparticles tunnel across the Josephson junction and limit the
# energy relaxation time. This notebook uses the QPDK `double_pad_transmon` layout
# as the geometry and the ElmerFEM `QuasiparticleDiffusion` solver to resolve the
# normalized quasiparticle density $x_{\text{qp}}$ in one capacitor pad after a
# localized injection.
#
# The model solves
#
# $$
# \frac{\partial x_{\text{qp}}}{\partial t}
# = \nabla\cdot(D\nabla x_{\text{qp}})
# - \frac{x_{\text{qp}}}{\tau}
# - r x_{\text{qp}}^2 + g,
# $$
#
# with a Robin trapping condition at the pad perimeter. Here $x_{\text{qp}}$ is
# the dimensionless quasiparticle density normalized by the Cooper-pair density,
# and $r$ is the recombination rate coefficient in $dx_{\text{qp}}/dt = -r
# x_{\text{qp}}^2$; it is the solver's `Quasiparticle Recombination Coefficient`
# $\gamma$ in normalized units. The linearized problem has exact rectangular
# eigenmodes, and the uniform nonlinear problem has an exact logistic solution.
# Both are used below to check the Elmer solution.
# The transport coefficients are representative aluminium values:
# [Wang et al., Nature Communications 5, 5836 (2014)](https://doi.org/10.1038/ncomms6836)
# measured $D = 18 \pm 2\ \text{cm}^2/\text{s}$ and a normalized-density
# recombination rate coefficient $r = 1/(80\text{–}170\ \text{ns})$, while
# [Zgirski et al. (2020)](https://doi.org/10.1103/PhysRevApplied.14.044024)
# measured $D = 100 \pm 5\ \text{cm}^2/\text{s}$ in an aluminium nanowire.
# [Yelton et al., arXiv:2402.15471 (2024)](https://arxiv.org/abs/2402.15471)
# measured a trapping rate $s = 5\times10^{-2}\ \mu\text{s}^{-1}$ and a peak
# $x_{\text{qp}} \simeq 7.5\times10^{-6}$. The QPDK default metal is Nb; the
# geometry is taken from QPDK and the transport parameters are illustrative
# aluminium values rather than calibrated QPDK process data. The perimeter sink
# $\kappa=sA/P$ is an illustrative mapping of the measured trapping rate.

# %% [markdown]
# :::{admonition} Required extras
# :class: tip
#
# Install ``qpdk[models]``, [meshio](https://github.com/nschloe/meshio), Jinja2 and SciPy:
#
# ```bash
# uv add "qpdk[models]" meshio "jinja2>=3.1" scipy
# # or with pip:
# pip install "qpdk[models]" meshio "jinja2>=3.1" scipy
# ```
#
# Elmer is external. The ``QuasiparticleDiffusion`` solver is not in a released
# Elmer build yet. Build the ``superconducting-quasiparticle`` branch and point
# ``ELMER_HOME``, ``ELMER_LIB`` and ``PATH`` at the installation, or leave
# ``QPDK_RUN_QPDIFF_SOLVE`` unset to use the stored results.
# :::
#
# ## Setup and parameters
# %% tags=["hide-input", "hide-output"]
import sys

if "google.colab" in sys.modules:
    import subprocess

    subprocess.check_call([
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "qpdk[models] @ git+https://github.com/gdsfactory/quantum-rf-pdk.git",
        "meshio>=5.3",
        "jinja2>=3.1",
        "scipy",
    ])

# %%
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("module://matplotlib_inline.backend_inline")
import matplotlib.pyplot as plt
import meshio
import numpy as np
from jinja2 import Template
from matplotlib import font_manager
from scipy.optimize import brentq

from qpdk import PDK
from qpdk.cells.transmon import double_pad_transmon
from qpdk.colormaps import QPDK
from qpdk.config import PATH
from qpdk.tech import LAYER

PDK.activate()

if (PATH.repo / "notebooks").is_dir():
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

RUN_SOLVE = os.environ.get("QPDK_RUN_QPDIFF_SOLVE") == "1"
QP_DATA = REPO_ROOT / "notebooks" / "data" / "quasiparticle_diffusion"
RESULTS_PATH = QP_DATA / "results.npz"
SIF_TEMPLATE_PATH = QP_DATA / "base.sif.j2"

# Representative Al parameters from the literature.
DIFFUSION = 18e-4  # m^2/s, Wang et al. (2014)
RECOMBINATION_COEFFICIENT = 1.0 / (
    100e-9
)  # s^-1 for normalized x_qp; Wang et al. (2014) 1/(80-170 ns)
TRAPPING_RATE = 5e-2 / 1e-6  # s^-1, Yelton et al. (2024)
XQP_PEAK = 7.5e-6  # Yelton et al. (2024) peak excess density
GAUSS_SIGMA = 50e-6  # m, injected cloud width
NONLINEAR_X0 = 1e-2  # illustrative high-density initial condition
LINEAR_DT = 2e-8  # s
LINEAR_DURATION = 60e-6  # s
LINEAR_OUTPUT_INTERVALS = 250  # time steps
NONLINEAR_DT = 2e-8  # s
NONLINEAR_DURATION = 40e-6  # s
NONLINEAR_OUTPUT_INTERVALS = 100  # time steps
REFINE_DURATION = 20e-6  # s
REFINE_MESH = (40, 64)
REFINE_TIME_DT = 1e-8  # s

# %% [markdown]
# ## QPDK transmon layout
#
# The QPDK `double_pad_transmon` cell contains two 250 µm × 400 µm metal pads
# separated by a 15 µm gap and connected by a Josephson junction. One pad is
# used as the diffusion domain. Its perimeter is the trapping boundary.
# %% tags=["hide-input"]
transmon = double_pad_transmon()
pad_polygons = transmon.get_polygons(by="name", layers=[LAYER.M1_DRAW])["M1_DRAW"]
junction_polygons = transmon.get_polygons(by="name", layers=[LAYER.JJ_AREA])["JJ_AREA"]
dbu_um = transmon.kcl.dbu
pad_bboxes = [polygon.bbox() for polygon in pad_polygons]
pad_vertices = []
for polygon in pad_polygons:
    pts = np.array([
        (point.x * dbu_um, point.y * dbu_um) for point in polygon.each_point_hull()
    ])
    pad_vertices.append(pts)
pad_bbox = pad_bboxes[0]
PAD_LENGTH = pad_bbox.width() * dbu_um * 1e-6  # m, x
PAD_WIDTH = pad_bbox.height() * dbu_um * 1e-6  # m, y
PAD_AREA = PAD_LENGTH * PAD_WIDTH
PAD_PERIMETER = 2.0 * (PAD_LENGTH + PAD_WIDTH)
TRAP_COEFFICIENT = TRAPPING_RATE * PAD_AREA / PAD_PERIMETER

print(f"Transmon footprint: {transmon.dxsize:.1f} x {transmon.dysize:.1f} um")
print(f"Modelled pad: {PAD_LENGTH * 1e6:.0f} um x {PAD_WIDTH * 1e6:.0f} um")
print(f"Pad area: {PAD_AREA * 1e12:.0f} um^2; perimeter: {PAD_PERIMETER * 1e6:.0f} um")
print(f"Effective boundary trapping velocity kappa: {TRAP_COEFFICIENT:.2f} m/s")

fig, axis = plt.subplots(figsize=(6.8, 4.4), layout="constrained")
for pts in pad_vertices:
    axis.fill(pts[:, 0], pts[:, 1], facecolor="#4c78a8", edgecolor="none")
for polygon in junction_polygons:
    pts = np.array([
        (point.x * dbu_um, point.y * dbu_um) for point in polygon.each_point_hull()
    ])
    axis.fill(pts[:, 0], pts[:, 1], facecolor="#d97757", edgecolor="none")
axis.set_aspect("equal")
axis.set_xlabel("x (µm)")
axis.set_ylabel("y (µm)")
axis.set_title("QPDK double-pad transmon layout")
axis.set_xlim(-270, 270)
axis.set_ylim(-220, 220)
plt.show()


# %% [markdown]
# ## Elmer model
#
# The two validation cases use dimensionless normalized density $x_{\text{qp}}$:
#
# 1. **Linear diffusion and boundary trapping.** A Gaussian cloud of width
#    $\sigma = 50$ µm and peak $x_{\text{qp}}(0) = 7.5\times 10^{-6}$ is injected
#    at the pad centre. With $r = 0$, the solution is a sum of rectangular Robin
#    eigenmodes with decay rates $D(k_x^2+k_y^2)$.
# 2. **Uniform nonlinear recombination.** A uniform density $x_{\text{qp}}(0)=
#    10^{-2}$ decays through $r x_{\text{qp}}^2$ and a linear trapping term
#    $s = 5\times 10^{-2}\ \mu\text{s}^{-1}$ with $D=0$. This exercises the
#    nonlinear recombination path and has the exact logistic solution.
#
# For the rectangular domain $0<x<L_x$, $0<y<L_y$ with trapping coefficient
# $\kappa$ on all edges, the even eigenfunctions are
# $\cos[k_x(x-L_x/2)]\cos[k_y(y-L_y/2)]$ with
# $k\tan(kL/2)=\kappa/D$ and $D(\kappa)$ inherited from the boundary condition
# $D\partial_n x_{\text{qp}}=-\kappa x_{\text{qp}}$.
# %% tags=["hide-input"]
def quad_mesh(directory: Path, length: float, width: float, nx: int, ny: int) -> None:
    """Write a structured 2-D quadrilateral Elmer mesh."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    n_nodes = (nx + 1) * (ny + 1)
    n_elements = nx * ny
    n_boundary = 2 * (nx + ny)
    (directory / "mesh.header").write_text(
        f"{n_nodes} {n_elements} {n_boundary}\n2\n202 {n_boundary}\n404 {n_elements}\n",
        encoding="utf-8",
    )
    with (directory / "mesh.nodes").open("w", encoding="utf-8") as handle:
        node_id = 1
        for j in range(ny + 1):
            for i in range(nx + 1):
                x = i * length / nx
                y = j * width / ny
                handle.write(f"{node_id} -1 {x:.12e} {y:.12e} 0.0\n")
                node_id += 1
    with (directory / "mesh.elements").open("w", encoding="utf-8") as handle:
        element_id = 1
        for j in range(ny):
            for i in range(nx):
                n00 = j * (nx + 1) + i + 1
                n10 = n00 + 1
                n11 = n00 + nx + 2
                n01 = n00 + nx + 1
                handle.write(f"{element_id} 1 404 {n00} {n10} {n11} {n01}\n")
                element_id += 1
    with (directory / "mesh.boundary").open("w", encoding="utf-8") as handle:
        boundary_id = 1
        for i in range(nx):
            n0 = i + 1
            n1 = n0 + 1
            handle.write(f"{boundary_id} 1 {i + 1} 0 202 {n1} {n0}\n")
            boundary_id += 1
        for j in range(ny):
            n0 = j * (nx + 1) + nx + 1
            n1 = (j + 1) * (nx + 1) + nx + 1
            handle.write(f"{boundary_id} 1 {j * nx + nx} 0 202 {n1} {n0}\n")
            boundary_id += 1
        for i in range(nx):
            j = ny
            n0 = j * (nx + 1) + i + 1
            n1 = n0 + 1
            handle.write(f"{boundary_id} 1 {(ny - 1) * nx + i + 1} 0 202 {n0} {n1}\n")
            boundary_id += 1
        for j in range(ny):
            n0 = j * (nx + 1) + 1
            n1 = (j + 1) * (nx + 1) + 1
            handle.write(f"{boundary_id} 1 {j * nx + 1} 0 202 {n0} {n1}\n")
            boundary_id += 1


def make_sif(
    *,
    n_steps: int,
    dt: float,
    output_interval: int,
    diffusion: float,
    lifetime: float | None,
    recombination: float | None,
    gaussian: bool,
    initial_density: float,
    initial_expression: str,
    kappa: float,
    nonlinear_iterations: int,
) -> str:
    """Render the Elmer input file from the Jinja2 template."""
    template = Template(SIF_TEMPLATE_PATH.read_text(encoding="utf-8"))
    return template.render(
        n_steps=n_steps,
        dt=dt,
        output_interval=output_interval,
        diffusion=diffusion,
        lifetime=lifetime,
        recombination=recombination,
        gaussian=gaussian,
        initial_density=initial_density,
        initial_expression=initial_expression,
        kappa=kappa,
        nonlinear_iterations=nonlinear_iterations,
        nonlinear_tolerance=1.0e-10,
        nonlinear_relaxation=1.0,
        matc_keyword="MATC",  # codespell:ignore
    )


def _elmer_executable() -> str:
    elmer_home = os.environ.get("ELMER_HOME")
    if elmer_home:
        candidate = Path(elmer_home) / "bin" / "ElmerSolver"
        if candidate.is_file():
            return str(candidate)
    executable = shutil.which("ElmerSolver")
    if executable is None:
        raise RuntimeError(
            "ElmerSolver was not found. Set ELMER_HOME to an Elmer installation "
            "with the QuasiparticleDiffusion module, or leave "
            "QPDK_RUN_QPDIFF_SOLVE unset."
        )
    return executable


def run_case(
    *,
    nx: int,
    ny: int,
    dt: float,
    duration: float,
    output_interval: int,
    diffusion: float,
    lifetime: float | None,
    recombination: float | None,
    gaussian: bool,
    initial_density: float,
    kappa: float,
    nonlinear_iterations: int,
) -> dict[str, np.ndarray]:
    """Run one 2-D quasiparticle transient and return the sampled field."""
    n_steps = round(duration / dt)
    elmer = _elmer_executable()
    with tempfile.TemporaryDirectory(prefix="qpdk_qpdiff_") as tmp:
        root = Path(tmp)
        quad_mesh(root / "pad", PAD_LENGTH, PAD_WIDTH, nx, ny)
        if gaussian:
            cx = 0.5 * PAD_LENGTH
            cy = 0.5 * PAD_WIDTH
            expression = (
                f"{initial_density}*exp(-((tx(0)-{cx:.12e})^2+"
                f"(tx(1)-{cy:.12e})^2)/(2.0*{GAUSS_SIGMA:.12e}*{GAUSS_SIGMA:.12e}))"
            )
        else:
            expression = ""
        (root / "case.sif").write_text(
            make_sif(
                n_steps=n_steps,
                dt=dt,
                output_interval=output_interval,
                diffusion=diffusion,
                lifetime=lifetime,
                recombination=recombination,
                gaussian=gaussian,
                initial_density=initial_density,
                initial_expression=expression,
                kappa=kappa,
                nonlinear_iterations=nonlinear_iterations,
            ),
            encoding="utf-8",
        )
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        completed = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            [elmer, "case.sif"],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        log = completed.stdout + completed.stderr
        lower_log = log.lower()
        if (
            completed.returncode != 0
            or "error::" in lower_log
            or "fatal" in lower_log
            or "nonlinear iteration did not converge" in lower_log
            or "nonlinear iteration diverged" in lower_log
            or "unknown keyword" in lower_log
        ):
            raise RuntimeError(f"Elmer solve failed:\n{log[-3000:]}")
        version_match = re.search(r"Version:\s*([^\r\n]+)", log)
        elmer_version = version_match.group(1).strip() if version_match else "unknown"
        files = sorted(
            (root / "pad").glob("case_t*.vtu"),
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
        fields = []
        x_nodes = None
        y_nodes = None
        for path in files:
            mesh = meshio.read(path)
            if x_nodes is None:
                x_nodes = np.asarray(mesh.points[:, 0], dtype=float)
                y_nodes = np.asarray(mesh.points[:, 1], dtype=float)
            fields.append(
                np.asarray(mesh.point_data["quasiparticle density"][:, 0], dtype=float)
            )
        if x_nodes is None or y_nodes is None:
            raise RuntimeError("No VTU output files were written")
        grid_x = x_nodes.reshape(ny + 1, nx + 1)
        grid_y = y_nodes.reshape(ny + 1, nx + 1)
        expected_x = np.broadcast_to(
            np.linspace(0.0, PAD_LENGTH, nx + 1), (ny + 1, nx + 1)
        )
        expected_y = np.broadcast_to(
            np.linspace(0.0, PAD_WIDTH, ny + 1)[:, None], (ny + 1, nx + 1)
        )
        if not (np.allclose(grid_x, expected_x) and np.allclose(grid_y, expected_y)):
            raise RuntimeError(
                "Elmer output node order does not match the structured mesh"
            )
        return {
            "x": x_nodes,
            "y": y_nodes,
            "t": np.asarray(steps, dtype=float) * dt,
            "density": np.asarray(fields),
            "nx": np.array(nx),
            "ny": np.array(ny),
            "elmer_version": elmer_version,
        }


def _linear_case(
    *,
    nx: int,
    ny: int,
    dt: float,
    duration: float,
    output_interval: int,
) -> dict[str, np.ndarray]:
    """Run the Gaussian-injection linear diffusion/trapping case."""
    return run_case(
        nx=nx,
        ny=ny,
        dt=dt,
        duration=duration,
        output_interval=output_interval,
        diffusion=DIFFUSION,
        lifetime=None,
        recombination=None,
        gaussian=True,
        initial_density=XQP_PEAK,
        kappa=TRAP_COEFFICIENT,
        nonlinear_iterations=1,
    )


def simulate_all() -> dict[str, np.ndarray]:
    """Run both quasiparticle transient cases and return stored arrays."""
    linear = _linear_case(
        nx=26,
        ny=40,
        dt=LINEAR_DT,
        duration=LINEAR_DURATION,
        output_interval=LINEAR_OUTPUT_INTERVALS,
    )
    nonlinear = run_case(
        nx=10,
        ny=10,
        dt=NONLINEAR_DT,
        duration=NONLINEAR_DURATION,
        output_interval=NONLINEAR_OUTPUT_INTERVALS,
        diffusion=0.0,
        lifetime=1.0 / TRAPPING_RATE,
        recombination=RECOMBINATION_COEFFICIENT,
        gaussian=False,
        initial_density=NONLINEAR_X0,
        kappa=0.0,
        nonlinear_iterations=50,
    )
    refine_mesh = _linear_case(
        nx=REFINE_MESH[0],
        ny=REFINE_MESH[1],
        dt=LINEAR_DT,
        duration=REFINE_DURATION,
        output_interval=LINEAR_OUTPUT_INTERVALS,
    )
    refine_time = _linear_case(
        nx=26,
        ny=40,
        dt=REFINE_TIME_DT,
        duration=REFINE_DURATION,
        output_interval=2 * LINEAR_OUTPUT_INTERVALS,
    )

    def center(field: dict[str, np.ndarray], nx: int, ny: int) -> np.ndarray:
        return field["density"].reshape(len(field["t"]), -1)[
            :, (ny // 2) * (nx + 1) + nx // 2
        ]

    return {
        "t_linear_ns": linear["t"] * 1e9,
        "linear_density": linear["density"].reshape(
            -1, int(linear["ny"]) + 1, int(linear["nx"]) + 1
        ),
        "linear_center": center(linear, 26, 40),
        "linear_nx": linear["nx"],
        "linear_ny": linear["ny"],
        "t_nonlinear_ns": nonlinear["t"] * 1e9,
        "nonlinear_density": nonlinear["density"].mean(axis=1),
        "nonlinear_nx": nonlinear["nx"],
        "nonlinear_ny": nonlinear["ny"],
        "t_refine_mesh_ns": refine_mesh["t"] * 1e9,
        "refine_mesh_center": center(refine_mesh, *REFINE_MESH),
        "t_refine_time_ns": refine_time["t"] * 1e9,
        "refine_time_center": center(refine_time, 26, 40),
        "pad_length": np.array(PAD_LENGTH),
        "pad_width": np.array(PAD_WIDTH),
        "diffusion": np.array(DIFFUSION),
        "trapping_rate": np.array(TRAPPING_RATE),
        "trapping_velocity": np.array(TRAP_COEFFICIENT),
        "gauss_sigma": np.array(GAUSS_SIGMA),
        "xqp_peak": np.array(XQP_PEAK),
        "linear_dt": np.array(LINEAR_DT),
        "nonlinear_dt": np.array(NONLINEAR_DT),
        "nonlinear_x0": np.array(NONLINEAR_X0),
        "recombination_coefficient": np.array(RECOMBINATION_COEFFICIENT),
        "elmer_version": np.array(linear["elmer_version"]),
    }


def validate_saved_results(saved: dict[str, np.ndarray]) -> None:
    """Check that the stored archive matches the current geometry and parameters."""
    expected = {
        "pad_length": PAD_LENGTH,
        "pad_width": PAD_WIDTH,
        "diffusion": DIFFUSION,
        "trapping_rate": TRAPPING_RATE,
        "trapping_velocity": TRAP_COEFFICIENT,
        "gauss_sigma": GAUSS_SIGMA,
        "xqp_peak": XQP_PEAK,
        "linear_dt": LINEAR_DT,
        "nonlinear_dt": NONLINEAR_DT,
        "nonlinear_x0": NONLINEAR_X0,
        "recombination_coefficient": RECOMBINATION_COEFFICIENT,
        "linear_nx": 26,
        "linear_ny": 40,
        "nonlinear_nx": 10,
        "nonlinear_ny": 10,
    }
    missing = [key for key in expected if key not in saved]
    if missing:
        raise RuntimeError(
            "Saved results are missing metadata: "
            + ", ".join(missing)
            + ". Rerun with QPDK_RUN_QPDIFF_SOLVE=1."
        )
    mismatched = [
        key
        for key, value in expected.items()
        if not np.isclose(float(saved[key]), float(value), rtol=1e-12, atol=0.0)
    ]
    if mismatched:
        raise RuntimeError(
            "Saved results do not match the current notebook parameters: "
            + ", ".join(mismatched)
            + ". Rerun with QPDK_RUN_QPDIFF_SOLVE=1."
        )


if RUN_SOLVE:
    print("Running the Elmer quasiparticle cases...")
    results = simulate_all()
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(RESULTS_PATH, **results)
    print(f"Saved Elmer results to {RESULTS_PATH.relative_to(REPO_ROOT)}")
else:
    results = dict(np.load(RESULTS_PATH))
    validate_saved_results(results)
    print(f"Loaded saved Elmer results from {RESULTS_PATH.relative_to(REPO_ROOT)}")
    print(f"Stored Elmer version: {results['elmer_version']}")


# %% [markdown]
# ## Exact eigenmode solution
#
# For a uniform initial density the Robin problem is separable. For the
# Gaussian injection used here the even modes are
# $\phi_{mn}=\cos[k_{x,m}(x-L_x/2)]\cos[k_{y,n}(y-L_y/2)]$, and the centre
# density is
#
# $$
# x_{\text{qp}}(L_x/2,L_y/2,t)=
# \sum_{m,n} c_{mn} e^{-D(k_{x,m}^2+k_{y,n}^2)t},
# $$
#
# where $c_{mn}$ are projections of the initial Gaussian onto the modes.
# %% tags=["hide-input"]
def robin_wavenumbers(
    length: float, kappa: float, diffusion: float, nmax: int = 20
) -> np.ndarray:
    """Return the even Robin wavenumbers for a strip of width length."""
    roots = []
    hl = 0.5 * kappa * length / diffusion
    for m in range(nmax):
        lower = m * np.pi + 1.0e-10
        upper = (m + 0.5) * np.pi - 1.0e-10
        u = brentq(lambda value: value * np.tan(value) - hl, lower, upper)
        roots.append(2.0 * u / length)
    return np.asarray(roots)


def gaussian_projection(length: float, sigma: float, wavenumber: float) -> float:
    """Project a centred Gaussian onto one even cosine mode."""
    xs = np.linspace(0.0, length, 4001)
    centre = 0.5 * length
    gaussian = np.exp(-((xs - centre) ** 2) / (2.0 * sigma * sigma))
    mode = np.cos(wavenumber * (xs - centre))
    return float(np.trapezoid(gaussian * mode, xs) / np.trapezoid(mode * mode, xs))


def analytic_center(
    times: np.ndarray,
    *,
    length: float,
    width: float,
    sigma: float,
    diffusion: float,
    kappa: float,
    peak: float,
    nmax: int = 20,
) -> np.ndarray:
    """Return the exact centre density for a centred Gaussian initial state."""
    kx = robin_wavenumbers(length, kappa, diffusion, nmax)
    ky = robin_wavenumbers(width, kappa, diffusion, nmax)
    coeff_x = np.array([gaussian_projection(length, sigma, k) for k in kx])
    coeff_y = np.array([gaussian_projection(width, sigma, k) for k in ky])
    rates = diffusion * (kx[:, None] ** 2 + ky[None, :] ** 2)
    weights = peak * coeff_x[:, None] * coeff_y[None, :]
    return np.array(
        [float(np.sum(weights * np.exp(-rates * time))) for time in times],
        dtype=float,
    )


# %% [markdown]
# ## Linear diffusion with boundary trapping
#
# The Elmer mesh has 26 x 40 quadrilateral elements. The simulation advances with
# BDF1 time steps of 0.02 µs. The centre density is compared with the eigenmode
# series at every saved time.
# %% tags=["hide-input"]
t_linear = results["t_linear_ns"] * 1e-9
linear_density = results["linear_density"]
nx = int(results["linear_nx"])
ny = int(results["linear_ny"])
linear_center = np.asarray(results["linear_center"])
linear_analytic = analytic_center(
    t_linear,
    length=PAD_LENGTH,
    width=PAD_WIDTH,
    sigma=GAUSS_SIGMA,
    diffusion=DIFFUSION,
    kappa=TRAP_COEFFICIENT,
    peak=XQP_PEAK,
)
relative_error = linear_center / linear_analytic - 1.0
print(f"{'t (us)':>8} {'Elmer x_qp':>14} {'analytic x_qp':>14} {'rel':>10}")
for idx in range(0, len(t_linear), 2):
    print(
        f"{t_linear[idx] * 1e6:8.2f} {linear_center[idx]:14.6e} "
        f"{linear_analytic[idx]:14.6e} {relative_error[idx]:+10.2%}"
    )
print(
    f"Maximum relative error after t = 5 us: {np.max(np.abs(relative_error[t_linear > 5e-6])):.2%}"
)

refine_mesh_t = results["t_refine_mesh_ns"] * 1e-9
refine_mesh_center = np.asarray(results["refine_mesh_center"])
refine_mesh_analytic = analytic_center(
    refine_mesh_t,
    length=PAD_LENGTH,
    width=PAD_WIDTH,
    sigma=GAUSS_SIGMA,
    diffusion=DIFFUSION,
    kappa=TRAP_COEFFICIENT,
    peak=XQP_PEAK,
)
refine_time_t = results["t_refine_time_ns"] * 1e-9
refine_time_center = np.asarray(results["refine_time_center"])
refine_time_analytic = analytic_center(
    refine_time_t,
    length=PAD_LENGTH,
    width=PAD_WIDTH,
    sigma=GAUSS_SIGMA,
    diffusion=DIFFUSION,
    kappa=TRAP_COEFFICIENT,
    peak=XQP_PEAK,
)
print("Refinement checks at the pad centre:")
print(
    f"  mesh 26 x 40, dt = {LINEAR_DT * 1e9:.0f} ns: max error after 5 us = "
    f"{np.max(np.abs(relative_error[t_linear > 5e-6])):.3%}"
)
print(
    f"  mesh {REFINE_MESH[0]} x {REFINE_MESH[1]}, dt = {LINEAR_DT * 1e9:.0f} ns: max error after 5 us = "
    f"{np.max(np.abs(refine_mesh_center / refine_mesh_analytic - 1.0)[refine_mesh_t > 5e-6]):.3%}"
)
print(
    f"  mesh 26 x 40, dt = {REFINE_TIME_DT * 1e9:.0f} ns: max error after 5 us = "
    f"{np.max(np.abs(refine_time_center / refine_time_analytic - 1.0)[refine_time_t > 5e-6]):.3%}"
)

# %% [markdown]
# The centre density decays from the initial peak to about 1 % of its value after
# 60 µs. The pointwise centre value matches the analytic Robin eigenmode series to
# better than 0.1 % once the initial narrow Gaussian has relaxed. Refining the
# mesh to 40 x 64 elements changes the pointwise error to about 0.13 %, while
# halving the time step reduces it to 0.02 %. The spatial maps below show the
# broadening and boundary loss of the injected cloud.
# %% tags=["hide-input"]
x_um = (np.arange(nx + 1) * (PAD_LENGTH / nx)) * 1e6
y_um = (np.arange(ny + 1) * (PAD_WIDTH / ny)) * 1e6
snapshot_indices = [0, 2, 6, len(t_linear) - 1]
fig, axes = plt.subplots(2, 2, figsize=(7.6, 7.0), layout="constrained")
for axis, index in zip(axes.flat, snapshot_indices, strict=True):
    mesh = axis.pcolormesh(
        x_um,
        y_um,
        linear_density[index],
        shading="gouraud",
        rasterized=True,
        norm=matplotlib.colors.LogNorm(
            vmin=max(1e-9, linear_density[index].max() * 1e-3),
            vmax=linear_density[index].max(),
        ),
        cmap="magma",
    )
    axis.set_title(f"t = {t_linear[index] * 1e6:.1f} µs")
    axis.set_xlabel("x (µm)")
    axis.set_ylabel("y (µm)")
    axis.set_aspect("equal")
    fig.colorbar(mesh, ax=axis, label="$x_{\\mathrm{qp}}$")
fig.suptitle("Quasiparticle density in a QPDK transmon pad")
plt.show()

fig, axis = plt.subplots(figsize=(6.6, 4.2), layout="constrained")
axis.semilogy(
    t_linear * 1e6,
    linear_analytic,
    color="0.25",
    linewidth=1.5,
    label="analytic eigenmodes",
)
axis.semilogy(
    t_linear * 1e6,
    linear_center,
    linestyle="none",
    marker="o",
    markersize=4,
    color="C0",
    label="Elmer",
)
axis.set_xlabel("time (µs)")
axis.set_ylabel("$x_{\\mathrm{qp}}$ at pad centre")
axis.set_title("Diffusion and Robin trapping in a 250 x 400 µm pad")
axis.set_xlim(0, LINEAR_DURATION * 1e6)
axis.legend()
plt.show()


# %% [markdown]
# ## Uniform nonlinear recombination
#
# With $D=0$ and a uniform initial density the spatial field remains uniform. The
# exact solution of $\dot{x}_{\text{qp}}=-s x_{\text{qp}}-r x_{\text{qp}}^2$ is
#
# $$
# x_{\text{qp}}(t)=\frac{x_0 e^{-st}}
# {1+(r x_0/s)(1-e^{-st})}.
# $$
#
# The high initial density $x_0=10^{-2}$ is chosen to make recombination
# comparable to trapping; the default peak in the diffusion case above is much
# smaller and in the linear regime. The error against the continuous logistic
# curve is dominated by BDF1 time discretization; the comparison against the
# discrete BDF1 recurrence isolates the nonlinear solver.
# %% tags=["hide-input"]
def logistic_bdf1(
    times: np.ndarray, x0: float, s: float, r: float, dt: float
) -> np.ndarray:
    """Return the BDF1 discrete solution of dx/dt = -s x - r x^2."""
    targets = np.rint(times / dt).astype(int)
    values = []
    n_val = x0
    target_index = 0
    for step in range(1, int(targets[-1]) + 1):
        b = 1.0 + s * dt
        n_val = (-b + np.sqrt(b * b + 4.0 * r * dt * n_val)) / (2.0 * r * dt)
        if step == targets[target_index]:
            values.append(n_val)
            target_index += 1
            if target_index == len(targets):
                break
    return np.asarray(values)


t_nonlinear = results["t_nonlinear_ns"] * 1e-9
nonlinear_density = results["nonlinear_density"]
s_trap = TRAPPING_RATE
r_rec = RECOMBINATION_COEFFICIENT
x0 = NONLINEAR_X0
nonlinear_analytic = (
    x0
    * np.exp(-s_trap * t_nonlinear)
    / (1.0 + (r_rec * x0 / s_trap) * (1.0 - np.exp(-s_trap * t_nonlinear)))
)
nonlinear_bdf1 = logistic_bdf1(t_nonlinear, x0, s_trap, r_rec, NONLINEAR_DT)
linear_reference = x0 * np.exp(-s_trap * t_nonlinear)
print(f"{'t (us)':>8} {'Elmer x_qp':>14} {'logistic':>14} {'BDF1':>14} {'linear':>14}")
for idx in range(0, len(t_nonlinear), max(1, len(t_nonlinear) // 6)):
    print(
        f"{t_nonlinear[idx] * 1e6:8.2f} {nonlinear_density[idx]:14.6e} "
        f"{nonlinear_analytic[idx]:14.6e} {nonlinear_bdf1[idx]:14.6e} "
        f"{linear_reference[idx]:14.6e}"
    )
print(
    "Maximum nonlinear error against continuous logistic: "
    f"{np.max(np.abs(nonlinear_density / nonlinear_analytic - 1.0)):.2%}"
)
print(
    "Maximum nonlinear error against BDF1 discrete solution: "
    f"{np.max(np.abs(nonlinear_density / nonlinear_bdf1 - 1.0)):.2e}"
)

fig, axis = plt.subplots(figsize=(6.6, 4.2), layout="constrained")
axis.semilogy(
    t_nonlinear * 1e6,
    linear_reference,
    color="0.55",
    linestyle="--",
    label="linear trapping only",
)
axis.semilogy(
    t_nonlinear * 1e6,
    nonlinear_analytic,
    color="0.25",
    linewidth=1.5,
    label="logistic analytic",
)
axis.semilogy(
    t_nonlinear * 1e6,
    nonlinear_density,
    linestyle="none",
    marker="o",
    markersize=4,
    color="C1",
    label="Elmer",
)
axis.set_xlabel("time (µs)")
axis.set_ylabel("$x_{\\mathrm{qp}}$")
axis.set_title("Uniform nonlinear recombination")
axis.set_xlim(0, NONLINEAR_DURATION * 1e6)
axis.legend()
plt.show()

# %% [markdown]
# ## Limits and outlook
#
# The model treats a single local-equilibrium quasiparticle density with
# constant effective diffusion, recombination, and trapping coefficients. It
# does not resolve the energy distribution, phonon coupling, gap suppression, or
# the Josephson junction tunneling rate. The Robin trapping coefficient is
# obtained by matching the uniform-mode trapping rate $s$ to a perimeter sink,
# $\kappa=sA/P$, so it represents a uniformly distributed perimeter sink rather
# than a specific vortex or normal-metal trap geometry. The nonlinear case is a
# numerical check at a high illustrative density. The diffusion case uses the
# aluminium film diffusion constant and recombination coefficient from
# [Wang et al. (2014)](https://doi.org/10.1038/ncomms6836), and the trapping
# rate and injection peak from
# [Yelton et al. (2024)](https://arxiv.org/abs/2402.15471). Zgirski et al.
# (2020) measured a larger $D$ in an aluminium nanowire; this notebook uses the
# film value, so the diffusion coefficient remains a material-dependent input.
#
# ## References
#
# - C. Wang et al., "Measurement and control of quasiparticle dynamics in a
#   superconducting qubit," *Nature Communications* **5**, 5836 (2014),
#   [doi:10.1038/ncomms6836](https://doi.org/10.1038/ncomms6836),
#   [arXiv:1406.7300](https://arxiv.org/abs/1406.7300).
# - M. Zgirski et al., "Heat hunting in a freezer: direct measurement of
#   quasiparticle diffusion in a superconducting nanowire," *Physical Review
#   Applied* **14**, 044024 (2020),
#   [doi:10.1103/PhysRevApplied.14.044024](https://doi.org/10.1103/PhysRevApplied.14.044024),
#   [arXiv:1911.02434](https://arxiv.org/abs/1911.02434).
# - E. Yelton et al., "Modeling phonon-mediated quasiparticle poisoning in
#   superconducting qubit arrays," [arXiv:2402.15471](https://arxiv.org/abs/2402.15471)
#   (2024).
# - J. M. Martinis, M. Ansmann, and J. Aumentado, "Energy decay in
#   superconducting Josephson-junction qubits from nonequilibrium quasiparticle
#   excitations," *Physical Review Letters* **103**, 097002 (2009),
#   [doi:10.1103/PhysRevLett.103.097002](https://doi.org/10.1103/PhysRevLett.103.097002).
# - R. Barends et al., "Quasiparticle relaxation in optically excited high-Q
#   superconducting resonators," *Physical Review Letters* **100**, 257002
#   (2008), [doi:10.1103/PhysRevLett.100.257002](https://doi.org/10.1103/PhysRevLett.100.257002).
# - S. B. Kaplan et al., "Quasiparticle and phonon lifetimes in superconductors,"
#   *Physical Review B* **14**, 4854 (1976),
#   [doi:10.1103/PhysRevB.14.4854](https://doi.org/10.1103/PhysRevB.14.4854).
# - A. Rothwarf and B. N. Taylor, "Measurement of recombination lifetimes in
#   superconductors," *Physical Review Letters* **19**, 27 (1967),
#   [doi:10.1103/PhysRevLett.19.27](https://doi.org/10.1103/PhysRevLett.19.27).
# - R.-P. Riwar et al., "Normal-metal quasiparticle traps for superconducting
#   qubits," [arXiv:1606.04591](https://arxiv.org/abs/1606.04591) (2016).
