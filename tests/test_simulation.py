"""Tests for the qpdk.simulation FEM helpers."""

import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tomllib
from contextlib import suppress
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Protocol, cast

import cloudpickle
import gdsfactory as gf
import pytest
from gdsfactory._gdsf import kernel

from qpdk.cells import (
    coupler_straight,
    double_pad_transmon_with_bbox,
    flipmon_with_bbox,
    tsv_transition_double_sided,
    xmon_transmon,
)
from qpdk.simulation import (
    FEM_LAYERS,
    FLIP_CHIP_FEM_LAYERS,
    RAY_PORT,
    TSV_FEM_LAYERS,
    SlurmCluster,
    SlurmJobError,
    cluster as cluster_module,
    flip_chip_stack,
    palace_run as palace_module,
    single_chip_stack,
    study as study_module,
    to_fem_regions,
    to_flip_chip_regions,
    to_tsv_regions,
    trial as worker,
    tsv_stack,
)
from qpdk.simulation.palace_run import (
    _slurm_mpi_launcher,
    add_domain_energy_postprocessing,
    align_junction_port,
    domain_loss_tangents,
    palace_command,
    verify_lumped_port_sheet,
    verify_port_connectivity,
)
from qpdk.simulation.trial import _summarise, main as run_trial, result_path
from qpdk.tech import LAYER, Chip


class _LayerMapItems(Protocol):
    """Runtime interface of the gdsfactory 10 layer map used by these tests."""

    def items(self) -> list[tuple[str, tuple[int, int]]]:
        """Return each layer name with its (layer, datatype) tuple."""
        ...


def _layer(layer: gf.typings.LayerSpec) -> tuple[int, int]:
    """Resolve a QPDK layer specification to a GDS layer and datatype tuple."""
    return gf.get_layer_tuple(layer)


def _box_region(x0: int, y0: int, x1: int, y1: int) -> kernel.Region:
    """Return a box region from database-unit bounds."""
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    return kernel.Region([kernel.Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])])


def _region(
    component: gf.Component, layer: tuple[int, int], *, merge: bool = True
) -> kernel.Region:
    """Return a component's flattened geometry on a layer as a kernel region."""
    dbu = float(component.kcl.dbu)
    region = kernel.Region()
    polygons = component.get_polygons(merge=False, by="tuple", layers=[layer]).get(
        layer, []
    )
    for polygon in polygons:
        points = [(round(float(x) / dbu), round(float(y) / dbu)) for x, y in polygon]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        if len(points) >= 3:
            region.insert(kernel.Polygon(points))
    return region.merged() if merge else region


def _add_rectangle(
    component: gf.Component,
    layer: tuple[int, int],
    box: tuple[float, float, float, float],
) -> None:
    """Add a micrometre box as a rectangle on a layer."""
    x0, y0, x1, y1 = box
    component.add_rectangle(layer, min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def _add_enlarged_rectangle(
    component: gf.Component, layer: tuple[int, int], dx: float, dy: float
) -> None:
    """Add a rectangle around the component bounds enlarged by margins."""
    box = component.dbbox()
    component.add_rectangle(
        layer, box.left - dx, box.bottom - dy, box.right + dx, box.top + dy
    )


def _replace_port(
    component: gf.Component,
    name: str,
    *,
    center: tuple[float, float] | None = None,
    orientation: float | None = None,
) -> None:
    """Replace a component port with one having an updated center or orientation."""
    port = component.ports[name]
    updated = gf.Port(
        name=port.name,
        port=port,
        center=center,
        orientation=orientation,
    )
    others = [other for other in component.ports if other.name != name]
    component.clear_ports()
    for other in others:
        component.add_port(name=other.name, port=other)
    component.add_port(name=name, port=updated)


def _sim_layout() -> gf.Component:
    """Return a small layout with a simulation area and feed ports."""

    @gf.cell
    def _layout() -> gf.Component:
        """Return a coupler straight with a simulation area around it."""
        c = gf.Component()
        ref = c << coupler_straight(gap=16.0, length=100.0)
        c.add_ports(ref.ports)
        _add_enlarged_rectangle(c, _layer(LAYER.SIM_AREA), 10, 10)
        return c

    return _layout()


BUMP_RADIUS = 7.5  # µm, matches the cell's own indium bump


def _bump(x: float, y: float) -> list[tuple[float, float]]:
    """Return a circular bump polygon of the standard radius at (x, y)."""
    return [
        (
            x + BUMP_RADIUS * math.cos(2 * math.pi * i / 64),
            y + BUMP_RADIUS * math.sin(2 * math.pi * i / 64),
        )
        for i in range(64)
    ]


def _flip_chip_layout() -> gf.Component:
    """Return a flipmon layout with corner ground bumps and a simulation area."""

    @gf.cell
    def _flipmon_layout() -> gf.Component:
        """Return a flipmon with corner bumps inside a simulation area."""
        c = gf.Component()
        ref = c << flipmon_with_bbox()
        c.add_ports(ref.ports)
        # Corner bumps tie the two chips' ground planes into a single node.
        for x, y in ((-150, -150), (150, -150), (-150, 150), (150, 150)):
            c.add_polygon(_bump(x, y), layer=_layer(LAYER.IND))
        _add_enlarged_rectangle(c, _layer(LAYER.SIM_AREA), 10, 10)
        return c

    return _flipmon_layout()


def test_to_fem_regions_ports_and_layers():
    """Check the converted component keeps its ports and populates every region."""
    c = to_fem_regions(_sim_layout())

    assert sorted(p.name for p in c.ports) == ["o1", "o2", "o3", "o4"]
    for name, layer in FEM_LAYERS.items():
        assert not _region(c, layer).is_empty(), f"{name} empty"


def test_to_fem_regions_conductor_excludes_etch():
    """Check the conductor is the simulation area minus the etch mask."""
    component = _sim_layout()
    c = to_fem_regions(component)

    etch = _region(component, _layer(LAYER.M1_ETCH))
    conductor = _region(c, FEM_LAYERS["SUPERCONDUCTOR"])
    sim_area = _region(c, FEM_LAYERS["SUBSTRATE"])
    assert (conductor & etch).is_empty()
    assert not conductor.is_empty()
    assert conductor.area() < sim_area.area()


def test_to_fem_regions_draw_bridges_etched_gap():
    """Check an additive draw shape punches through the etched gap."""
    component = gf.Component()
    _add_rectangle(component, _layer(LAYER.SIM_AREA), (0, 0, 100, 100))
    _add_rectangle(component, _layer(LAYER.M1_ETCH), (48, 0, 52, 100))
    _add_rectangle(component, _layer(LAYER.M1_DRAW), (45, 48, 55, 52))

    converted = to_fem_regions(component)
    conductor = _region(converted, FEM_LAYERS["SUPERCONDUCTOR"])

    assert conductor.count() == 1
    assert (conductor & _box_region(49000, 49000, 51000, 51000)).area() > 0
    assert (conductor & _box_region(49000, 10000, 51000, 20000)).is_empty()
    assert not _region(component, _layer(LAYER.M1_DRAW)).is_empty()


def test_to_fem_regions_preserves_conductor_holes():
    """Check a conductor hole survives conversion as polygon topology."""
    component = gf.Component()
    _add_rectangle(component, _layer(LAYER.SIM_AREA), (0, 0, 100, 100))
    _add_rectangle(component, _layer(LAYER.M1_ETCH), (20, 20, 80, 80))
    _add_rectangle(component, _layer(LAYER.M1_DRAW), (30, 30, 70, 70))

    converted = to_fem_regions(component)
    contours = converted.polygon_contours(FEM_LAYERS["SUPERCONDUCTOR"])
    assert sorted(len(contour.holes) for contour in contours) == [0, 1]


def _require_gsim() -> None:
    """Skip unless gsim imports; gmsh can raise OSError, not just ImportError."""
    try:
        importlib.import_module("gsim")
    except (ImportError, OSError):
        pytest.skip("gsim unavailable (missing package or GL system libraries)")


def test_single_chip_stack_matches_material_properties():
    """Check the single-chip stack uses the QPDK silicon properties."""
    _require_gsim()

    stack = single_chip_stack(substrate_thickness=200.0, vacuum_thickness=100.0)
    assert stack.layers["SUBSTRATE"].zmax == pytest.approx(200.0)
    assert stack.layers["VACUUM"].zmax == pytest.approx(300.0)
    assert stack.layers["SUPERCONDUCTOR"].thickness == 0
    assert stack.materials["qpdk-silicon"]["permittivity"] == pytest.approx(11.45)
    assert stack.materials["qpdk-silicon"]["loss_tangent"] == pytest.approx(2.7e-6)


def test_layer_stacks_without_optional_gsim(monkeypatch):
    """Check both exported stacks when gsim's native libraries are missing."""
    gsim = ModuleType("gsim")
    common = ModuleType("gsim.common")
    stack_module = ModuleType("gsim.common.stack")
    materials = ModuleType("gsim.common.stack.materials")

    class Layer(SimpleNamespace):
        """Minimal stand-in for gsim's Layer record."""

    class LayerStack:
        """Minimal stand-in for gsim's LayerStack container."""

        def __init__(self, pdk_name):
            """Initialize an empty stack for the named PDK."""
            self.pdk_name = pdk_name
            self.layers = {}
            self.materials = {}

    stack_module.__dict__.update(Layer=Layer, LayerStack=LayerStack)
    materials.__dict__["MATERIALS_DB"] = {
        "vacuum": SimpleNamespace(to_dict=lambda: {"permittivity": 1.0})
    }
    for name, module in (
        ("gsim", gsim),
        ("gsim.common", common),
        ("gsim.common.stack", stack_module),
        ("gsim.common.stack.materials", materials),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    stack = single_chip_stack(substrate_thickness=200.0, vacuum_thickness=100.0)
    assert stack.pdk_name == "qpdk"
    assert stack.layers["SUBSTRATE"].gds_layer == FEM_LAYERS["SUBSTRATE"]
    assert stack.layers["SUBSTRATE"].zmax == pytest.approx(200.0)
    assert stack.layers["SUPERCONDUCTOR"].zmin == pytest.approx(200.0)
    assert stack.layers["SUPERCONDUCTOR"].zmax == pytest.approx(200.0)
    assert stack.layers["VACUUM"].zmax == pytest.approx(300.0)
    assert stack.materials["qpdk-silicon"] == {
        "permittivity": pytest.approx(11.45),
        "loss_tangent": pytest.approx(2.7e-6),
    }
    assert stack.materials["vacuum"] == {"permittivity": 1.0}

    flip_stack = flip_chip_stack(substrate_thickness=200.0, bump_thickness=10.0)
    assert flip_stack.layers["SUBSTRATE"].zmin == pytest.approx(-200.0)
    assert flip_stack.layers["VACUUM"].zmax == pytest.approx(10.0)
    assert flip_stack.layers["BUMP"].thickness == pytest.approx(10.0)
    assert flip_stack.layers["M2"].zmin == pytest.approx(10.0)
    assert flip_stack.layers["SUBSTRATE_TOP"].zmax == pytest.approx(210.0)
    assert flip_stack.layers["SUBSTRATE_TOP"].material == "qpdk-silicon"
    assert flip_stack.materials["qpdk-indium"]["conductivity"] == pytest.approx(1.16e7)


def test_to_fem_regions_requires_sim_area():
    """A component without SIM_AREA must fail loudly, not model empty space."""
    with pytest.raises(ValueError, match="SIM_AREA"):
        to_fem_regions(coupler_straight(gap=16.0, length=100.0))


def test_to_fem_regions_rejects_fully_etched_area():
    """Check a simulation area that is fully etched away is rejected."""
    component = gf.Component()
    for layer in (LAYER.SIM_AREA, LAYER.M1_ETCH):
        _add_rectangle(component, _layer(layer), (0, 0, 100, 100))

    with pytest.raises(ValueError, match="fully etched away"):
        to_fem_regions(component)


@pytest.mark.parametrize(
    "fem_layers",
    [
        pytest.param(FEM_LAYERS, id="single_chip"),
        pytest.param(FLIP_CHIP_FEM_LAYERS, id="flip_chip"),
        pytest.param(TSV_FEM_LAYERS, id="tsv"),
    ],
)
def test_fem_layers_do_not_collide_with_mask_layers(fem_layers):
    """FEM regions must not land on real mask layers."""
    layer_map = cast(_LayerMapItems, LAYER)
    mask_layers = {tuple(layer) for layer in dict(layer_map.items()).values()}
    assert mask_layers, "no mask layers found; the check would be vacuous"
    for name, layer in fem_layers.items():
        assert layer not in mask_layers, f"{name} collides with a mask layer"


def test_to_flip_chip_regions_topology():
    """Check both chips convert to the expected islands, bumps and ports."""
    c = to_flip_chip_regions(_flip_chip_layout())

    assert sorted(p.name for p in c.ports) == [
        "center",
        "inner_ring_near_junction",
        "junction",
        "outer_ring_near_junction",
        "outer_ring_outside",
    ]
    regions = {name: _region(c, layer) for name, layer in FLIP_CHIP_FEM_LAYERS.items()}
    # Both chips follow the subtractive convention inside their etched
    # bounding circles, so each metal splits into isolated islands plus
    # the surrounding ground plane.
    assert len(regions["M1"]) == 3  # ground plane, outer ring, inner circle
    assert len(regions["M2"]) == 2  # ground plane, top circle

    def islands(region: kernel.Region) -> kernel.Region:
        """Return the isolated islands (everything but the ground frame)."""
        ground = max(region.each(), key=lambda poly: poly.area())
        return region - kernel.Region([ground])

    # The center bump must bridge the two isolated islands (the inner
    # circle on M1 and the top circle on M2), not merely land anywhere on
    # the near-ubiquitous ground planes.
    dbu = c.kcl.dbu
    center_bump = _box_region(
        round(-8 / dbu), round(-8 / dbu), round(8 / dbu), round(8 / dbu)
    )
    assert not (center_bump & islands(regions["M1"])).is_empty()
    assert not (center_bump & islands(regions["M2"])).is_empty()
    # Every bump must land on conductor of both chips to actually connect.
    assert (regions["BUMP"] - regions["M1"]).is_empty()
    assert (regions["BUMP"] - regions["M2"]).is_empty()


def test_to_flip_chip_regions_requires_sim_area():
    """Check a flip-chip conversion without a simulation area fails."""
    with pytest.raises(ValueError, match="no SIM_AREA"):
        to_flip_chip_regions(flipmon_with_bbox())


def test_to_flip_chip_regions_requires_both_metal_levels():
    """Check a missing M2 level is reported by name."""
    component = gf.Component()
    _add_rectangle(component, _layer(LAYER.SIM_AREA), (0, 0, 100, 100))
    _add_rectangle(component, _layer(LAYER.M1_ETCH), (40, 40, 60, 60))
    with pytest.raises(ValueError, match="metal level M2"):
        to_flip_chip_regions(component)


def test_to_flip_chip_regions_requires_bumps():
    """Check a flip-chip layout without indium bumps fails."""
    component = gf.Component()
    _add_rectangle(component, _layer(LAYER.SIM_AREA), (0, 0, 100, 100))
    for layer in (LAYER.M1_ETCH, LAYER.M2_ETCH):
        _add_rectangle(component, _layer(layer), (40, 40, 60, 60))
    with pytest.raises(ValueError, match="no indium bumps"):
        to_flip_chip_regions(component)


def test_to_flip_chip_regions_bump_off_metal_detected():
    """A bump in the etched lead gap is visible in the converted regions.

    The topology test asserts every bump lands on conductor of both chips;
    this is the negative case proving that assertion has teeth: a bump
    placed in the etched junction gap (no bottom-chip metal under it — the
    M2 top circle above does not help) shows up outside the M1 conductor.
    """

    @gf.cell
    def _bad_bump_layout() -> gf.Component:
        """Return a flipmon layout with one bump in the etched lead gap."""
        c = gf.Component()
        ref = c << flipmon_with_bbox()
        c.add_ports(ref.ports)
        # In the 12 um etched lead gap between the inner circle and the ring.
        c.add_polygon(_bump(66.0, 0.0), layer=_layer(LAYER.IND))
        _add_enlarged_rectangle(c, _layer(LAYER.SIM_AREA), 10, 10)
        return c

    c = to_flip_chip_regions(_bad_bump_layout())
    bumps = _region(c, FLIP_CHIP_FEM_LAYERS["BUMP"])
    m1 = _region(c, FLIP_CHIP_FEM_LAYERS["M1"])
    assert not (bumps - m1).is_empty(), "off-metal bump not detected"


def test_flip_chip_stack_matches_conventions():
    """Check the flip-chip stack places both chips and conductive bumps."""
    _require_gsim()

    stack = flip_chip_stack(substrate_thickness=200.0, bump_thickness=10.0)
    assert stack.layers["SUBSTRATE"].zmin == pytest.approx(-200.0)
    assert stack.layers["M1"].zmax == pytest.approx(0.0)
    assert stack.layers["VACUUM"].zmax == pytest.approx(10.0)
    assert stack.layers["M2"].zmin == pytest.approx(10.0)
    assert stack.layers["SUBSTRATE_TOP"].zmax == pytest.approx(210.0)
    assert stack.layers["BUMP"].layer_type == "via"
    # The bump must be a real 3-D volume spanning the gap: a zero-height via
    # would degrade to a 2-D PEC sheet and connect nothing.
    assert stack.layers["BUMP"].zmin == pytest.approx(0.0)
    assert stack.layers["BUMP"].zmax == pytest.approx(10.0)
    assert stack.layers["BUMP"].thickness > 0
    # Every layer's material must resolve in the stack's own materials dict;
    # gsim has no builtin fallback and silently emits Permittivity 1.0 for
    # unknown materials (this caught the top substrate modeled as vacuum).
    stack.validate_stack()
    # Without a conductivity gsim demotes each bump to a 2-D PEC sheet at
    # its base, so the two chips would no longer connect.
    assert stack.materials["qpdk-indium"]["conductivity"] > 0.0
    assert stack.materials["qpdk-silicon"]["permittivity"] == pytest.approx(11.45)


def test_slurm_cluster_ray_script_requests_the_allocation():
    """Check the Ray allocation script requests nodes, cores and memory."""
    cluster = SlurmCluster(
        partition="batch-a,batch-b",
        nodes=3,
        cores_per_node=32,
        solver_cores=8,
        mem_per_node="96G",
        account="proj",
    )
    script = cluster.sbatch_script("python driver.py")

    assert "#SBATCH --partition=batch-a,batch-b" in script
    assert "#SBATCH --account=proj" in script
    assert "#SBATCH --nodes=3" in script
    # One task per node: that is what starts one Ray daemon per node.
    assert "#SBATCH --ntasks-per-node=1" in script
    assert "#SBATCH --cpus-per-task=32" in script
    # Slurm sites default to a few hundred MB per core, so memory is required.
    assert "#SBATCH --mem=96G" in script


def test_slurm_cluster_script_starts_head_then_workers():
    """Check the Ray script starts the head before the workers join."""
    cluster = SlurmCluster(nodes=2, cores_per_node=16, solver_cores=4)
    script = cluster.sbatch_script("python driver.py")

    assert script.startswith("#!/bin/bash")
    # The head must come up before the workers can join it.
    assert (
        script.index("ray start --head")
        < script.index("ray status > /dev/null")
        < script.index("ray start --address")
    )
    assert f"${RAY_PORT}" not in script  # formatted, not left as a template
    assert f":{RAY_PORT}" in script
    assert script.index("ray start --address") < script.index("ray.nodes()")
    assert script.index("ray.nodes()") < script.index("python driver.py")
    assert "Ray workers did not join the allocation" in script
    # A process pool that inherits BLAS threads would thrash a shared node.
    assert "OMP_NUM_THREADS=1" in script
    # Slurm runs a spool copy, so the submit directory has to be resolved.
    assert "SLURM_SUBMIT_DIR" in script


def test_slurm_cluster_single_node_has_no_worker_step():
    """Check a single-node allocation skips the worker join step."""
    script = SlurmCluster(nodes=1).sbatch_script("true")
    assert "ray start --head" in script
    assert "ray start --address" not in script
    assert "ray.nodes()) >= 1" in script


def test_slurm_cluster_rejects_unschedulable_request():
    """Check a request with more solver cores than node cores fails."""
    with pytest.raises(ValueError, match="no trial could ever run"):
        SlurmCluster(cores_per_node=4, solver_cores=8)


def test_slurm_log_path_is_absolute_and_created(tmp_path, monkeypatch):
    """Check task scripts write to an absolute log directory and create it."""
    monkeypatch.chdir(tmp_path)
    cluster = SlurmCluster(log_dir="logs")
    script = cluster.write_task_script(tmp_path / "jobs" / "trial.sbatch", "true")

    assert str(tmp_path / "logs") in script.read_text()
    assert (tmp_path / "logs").is_dir()


def test_domain_loss_tangents_follow_attribute_order(tmp_path):
    """Gsim emits materials out of attribute order; the lookup must sort."""
    # Materials deliberately listed with the silicon first, the way the mesh
    # generator produced them, against attributes 2 and 1 respectively.
    (tmp_path / "config.json").write_text(
        json.dumps({
            "Domains": {
                "Materials": [
                    {"Attributes": [2], "Permittivity": 11.45, "LossTan": 2.7e-6},
                    {"Attributes": [1], "Permittivity": 1.0, "LossTan": 0.0},
                ],
                "Postprocessing": {"Energy": [], "Probe": []},
            }
        })
    )

    assert add_domain_energy_postprocessing(tmp_path) == [1, 2]
    # Index 1 is the vacuum (attribute 1), index 2 the lossy silicon.
    assert domain_loss_tangents(tmp_path) == {1: 0.0, 2: 2.7e-6}

    config = json.loads((tmp_path / "config.json").read_text())
    assert config["Domains"]["Postprocessing"]["Energy"] == [
        {"Attributes": [1], "Index": 1},
        {"Attributes": [2], "Index": 2},
    ]


def test_slurm_task_script_solves_one_trial():
    """Check one task script submission solves one trial MPI job."""
    cluster = SlurmCluster(
        partition="batch-a,batch-b",
        cores_per_node=40,
        solver_cores=8,
        mem_per_task="24G",
        job_name="qpdk-trial",
    )
    script = cluster.task_sbatch_script('python -m qpdk.simulation.trial "$1"')

    assert "#SBATCH --nodes=1" in script
    assert "#SBATCH --ntasks-per-node=8" in script
    assert "#SBATCH --cpus-per-task=1" in script
    assert "#SBATCH --mem=24G" in script
    assert "QPDK_MPI_NODES=1" in script
    # One job per trial, so no array indexing and a plain per-job log name.
    assert "--array" not in script
    assert "%j.out" in script
    # Slurm forwards the arguments after the script name, so one script serves
    # every trial and only its parameter file differs.
    assert '"$1"' in script
    assert "OMP_NUM_THREADS=1" in script


def test_slurm_task_script_splits_a_trial_across_nodes():
    """Check a trial can spread ranks over several allocation nodes."""
    cluster = SlurmCluster(solver_cores=8, trial_nodes=2, mem_per_task="32G")
    script = cluster.task_sbatch_script("true")

    assert "#SBATCH --nodes=2" in script
    assert "#SBATCH --ntasks-per-node=4" in script
    assert "#SBATCH --mem=32G" in script
    assert "QPDK_MPI_NODES=2" in script
    larger_trial = SlurmCluster(cores_per_node=8, solver_cores=24, trial_nodes=3)
    assert "#SBATCH --ntasks-per-node=8" in larger_trial.task_sbatch_script("true")
    with pytest.raises(ValueError, match="Ray keeps a trial on one node"):
        larger_trial.sbatch_script("true")
    with pytest.raises(ValueError, match="divisible"):
        SlurmCluster(solver_cores=8, trial_nodes=3)


def test_driver_script_is_one_core_and_outlives_the_study():
    """Check the driver job gets one core and its own time limit."""
    cluster = SlurmCluster(solver_cores=8, driver_time_limit="12:00:00")
    script = cluster.driver_sbatch_script("python driver.py")

    assert "#SBATCH --cpus-per-task=1" in script
    assert "#SBATCH --time=12:00:00" in script
    assert "#SBATCH --mem=2G" in script
    # The driver is not an array, and its log is not per-task.
    assert "--array" not in script
    assert "%A" not in script
    assert "python driver.py" in script


def test_slurm_scripts_survive_a_missing_submit_dir():
    """Slurm does not set SLURM_SUBMIT_DIR for jobs submitted from a compute node.

    A plain `cd "$SLURM_SUBMIT_DIR"` then quietly leaves the job in $HOME, so
    every script falls back to the working directory instead.
    """
    cluster = SlurmCluster(nodes=2, cores_per_node=16, solver_cores=4)

    for script in (
        cluster.task_sbatch_script("true"),
        cluster.driver_sbatch_script("true"),
        cluster.sbatch_script("true"),
    ):
        assert 'cd "${SLURM_SUBMIT_DIR:-$PWD}"' in script


def test_slurm_submit_reports_the_job_id(monkeypatch):
    """Check submitting a script parses and returns the Slurm job id."""
    captured = {}

    class Result:
        """Minimal completed subprocess result."""

        returncode = 0
        stdout = "Submitted batch job 20386936\n"
        stderr = ""

    def fake_run(command, **_kwargs):
        """Record the submit command and return the canned result."""
        captured["command"] = command
        return Result()

    monkeypatch.setattr(cluster_module.subprocess, "run", fake_run)
    assert cluster_module.submit("run.sbatch") == "20386936"
    assert captured["command"] == ["sbatch", "run.sbatch"]


def test_slurm_submit_raises_on_failure(monkeypatch):
    """Check a failed submission reports the controller error."""

    class Result:
        """Minimal failed subprocess result."""

        returncode = 1
        stdout = ""
        stderr = "Invalid account"

    monkeypatch.setattr(cluster_module.subprocess, "run", lambda *_, **__: Result())
    with pytest.raises(SlurmJobError, match="Invalid account"):
        cluster_module.submit("run.sbatch")


@pytest.mark.parametrize("stdout", ["", "Submitted batch job", "warning: retry later"])
def test_slurm_submit_rejects_missing_job_id(monkeypatch, stdout):
    """Check a submission reply without a job id is rejected."""

    class Result:
        """Minimal successful subprocess result with canned stdout."""

        returncode = 0
        stderr = ""

    Result.stdout = stdout
    monkeypatch.setattr(cluster_module.subprocess, "run", lambda *_, **__: Result())
    with pytest.raises(SlurmJobError, match="no job id"):
        cluster_module.submit("run.sbatch")


def test_slurm_submit_uses_numeric_id_for_federated_job(monkeypatch):
    """Check a federated job id is reduced to its numeric part."""

    class Result:
        """Minimal successful subprocess result for a federated cluster."""

        returncode = 0
        stdout = "Submitted batch job 12345;cluster\n"
        stderr = ""

    monkeypatch.setattr(cluster_module.subprocess, "run", lambda *_, **__: Result())
    assert cluster_module.submit("run.sbatch") == "12345"


def test_slurm_wait_ignores_a_single_queue_miss(monkeypatch):
    """A just-submitted job can be briefly absent from squeue."""
    states = iter(["RUNNING", None, "RUNNING", None, None])
    monkeypatch.setattr(cluster_module, "job_state", lambda _job_id: next(states))
    monkeypatch.setattr(cluster_module.time, "sleep", lambda *_: None)

    # Three real states means it must not have returned on the first miss.
    cluster_module.wait("1", poll_seconds=0)
    assert next(states, "exhausted") == "exhausted"


def test_slurm_wait_resets_completion_after_query_failure(monkeypatch):
    """Check a controller outage restarts the wait completion count."""
    states = iter([None, SlurmJobError("outage"), None, "RUNNING", None, None])

    def job_state(_job_id):
        """Yield the next scripted queue state or raise its outage."""
        state = next(states)
        if isinstance(state, Exception):
            raise state
        return state

    monkeypatch.setattr(cluster_module, "job_state", job_state)
    monkeypatch.setattr(cluster_module.time, "sleep", lambda *_: None)
    cluster_module.wait("1", poll_seconds=0)
    assert next(states, "exhausted") == "exhausted"


def test_slurm_job_state_distinguishes_controller_failure_from_completed_job(
    monkeypatch,
):
    """Check an empty queue reply is completed while a failed query raises."""
    monkeypatch.setattr(
        cluster_module.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=1, stderr="controller unavailable", stdout=""
        ),
    )
    with pytest.raises(SlurmJobError, match="controller unavailable"):
        cluster_module.job_state("42")

    monkeypatch.setattr(
        cluster_module.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stderr="", stdout=""),
    )
    assert cluster_module.job_state("42") is None


def test_slurm_wait_stops_after_repeated_controller_failures(monkeypatch):
    """Check wait gives up after repeated controller query failures."""

    def failed_query(_job_id):
        """Raise a controller outage on every queue query."""
        raise SlurmJobError("controller unavailable")

    monkeypatch.setattr(cluster_module, "job_state", failed_query)
    monkeypatch.setattr(cluster_module.time, "sleep", lambda *_: None)
    with pytest.raises(SlurmJobError, match="squeue failed 3 times"):
        cluster_module.wait("42", poll_seconds=0, max_query_failures=2)


def test_trial_result_path_is_beside_the_parameters(tmp_path):
    """Check a trial result file replaces the parameter file extension."""
    assert (
        result_path(tmp_path / "trial_0007.json") == tmp_path / "trial_0007.result.json"
    )


@pytest.fixture(scope="module")
def transmon_notebook():
    """Execute the transmon notebook setup and return its namespace."""
    _require_gsim()
    source_path = (
        Path(__file__).parents[1] / "notebooks/src/palace_batched_qubit_optimization.py"
    )
    setup = source_path.read_text().split("# %%\ndemo_layout =", 1)[0]
    namespace = {"__name__": "__main__"}
    exec(compile(setup, str(source_path), "exec"), namespace)  # ruff: ignore[exec]
    return namespace


@pytest.mark.parametrize("fundamental_pj", [0.5, 0.9872827])
def test_evaluate_simulation_picks_the_fundamental_not_the_largest(
    tmp_path, fundamental_pj: float, transmon_notebook
):
    """Pick the lowest qualifying mode even when a harmonic has more participation."""
    palace = tmp_path / "output" / "palace"
    palace.mkdir(parents=True)
    (tmp_path / "config.json").write_text(
        json.dumps({
            "Domains": {
                "Materials": [
                    {"Attributes": [1], "LossTan": 0.0},
                    {"Attributes": [2], "LossTan": 2.7e-6},
                ]
            }
        })
    )
    (palace / "eig.csv").write_text(
        "        m, Re{f} (GHz), Im{f} (GHz), Q\n"
        " 1.00e+00, +2.868516e+00, +3.5e-06, +4.03e+05\n"
        " 2.00e+00, +1.391516e+01, +1.7e-05, +4.01e+05\n"
        " 3.00e+00, +2.198966e+01, +2.8e-05, +3.92e+05\n"
    )
    (palace / "port-EPR.csv").write_text(
        "        m, p[1]\n"
        f" 1.00e+00, -{fundamental_pj:.7e}\n"
        " 2.00e+00, +7.385873e-03\n"
        " 3.00e+00, +9.936045e-01\n"
    )
    (palace / "domain-E.csv").write_text(
        "        m, p_elec[1], p_elec[2]\n"
        " 1.00e+00, +0.08, +0.92\n"
        " 2.00e+00, +0.08, +0.92\n"
        " 3.00e+00, +0.08, +0.92\n"
    )
    (palace / "surface-Q.csv").write_text(
        "m, p_surf[1], Q_surf[1], p_surf[2], Q_surf[2], p_surf[3], Q_surf[3]\n"
        "1, 1e-4, 1e7, 9e-5, 1.1e7, 7e-7, 1.4e9\n"
        "2, 2e-4, 5e6, 8e-5, 1.2e7, 6e-7, 1.6e9\n"
        "3, 3e-4, 3e6, 7e-5, 1.4e7, 5e-7, 2e9\n"
    )

    evaluate_simulation = transmon_notebook["evaluate_simulation"]
    row = evaluate_simulation(tmp_path)

    assert row["mode_index"] == 1
    assert row["f_linear"] == pytest.approx(2.868516e9, rel=1e-9)
    assert row["quality_factor"] == pytest.approx(1 / (0.92 * 2.7e-6))
    assert row["eigenmode_quality_factor"] == pytest.approx(4.03e5)
    assert row["T1"] == pytest.approx(
        row["quality_factor"] / (2 * math.pi * row["f_linear"])
    )
    assert row["participation_sa"] == pytest.approx(1e-4)
    assert row["participation_ms"] == pytest.approx(9e-5)
    assert row["participation_ma"] == pytest.approx(7e-7)

    (palace / "domain-E.csv").write_text("m, p_elec[1]\n1, +0.08\n2, +0.08\n3, +0.08\n")
    with pytest.raises(ValueError, match="missing a configured dielectric domain"):
        evaluate_simulation(tmp_path)


@pytest.mark.parametrize("low_pj", [4e-6, 0.09766947, 0.3803881, 0.4999999])
def test_evaluate_simulation_skips_modes_without_junction_energy(
    tmp_path, transmon_notebook, low_pj: float
):
    """A packaging mode below the qubit mode is not the qubit mode."""
    palace = tmp_path / "output" / "palace"
    palace.mkdir(parents=True)
    (tmp_path / "config.json").write_text(
        json.dumps({
            "Domains": {
                "Materials": [
                    {"Attributes": [1], "LossTan": 2.7e-6},
                    {"Attributes": [2], "LossTan": 0.0},
                ]
            }
        })
    )
    (palace / "eig.csv").write_text(
        "        m, Re{f} (GHz), Im{f} (GHz), Q\n"
        " 1.00e+00, +1.500000e+00, +1.0e-06, +4.00e+05\n"
        " 2.00e+00, +4.500000e+00, +1.0e-05, +4.00e+05\n"
    )
    (palace / "port-EPR.csv").write_text(
        f"        m, p[1]\n 1.00e+00, +{low_pj:.7e}\n 2.00e+00, +6.0e-01\n"
    )
    (palace / "domain-E.csv").write_text(
        "        m, p_elec[1], p_elec[2]\n"
        " 1.00e+00, +0.08, +0.92\n 2.00e+00, +0.08, +0.92\n"
    )

    row = transmon_notebook["evaluate_simulation"](tmp_path)
    assert row["mode_index"] == 2
    assert row["quality_factor"] == pytest.approx(1 / (0.08 * 2.7e-6))

    (palace / "port-EPR.csv").write_text("m, p[1]\n1, +0.09766947\n2, -0.3803881\n")
    with pytest.raises(ValueError, match="no mode carries junction energy"):
        transmon_notebook["evaluate_simulation"](tmp_path)


def _write_config(tmp_path, boundaries):
    """Write a minimal Palace config carrying only the boundaries under test."""
    (tmp_path / "config.json").write_text(json.dumps({"Boundaries": boundaries}))
    return tmp_path


def test_verify_port_connectivity_reports_a_consumed_port(tmp_path):
    """A port whose surface the boolean pipeline ate leaves no LumpedPort entry.

    That is the exact failure this check exists for, so it must be the
    documented ValueError rather than an IndexError off an empty list.
    """
    sim_dir = _write_config(tmp_path, {"PEC": {"Attributes": [3]}, "LumpedPort": []})
    with pytest.raises(ValueError, match="no lumped port"):
        verify_port_connectivity(sim_dir)


def test_verify_port_connectivity_reports_missing_conductors(tmp_path):
    """PEC is omitted entirely when nothing reduces to a planar conductor."""
    sim_dir = _write_config(tmp_path, {"LumpedPort": [{"Index": 1}]})
    with pytest.raises(ValueError, match="no PEC conductor"):
        verify_port_connectivity(sim_dir)


PAD_GAP = 15.0  # µm


@gf.cell
def _qubit_layout(
    qubit: str, rotation: float, origin: tuple[float, float]
) -> gf.Component:
    """Place a qubit cell rotated and moved inside a simulation area."""
    c = gf.Component()
    ref = c << (
        double_pad_transmon_with_bbox(pad_gap=PAD_GAP)
        if qubit == "double_pad_transmon_with_bbox"
        else xmon_transmon()
    )
    ref.rotate(rotation)
    ref.move(origin)
    c.add_ports(ref.ports)
    _add_enlarged_rectangle(c, _layer(LAYER.SIM_AREA), 50, 50)
    return c


def _qubit_regions(
    rotation: float = 0,
    origin: tuple[float, float] = (0, 0),
    qubit: str = "double_pad_transmon_with_bbox",
) -> gf.Component:
    """Return a converted qubit with its junction placement port."""
    return to_fem_regions(_qubit_layout(qubit, rotation, origin))


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("origin", [(0, 0), (123.4, -56.7)])
def test_align_junction_port_bridges_the_pad_gap(rotation, origin):
    """Check alignment rotates the marker across the gap and keeps its centre."""
    regions = _qubit_regions(rotation, origin)
    marker = regions.ports["junction"].orientation

    assert align_junction_port(regions) == pytest.approx(PAD_GAP)
    assert regions.ports["junction"].orientation == pytest.approx((marker + 90) % 360)
    assert regions.ports["junction"].dcenter == pytest.approx(origin)


def test_align_junction_port_recentres_an_offset_marker():
    """Check alignment moves an offset marker back to the gap centre."""
    regions = _qubit_regions()
    _replace_port(regions, "junction", center=(3.0, 0.0))

    assert align_junction_port(regions) == pytest.approx(PAD_GAP)
    assert regions.ports["junction"].dcenter == pytest.approx((0.0, 0.0))


def test_align_junction_port_bridges_an_odd_dbu_gap():
    """An odd-dbu gap gets a sheet one dbu longer, centred on the grid."""
    regions = _qubit_regions()
    _add_rectangle(regions, FEM_LAYERS["SUPERCONDUCTOR"], (-7.5, -1, -7.499, 1))

    assert align_junction_port(regions) == pytest.approx(PAD_GAP)
    assert regions.ports["junction"].dcenter == pytest.approx((0.001, 0.0))


def test_align_junction_port_is_idempotent():
    """Check aligning an already aligned junction port changes nothing."""
    regions = _qubit_regions()
    length = align_junction_port(regions)
    orientation = regions.ports["junction"].orientation

    assert align_junction_port(regions) == length
    assert regions.ports["junction"].orientation == orientation


@pytest.mark.parametrize("orientation", [30, 45])
def test_align_junction_port_rejects_a_non_cardinal_port(orientation):
    """Check alignment rejects a junction port off the x or y axis."""
    regions = _qubit_regions()
    _replace_port(regions, "junction", orientation=orientation)

    with pytest.raises(ValueError, match="must be axis-aligned"):
        align_junction_port(regions)


def test_align_junction_port_rejects_a_marker_across_the_gap():
    """The Xmon marker already points across its gap to ground."""
    regions = _qubit_regions(qubit="xmon_transmon")

    marker = regions.ports["junction"]
    orientation, center = marker.orientation, marker.dcenter

    with pytest.raises(ValueError, match="does not sit in a gap"):
        align_junction_port(regions)
    marker = regions.ports["junction"]
    assert marker.orientation == orientation
    assert marker.dcenter == center
    assert "lumped_port_length" not in marker.info


def test_verify_lumped_port_sheet_rejects_a_sheet_over_the_pads():
    """Check a lumped port sheet that overlaps the pads is rejected."""
    regions = _qubit_regions()
    align_junction_port(regions)

    with pytest.raises(ValueError, match="overlaps conductor"):
        verify_lumped_port_sheet(regions, "junction", 25.0)


def test_verify_lumped_port_sheet_rejects_a_sheet_short_of_a_pad():
    """Check a lumped port sheet missing a pad is rejected."""
    regions = _qubit_regions()
    align_junction_port(regions)

    with pytest.raises(ValueError, match="does not run from one conductor"):
        verify_lumped_port_sheet(regions, "junction", PAD_GAP - 1)


def test_verify_lumped_port_sheet_rejects_a_one_dbu_gap():
    """Check a sheet one dbu too long on a pad is rejected."""
    regions = _qubit_regions()
    align_junction_port(regions)

    with pytest.raises(ValueError, match="does not run from one conductor"):
        verify_lumped_port_sheet(regions, "junction", PAD_GAP - 0.002)


def test_verify_lumped_port_sheet_rejects_two_conductors_at_one_end():
    """Two separate conductors at the same end do not make a bridge."""
    regions = _qubit_regions()
    align_junction_port(regions)
    p = regions.ports["junction"]
    assert p.orientation % 180 == 0
    end = -(PAD_GAP - 1) / 2
    w = p.width / 2
    layer = FEM_LAYERS["SUPERCONDUCTOR"]
    for lo, hi in ((-w, -w / 4), (w / 4, w)):
        _add_rectangle(regions, layer, (end - 0.2, lo, end, hi))

    with pytest.raises(ValueError, match="does not run from one conductor"):
        verify_lumped_port_sheet(regions, "junction", PAD_GAP - 1)


def test_verify_lumped_port_sheet_rejects_a_third_conductor():
    """A second conductor at one end makes the sheet bridge three."""
    regions = _qubit_regions()
    align_junction_port(regions)
    p = regions.ports["junction"]
    assert p.orientation % 180 == 0
    end = -(PAD_GAP - 1) / 2
    w = p.width / 2
    layer = FEM_LAYERS["SUPERCONDUCTOR"]
    for lo, hi in ((-w, -w / 4), (w / 4, w)):
        _add_rectangle(regions, layer, (end - 0.2, lo, end, hi))
    _add_rectangle(regions, layer, (-end, -w, -end + 0.2, w))

    with pytest.raises(ValueError, match="does not run from one conductor"):
        verify_lumped_port_sheet(regions, "junction", PAD_GAP - 1)


def test_align_junction_port_rejects_a_different_width_on_repeat():
    """Check re-aligning a port at another width is rejected."""
    regions = _qubit_regions()
    align_junction_port(regions, width=2.0)

    with pytest.raises(ValueError, match="aligned for a 2 µm wide"):
        align_junction_port(regions, width=0.5)


def test_verify_lumped_port_sheet_rejects_a_non_cardinal_port():
    """Check the sheet check rejects a port off the x or y axis."""
    regions = _qubit_regions()
    align_junction_port(regions)
    _replace_port(regions, "junction", orientation=45)

    with pytest.raises(ValueError, match="must be axis-aligned"):
        verify_lumped_port_sheet(regions, "junction", PAD_GAP)


def test_verify_lumped_port_sheet_rejects_the_unrotated_marker():
    """The placement marker points along the wire, so its sheet lies across the pads."""
    regions = _qubit_regions()

    with pytest.raises(ValueError, match="overlaps conductor"):
        verify_lumped_port_sheet(regions, "junction", PAD_GAP)


def test_palace_command_uses_the_native_launcher(monkeypatch):
    """The standard native Palace launcher starts MPI itself."""
    monkeypatch.delenv("QPDK_PALACE_SIF", raising=False)
    assert palace_command(ranks=4) == ["palace", "-np", "4", "config.json"]


def test_palace_command_wraps_an_apptainer_image(monkeypatch):
    """A compute node runs the solver from a container, with its own MPI."""
    monkeypatch.setenv("QPDK_PALACE_SIF", "/images/palace.sif")
    command = palace_command(ranks=8)

    assert command[:4] == ["apptainer", "exec", "--cleanenv", "--env"]
    assert command[4] == (
        "OMP_NUM_THREADS=1,MKL_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,NUMEXPR_NUM_THREADS=1"
    )
    assert command[5] == "/images/palace.sif"
    # The ranks still go to mpirun inside the image, not to apptainer.
    assert command[6:] == [
        "mpirun",
        "-np",
        "8",
        "palace-x86_64.bin",
        "config.json",
    ]


def test_slurm_mpi_launcher_maps_container_ranks_across_nodes(tmp_path, monkeypatch):
    """Check multi-node launch hosts ranks and writes the MPI agent script."""
    monkeypatch.setenv("QPDK_MPI_NODES", "2")
    monkeypatch.setenv("QPDK_PALACE_SIF", "/images/palace.sif")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "csl[1-2]")
    monkeypatch.setattr(
        "qpdk.simulation.palace_run.subprocess.check_output",
        lambda _command, **_kwargs: "csl1\ncsl2\n",
    )

    options = _slurm_mpi_launcher(tmp_path, 8)
    command = palace_command(ranks=8, launcher_args=options)

    assert (tmp_path / "palace.hosts").read_text() == ("csl1 slots=4\ncsl2 slots=4\n")
    agent = (tmp_path / "palace-mpi-agent").read_text()
    assert "StrictHostKeyChecking=no" not in agent
    assert "UserKnownHostsFile=/dev/null" not in agent
    assert "ppr:4:node" in command
    assert str(tmp_path / "palace-mpi-agent") in command
    assert (
        "apptainer exec --cleanenv --env OMP_NUM_THREADS=1,MKL_NUM_THREADS=1,"
        "OPENBLAS_NUM_THREADS=1,NUMEXPR_NUM_THREADS=1 $quoted_sif /bin/sh -c $quoted_cmd"
        in (tmp_path / "palace-mpi-agent").read_text()
    )


def _two_port_mesh(tmp_path, *, metal_name="SUPERCONDUCTOR_pec"):
    """Write a mesh with one port touching metal and one isolated from it.

    Three coplanar rectangles: the conductor, a port sharing an edge with it
    (so the two surfaces share mesh nodes), and a port off on its own.

    Returns:
        The directory the mesh was written to.
    """
    try:
        gmsh = importlib.import_module("gmsh")
    except (ImportError, OSError):
        return pytest.skip("gmsh unavailable (missing package or GL system libraries)")
    gmsh.initialize()
    try:
        geo = gmsh.model.geo
        # Conductor (0,0)-(1,1) and an attached port (1,0)-(2,1) reusing the
        # shared edge, so the meshes are conformal across it.
        pts = {
            n: geo.addPoint(*xy, 0)
            for n, xy in {
                "a": (0, 0),
                "b": (1, 0),
                "c": (1, 1),
                "d": (0, 1),
                "e": (2, 0),
                "f": (2, 1),
                "g": (5, 0),
                "h": (6, 0),
                "i": (6, 1),
                "j": (5, 1),
            }.items()
        }
        shared = geo.addLine(pts["b"], pts["c"])
        metal = geo.addPlaneSurface([
            geo.addCurveLoop([
                geo.addLine(pts["a"], pts["b"]),
                shared,
                geo.addLine(pts["c"], pts["d"]),
                geo.addLine(pts["d"], pts["a"]),
            ])
        ])
        attached = geo.addPlaneSurface([
            geo.addCurveLoop([
                geo.addLine(pts["b"], pts["e"]),
                geo.addLine(pts["e"], pts["f"]),
                geo.addLine(pts["f"], pts["c"]),
                -shared,
            ])
        ])
        orphaned = geo.addPlaneSurface([
            geo.addCurveLoop([
                geo.addLine(pts["g"], pts["h"]),
                geo.addLine(pts["h"], pts["i"]),
                geo.addLine(pts["i"], pts["j"]),
                geo.addLine(pts["j"], pts["g"]),
            ])
        ])
        geo.synchronize()
        for surface, tag, name in (
            (metal, 3, metal_name),
            (attached, 1, "P1"),
            (orphaned, 2, "P2"),
        ):
            gmsh.model.addPhysicalGroup(2, [surface], tag)
            gmsh.model.setPhysicalName(2, tag, name)
        gmsh.model.mesh.generate(2)
        gmsh.write(str(tmp_path / "palace.msh"))
    finally:
        gmsh.finalize()
    return tmp_path


def test_verify_port_connectivity_accepts_an_attached_port(tmp_path):
    """A port sharing an edge with the conductor shares mesh nodes with it."""
    sim_dir = _two_port_mesh(tmp_path)
    _write_config(sim_dir, {"PEC": {"Attributes": [3]}, "LumpedPort": [{"Index": 1}]})

    assert verify_port_connectivity(sim_dir)["P1"] > 0


@pytest.mark.parametrize(
    ("metal_name", "pec_attributes"),
    [("SUPERCONDUCTOR", [3]), ("SUPERCONDUCTOR_pec", [999])],
)
def test_verify_port_connectivity_finds_conductor_by_tag_or_name(
    tmp_path, metal_name, pec_attributes
):
    """Check conductor surfaces resolve by PEC attribute tag or _pec suffix."""
    sim_dir = _two_port_mesh(tmp_path, metal_name=metal_name)
    _write_config(
        sim_dir,
        {"PEC": {"Attributes": pec_attributes}, "LumpedPort": [{"Index": 1}]},
    )

    assert verify_port_connectivity(sim_dir)["P1"] > 0


def test_verify_port_connectivity_rejects_an_orphaned_port(tmp_path):
    """The failure the check exists for: a port with no metal under it."""
    sim_dir = _two_port_mesh(tmp_path)
    _write_config(sim_dir, {"PEC": {"Attributes": [3]}, "LumpedPort": [{"Index": 2}]})

    with pytest.raises(ValueError, match="share no mesh nodes"):
        verify_port_connectivity(sim_dir)


def test_transmon_worker_builds_a_connected_palace_mesh(tmp_path, transmon_notebook):
    """Check the notebook worker builds a Palace mesh and config."""
    _require_gsim()
    evaluator = cloudpickle.loads(
        cloudpickle.dumps(transmon_notebook["evaluate_layout"])
    )
    build_simulation = evaluator.__globals__["build_simulation"]
    layout = evaluator.__globals__["Layout"]

    sim_dir = build_simulation(
        layout(pad_width=20, pad_height=40, pad_gap=10),
        tmp_path / "trial",
        num_modes=1,
        substrate_thickness=20,
        vacuum_thickness=20,
        lateral_margin=20,
        refined_mesh_size=1.0,
        linear_max_its=3,
    )
    config = json.loads((sim_dir / "config.json").read_text())
    assert (sim_dir / "palace.msh").stat().st_size > 0
    assert config["Solver"]["Eigenmode"]["N"] == 1
    assert config["Solver"]["Linear"]["MaxIts"] == 3
    assert config["Domains"]["Postprocessing"]["Energy"]


class _StubRunner:
    """Finishes a trial after a fixed number of polls, newest last."""

    def __init__(self, polls_needed=1, fail=()):
        """Initialize the stub with its poll count and failing trial names."""
        self.polls_needed = polls_needed
        self.fail = set(fail)
        self.started = []
        self.polls = {}
        self.peak_in_flight = 0
        self.live = 0

    def start(self, name, params):  # ruff: ignore[unused-method-parameter]
        """Record a started trial and return its handle."""
        self.started.append(name)
        self.polls[name] = 0
        self.live += 1
        self.peak_in_flight = max(self.peak_in_flight, self.live)
        return name

    def collect(self, handle):
        """Return the trial result once its poll count is reached."""
        self.polls[handle] += 1
        if self.polls[handle] < self.polls_needed:
            return None
        self.live -= 1
        if handle in self.fail:
            return {"error": "stub failure"}
        return {"f01": 4.5e9, "T1": 1e-5, "footprint_mm2": 0.2}


def _study():
    """Return a fresh three-objective Optuna study."""
    optuna = pytest.importorskip("optuna")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna.create_study(directions=["minimize", "maximize", "minimize"])


def _suggest(trial):
    """Suggest the pad width parameter for a stub trial."""
    trial.suggest_float("pad_width", 100.0, 400.0)


def _objectives(row):
    """Return the three study objectives for a trial result row."""
    return [abs(row["f01"] - 4.5e9) / 4.5e9, row["T1"], row["footprint_mm2"]]


def test_run_study_keeps_trials_in_flight_without_batch_barriers(monkeypatch):
    """Concurrency is a standing limit, not a wave that must drain first."""
    monkeypatch.setattr(study_module.time, "sleep", lambda *_: None)
    runner = _StubRunner(polls_needed=3)

    rows = study_module.run_study(
        _study(),
        runner,
        suggest=_suggest,
        objectives=_objectives,
        n_trials=10,
        max_in_flight=4,
    )

    assert sorted(row["trial"] for row in rows) == list(range(10))
    assert len(rows) == 10
    # Never exceeds the cap, and actually uses it rather than draining first.
    assert runner.peak_in_flight == 4
    assert len(runner.started) == 10


def test_run_study_prunes_failures_and_keeps_going(monkeypatch):
    """A failed trial is pruned, not fatal, and its slot is refilled."""
    monkeypatch.setattr(study_module.time, "sleep", lambda *_: None)
    runner = _StubRunner(fail={"trial_0000", "trial_0002"})

    rows = study_module.run_study(
        _study(),
        runner,
        suggest=_suggest,
        objectives=_objectives,
        n_trials=6,
        max_in_flight=2,
    )

    assert len(rows) == 4
    assert len(runner.started) == 6


def test_run_study_raises_when_every_trial_fails(monkeypatch):
    """Nothing to analyse is an error, not an empty table."""
    monkeypatch.setattr(study_module.time, "sleep", lambda *_: None)
    runner = _StubRunner(fail={f"trial_{i:04d}" for i in range(4)})

    with pytest.raises(RuntimeError, match="all 4 trials failed"):
        study_module.run_study(
            _study(),
            runner,
            suggest=_suggest,
            objectives=_objectives,
            n_trials=4,
            max_in_flight=2,
        )


def test_slurm_runner_submits_one_job_per_trial(tmp_path, monkeypatch):
    """Each trial is its own submission of one shared script.

    Slurm forwards the arguments after the script name, so the script is
    written once and only the parameter file differs between submissions.
    """
    submitted = []
    monkeypatch.setattr(
        study_module,
        "submit",
        lambda script, *args: submitted.append((script, args)) or str(len(submitted)),
    )
    runner = study_module.SlurmRunner(
        cluster=SlurmCluster(log_dir=str(tmp_path / "logs")),
        run_root=tmp_path,
        ranks=8,
        evaluator="mysweep:evaluate_layout",
    )

    runner.start("trial_0000", {"pad_width": 200.0})
    runner.start("trial_0001", {"pad_width": 300.0})

    # One script, reused; two submissions, each with its own parameter file.
    assert len({script for script, _ in submitted}) == 1
    assert [Path(args[0]).name for _, args in submitted] == [
        "trial_0000.json",
        "trial_0001.json",
    ]
    assert json.loads((tmp_path / "params" / "trial_0000.json").read_text()) == {
        "pad_width": 200.0
    }


def test_slurm_runner_sends_notebook_evaluator_to_worker(tmp_path, monkeypatch):
    """Check a callable evaluator is pickled and loaded by the worker."""
    offset = 7.0

    def evaluate(params, run_root, *, ranks, sim_dir, timeout):
        """Evaluate a trial and return its score and rank count."""
        assert run_root == tmp_path
        assert sim_dir == tmp_path / "params" / "trial_0000"
        assert timeout > 0
        return {"score": params["pad_width"] + offset, "ranks": ranks}

    monkeypatch.setattr(study_module, "submit", lambda *_a, **_k: "42")
    runner = study_module.SlurmRunner(
        cluster=SlurmCluster(log_dir=str(tmp_path / "logs")),
        run_root=tmp_path,
        ranks=4,
        evaluator=evaluate,
    )
    _, params_path = runner.start("trial_0000", {"pad_width": 200.0})
    evaluator_path = tmp_path / "evaluator.pkl"

    assert evaluator_path.exists()
    assert "--evaluator-file" in (tmp_path / "trial.sbatch").read_text()
    assert (
        run_trial([
            str(params_path),
            "--run-root",
            str(tmp_path),
            "--ranks",
            "4",
            "--evaluator-file",
            str(evaluator_path),
        ])
        == 0
    )
    assert json.loads(result_path(params_path).read_text()) == {
        "score": 207.0,
        "ranks": 4,
    }


def test_slurm_runner_reports_a_job_that_vanished(tmp_path, monkeypatch):
    """Gone from the queue with no result is a failure, not "still running"."""
    monkeypatch.setattr(study_module, "submit", lambda *_a, **_k: "424242")
    monkeypatch.setattr(study_module, "job_state", lambda _job_id: None)
    runner = study_module.SlurmRunner(
        cluster=SlurmCluster(log_dir=str(tmp_path / "logs")),
        run_root=tmp_path,
        ranks=1,
        evaluator="mysweep:evaluate_layout",
    )

    handle = runner.start("trial_0000", {"pad_width": 200.0})
    clock = iter([0.0, 61.0])
    monkeypatch.setattr(study_module.time, "monotonic", lambda: next(clock))
    assert runner.collect(handle) is None
    row = runner.collect(handle)

    assert row is not None
    assert "left the queue" in row["error"]


def test_ray_runner_requires_an_allocation(tmp_path, monkeypatch):
    """Check the Ray runner refuses to start without an allocation address."""
    monkeypatch.setitem(sys.modules, "ray", ModuleType("ray"))
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    runner = study_module.RayRunner(tmp_path, ranks=2, evaluator=lambda *_a: {})

    with pytest.raises(RuntimeError, match="RAY_ADDRESS is not set"):
        runner.start("trial_0000", {"pad_width": 200.0})


def test_ray_runner_dispatches_and_collects_trial_results(tmp_path, monkeypatch):
    """Check Ray submission, pending collection, results and failures."""
    ray = ModuleType("ray")
    monkeypatch.setitem(sys.modules, "ray", ray)
    monkeypatch.setenv("RAY_ADDRESS", "ray://head")
    launched = []
    monkeypatch.setattr(
        ray, "init", lambda **kwargs: launched.append(kwargs), raising=False
    )

    monkeypatch.setenv("QPDK_PALACE_SIF", "/scratch/palace.sif")

    def remote(*, num_cpus, runtime_env):
        """Return a fake Ray remote decorator with the requested resources."""
        assert runtime_env == {"env_vars": {"QPDK_PALACE_SIF": "/scratch/palace.sif"}}
        assert num_cpus == 4
        return lambda evaluate: SimpleNamespace(remote=evaluate)

    monkeypatch.setattr(ray, "remote", remote, raising=False)

    def evaluate(params, run_root, *, ranks, sim_dir):
        """Check the worker inputs and return the pad width as score."""
        assert run_root == tmp_path.resolve()
        assert ranks == 4
        assert sim_dir == tmp_path / "trial_0000"
        return {"score": params["pad_width"]}

    runner = study_module.RayRunner(tmp_path, ranks=4, evaluator=evaluate)
    handle = runner.start("trial_0000", {"pad_width": 200.0})
    assert launched == [{"address": "ray://head", "ignore_reinit_error": True}]

    ready = False

    def wait(refs, *, timeout):
        """Return ready references according to the test's readiness flag."""
        assert timeout == 0
        return (refs, []) if ready else ([], refs)

    monkeypatch.setattr(ray, "wait", wait, raising=False)
    assert runner.collect(handle) is None
    ready = True
    monkeypatch.setattr(ray, "get", lambda ref: ref, raising=False)
    assert runner.collect(handle) == {"score": 200.0}

    def failed_task(_ref):
        """Raise as if the Ray worker were lost."""
        raise RuntimeError("worker lost")

    monkeypatch.setattr(ray, "get", failed_task)
    assert runner.collect(handle) == {"error": "RuntimeError: worker lost"}

    evaluator_module = ModuleType("test_ray_evaluator")
    monkeypatch.setattr(evaluator_module, "evaluate", evaluate, raising=False)
    monkeypatch.setitem(sys.modules, evaluator_module.__name__, evaluator_module)
    runner.evaluator = "test_ray_evaluator:evaluate"
    assert runner.start("trial_0000", {"pad_width": 300.0}) == {"score": 300.0}


def test_trial_worker_writes_an_evaluator_failure(tmp_path, monkeypatch):
    """Check a worker writes an evaluator exception to the result file."""
    evaluator_module = ModuleType("test_failing_evaluator")

    def evaluate(*_args, **_kwargs):
        """Raise an evaluator failure to be recorded by the worker."""
        raise RuntimeError("mesh failed")

    monkeypatch.setattr(evaluator_module, "evaluate", evaluate, raising=False)
    monkeypatch.setitem(sys.modules, evaluator_module.__name__, evaluator_module)
    params_path = tmp_path / "params" / "trial_0000.json"
    params_path.parent.mkdir()
    params_path.write_text(json.dumps({"pad_width": 200.0}))

    assert (
        run_trial([
            str(params_path),
            "--run-root",
            str(tmp_path),
            "--evaluator",
            "test_failing_evaluator:evaluate",
        ])
        == 1
    )
    assert json.loads(result_path(params_path).read_text()) == {
        "error": "RuntimeError: mesh failed"
    }


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        # Eigenmode, S-parameter and capacitance rows share no keys at all, so
        # the trial entry point must not assume any of them.
        ({"f01": 4.83e9, "T1": 1.33e-05}, "f01=4.83e+09  T1=1.33e-05"),
        ({"s11_db": -0.42, "s21_db": -3.1}, "s11_db=-0.42  s21_db=-3.1"),
        ({"c_matrix_ff": 143.2}, "c_matrix_ff=143.2"),
    ],
)
def test_trial_summary_does_not_assume_a_simulation_type(row, expected):
    """Check the trial summary formats scalar results from any simulation type."""
    assert _summarise(row) == expected


def test_trial_summary_survives_a_row_with_no_scalars():
    """Booleans are not results, and a row may carry only structured data."""
    assert "no scalar results" in _summarise({"converged": True, "modes": [1, 2]})


def test_trial_declares_runnable_script_metadata():
    """PEP 723 metadata lets a node with no project environment run it.

    A generated sbatch script may invoke this file directly, so the dependency
    block has to stay valid TOML and include the solver dependencies.
    """
    src = (
        Path(__file__).parent.parent / "qpdk" / "simulation" / "trial.py"
    ).read_text()
    block = re.search(r"^# /// script$(.*?)^# ///$", src, re.MULTILINE | re.DOTALL)
    assert block, "inline script metadata missing"
    body = "".join(
        line[2:] if line.startswith("# ") else line[1:]
        for line in block.group(1).splitlines(keepends=True)
    )
    meta = tomllib.loads(body)

    assert meta["dependencies"] == [
        "qpdk[models,optimization]",
        "gsim @ git+https://github.com/nikosavola/gsim.git@946c3973b6311f0a4a3cf3bd601336ad7a186dfb",
    ]
    # gsim pins a 3.12-only gdsfactoryplus, so a standalone run must say so.
    assert meta["requires-python"] == ">=3.12,<3.13"


@pytest.mark.parametrize("max_in_flight", [0, -1])
def test_run_study_rejects_nonpositive_concurrency(max_in_flight):
    """Check a non-positive in-flight limit is rejected."""
    with pytest.raises(ValueError, match="max_in_flight must be positive"):
        study_module.run_study(
            _study(),
            _StubRunner(),
            suggest=_suggest,
            objectives=_objectives,
            n_trials=1,
            max_in_flight=max_in_flight,
        )


def test_slurm_runner_rejects_reusing_a_study_directory(tmp_path, monkeypatch):
    """Check a second run refuses to reuse an existing trial directory."""
    monkeypatch.setattr(study_module, "submit", lambda *_: "42")
    first = study_module.SlurmRunner(SlurmCluster(), tmp_path, 1, "sweep:evaluate")
    handle = first.start("trial_0000", {"width": 1})
    result_path(handle[1]).write_text('{"score": 1}')
    second = study_module.SlurmRunner(SlurmCluster(), tmp_path, 1, "sweep:evaluate")
    with pytest.raises(FileExistsError):
        second.start("trial_0000", {"width": 2})
    assert json.loads(handle[1].read_text()) == {"width": 1}


def test_slurm_runner_tolerates_a_transient_queue_miss(tmp_path, monkeypatch):
    """Check a momentarily missing job is treated as pending, not failed."""
    monkeypatch.setattr(study_module, "submit", lambda *_: "42")
    states = iter([None, "PENDING", None])
    monkeypatch.setattr(study_module, "job_state", lambda _: next(states))
    runner = study_module.SlurmRunner(SlurmCluster(), tmp_path, 1, "sweep:evaluate")
    handle = runner.start("trial_0000", {})
    for _ in range(3):
        assert runner.collect(handle) is None
    result_path(handle[1]).write_text('{"score": 7}')
    assert runner.collect(handle) == {"score": 7}


def test_trial_result_is_published_only_after_json_is_complete(tmp_path, monkeypatch):
    """Check a partial result write never leaves the destination visible."""
    destination = tmp_path / "result.json"
    original_dump = json.dump

    def partial_dump(row, stream):
        """Write partial JSON before replacing it with the full row."""
        stream.write('{"partial":')
        stream.flush()
        assert not destination.exists()
        stream.seek(0)
        stream.truncate()
        original_dump(row, stream)

    monkeypatch.setattr(worker.json, "dump", partial_dump)
    worker._write_result(destination, {"score": 7})
    assert json.loads(destination.read_text()) == {"score": 7}
    assert list(tmp_path.iterdir()) == [destination]


def test_slurm_queue_grace_survives_rapid_polls(tmp_path, monkeypatch):
    """Check rapid polling does not expire the initial queue grace period."""
    monkeypatch.setattr(study_module, "submit", lambda *_: "42")
    monkeypatch.setattr(study_module, "job_state", lambda _: None)
    monkeypatch.setattr(study_module.time, "monotonic", lambda: 100.0)
    runner = study_module.SlurmRunner(SlurmCluster(), tmp_path, 1, "sweep:evaluate")
    handle = runner.start("trial_0000", {})
    for _ in range(100):
        assert runner.collect(handle) is None
    result_path(handle[1]).write_text('{"score": 7}')
    assert runner.collect(handle) == {"score": 7}


@pytest.mark.skipif(os.name != "posix", reason="Slurm jobs use POSIX shells")
def test_ray_script_sets_up_workers_and_cleans_only_its_steps(tmp_path, monkeypatch):
    """Check the generated Ray script starts and cleans up its own workers."""
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("Bash is unavailable")
    major = subprocess.check_output(  # ruff: ignore[subprocess-without-shell-equals-true]
        [bash, "-c", 'echo "${BASH_VERSINFO[0]}"'], text=True
    )
    if int(major) < 4:
        pytest.skip("Slurm job scripts need Bash 4 or newer")
    commands = {
        "scontrol": "printf 'head\\nworker\\n'\n",
        "srun": """while [[ "$1" != ray && "$1" != bash ]]; do
  case "$1" in --nodelist=*) export TEST_NODE="${1#*=}" ;; esac
  shift
done
exec "$@"
""",
        "ray": """case "$1" in
  status) exit 0 ;;
  start)
    [[ "$LOCAL_READY" == "$TEST_NODE" ]] || exit 4
    echo "$$" >> "$TEST_RAY_PIDS"
    exec sleep 300 ;;
  stop) exit 99 ;;
esac
""",
        "python": """cat >/dev/null
for _ in $(seq 1 200); do
  [[ $(wc -l < "$TEST_RAY_PIDS") -eq 2 ]] && exit 0
  sleep 0.01
done
exit 5
""",
    }
    for name, body in commands.items():
        executable = tmp_path / name
        executable.write_text("#!/bin/bash\nset -eu\n" + body)
        executable.chmod(0o755)
    pids = tmp_path / "ray-pids"
    pids.touch()
    monkeypatch.setenv("TEST_RAY_PIDS", str(pids))
    monkeypatch.setenv("TEST_NODE", "head")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "head,worker")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    cluster = SlurmCluster(
        nodes=2, setup='export LOCAL_READY="$TEST_NODE"', log_dir=str(tmp_path)
    )
    script = cluster.write_sbatch_script(tmp_path / "ray.sbatch", "exit 7")
    assert "#SBATCH --exclusive" in script.read_text()
    try:
        completed = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            [bash, str(script)], timeout=10, check=False
        )
        assert completed.returncode == 7
        worker_pids = [int(pid) for pid in pids.read_text().splitlines()]
        assert len(worker_pids) == 2
        for pid in worker_pids:
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
    finally:
        for pid in pids.read_text().splitlines():
            with suppress(ProcessLookupError):
                os.kill(int(pid), 15)


@pytest.mark.skipif(os.name != "posix", reason="Palace MPI launch uses POSIX processes")
def test_solver_timeout_stops_launcher_children(tmp_path, monkeypatch):
    """Check a solver timeout terminates launcher child processes."""
    child = (
        "import signal,time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM, lambda *_: "
        "(Path('child-stopped').touch(), exit(0))); "
        "Path('child-ready').touch(); time.sleep(60)"
    )
    launcher = tmp_path / "launcher.py"
    launcher.write_text(
        "import signal,subprocess,sys,time\nfrom pathlib import Path\n"
        f"child = subprocess.Popen([sys.executable, '-c', {child!r}])\n"
        "def stop(*_):\n    child.wait()\n    raise SystemExit(0)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "while not Path('child-ready').exists(): time.sleep(0.01)\n"
        "Path('child-pid').write_text(str(child.pid))\n"
        "time.sleep(60)\n"
    )
    monkeypatch.setattr(palace_module, "_slurm_mpi_launcher", lambda *_: [])
    monkeypatch.setattr(
        palace_module, "palace_command", lambda **_: [sys.executable, str(launcher)]
    )
    with pytest.raises(subprocess.TimeoutExpired):
        palace_module.solve(tmp_path, ranks=1, timeout=1.0)
    assert (tmp_path / "child-stopped").exists()
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "child-pid").read_text()), 0)


def test_slurm_runner_retries_queue_outages_without_consuming_the_slot(
    tmp_path, monkeypatch
):
    """Check queue outages retry later without using up the grace timeout."""
    monkeypatch.setattr(study_module, "submit", lambda *_: "42")
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(study_module.time, "monotonic", lambda: clock.now)
    states = iter([SlurmJobError("controller unavailable"), "PENDING"])
    calls = []

    def query(job_id):
        """Record the query and raise or return the next scripted state."""
        calls.append(job_id)
        state = next(states)
        if isinstance(state, Exception):
            raise state
        return state

    monkeypatch.setattr(study_module, "job_state", query)
    runner = study_module.SlurmRunner(SlurmCluster(), tmp_path, 1, "sweep:evaluate")
    handle = runner.start("trial_0000", {})
    for _ in range(20):
        assert runner.collect(handle) is None
    assert calls == ["42"]
    clock.now = 20.0
    assert runner.collect(handle) is None
    assert calls == ["42", "42"]
    result_path(handle[1]).write_text('{"score": 7}')
    assert runner.collect(handle) == {"score": 7}


def test_slurm_runner_bounds_queue_outage_retries(tmp_path, monkeypatch):
    """Check persistent controller outages eventually raise."""
    monkeypatch.setattr(study_module, "submit", lambda *_: "42")
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(study_module.time, "monotonic", lambda: clock.now)

    def query(_):
        """Raise a controller outage on every queue query."""
        raise SlurmJobError("controller unavailable")

    monkeypatch.setattr(study_module, "job_state", query)
    runner = study_module.SlurmRunner(SlurmCluster(), tmp_path, 1, "sweep:evaluate")
    handle = runner.start("trial_0000", {})
    for _ in range(10):
        assert runner.collect(handle) is None
        clock.now += 20.0
    with pytest.raises(SlurmJobError, match="controller unavailable"):
        runner.collect(handle)


def test_evaluator_uses_configured_junction_inductance(
    tmp_path, monkeypatch, transmon_notebook
):
    """Check the evaluator passes the configured junction inductance through."""
    seen = []
    monkeypatch.setitem(transmon_notebook, "L_JUNCTION", 22e-9)
    monkeypatch.setitem(
        transmon_notebook,
        "build_simulation",
        lambda *_args, **kwargs: seen.append(kwargs["junction_inductance"]),
    )
    monkeypatch.setitem(transmon_notebook, "solve", lambda *_args, **_kwargs: None)
    monkeypatch.setitem(transmon_notebook, "evaluate_simulation", lambda *_: {})
    params = {"pad_width": 200.0, "pad_height": 300.0, "pad_gap": 20.0}
    evaluate = transmon_notebook["evaluate_layout"]
    evaluate(params, tmp_path)
    evaluate(params, tmp_path, junction_inductance=18e-9)
    assert seen == [22e-9, 18e-9]


def test_slurm_job_state_accepts_a_purged_job(monkeypatch):
    """Check a purged Slurm job is reported as completed."""
    monkeypatch.setattr(
        cluster_module.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="slurm_load_jobs error: Invalid job id specified\n",
        ),
    )
    assert cluster_module.job_state("42") is None


@pytest.mark.parametrize("ranks", [0, -1, 5, 3])
def test_slurm_runner_rejects_ranks_outside_the_allocation(tmp_path, ranks):
    """Check ranks must be positive and fit evenly in the allocation."""
    run_root = tmp_path / "run"
    cluster = SlurmCluster(solver_cores=4, trial_nodes=2)
    with pytest.raises(ValueError, match="ranks must be positive"):
        study_module.SlurmRunner(cluster, run_root, ranks, "sweep:evaluate")
    assert not run_root.exists()


def test_runners_import_without_optuna(tmp_path, monkeypatch):
    """Check study runners work without Optuna until a study is run."""
    name = "test_study_without_optuna"
    spec = spec_from_file_location(name, study_module.__file__)
    assert spec is not None
    assert spec.loader is not None
    module = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "optuna", None)
    spec.loader.exec_module(module)
    module.SlurmRunner(SlurmCluster(), tmp_path, 1, "sweep:evaluate")
    module.RayRunner(tmp_path, 1, "sweep:evaluate")
    assert "optuna" not in vars(module)
    with pytest.raises(ModuleNotFoundError, match=r"install qpdk\[models\]"):
        module.run_study(
            None,
            None,
            suggest=lambda _: None,
            objectives=lambda _: [],
            n_trials=1,
            max_in_flight=1,
        )


@gf.cell
def _tsv_layout(chip: Chip = "bottom") -> gf.Component:
    """Return a TSV transition layout with a simulation area around it."""
    c = gf.Component()
    ref = c << tsv_transition_double_sided(chip=chip)
    c.add_ports(ref.ports)
    # Enlarge only across the line: the CPW ends must reach the SIM_AREA edge,
    # otherwise the metal beyond them would short the signal to ground.
    _add_enlarged_rectangle(c, _layer(LAYER.SIM_AREA), 0, 50)
    return c


def _tsv_regions(c: gf.Component) -> dict[str, kernel.Region]:
    """Return the converted TSV metal, backside metal and via regions."""
    return {name: _region(c, TSV_FEM_LAYERS[name]) for name in ("M1", "MB", "TSV")}


@pytest.mark.parametrize("chip", ["bottom", "top"])
def test_to_tsv_regions_topology(chip: Chip):
    """Check both faces convert to islands with vias landing on both."""
    c = to_tsv_regions(_tsv_layout(chip), chip=chip)

    assert sorted(p.name for p in c.ports) == ["o1", "o2"]
    regions = _tsv_regions(c)
    # Each face is a ground plane plus the isolated signal pad/taper.
    assert len(regions["M1"]) == 2
    assert len(regions["MB"]) == 2
    # Every TSV must land on conductor of both faces to connect them.
    assert not regions["TSV"].is_empty()
    assert (regions["TSV"] - regions["M1"]).is_empty()
    assert (regions["TSV"] - regions["MB"]).is_empty()


def test_to_tsv_regions_requires_sim_area():
    """Check a TSV layout without a simulation area fails."""
    with pytest.raises(ValueError, match="no SIM_AREA"):
        to_tsv_regions(tsv_transition_double_sided())


def test_to_tsv_regions_requires_backside_metal():
    """Check a TSV layout without backside metal fails by level name."""
    component = gf.Component()
    _add_rectangle(component, _layer(LAYER.SIM_AREA), (0, 0, 100, 100))
    _add_rectangle(component, _layer(LAYER.M1_ETCH), (40, 40, 60, 60))
    with pytest.raises(ValueError, match="metal level MB"):
        to_tsv_regions(component)


def test_to_tsv_regions_reads_only_its_chip():
    """Check converting the wrong chip fails instead of returning solid planes."""
    # A top-chip layout has no bottom-chip metal, so converting the wrong chip
    # must fail instead of silently returning solid planes.
    with pytest.raises(ValueError, match="metal level M1"):
        to_tsv_regions(_tsv_layout("top"))


def test_to_tsv_regions_requires_tsvs():
    """Check a TSV conversion without vias fails."""
    component = gf.Component()
    _add_rectangle(component, _layer(LAYER.SIM_AREA), (0, 0, 100, 100))
    for layer in (LAYER.M1_ETCH, LAYER.MB_ETCH):
        _add_rectangle(component, _layer(layer), (40, 40, 60, 60))
    with pytest.raises(ValueError, match="no TSVs"):
        to_tsv_regions(component)


def test_tsv_stack_matches_conventions():
    """Check the TSV layer stack places metal, substrate, vias and air correctly."""
    _require_gsim()

    stack = tsv_stack(substrate_thickness=200.0, vacuum_thickness=300.0)
    assert stack.layers["M1"].zmin == pytest.approx(0.0)
    assert stack.layers["MB"].zmin == pytest.approx(-200.0)
    assert stack.layers["SUBSTRATE"].zmin == pytest.approx(-200.0)
    assert stack.layers["SUBSTRATE"].zmax == pytest.approx(0.0)
    assert stack.layers["VACUUM"].zmax == pytest.approx(300.0)
    assert stack.layers["VACUUM_BOTTOM"].zmin == pytest.approx(-500.0)
    # The TSV must be a real volume through the whole substrate; a
    # zero-height via would degrade to a PEC sheet and connect nothing.
    assert stack.layers["TSV"].layer_type == "via"
    assert stack.layers["TSV"].zmin == pytest.approx(-200.0)
    assert stack.layers["TSV"].zmax == pytest.approx(0.0)
    stack.validate_stack()
    assert stack.materials["qpdk-tsv-lining"]["conductivity"] > 0.0
    assert stack.materials["qpdk-silicon"]["permittivity"] == pytest.approx(11.45)
