"""Resumable Palace electrostatic runs on the cloud, at most five jobs at a time.

A recipe describes each solve as a :class:`Job`: JSON-serialisable inputs, whose
hash names the run directory, and a callable that meshes and configures it.
:func:`run_batches` submits jobs in batches, waits for a whole batch before it
starts the next, and stores one ``complete.json`` per finished job. A job with
a ``job.json`` but no ``complete.json`` is reattached, never submitted again.

Submission has two steps so that a crash cannot start a job twice: the cloud job
is created and its id saved as ``created``, and only then is it started and
saved as ``started``. A saved job still marked ``created`` is started on resume
instead of creating a new one.

This helper is separate from ``_palace.py`` on purpose: that file's checksum is
part of the cache key of every other recipe.
"""

# Native solver imports need system libraries; keep previews independent of them.
# ruff: file-ignore[import-outside-top-level]

from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from qpdk import logger

if TYPE_CHECKING:
    from _experiment import Geometry, Settings

MAX_CONCURRENT = 5
"""Hard upper bound on cloud jobs that are submitted but not yet collected."""

RESULT_FILES = ("terminal-C.csv", "terminal-Cm.csv", "error-indicators.csv")
"""Result files kept next to ``complete.json``."""

SIM_DIR = "sim"
"""Subfolder of a run holding what gsim uploads: mesh, config and nothing else.

gsim hashes every file of its output directory for the cloud result cache and
uploads them all, so this runner's bookkeeping lives one level up.
"""

SIZING_FILE = "metadata.json"
"""Palace sizing hints that gsim writes next to the config and uploads with it.

It holds the tetrahedron count and the element order. gsim leaves it out of the
cache key. A gsim without it cannot tell the cloud how large a job is.
"""

JOB_CREATED = "created"
"""Saved status: uploaded, id known, not yet started."""

JOB_STARTED = "started"
"""Saved status: the start call returned."""

JOB_CACHED = "cached"
"""Saved status: an identical finished cloud job was reused; nothing to start."""


def sim_dir(run: Path) -> Path:
    """Return the folder of a run that gsim meshes into and uploads."""
    return run / SIM_DIR


def job_key(inputs: Mapping[str, Any]) -> str:
    """Return the run identity: the hash of the JSON-serialised solver inputs."""
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:20]


@dataclass(slots=True)
class Prepared:
    """A meshed and configured simulation, ready for submission."""

    sim: Any
    tetrahedra: int | None = None
    estimated_runtime_s: float | None = None
    sizing: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class Created:
    """A cloud job that exists and has an id, and whether it still needs a start."""

    job_id: str
    needs_start: bool = True


@dataclass(frozen=True, slots=True, kw_only=True)
class Job:
    """One electrostatic solve.

    Args:
        name: Label for logs and tables; not part of the identity.
        inputs: Everything that affects the solve, JSON-serialisable. Keep the
            sweep grid out of it so a larger grid reuses finished runs.
        terminals: Terminal names in matrix row and column order.
        tolerance: Linear-solver tolerance the run was configured with.
        prepare: Mesh and configure the job in the given run directory.
    """

    name: str
    inputs: dict[str, Any]
    terminals: tuple[str, ...]
    tolerance: float
    prepare: Callable[[Path], Prepared]

    @property
    def key(self) -> str:
        """Run directory name."""
        return job_key(self.inputs)


class Backend(Protocol):
    """What the runner needs from the cloud; tests replace it with a fake."""

    def create(self, prepared: Prepared, run_dir: Path) -> Created:
        """Upload the job without starting it, or find a cached one; return its id."""
        ...

    def start(self, job_id: str) -> None:
        """Start a job that :meth:`create` returned with ``needs_start``."""
        ...

    def status(self, job_id: str) -> str:
        """Return ``created``, ``queued``, ``running``, ``completed`` or ``failed``."""
        ...

    def wait(
        self, job_ids: Sequence[str], parent_dir: Path
    ) -> dict[str, Mapping[str, Path] | Exception]:
        """Wait for every job; return its result files or the error it raised."""
        ...


def result_files(result: Any) -> dict[str, Path]:
    """Return ``{file name: path}`` from either shape gsim may return.

    Raises:
        TypeError: If the result has neither shape.
    """
    if isinstance(result, Mapping):
        return {str(name): Path(path) for name, path in result.items()}
    files = getattr(result, "files", None)
    if isinstance(files, Mapping):
        return {str(name): Path(path) for name, path in files.items()}
    raise TypeError(f"Unrecognised result type {type(result).__name__}")


class GsimBackend:
    """Submit and collect jobs with ``gsim.gcloud``.

    Constructing this object does not touch the network. Pass ``gcloud`` to
    use another module with the same functions.
    """

    def __init__(self, gcloud: Any = None) -> None:
        """Import ``gsim.gcloud`` unless a replacement is given."""
        if gcloud is None:
            from gsim import gcloud as imported

            gcloud = imported
            if not hasattr(gcloud, "wait_for_outcomes"):
                raise RuntimeError(
                    "Run the recipe with uv run --script for cloud sizing and batch results."
                )
        self._gcloud = gcloud
        self._collected: dict[str, Mapping[str, Path] | Exception] = {}

    def create(self, prepared: Prepared, run_dir: Path) -> Created:
        """Upload a job without starting it; byte-identical inputs reuse a result.

        Returns:
            The cloud job id, and whether it still has to be started.

        Raises:
            RuntimeError: If gsim did not write its sizing file, so the cloud
                could not size the job.
        """
        folder = sim_dir(run_dir)
        sizing = read_sizing(folder)
        if prepared.sizing is not None and prepared.sizing != sizing:
            raise RuntimeError("Cloud sizing changed after meshing")
        if not sizing or not sizing["estimated_field_dofs"]:
            raise RuntimeError(
                "Missing electrostatic sizing. Remesh with the recipe's pinned gsim."
            )
        digest, cached = self._gcloud.check_cache_for_dir(folder, "palace")
        if cached is not None:
            return Created(str(cached), needs_start=False)
        # Upload the exact inputs we sized. sim.upload() regenerates the sidecar.
        job_id = self._gcloud.upload(folder, "palace", verbose=False, input_hash=digest)
        return Created(str(job_id))

    def start(self, job_id: str) -> None:
        """Start an uploaded job."""
        self._gcloud.start(job_id, verbose=False)

    def status(self, job_id: str) -> str:
        """Return the cloud status string of a job."""
        return str(self._gcloud.get_status(job_id))

    def wait(
        self, job_ids: Sequence[str], parent_dir: Path
    ) -> dict[str, Mapping[str, Path] | Exception]:
        """Keep each outcome, including downloads from a partly failed batch."""
        pending = [key for key in dict.fromkeys(job_ids) if key not in self._collected]
        if pending:
            batch = self._gcloud.wait_for_outcomes(*pending, parent_dir=parent_dir)
            for key, outcome in batch.items():
                if outcome.error or outcome.status != "completed":
                    self._collected[key] = RuntimeError(outcome.error or outcome.status)
                else:
                    try:
                        self._collected[key] = result_files(outcome.result)
                    except TypeError as error:
                        self._collected[key] = error
        return {key: self._collected[key] for key in job_ids}


def _size_electrostatic(folder: Path) -> None:
    """Estimate scalar H1 unknowns before Palace splits interior boundaries."""
    path = folder / SIZING_FILE
    if not path.is_file():
        return
    document = _read_json(path)
    mesh = document["mesh"]
    simulation = document["simulation"]
    estimate = mesh.get("field_dofs", {})
    if estimate.get("estimated_field_dofs") is not None:
        return
    if (
        simulation["problem_type"] != "Electrostatic"
        or mesh.get("dimension") != 3
        or mesh.get("geometry_orders") != [1]
        or mesh.get("elements_by_type", {}).get("Tetrahedron 4")
        != mesh.get("tetrahedra")
        or not mesh.get("topology")
    ):
        return
    p = simulation["field_order"]
    topology = mesh["topology"]
    # Interior boundaries can split vertices later in Palace.
    count = (
        mesh["nodes"]
        + (p - 1) * topology["edges"]
        + math.comb(p - 1, 2) * topology["triangular_faces"]
        + math.comb(p - 1, 3) * mesh["tetrahedra"]
    )
    mesh["field_dofs"] = {
        "field_order": p,
        "problem_type": "Electrostatic",
        "method": "tetrahedral_h1_topology_v1",
        "scope": "before_palace_preprocessing",
        "estimated_field_dofs": count,
    }
    _write_json(path, document)


def prepare_sim(
    geometry: Geometry,
    *,
    settings: Settings,
    inputs: Mapping[str, Any],
    run_dir: Path,
) -> Prepared:
    """Mesh sheets on silicon, write and validate the Palace config.

    Use the same stack, conductor groups and domain as the local recipe.

    Returns:
        The simulation with the tetrahedron count and gsim's runtime heuristic.

    Raises:
        ValueError: If the terminals differ from the geometry or the config is
            invalid.
    """
    from gsim.palace import ElectrostaticSim

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "inputs.json").write_text(json.dumps(inputs, indent=2), encoding="utf-8")
    # Start clean: everything in this folder is uploaded and hashed.
    shutil.rmtree(sim_dir(run_dir), ignore_errors=True)
    sim_dir(run_dir).mkdir()
    sim = ElectrostaticSim()
    sim.set_geometry(geometry.component)
    sim.set_output_dir(sim_dir(run_dir))
    if geometry.mesh is None:
        raise ValueError("Cloud recipes require a stack mesh callback")
    geometry.mesh(sim)
    actual = [terminal.name for terminal in sim.terminals]
    if actual != list(geometry.terminal_ports):
        raise ValueError(f"Mesh terminals {actual} != {list(geometry.terminal_ports)}")
    # Warm starts change the norm used to normalize the logged residuals.
    sim.set_solver(
        order=settings.order,
        tolerance=settings.tolerance,
        max_iterations=1000,
        solver_type="Default",
        preconditioner="BoomerAMG",
        initial_guess=False,
    )
    sim.set_electrostatic(save_fields=0)
    sim.write_config()
    report = sim.validate_config()
    if not report.valid:
        raise ValueError(f"Invalid Palace config: {report}")
    estimate = None
    try:
        from gsim import gcloud

        estimate = float(gcloud.estimate_runtime_seconds(sim_dir(run_dir)))
    except ImportError:
        pass
    _size_electrostatic(sim_dir(run_dir))
    sizing = read_sizing(sim_dir(run_dir))
    tetrahedra = sizing["tetrahedra"] if sizing else None
    return Prepared(
        sim=sim,
        tetrahedra=None if tetrahedra is None else int(tetrahedra),
        estimated_runtime_s=estimate,
        sizing=sizing,
    )


def read_sizing(folder: Path) -> dict[str, Any] | None:
    """Summarise the sizing file gsim wrote into a sim folder.

    Returns:
        The tetrahedron count, element order and input field estimate, or
        ``None`` if the folder has no sizing file. Local runs can use meshes
        without the topology needed to estimate the field count.
    """
    path = folder / SIZING_FILE
    if not path.is_file():
        return None
    document = _read_json(path)
    mesh = document.get("mesh", {})
    return {
        "schema_version": document.get("schema_version"),
        "tetrahedra": mesh.get("tetrahedra"),
        "field_order": document.get("simulation", {}).get("field_order"),
        "estimated_field_dofs": mesh.get("field_dofs", {}).get("estimated_field_dofs"),
    }


def _read_json(path: Path) -> dict[str, Any]:
    """Return the JSON object stored in a UTF-8 file."""
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    """Store a mapping as indented JSON in a UTF-8 file, replacing the file."""
    staging = path.with_suffix(".tmp")
    try:
        staging.write_text(json.dumps(value, indent=2), encoding="utf-8")
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def _save_job(run: Path, job_id: str, status: str) -> None:
    """Store the cloud job id of a run with its submission status."""
    _write_json(run / "job.json", {"job_id": job_id, "status": status})


def read_complete(workdir: Path, job: Job) -> dict[str, Any] | None:
    """Return a job's stored result, or ``None`` if it has not finished."""
    path = workdir / job.key / "complete.json"
    return _read_json(path) if path.is_file() else None


def finalize(
    job: Job, run: Path, files: Mapping[str, Path], job_id: str
) -> dict[str, Any]:
    """Check one downloaded result and write ``complete.json``.

    The Maxwell matrix must be physical. The FEM error indicator must be
    present. Each terminal must have a converged solve in the Palace log.

    Returns:
        The stored record.

    Raises:
        FileNotFoundError: If a capacitance matrix or the error indicator is
            missing from the download.
        ValueError: If the matrix is not physical or the indicator is invalid.
        RuntimeError: If terminal convergence is missing or outside tolerance.
    """
    from gsim.palace.capacitance import load_capacitance
    from gsim.palace.results import load_text_results

    from qpdk.models.datasets.capacitance import check_maxwell

    matrices = load_capacitance(dict(files), terminal_names=job.terminals)
    check_maxwell(matrices.maxwell)
    if problems := matrices.problems(rtol=1e-8):
        raise ValueError(f"Inconsistent Palace results: {problems}")
    if "error-indicators.csv" not in files:
        raise FileNotFoundError("error-indicators.csv is missing from the download")
    indicators = load_text_results({
        "error-indicators.csv": files["error-indicators.csv"]
    }).error_indicators
    if (
        indicators is None
        or not math.isfinite(indicators["norm"])
        or indicators["norm"] < 0
    ):
        raise ValueError("Invalid FEM error indicator")
    diagnostics = {"fem_error_indicator_norm": float(indicators["norm"])}
    from _palace import solver_diagnostics

    logs = sorted(name for name in files if name.endswith(".log"))
    kept = run / "results"
    kept.mkdir(exist_ok=True)
    for name in (*RESULT_FILES, *logs):
        if name in files:
            shutil.copy2(files[name], kept / Path(name).name)
    for name in logs:
        text = Path(files[name]).read_text(encoding="utf-8", errors="replace")
        if "KSP residual norm" in text:
            diagnostics |= solver_diagnostics(
                text, terminals=len(job.terminals), tolerance=job.tolerance
            )
            break
    else:
        raise RuntimeError("Missing Palace terminal convergence log")
    mesh = _read_json(run / "mesh.json") if (run / "mesh.json").is_file() else {}
    record = {
        "name": job.name,
        "job_id": job_id,
        "terminals": list(job.terminals),
        "maxwell_capacitance": matrices.maxwell.tolist(),
        "diagnostics": diagnostics,
        "tetrahedra": mesh.get("tetrahedra"),
    }
    _write_json(run / "complete.json", record)
    (sim_dir(run) / "palace.msh").unlink(missing_ok=True)
    return record


@dataclass(slots=True)
class Report:
    """What :func:`run_batches` did."""

    reused: list[str] = field(default_factory=list)
    reattached: list[str] = field(default_factory=list)
    resumed: list[str] = field(default_factory=list)
    """Saved jobs that were still ``created`` and were started on resume."""
    submitted: list[str] = field(default_factory=list)
    completed: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    batches: list[list[str]] = field(default_factory=list)


def unique_jobs(jobs: Sequence[Job]) -> list[Job]:
    """Drop jobs whose inputs, and so whose run, are identical."""
    seen: dict[str, Job] = {}
    for job in jobs:
        seen.setdefault(job.key, job)
    return list(seen.values())


def run_batches(
    jobs: Sequence[Job],
    *,
    workdir: Path,
    backend: Backend,
    max_concurrent: int = MAX_CONCURRENT,
    retry_failed: bool = False,
) -> Report:
    """Run jobs in batches; a batch is collected before the next is submitted.

    Jobs with ``complete.json`` are skipped. A job with ``job.json`` is
    reattached with its stored id; if that file says ``created`` and the cloud
    agrees, the job is started first. A job that failed is reported and left
    without ``complete.json``; it is submitted again only with
    ``retry_failed``. Meshing happens just before submission, so only one mesh
    is prepared at a time. Failed runs keep their inputs for diagnosis.

    Returns:
        The jobs that were reused, reattached, resumed, submitted, completed or
        failed.

    Raises:
        ValueError: If ``max_concurrent`` is not between 1 and ``MAX_CONCURRENT``.
    """
    if not 1 <= max_concurrent <= MAX_CONCURRENT:
        raise ValueError(f"max_concurrent must be in 1..{MAX_CONCURRENT}")
    workdir.mkdir(parents=True, exist_ok=True)
    downloads = workdir / "downloads"
    report = Report()
    batch: list[tuple[Job, str]] = []

    def collect() -> None:
        if not batch:
            return
        report.batches.append([job.name for job, _ in batch])
        outcome = backend.wait([job_id for _, job_id in batch], downloads)
        for job, job_id in batch:
            run = workdir / job.key
            result = outcome.get(job_id, RuntimeError("no result returned"))
            failure = result if isinstance(result, Exception) else None
            if failure is None:
                try:
                    finalize(job, run, result, job_id)
                except Exception as error:
                    failure = error
            if failure is not None:
                report.failed[job.name] = f"{type(failure).__name__}: {failure}"
                _write_json(
                    run / "failed.json",
                    {"job_id": job_id, "error": report.failed[job.name]},
                )
                logger.error(f"{job.name} failed: {report.failed[job.name]}")
            else:
                report.completed.append(job.name)
        batch.clear()

    # A resumed sweep can insert new points before jobs already running in the cloud.
    active = []
    waiting = []
    statuses = {}
    for job in unique_jobs(jobs):
        run = workdir / job.key
        if (run / "job.json").is_file() and not (run / "complete.json").is_file():
            job_id = _read_json(run / "job.json")["job_id"]
            statuses[job_id] = backend.status(job_id).casefold()
            if statuses[job_id] not in {"created", "failed"}:
                active.append(job)
                continue
        waiting.append(job)
    for job in (*active, *waiting):
        run = workdir / job.key
        if (run / "complete.json").is_file():
            report.reused.append(job.name)
            continue
        job_json = run / "job.json"
        if job_json.is_file():
            saved = _read_json(job_json)
            job_id = saved["job_id"]
            cloud_status = statuses[job_id]
            if cloud_status == "failed":
                if not retry_failed:
                    report.failed[job.name] = f"cloud job {job_id} failed"
                    continue
                job_json.unlink()
            else:
                # A crash can leave a running job marked created on disk.
                if (
                    saved.get("status", JOB_STARTED) == JOB_CREATED
                    and cloud_status == "created"
                ):
                    logger.info(f"Starting saved job {job_id} of {job.name}")
                    backend.start(job_id)
                    _save_job(run, job_id, JOB_STARTED)
                    report.resumed.append(job.name)
                logger.info(f"Reattaching {job.name}: job {job_id}")
                report.reattached.append(job.name)
                batch.append((job, job_id))
                if len(batch) == max_concurrent:
                    collect()
                continue
        prepared = job.prepare(run)
        _write_json(
            run / "mesh.json",
            {
                "tetrahedra": prepared.tetrahedra,
                "estimated_runtime_s": prepared.estimated_runtime_s,
                "sizing": prepared.sizing,
            },
        )
        logger.info(
            f"Submitting {job.name}: {prepared.tetrahedra} tetrahedra, "
            f"gsim heuristic {prepared.estimated_runtime_s} s, sizing {prepared.sizing}"
        )
        created = backend.create(prepared, run)
        job_id = created.job_id
        _save_job(run, job_id, JOB_CREATED if created.needs_start else JOB_CACHED)
        (run / "failed.json").unlink(missing_ok=True)
        if created.needs_start:
            backend.start(job_id)
            _save_job(run, job_id, JOB_STARTED)
        report.submitted.append(job.name)
        batch.append((job, job_id))
        if len(batch) == max_concurrent:
            collect()
    collect()
    return report
