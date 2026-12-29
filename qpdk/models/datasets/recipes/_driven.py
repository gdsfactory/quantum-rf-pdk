"""Resumable Palace sweeps for labelled N-port scattering datasets.

A recipe prepares the geometry, mesh, ports, sweep and config. This helper
runs one complete frequency sweep per geometry and stores all matrix entries
using the usual dataset schema. It makes no assumptions about port names,
layer stacks, or lumped versus wave ports.
"""

# Native solver imports need system libraries; keep previews independent of them.
# ruff: file-ignore[import-outside-top-level]

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable
from csv import reader
from dataclasses import dataclass, field
from functools import cache
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, cast

import numpy as np
import typer
from _palace import _run_palace, fingerprint, runtime
from _plan import count_points

from qpdk import PDK, logger
from qpdk.models.datasets import Axis, Dataset, DatasetMetadata, Quantity, QuantityKind
from qpdk.models.datasets.generate import (
    merge,
    partition_grid,
    sweep,
    write,
)

if TYPE_CHECKING:
    from gsim.palace import DrivenSim

_NUMBER = r"[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
_EXCITATION_HEADER = re.compile(r"^Sweeping excitation index (\d+) \((\d+)/(\d+)\):$")
_SWEEP_ITERATION = re.compile(rf"^It (\d+)/(\d+):\s*ω/2π\s*=\s*({_NUMBER})\s+GHz\b")


def _positive_real(value: Any, name: str) -> float:
    """Validate a numeric reference value."""
    number = float(value) if type(value) in {float, int} else math.nan
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a finite positive real number")
    return number


def _validate_provenance(provenance: dict[str, Any]) -> float:
    """Require a common real reference impedance and nonblank reference planes."""
    impedance = _positive_real(
        provenance.get("reference_impedance_ohm"), "reference_impedance_ohm"
    )
    planes = provenance.get("reference_planes")
    if not isinstance(planes, str) or not planes.strip():
        raise ValueError("Recipe provenance requires a nonblank reference_planes")
    return impedance


def _port_numbers(
    path: Path, terminals: tuple[str, ...], reference_impedance_ohm: float
) -> set[int]:
    """Validate port names and Z0 metadata, returning the actual port numbers."""
    data = json.loads(path.read_bytes())
    ports = data.get("ports") if isinstance(data, dict) else None
    if not isinstance(ports, list) or not ports:
        raise ValueError(f"Missing ports in {path}")
    numbers: set[int] = set()
    names: list[str] = []
    for entry in ports:
        if not isinstance(entry, dict) or not entry:
            raise ValueError(f"Invalid port entry in {path}")
        number = entry.get("portnumber")
        name = entry.get("name")
        if isinstance(number, bool) or not isinstance(number, int) or number < 1:
            raise ValueError(f"Invalid portnumber in {path}")
        if number in numbers:
            raise ValueError(f"Duplicate portnumber {number} in {path}")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError(f"Invalid or duplicate port name in {path}")
        if _positive_real(entry.get("Z0"), "Z0") != reference_impedance_ohm:
            raise ValueError(
                f"Port Z0 in {path} does not match reference_impedance_ohm"
            )
        numbers.add(number)
        names.append(name)
    if sorted(names) != sorted(terminals):
        raise ValueError(f"Unexpected ports in {path}: {names}")
    return numbers


def _fixed_sweep_blocks(
    lines: list[str],
    port_numbers: set[int],
    frequencies: list[float],
) -> dict[tuple[int, int], list[str]]:
    """Key complete fixed-sweep convergence blocks by port number and frequency."""
    if any(
        "Adaptive sampling" in line or line.startswith("Adding excitation index")
        for line in lines
    ):
        raise ValueError("Only fixed nonadaptive driven sweeps are admitted")
    result: dict[tuple[int, int], list[str]] = {}
    seen: set[int] = set()
    port = None
    block = None
    for line in lines:
        if line.startswith("Sweeping excitation index"):
            header = _EXCITATION_HEADER.fullmatch(line)
            if (
                not header
                or int(header[3]) != len(port_numbers)
                or int(header[2]) != len(seen) + 1
            ):
                raise ValueError("Invalid excitation header")
            port = int(header[1])
            if port in seen or port not in port_numbers:
                raise ValueError(f"Duplicate excitation or unexpected port {port}")
            seen.add(port)
            block = None
        elif line.startswith("It ") and "ω/2π" in line:
            if port is None:
                if len(port_numbers) != 1:
                    raise ValueError("Missing excitation header")
                port = next(iter(port_numbers))
                seen.add(port)
            step = _SWEEP_ITERATION.match(line)
            if (
                not step
                or int(step[2]) != len(frequencies)
                or not 1 <= int(step[1]) <= len(frequencies)
            ):
                raise ValueError("Invalid frequency iteration header")
            index = int(step[1]) - 1
            # Palace rounds the log to four significant figures, even on dense sweeps.
            if not math.isclose(
                float(step[3]), float(f"{frequencies[index] / 1e9:.3e}")
            ):
                raise ValueError("Unexpected frequency in solver log")
            if (port, index) in result:
                raise ValueError("Duplicate frequency block")
            block = [line]
            result[port, index] = block
        elif block is not None:
            block.append(line)
    if len(result) != len(port_numbers) * len(frequencies):
        raise ValueError("Missing frequency or excitation convergence blocks")
    return result


@dataclass(frozen=True, slots=True, kw_only=True)
class Recipe:
    """Describe a passive N-port experiment and how to prepare each geometry.

    The generator runs one complete frequency sweep per geometry and stores
    every complex S-parameter in the requested terminal order. Each port needs
    its own independent excitation and a real, positive reference impedance.

    Args:
        name: Dataset identifier, also used for the default output directory.
        script: Recipe source path, usually ``Path(__file__)``. Its checksum is
            recorded with the dataset to identify the code that generated it.
        grid: Numeric geometry parameters and their sampled values. All
            combinations are simulated, with lengths in um unless overridden
            by ``axis_units``. These axes are interpolated by the dataset model.
        frequencies: Full frequency grid in Hz, finite, positive and strictly
            increasing. The prepared solver sweep must return these frequencies
            for every geometry and excitation.
        terminals: Port names in matrix row and column order. These must match
            the names configured by ``prepare`` and become the SAX model ports.
        prepare: Callable ``prepare(point, output, processes)`` returning a
            meshed ``DrivenSim`` with its ports, sweep and final config written
            in ``output``. ``point`` contains one value from each grid axis and
            variant, and ``processes`` is the requested MPI process count. The
            generator runs the returned simulation and collects its results.
        description: Short description of the device and its physical setting,
            stored with the dataset for users loading it later.
        provenance: JSON-serializable settings and assumptions, including mesh,
            materials, port reference impedances and reference planes. Include
            every setting that affects the solve. Must contain a finite positive
            real ``reference_impedance_ohm`` shared by all terminals and a
            nonblank ``reference_planes`` string. These values form part of the
            cache key, so changing them starts new simulations.
        reference_ground: Name of the common reference conductor in the dataset
            metadata. Configure the actual ground geometry and boundaries in
            ``prepare``.
        variants: Discrete choices sampled alongside the numeric grid, such as
            ``{"n_turns": ["3", "5"]}``. Values are strings and are selected
            explicitly when loading a model, rather than interpolated.
        axis_units: Unit labels for numeric grid axes, defaulting to ``"um"``.
            These labels do not convert values; ``prepare`` must interpret them
            consistently. Frequency is always stored in Hz.
        reciprocal: Whether to check that exchanging input and output ports
            leaves the response unchanged. Set False for nonreciprocal media.
            Passivity is checked in either case.
    """

    name: str
    script: Path
    grid: dict[str, list[float]]
    frequencies: list[float]
    terminals: tuple[str, ...]
    prepare: Callable[[dict[str, float | str], Path, int], DrivenSim]
    description: str
    provenance: dict[str, Any]
    reference_ground: str = "ground"
    variants: dict[str, list[str]] = field(default_factory=dict)
    axis_units: dict[str, str] = field(default_factory=dict)
    reciprocal: bool = True

    def __post_init__(self) -> None:
        """Reject invalid frequency grids and incomplete physical provenance."""
        if not self.frequencies or any(
            not np.isfinite(f) or f <= 0 for f in self.frequencies
        ):
            raise ValueError("Frequencies must be finite and positive")
        if any(
            a >= b for a, b in zip(self.frequencies, self.frequencies[1:], strict=False)
        ):
            raise ValueError("Frequencies must be strictly increasing")
        _validate_provenance(self.provenance)


def response(
    run: Path,
    terminals: tuple[str, ...],
    frequencies: list[float],
    *,
    reference_impedance_ohm: float = 50.0,
    reciprocal: bool = True,
) -> np.ndarray:
    """Read a complete converged fixed sweep in the requested port order.

    Require convergence evidence for every excitation and frequency block,
    exact named terminal metadata with matching Z0, and finite S-parameters.
    Allow 0.005 absolute reciprocity error and 0.01 passivity excess. These
    are numerical sanity checks, not mesh or interpolation accuracy bounds.

    Returns:
        Complex array with frequency, output port and input port dimensions.

    Raises:
        ValueError: If convergence, port coverage, reciprocity or passivity fails.
    """
    from gsim.palace._validation_log import (
        clean_lines,
        solver_checks,
    )
    from gsim.palace.results import (
        _find_port_info,
        _parse_sparam_col,
        _resolve_source,
        load_sparams,
    )

    impedance = _positive_real(reference_impedance_ohm, "reference_impedance_ohm")
    lines = clean_lines((run / "solver.log").read_text())
    checks, _ = solver_checks(lines, estimator_disabled=False)
    if checks.status != "passed":
        raise ValueError(f"Driven solver did not converge in {run}")
    csv_path = cast(Path, _resolve_source(run)[0])
    info_path = _find_port_info(run, csv_path)
    if info_path is None:
        raise ValueError(f"Missing port_information.json in {run}")
    port_numbers = _port_numbers(info_path, terminals, impedance)
    for (port, index), block in _fixed_sweep_blocks(
        lines, port_numbers, frequencies
    ).items():
        block_checks, _ = solver_checks(block, estimator_disabled=False)
        if block_checks.status != "passed":
            raise ValueError(
                f"Missing or failed convergence for excitation {port}, "
                f"frequency {frequencies[index]:g} Hz in {run}"
            )
    data = load_sparams(run)
    if set(data.port_names) != set(terminals):
        raise ValueError(f"Unexpected ports in {run}: {data.port_names}")
    with csv_path.open(newline="") as stream:
        columns = next(reader(stream))
    parts: dict[tuple[int, int], set[str]] = {}
    for column in columns:
        if (parsed := _parse_sparam_col(column.strip())) is not None:
            i, j, kind = parsed
            parts.setdefault((i, j), set()).add(kind)
    # The result reader supplies zero phase for a missing column.
    if len(parts) != len(terminals) ** 2 or any(
        kinds != {"db", "deg"} for kinds in parts.values()
    ):
        raise ValueError(f"Incomplete complex S-parameter columns in {run}")
    np.testing.assert_allclose(
        np.asarray(data.freq) * 1e9, frequencies, rtol=1e-8, atol=1e-3
    )
    matrix = np.stack(
        [np.stack([data[a, b].complex for b in terminals], axis=-1) for a in terminals],
        axis=-2,
    )
    if (
        matrix.shape != (len(frequencies), len(terminals), len(terminals))
        or not np.isfinite(matrix).all()
    ):
        raise ValueError(f"Incomplete or nonfinite S-parameters in {run}")
    if reciprocal and np.max(np.abs(matrix - matrix.swapaxes(-1, -2))) > 0.005:
        raise ValueError(f"Scattering reciprocity failed in {run}")
    if np.linalg.svd(matrix, compute_uv=False).max() > 1.01:
        raise ValueError(f"Scattering passivity failed in {run}")
    return matrix


def generate(
    recipe: Recipe,
    *,
    grid: dict[str, list[float]],
    output: Path,
    workdir: Path,
    executable: Path | None = None,
    sif: Path | None = None,
    processes: int = 4,
    container_binary: str = "palace-x86_64.bin",
) -> Dataset:
    """Run each geometry once and write a complete complex frequency grid."""
    impedance = _validate_provenance(recipe.provenance)
    PDK.activate()
    execution, files = runtime(executable, sif, container_binary)
    provenance = {
        **fingerprint(recipe.script),
        **files,
        **recipe.provenance,
        "driven_helper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "processes": processes,
        "reciprocal": recipe.reciprocal,
        "diagnostics": "Converged at every frequency and excitation; reciprocity error <= 0.005 when requested; maximum singular value <= 1.01",
    }
    if "linear_initial_guess" not in recipe.provenance:
        provenance.pop("linear_initial_guess", None)
    metadata = DatasetMetadata(
        name=recipe.name,
        description=recipe.description,
        axes=(
            *(
                Axis(name=name, unit=recipe.axis_units.get(name, "um"))
                for name in recipe.grid
            ),
            Axis(name="frequency", unit="Hz"),
        ),
        variants=tuple(recipe.variants),
        terminals=recipe.terminals,
        reference_ground=recipe.reference_ground,
        quantities=(
            Quantity(
                name="s_parameters",
                kind=QuantityKind.S_PARAMETERS,
                unit="1",
                complex=True,
            ),
        ),
        provenance=provenance,
    )

    @cache
    def solve_geometry(values: tuple[float | str, ...]) -> np.ndarray:
        point = dict(zip((*recipe.grid, *recipe.variants), values, strict=True))
        inputs = {
            "point": point,
            "frequencies_Hz": recipe.frequencies,
            "terminals": recipe.terminals,
            "provenance": {
                name: value
                for name, value in provenance.items()
                if name != "generator_sha256"
            },
        }
        key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[
            :20
        ]
        run = workdir.resolve() / key
        complete = run / "complete.json"
        if not complete.exists():
            run.mkdir(parents=True, exist_ok=True)
            (run / "inputs.json").write_text(json.dumps(inputs, indent=2))
            recipe.prepare(point, run, processes)
            _run_palace(execution, run, processes)
        matrix = response(
            run,
            recipe.terminals,
            recipe.frequencies,
            reference_impedance_ohm=impedance,
            reciprocal=recipe.reciprocal,
        )
        complete.write_text(json.dumps({"terminals": recipe.terminals}))
        return matrix

    def solve(frequency: float, **point: float | str) -> dict[str, np.ndarray]:
        matrix = solve_geometry(
            tuple(point[name] for name in (*recipe.grid, *recipe.variants))
        )
        return {"s_parameters": matrix[recipe.frequencies.index(frequency)]}

    data = write(
        output,
        metadata,
        sweep(
            metadata, solve, {**grid, "frequency": recipe.frequencies}, recipe.variants
        ),
    )
    for values in product(*recipe.variants.values()):
        data.grid(
            "s_parameters",
            allow_missing=False,
            **dict(zip(recipe.variants, values, strict=True)),
        )
    return data


def run_cli(recipe: Recipe) -> None:
    """Preview, generate geometry shards, or merge their full frequency sweeps."""

    def main(
        dry_run: bool = False,
        shard: Annotated[int, typer.Option(min=0)] = 0,
        shards: Annotated[int, typer.Option(min=1)] = 1,
        merge_shards: Annotated[list[Path] | None, typer.Option()] = None,
        output: Path | None = None,
        workdir: Path | None = None,
        executable: Path | None = None,
        sif: Path | None = None,
        processes: Annotated[int, typer.Option(min=1)] = 4,
        container_binary: str = "palace-x86_64.bin",
    ) -> None:
        """Generate an N-port S-parameter dataset with Palace."""
        if executable is not None and sif is not None:
            raise typer.BadParameter("Choose --executable or --sif")
        output = output or Path("build/datasets") / recipe.name
        workdir = workdir or Path("build/palace") / recipe.name
        if merge_shards:
            merge(
                merge_shards,
                output,
                grid={**recipe.grid, "frequency": recipe.frequencies},
                variants=recipe.variants,
            )
            return
        grid = partition_grid(recipe.grid, shard=shard, shards=shards)
        count = count_points(grid, recipe.variants)
        if dry_run:
            logger.info(
                f"{recipe.name}: {count} geometries, "
                f"{len(recipe.frequencies)} frequencies, "
                f"{len(recipe.terminals)} excitations"
            )
        else:
            generate(
                recipe,
                grid=grid,
                output=output,
                workdir=workdir,
                executable=executable,
                sif=sif,
                processes=processes,
                container_binary=container_binary,
            )

    typer.run(main)
