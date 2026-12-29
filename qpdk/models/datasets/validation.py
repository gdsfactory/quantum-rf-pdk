"""Independent accuracy checks for electrostatic qubit datasets."""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from itertools import pairwise
from math import isfinite, prod
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import polars as pl
from jax.typing import ArrayLike

from qpdk.models.datasets.capacitance import (
    check_maxwell,
    differential_capacitance,
    maxwell_to_mutual,
)
from qpdk.models.datasets.metadata import QuantityKind
from qpdk.models.datasets.table import to_grid, validate

if TYPE_CHECKING:
    from qpdk.models.datasets.metadata import DatasetMetadata


def file_sha256(path: Path) -> str:
    """Hash a file without loading large evidence files into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_json(path: Path) -> Any:
    """Read one retained JSON artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def json_safe(value: Any) -> Any:
    """Keep nonfinite rejected values representable in strict JSON."""
    if isinstance(value, float) and not isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def static_solver_diagnostics(
    log: str, *, terminals: int, tolerance: float
) -> dict[str, float]:
    """Check retained Palace static-solve logs without loading a solver backend.

    Residual ratios assume zero initial guesses, enforced by the caller's native
    config checks. Auxiliary estimator solves do not describe terminal convergence.

    Returns:
        Worst terminal final/initial residual ratio and iteration count.

    Raises:
        RuntimeError: If terminal solves are missing or fail the requested tolerance.
    """
    cleaned = (
        "\n".join(
            re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", line).strip()
            for line in log.splitlines()
        )
        + "\n"
    )
    blocks = re.split(
        r"^It \d+/\d+:\s+Index\s*=\s*(\d+)[^\n]*\n",
        cleaned,
        flags=re.MULTILINE,
    )
    metrics = []
    for index, block in zip(blocks[1::2], blocks[2::2], strict=True):
        field_log = block.split("Updating solution error estimates", 1)[0]
        iterations = re.findall(r"solver converged in (\d+) iterations?\b", field_log)
        try:
            residuals = [
                float(value)
                for value in re.findall(r"KSP residual norm (\S+)", field_log)
            ]
        except ValueError as error:
            raise RuntimeError("Missing solver convergence in Palace log") from error
        if (
            re.search(
                r"did not converge|failed to converge|diverged",
                field_log,
                re.IGNORECASE,
            )
            or len(iterations) != 1
            or len(residuals) < 2
            or not all(isfinite(value) and value >= 0 for value in residuals)
            or residuals[0] <= 0
        ):
            raise RuntimeError("Missing solver convergence in Palace log")
        ratio = residuals[-1] / residuals[0]
        if not isfinite(ratio):
            raise RuntimeError("Missing solver convergence in Palace log")
        metrics.append((int(index), int(iterations[0]), ratio))
    if [index for index, _, _ in metrics] != list(range(1, terminals + 1)):
        raise RuntimeError("Missing terminal solves in Palace log")
    ratio = max(ratio for _, _, ratio in metrics)
    if ratio > tolerance * 1.00001:
        raise RuntimeError(f"Solver residual {ratio:g} exceeds tolerance {tolerance:g}")
    return {
        "solver_relative_residual": ratio,
        "solver_iterations": float(max(iterations for _, iterations, _ in metrics)),
    }


def compare_capacitances(
    actual: ArrayLike,
    reference: ArrayLike,
    *,
    terminals: Sequence[str],
    junction: tuple[str, str | None],
    rtol: float = 0.02,
    atol: float = 1e-17,
) -> dict[str, Any]:
    """Check matrix entries, ground sums and qubit charge energy against a solve.

    Tolerances apply separately to every entry, including weak mutual terms.
    Charge capacitances are checked with the readout both grounded and floating.
    ``atol`` is in F. An allowance fraction at most one passes the check.
    These checks run eagerly, outside JAX tracing.

    Returns:
        JSON-compatible errors and a combined pass flag.

    Raises:
        ValueError: If terminal conventions, tolerances or matrices are invalid.
    """
    a, b = jnp.asarray(actual), jnp.asarray(reference)
    n = len(terminals)
    if a.shape != (n, n) or b.shape != (n, n):
        raise ValueError("Matrices must match the ordered terminals")
    if (
        len(set(terminals)) != n
        or junction[0] not in terminals
        or junction[1] == junction[0]
        or (junction[1] is not None and junction[1] not in terminals)
    ):
        raise ValueError("Junction must name distinct terminals or reference ground")
    if rtol < 0 or atol <= 0:
        raise ValueError("Require nonnegative rtol and positive absolute tolerance")
    check_maxwell(a)
    check_maxwell(b)
    positive = terminals.index(junction[0])
    negative = None if junction[1] is None else terminals.index(junction[1])

    def charge(matrix: jnp.ndarray, *, grounded: bool) -> jnp.ndarray:
        if negative is None:
            return (
                matrix[positive, positive]
                if grounded
                else 1 / jnp.linalg.inv(matrix)[positive, positive]
            )
        if grounded:
            indices = jnp.asarray([positive, negative])
            return differential_capacitance(matrix[indices[:, None], indices[None, :]])
        return differential_capacitance(matrix, positive, negative)

    comparisons = {
        "matrix": (a, b),
        "ground": (a.sum(-1), b.sum(-1)),
        "qubit_readout_grounded": (charge(a, grounded=True), charge(b, grounded=True)),
        "qubit_readout_floating": (
            charge(a, grounded=False),
            charge(b, grounded=False),
        ),
    }
    errors = {
        name: {
            "max_absolute_F": float(jnp.max(jnp.abs(x - y))),
            "allowance_fraction": float(
                jnp.max(jnp.abs(x - y) / (atol + rtol * jnp.abs(y)))
            ),
        }
        for name, (x, y) in comparisons.items()
    }
    return {
        "errors": errors,
        "passed": all(error["allowance_fraction"] <= 1 for error in errors.values()),
    }


def compare_numerical_control(
    candidate: dict[str, Any],
    row: dict[str, Any],
    terminals: tuple[str, ...],
    junction: tuple[str, str | None],
    stable: tuple[str, ...],
) -> dict[str, Any]:
    """Compare identical geometry with one independently refined solver setting."""
    control = row["control"]
    if row["point"] != candidate["point"]:
        raise ValueError("Numerical controls must use the identical geometry")
    changed = {
        key
        for key in candidate["settings"]
        if candidate["settings"][key] != row["settings"][key]
    }
    allowed = {
        "fine-h": {"near_mesh", "far_mesh"},
        "hp4": {"order"},
        "domain": {"domain_pad"},
    }[control]
    if not changed or not changed <= allowed:
        raise ValueError("Numerical control changes unrelated solver settings")
    if (
        control == "fine-h"
        and any(row["settings"][key] >= candidate["settings"][key] for key in changed)
    ) or (
        control != "fine-h"
        and any(row["settings"][key] <= candidate["settings"][key] for key in changed)
    ):
        raise ValueError("Numerical control must refine the candidate")
    if any(
        candidate["source"]["provenance"][key] != row["source"]["provenance"][key]
        for key in stable
        if key != "settings"
    ):
        raise ValueError("Numerical control physics or solver provenance differs")
    return {
        "control": control,
        "point": row["point"],
        "candidate_source": candidate["source"],
        "reference_source": row["source"],
        "candidate_settings": candidate["settings"],
        "reference_settings": row["settings"],
        "candidate_maxwell_F": candidate["maxwell_F"],
        "reference_maxwell_F": row["maxwell_F"],
        **compare_capacitances(
            candidate["maxwell_F"],
            row["maxwell_F"],
            terminals=terminals,
            junction=junction,
        ),
    }


def validate_native_capacitances(
    frame: "pl.DataFrame",
    metadata: "DatasetMetadata",
    grid: Mapping[str, Sequence[float]],
    variants: Mapping[str, str],
    *,
    tolerance: float,
) -> dict[str, Any]:
    """Check eager native capacitance tables against an externally frozen grid.

    Every declared quantity must cover the full task grid before gridding can
    infer a smaller domain. Maxwell and mutual matrices must agree. The FEM
    indicator is nonnegative, not an accuracy bound. Iterations are nonnegative
    integers and relative residuals lie between zero and the solver tolerance.
    Synthetic fixtures can exercise these checks without claiming FEM admission.

    Returns:
        Raw values in metadata axis and terminal order for embedding as evidence.

    Raises:
        ValueError: If quantities, coordinates, matrices or diagnostics are invalid.
    """
    axes = [axis.name for axis in metadata.axes]
    if set(grid) != set(axes) or any(
        not len(coords)
        or list(coords) != sorted(set(coords))
        or not all(isfinite(value) for value in coords)
        for coords in grid.values()
    ):
        raise ValueError(
            "Native grid must have finite, unique, ascending metadata axes"
        )
    required = {
        "maxwell_capacitance",
        "mutual_capacitance",
        "fem_error_indicator_norm",
        "solver_iterations",
        "solver_relative_residual",
    }
    if not required <= {q.name for q in metadata.quantities}:
        raise ValueError("Native capacitance quantities or diagnostics are missing")
    for quantity in metadata.quantities:
        if quantity.name not in required:
            continue
        kind = {
            "maxwell_capacitance": QuantityKind.MAXWELL_CAPACITANCE,
            "mutual_capacitance": QuantityKind.MUTUAL_CAPACITANCE,
        }.get(quantity.name, QuantityKind.CIRCUIT_PARAMETER)
        if (
            quantity.kind != kind
            or quantity.complex
            or quantity.unit != ("1" if kind == QuantityKind.CIRCUIT_PARAMETER else "F")
        ):
            raise ValueError("Native capacitance quantity kinds or units differ")
    if set(variants) != set(metadata.variants):
        raise ValueError("Native variants differ from metadata")
    validate(frame, metadata)
    if any(
        frame[name].unique().to_list() != [value] for name, value in variants.items()
    ):
        raise ValueError("Native variant differs from its task")
    values = {}
    for quantity in metadata.quantities:
        selected = frame.filter(pl.col("quantity") == quantity.name)
        if any(
            selected[name].unique().sort().to_list() != list(grid[name])
            for name in axes
        ):
            raise ValueError(
                f"Native quantity {quantity.name} differs from its task grid"
            )
        values[quantity.name] = to_grid(
            frame, metadata, quantity.name, allow_missing=False, **variants
        ).values
    matrix = values["maxwell_capacitance"]
    check_maxwell(matrix)
    if not bool(
        jnp.allclose(
            values["mutual_capacitance"], maxwell_to_mutual(matrix), rtol=1e-9, atol=0
        )
    ):
        raise ValueError("Native Maxwell and mutual capacitances disagree")
    for name in (
        "fem_error_indicator_norm",
        "solver_iterations",
        "solver_relative_residual",
    ):
        samples = jnp.asarray(values[name])
        if not bool(jnp.isfinite(samples).all() & (samples >= 0).all()):
            raise ValueError(f"Native {name} must be finite and nonnegative")
    iterations = jnp.asarray(values["solver_iterations"])
    if not bool((iterations == jnp.floor(iterations)).all()):
        raise ValueError("Native solver_iterations must be integral")
    if (
        not isfinite(tolerance)
        or tolerance < 0
        or bool((jnp.asarray(values["solver_relative_residual"]) > tolerance).any())
    ):
        raise ValueError("Native residual exceeds its tolerance")
    return {name: array.tolist() for name, array in values.items()}


def held_out_coverage(
    grid: dict[str, list[float]],
    rows: list[dict[str, Any]],
    *,
    require_all: bool = False,
) -> dict[str, Any]:
    """Count distinct interior cells and both boundaries of every grid axis."""
    cells = set()
    boundaries = set()
    for row in rows:
        if not row["anchor"].startswith("dense-held-"):
            continue
        point = row["point"]
        cell = []
        for name, coords in grid.items():
            if point[name] in {coords[0], coords[-1]}:
                boundaries.add((name, point[name]))
            interval = next(
                (
                    i
                    for i, (lo, hi) in enumerate(pairwise(coords))
                    if lo < point[name] < hi
                ),
                None,
            )
            if interval is not None:
                cell.append(interval)
        if len(cell) == len(grid):
            cells.add(tuple(cell))
    total = prod(len(coords) - 1 for coords in grid.values())
    all_intervals = all(
        set(range(len(coords) - 1)) <= {cell[axis] for cell in cells}
        for axis, coords in enumerate(grid.values())
    )
    return {
        "interior_cells_tested": len(cells),
        "total_interior_cells": total,
        "tested_cell_indices": [list(cell) for cell in sorted(cells)],
        "boundaries_tested": [list(boundary) for boundary in sorted(boundaries)],
        "passed": len(cells) >= (total if require_all else min(64, total))
        and len(boundaries) == 2 * len(grid)
        and all_intervals,
    }
