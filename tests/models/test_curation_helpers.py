"""Shared curation helpers keep their numerical and JSON behavior."""

import hashlib
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from qpdk.models.datasets import validation
from qpdk.models.datasets.recipes import (
    curate_double_pad,
    curate_flipmon_bonded,
    curate_qubit_readout,
    curate_xmon,
)


def test_curate_modules_share_validation_helpers() -> None:
    shared: dict[ModuleType, dict[str, Any]] = {
        curate_double_pad: {
            "_sha256": validation.file_sha256,
            "_json": validation.load_json,
            "_json_safe": validation.json_safe,
        },
        curate_flipmon_bonded: {
            "_sha256": validation.file_sha256,
            "_coverage": validation.held_out_coverage,
            "_numerical_comparison": validation.compare_numerical_control,
            "_safe": validation.json_safe,
        },
        curate_qubit_readout: {
            "_coverage": validation.held_out_coverage,
            "_numerical_comparison": validation.compare_numerical_control,
        },
        curate_xmon: {
            "_sha256": validation.file_sha256,
            "_json": validation.load_json,
            "_json_safe": validation.json_safe,
            "_coverage": validation.held_out_coverage,
            "_numerical_comparison": validation.compare_numerical_control,
        },
    }
    for module, attributes in shared.items():
        for name, helper in attributes.items():
            assert getattr(module, name) is helper


def test_file_sha256_and_load_json(tmp_path: Path) -> None:
    path = tmp_path / "artifact.json"
    payload = {"name": "fixture", "values": [1, 2.5]}
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert validation.file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()
    assert validation.load_json(path) == payload


def test_json_safe_preserves_strict_json_without_mutating_input() -> None:
    nested = {
        "finite": 1.5,
        "nan": float("nan"),
        "infinity": float("inf"),
        "items": (1.0, float("-inf"), [2.0]),
    }
    result = validation.json_safe(nested)
    assert result == {
        "finite": 1.5,
        "nan": "nan",
        "infinity": "inf",
        "items": [1.0, "-inf", [2.0]],
    }
    assert isinstance(nested["items"], tuple)
    json.dumps(result, allow_nan=False)


def test_held_out_coverage_counts_cells_and_boundaries() -> None:
    grid = {"a": [0.0, 1.0, 2.0], "b": [0.0, 1.0, 2.0]}
    points = [{"a": a, "b": b} for a in (0.5, 1.5) for b in (0.5, 1.5)]
    points += [{"a": a, "b": 0.5} for a in (0.0, 2.0)]
    points += [{"a": 0.5, "b": b} for b in (0.0, 2.0)]
    rows = [{"anchor": f"dense-held-{i}", "point": p} for i, p in enumerate(points)]
    report = validation.held_out_coverage(grid, rows)
    assert report == {
        "interior_cells_tested": 4,
        "total_interior_cells": 4,
        "tested_cell_indices": [[0, 0], [0, 1], [1, 0], [1, 1]],
        "boundaries_tested": [["a", 0.0], ["a", 2.0], ["b", 0.0], ["b", 2.0]],
        "passed": True,
    }
    assert not validation.held_out_coverage(grid, rows[:-1])["passed"]
    ignored = validation.held_out_coverage(
        grid, [*rows, {"anchor": "nominal", "point": {"a": 1.0, "b": 1.0}}]
    )
    assert ignored == report


def _numerical_fixture() -> tuple[dict[str, Any], dict[str, Any]]:
    """Build one identical-geometry fine-h reference pair."""
    settings = {
        "near_mesh": 2.0,
        "far_mesh": 10.0,
        "order": 3,
        "domain_pad": 100.0,
    }
    matrix = [[1e-13, -2e-14], [-2e-14, 1e-13]]
    candidate = {
        "point": {"a": 1.0},
        "settings": settings,
        "source": {"provenance": {"solver": "palace", "settings": settings}},
        "maxwell_F": matrix,
    }
    row = {
        "control": "fine-h",
        "point": {"a": 1.0},
        "settings": settings | {"near_mesh": 1.0, "far_mesh": 5.0},
        "source": {"provenance": {"solver": "palace", "settings": settings}},
        "maxwell_F": matrix,
    }
    return candidate, row


def test_compare_numerical_control_accepts_only_refinement() -> None:
    candidate, row = _numerical_fixture()
    result = validation.compare_numerical_control(
        candidate, row, ("a", "b"), ("a", None), ("solver", "settings")
    )
    assert result["passed"]
    assert result["control"] == "fine-h"
    assert result["candidate_maxwell_F"] == candidate["maxwell_F"]

    unrelated = row | {"settings": candidate["settings"] | {"order": 4}}
    with pytest.raises(ValueError, match="unrelated solver settings"):
        validation.compare_numerical_control(
            candidate, unrelated, ("a", "b"), ("a", None), ("solver",)
        )

    coarser = row | {"settings": candidate["settings"] | {"near_mesh": 3.0}}
    with pytest.raises(ValueError, match="refine the candidate"):
        validation.compare_numerical_control(
            candidate, coarser, ("a", "b"), ("a", None), ("solver",)
        )

    moved = row | {"point": {"a": 2.0}}
    with pytest.raises(ValueError, match="identical geometry"):
        validation.compare_numerical_control(
            candidate, moved, ("a", "b"), ("a", None), ("solver",)
        )

    changed_physics = row | {
        "source": {"provenance": {"solver": "other", "settings": candidate["settings"]}}
    }
    with pytest.raises(ValueError, match="provenance differs"):
        validation.compare_numerical_control(
            candidate, changed_physics, ("a", "b"), ("a", None), ("solver",)
        )
