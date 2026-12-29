"""Read-only summaries of dataset metadata, tables and validation evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from qpdk.models.datasets import (
    Axis,
    Dataset,
    DatasetMetadata,
    Quantity,
    QuantityKind,
)
from qpdk.models.datasets.generate import sweep

if TYPE_CHECKING:
    import polars as pl


def _synthetic_metadata(validation: dict[str, object] | None = None) -> DatasetMetadata:
    provenance: dict[str, object] = {
        "solver": "analytical_fixture",
        "versions": {"fixture": "1.0"},
        "reference_planes": "port reference planes",
        "reference_impedance_ohm": 75.0,
    }
    if validation is not None:
        provenance["validation"] = validation
    return DatasetMetadata(
        name="inspection_fixture",
        description="Synthetic dataset for inspection tests.",
        synthetic=True,
        axes=(
            Axis(name="length", unit="um", validated=(2.0, 8.0)),
            Axis(name="frequency", unit="Hz"),
        ),
        variants=("layout",),
        quantities=(
            Quantity(
                name="maxwell_capacitance",
                kind=QuantityKind.MAXWELL_CAPACITANCE,
                unit="F",
            ),
            Quantity(
                name="solver_relative_residual",
                kind=QuantityKind.CIRCUIT_PARAMETER,
                unit="1",
            ),
        ),
        terminals=("out", "in"),
        reference_ground="frame",
        provenance=provenance,
    )


def _synthetic_frame(metadata: DatasetMetadata) -> pl.DataFrame:
    def solve(length: float, frequency: float, layout: str) -> dict | None:
        if (length, layout, frequency) == (1.0, "b", 1e9):
            return None
        return {
            "maxwell_capacitance": [
                [1.0e-15, -0.5e-15],
                [-0.5e-15, 2.0e-15],
            ],
            "solver_relative_residual": 1e-10,
        }

    return sweep(
        metadata,
        solve,
        {"length": [1.0, 5.0, 10.0], "frequency": [1e9, 2e9]},
        {"layout": ["b", "a"]},
    )


def test_bundled_meander_sparameters_description() -> None:
    data = Dataset("meander_sparameters_palace")
    summary = json.loads(json.dumps(data.describe()))
    assert summary["name"] == "meander_sparameters_palace"
    assert summary["synthetic"] is False
    assert summary["terminals"] == ["o1", "o2"]
    assert summary["reference_ground"] == "coplanar_return_frame"
    assert summary["reference_impedance_ohm"] == pytest.approx(50.0)
    assert summary["reference_planes"] == (
        "Wire ends, each excited across the 20 um gap to the ground frame, without de-embedding"
    )
    axes = {axis["name"]: axis for axis in summary["axes"]}
    assert list(axes) == ["turn_length", "wire_width", "wire_gap", "frequency"]
    assert (
        axes["turn_length"]["unit"],
        axes["turn_length"]["count"],
        axes["turn_length"]["min"],
        axes["turn_length"]["max"],
    ) == ("um", 9, 100.0, 300.0)
    assert (
        axes["wire_width"]["count"],
        axes["wire_width"]["min"],
        axes["wire_width"]["max"],
    ) == (3, 1.0, 2.0)
    assert (
        axes["wire_gap"]["count"],
        axes["wire_gap"]["min"],
        axes["wire_gap"]["max"],
    ) == (3, 2.0, 8.0)
    assert axes["frequency"]["unit"] == "Hz"
    assert axes["frequency"]["count"] == 40
    assert axes["frequency"]["min"] == pytest.approx(0.5e9)
    assert axes["frequency"]["max"] == pytest.approx(20e9)
    assert summary["variants"] == {"n_turns": ["3", "5", "7"]}
    assert summary["status_counts"] == {"ok": 38880}
    assert summary["quantities"] == [
        {
            "name": "s_parameters",
            "kind": "s_parameters",
            "unit": "1",
            "complex": True,
            "matrix": True,
        }
    ]
    assert summary["solver"] == "Palace"
    assert isinstance(summary["versions"], dict)
    assert "qpdk" in summary["versions"]


def test_bundled_meander_sparameters_validation_report() -> None:
    report = json.loads(
        json.dumps(Dataset("meander_sparameters_palace").validation_report())
    )
    assert report["dataset"] == "meander_sparameters_palace"
    interpolation = report["evidence"]["interpolation"]
    assert interpolation["type"] == "object"
    assert {"checks", "passed"} <= set(interpolation["keys"])
    assert interpolation["passed"] is True


def test_bundled_meander_ground_capacitance_description() -> None:
    data = Dataset("meander_ground_capacitance_palace")
    summary = json.loads(json.dumps(data.describe()))
    assert summary["synthetic"] is False
    assert summary["terminals"] == ["winding"]
    assert summary["reference_ground"] == "coplanar_return_frame"
    assert summary["reference_planes"] is None
    assert summary["reference_impedance_ohm"] is None
    axes = {axis["name"]: axis for axis in summary["axes"]}
    assert list(axes) == ["turn_length", "wire_width", "wire_gap"]
    assert (
        axes["turn_length"]["unit"],
        axes["turn_length"]["count"],
        axes["turn_length"]["min"],
        axes["turn_length"]["max"],
    ) == ("um", 3, 100.0, 300.0)
    assert (
        axes["wire_width"]["count"],
        axes["wire_width"]["min"],
        axes["wire_width"]["max"],
    ) == (2, 1.0, 2.0)
    assert (
        axes["wire_gap"]["count"],
        axes["wire_gap"]["min"],
        axes["wire_gap"]["max"],
    ) == (3, 2.0, 8.0)
    assert summary["variants"] == {"n_turns": ["3", "5", "7"]}
    assert summary["status_counts"] == {"ok": 270}
    assert [quantity["name"] for quantity in summary["quantities"]] == [
        "maxwell_capacitance",
        "mutual_capacitance",
        "fem_error_indicator_norm",
        "solver_relative_residual",
        "solver_iterations",
    ]
    report = json.loads(json.dumps(data.validation_report()))
    assert report["evidence"]["samples"] == {"type": "list", "count": 14}


def test_synthetic_description_and_absent_validation(tmp_path: Path) -> None:
    metadata = _synthetic_metadata()
    data = Dataset(tmp_path / "dataset", metadata)
    data.append(_synthetic_frame(metadata))
    summary = json.loads(json.dumps(data.describe()))
    assert summary["description"] == "Synthetic dataset for inspection tests."
    assert summary["synthetic"] is True
    assert summary["terminals"] == ["out", "in"]
    assert summary["reference_ground"] == "frame"
    assert summary["reference_planes"] == "port reference planes"
    assert summary["reference_impedance_ohm"] == pytest.approx(75.0)
    assert summary["variants"] == {"layout": ["a", "b"]}
    assert summary["axes"] == [
        {
            "name": "length",
            "unit": "um",
            "count": 3,
            "min": 1.0,
            "max": 10.0,
            "validated": [2.0, 8.0],
        },
        {
            "name": "frequency",
            "unit": "Hz",
            "count": 2,
            "min": 1e9,
            "max": 2e9,
            "validated": None,
        },
    ]
    assert summary["quantities"] == [
        {
            "name": "maxwell_capacitance",
            "kind": "maxwell_capacitance",
            "unit": "F",
            "complex": False,
            "matrix": True,
        },
        {
            "name": "solver_relative_residual",
            "kind": "circuit_parameter",
            "unit": "1",
            "complex": False,
            "matrix": False,
        },
    ]
    assert summary["status_counts"] == {"failed": 5, "ok": 55}
    assert summary["solver"] == "analytical_fixture"
    assert summary["versions"] == {"fixture": "1.0"}
    versions = summary["versions"]
    assert isinstance(versions, dict)
    versions["fixture"] = "changed"
    assert data.metadata.provenance["versions"] == {"fixture": "1.0"}
    assert data.validation_report() == {
        "dataset": "inspection_fixture",
        "passed": None,
        "evidence": {},
    }


def test_validation_report_does_not_infer_pass_from_subchecks(tmp_path: Path) -> None:
    validation: dict[str, object] = {
        "interpolation": {"passed": True, "checks": [1, 2, 3]},
        "convergence": {"convergence_passed": True},
    }
    data = Dataset(tmp_path, _synthetic_metadata(validation))
    report = json.loads(json.dumps(data.validation_report()))
    assert report["dataset"] == "inspection_fixture"
    assert report["passed"] is None
    assert list(report["evidence"]) == ["convergence", "interpolation"]
    assert report["evidence"]["interpolation"] == {
        "type": "object",
        "keys": ["checks", "passed"],
        "passed": True,
    }
    assert report["evidence"]["convergence"] == {
        "type": "object",
        "keys": ["convergence_passed"],
    }


@pytest.mark.parametrize(("passed", "expected"), [(True, True), (False, False)])
def test_validation_report_uses_explicit_passed(
    tmp_path: Path, passed: bool, expected: bool
) -> None:
    data = Dataset(
        tmp_path,
        _synthetic_metadata({
            "passed": passed,
            "samples": [{}, {}],
            "note": "text",
        }),
    )
    report = json.loads(json.dumps(data.validation_report()))
    assert report["passed"] is expected
    assert list(report["evidence"]) == ["note", "passed", "samples"]
    assert report["evidence"]["passed"] == {"type": "boolean", "value": expected}
    assert report["evidence"]["samples"] == {"type": "list", "count": 2}
    assert report["evidence"]["note"] == {"type": "string", "value": "text"}


def test_validation_report_ignores_non_boolean_passed(tmp_path: Path) -> None:
    data = Dataset(tmp_path, _synthetic_metadata({"passed": "yes"}))
    assert data.validation_report()["passed"] is None


def test_nonfinite_evidence(tmp_path: Path) -> None:
    data = Dataset(tmp_path, _synthetic_metadata({"error": float("inf")}))
    json.dumps(data.validation_report(), allow_nan=False)
