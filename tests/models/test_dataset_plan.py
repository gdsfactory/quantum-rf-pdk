"""Dataset previews validate and report the same shard and chunk plan as runs."""

import importlib
from collections.abc import Callable
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import gdsfactory as gf
import jax.numpy as jnp
import pytest
import typer
from typer.testing import CliRunner, Result

from qpdk.models.datasets.generate import partition_grid
from qpdk.models.datasets.recipes._plan import chunk_points, count_points
from qpdk.tech import LAYER

GRID = {"width": [2.0, 4.0, 6.0, 8.0, 10.0]}


@pytest.fixture
def driven(monkeypatch: pytest.MonkeyPatch) -> Any:
    scripts = Path(__file__).resolve().parents[2] / "qpdk/models/datasets/recipes"
    monkeypatch.syspath_prepend(str(scripts))
    return importlib.import_module("_driven")


@pytest.fixture
def experiment(monkeypatch: pytest.MonkeyPatch) -> Any:
    scripts = Path(__file__).resolve().parents[2] / "qpdk/models/datasets/recipes"
    monkeypatch.syspath_prepend(str(scripts))
    return importlib.import_module("_experiment")


def _run_cli(
    monkeypatch: pytest.MonkeyPatch, module: Any, recipe: Any, args: list[str]
) -> tuple[Result, Mock]:
    app = typer.Typer()
    monkeypatch.setattr(module.typer, "run", app.command())
    info = Mock()
    monkeypatch.setattr(module, "logger", SimpleNamespace(info=info))
    module.run_cli(recipe)
    return CliRunner().invoke(app, args), info


def _driven_recipe(driven: Any) -> Any:
    return driven.Recipe(
        name="plan-fixture",
        script=Path(__file__),
        grid=GRID,
        frequencies=[1e9, 2e9, 3e9],
        variants={"turns": ["3", "5"]},
        terminals=("o1", "o2"),
        prepare=Mock(),
        description="Plan fixture for previews.",
        provenance={"reference_impedance_ohm": 50.0, "reference_planes": "Fixture"},
    )


def _geometry(experiment: Any) -> Callable[..., Any]:
    def geometry(point: dict[str, float | str], _settings: Any, _processes: int) -> Any:
        component = gf.Component()
        width = float(point["width"])
        for name, x in (("a", 0.0), ("b", 10.0)):
            component.add_polygon(
                [(x, 0), (x + width, 0), (x + width, 4), (x, 4)],
                layer=LAYER.M1_DRAW,
            )
            component.add_port(name, center=(x, 2), width=1, layer=LAYER.M1_DRAW)
        return experiment.Geometry(
            component=component,
            bounds=(-10.0, -10.0, 20.0 + width, 14.0),
            terminal_ports={"a": "a", "b": "b"},
        )

    return geometry


def _experiment_recipe(
    experiment: Any,
    *,
    variants: dict[str, list[str]] | None = None,
    geometry: Callable[..., Any] | None = None,
) -> Any:
    return experiment.Recipe(
        name="experiment-plan",
        script=Path(__file__),
        grid=GRID,
        variants=variants or {},
        terminals=("a", "b"),
        geometry=geometry or Mock(),
        description="Plan fixture for previews.",
        provenance={"reference_impedance_ohm": 50.0, "reference_planes": "Fixture"},
    )


def test_chunk_points_splits_uneven_grid_without_gaps() -> None:
    parts = [chunk_points(GRID, chunk=i, chunks=3) for i in range(3)]
    assert [len(part) for part in parts] == [2, 2, 1]
    assert parts[0] == [(2.0,), (8.0,)]
    assert parts[1] == [(4.0,), (10.0,)]
    assert parts[2] == [(6.0,)]
    flattened = [point for part in parts for point in part]
    assert len(flattened) == 5
    assert set(flattened) == set(product(*GRID.values()))


def test_chunk_points_flattens_product_in_grid_order() -> None:
    grid = {"a": [1.0, 2.0], "b": [10.0, 20.0, 30.0]}
    parts = [chunk_points(grid, chunk=i, chunks=4) for i in range(4)]
    assert [len(part) for part in parts] == [2, 2, 1, 1]
    assert parts[0] == [(1.0, 10.0), (2.0, 20.0)]
    flattened = [point for part in parts for point in part]
    assert set(flattened) == set(product(*grid.values()))


@pytest.mark.parametrize(("chunk", "chunks"), [(-1, 2), (2, 2), (0, 0), (5, 5), (0, 6)])
def test_chunk_points_rejects_bad_plans(chunk: int, chunks: int) -> None:
    with pytest.raises(ValueError, match="Require"):
        chunk_points(GRID, chunk=chunk, chunks=chunks)


def test_count_points_includes_variants_and_chunk_counts() -> None:
    variants = {"turns": ["3", "5"], "film": ["a", "b"]}
    assert count_points(GRID, variants) == 20
    assert count_points(GRID, chunk=0, chunks=3) == 2
    assert count_points(GRID, chunk=1, chunks=3) == 2
    assert count_points(GRID, chunk=2, chunks=3) == 1
    with pytest.raises(ValueError, match="without variants"):
        count_points(GRID, variants, chunk=0, chunks=2)
    with pytest.raises(ValueError, match="Every variant"):
        count_points(GRID, {"turns": []})


@pytest.mark.parametrize(("shard", "shards"), [(-1, 2), (2, 2), (0, 0), (0, 6)])
def test_partition_grid_rejects_bad_shards(shard: int, shards: int) -> None:
    with pytest.raises(ValueError, match="Require"):
        partition_grid(GRID, shard=shard, shards=shards)


@pytest.mark.parametrize(
    ("shard", "expected_grid", "count"),
    [
        (0, {"width": [2.0, 8.0]}, 4),
        (1, {"width": [4.0, 10.0]}, 4),
        (2, {"width": [6.0]}, 2),
    ],
)
def test_driven_dry_run_reports_shard_and_variant_count(
    driven: Any,
    monkeypatch: pytest.MonkeyPatch,
    shard: int,
    expected_grid: dict[str, list[float]],
    count: int,
) -> None:
    recipe = _driven_recipe(driven)
    generate = Mock()
    monkeypatch.setattr(driven, "generate", generate)
    args = ["--shard", str(shard), "--shards", "3"]
    result, info = _run_cli(monkeypatch, driven, recipe, ["--dry-run", *args])
    assert result.exit_code == 0, result.output
    assert info.call_count == 1
    message = info.call_args.args[0]
    assert f"{count} geometries" in message
    assert "3 frequencies" in message
    assert "2 excitations" in message
    generate.assert_not_called()
    assert partition_grid(GRID, shard=shard, shards=3) == expected_grid

    result, _ = _run_cli(monkeypatch, driven, recipe, args)
    assert result.exit_code == 0, result.output
    assert generate.call_args.kwargs["grid"] == expected_grid


@pytest.mark.parametrize(
    "args",
    [
        ["--dry-run", "--shard", "2", "--shards", "2"],
        ["--dry-run", "--shard", "0", "--shards", "6"],
    ],
)
def test_driven_dry_run_rejects_bad_shards(
    driven: Any, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    recipe = _driven_recipe(driven)
    generate = Mock()
    monkeypatch.setattr(driven, "generate", generate)
    result, info = _run_cli(monkeypatch, driven, recipe, args)
    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
    assert "Require" in str(result.exception)
    generate.assert_not_called()
    info.assert_not_called()


@pytest.mark.parametrize(("chunk", "count"), [(0, 2), (1, 1)])
def test_experiment_dry_run_counts_uneven_sharded_chunks(
    experiment: Any,
    monkeypatch: pytest.MonkeyPatch,
    chunk: int,
    count: int,
) -> None:
    recipe = _experiment_recipe(experiment)
    generate = Mock()
    monkeypatch.setattr(experiment, "generate", generate)
    args = [
        "--shard",
        "0",
        "--shards",
        "2",
        "--chunk",
        str(chunk),
        "--chunks",
        "2",
    ]
    result, info = _run_cli(monkeypatch, experiment, recipe, ["--dry-run", *args])
    assert result.exit_code == 0, result.output
    assert f"{count} points" in info.call_args.args[0]
    generate.assert_not_called()

    result, _ = _run_cli(monkeypatch, experiment, recipe, args)
    assert result.exit_code == 0, result.output
    assert generate.call_args.kwargs["grid"] == {"width": [2.0, 6.0, 10.0]}
    assert generate.call_args.kwargs["chunk"] == chunk
    assert generate.call_args.kwargs["chunks"] == 2


def test_experiment_dry_run_counts_variants_after_sharding(
    experiment: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = _experiment_recipe(experiment, variants={"scale": ["1", "2"]})
    generate = Mock()
    monkeypatch.setattr(experiment, "generate", generate)
    args = ["--shard", "2", "--shards", "3"]
    result, info = _run_cli(monkeypatch, experiment, recipe, ["--dry-run", *args])
    assert result.exit_code == 0, result.output
    message = info.call_args.args[0]
    assert "2 points" in message
    assert "{'width': [6.0]}" in message
    generate.assert_not_called()

    result, _ = _run_cli(monkeypatch, experiment, recipe, args)
    assert result.exit_code == 0, result.output
    assert generate.call_args.kwargs["grid"] == {"width": [6.0]}
    assert generate.call_args.kwargs["chunk"] is None


@pytest.mark.parametrize(
    "args",
    [
        ["--dry-run", "--shard", "2", "--shards", "2"],
        ["--dry-run", "--shard", "0", "--shards", "6"],
    ],
)
def test_experiment_dry_run_rejects_bad_shards(
    experiment: Any, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    recipe = _experiment_recipe(experiment)
    generate = Mock()
    monkeypatch.setattr(experiment, "generate", generate)
    result, info = _run_cli(monkeypatch, experiment, recipe, args)
    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
    assert "Require" in str(result.exception)
    generate.assert_not_called()
    info.assert_not_called()


@pytest.mark.parametrize(
    "args",
    [
        ["--dry-run", "--chunk", "3", "--chunks", "3"],
        ["--dry-run", "--chunk", "0", "--chunks", "6"],
    ],
)
def test_experiment_dry_run_rejects_bad_chunks(
    experiment: Any, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    recipe = _experiment_recipe(experiment)
    generate = Mock()
    monkeypatch.setattr(experiment, "generate", generate)
    result, info = _run_cli(monkeypatch, experiment, recipe, args)
    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
    assert "Require" in str(result.exception)
    generate.assert_not_called()
    info.assert_not_called()


def test_experiment_dry_run_rejects_chunk_with_variants(
    experiment: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = _experiment_recipe(experiment, variants={"scale": ["1", "2"]})
    generate = Mock()
    monkeypatch.setattr(experiment, "generate", generate)
    result, info = _run_cli(
        monkeypatch,
        experiment,
        recipe,
        ["--dry-run", "--chunk", "0", "--chunks", "2"],
    )
    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
    assert "without variants" in str(result.exception)
    generate.assert_not_called()
    info.assert_not_called()


def test_experiment_chunk_execution_runs_previewed_point(
    experiment: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    helper = importlib.import_module("_palace")
    monkeypatch.setattr(helper, "runtime", lambda *_args: ({}, {}))
    monkeypatch.setattr(helper, "fingerprint", lambda _path: {})

    def extract(*_args: Any, **kwargs: Any) -> dict[str, Any]:
        point = kwargs["inputs"]["point"]
        capacitance = (
            jnp.array([[3.0, -1.0], [-1.0, 3.0]]) * float(point["width"]) * 1e-15
        )
        return {
            "maxwell_capacitance": capacitance,
            "fem_error_indicator_norm": 0.1,
            "solver_relative_residual": 1e-10,
            "solver_iterations": 3.0,
        }

    calls = Mock(side_effect=extract)
    monkeypatch.setattr(helper, "extract", calls)
    recipe = _experiment_recipe(experiment, geometry=_geometry(experiment))
    data = experiment.generate(
        recipe,
        grid=GRID,
        output=tmp_path / "data",
        workdir=tmp_path / "runs",
        chunk=2,
        chunks=3,
    )
    assert calls.call_count == 1
    grid = data.grid("maxwell_capacitance", allow_missing=False)
    assert grid.coords[0].tolist() == [6.0]
