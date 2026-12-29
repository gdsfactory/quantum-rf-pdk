"""Full sweeps retain every labelled port and solve each geometry only once."""

import importlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import typer
from click import unstyle
from typer.testing import CliRunner

from qpdk.models.datasets import s_parameters_model
from qpdk.models.datasets.generate import merge, partition_grid


def _sweep_block(
    port: int, position: int, total: int, frequencies_hz: list[float]
) -> list[str]:
    lines = [f"Sweeping excitation index {port} ({position}/{total}):"]
    for step, frequency in enumerate(frequencies_hz, start=1):
        lines.extend((
            f"It {step}/{len(frequencies_hz)}: ω/2π = {frequency / 1e9:.3e} GHz",
            "GMRES solver converged in 11 iterations",
        ))
    return lines


def _log_lines(
    excitations: list[int],
    frequencies_hz: list[float],
    *,
    omit_headers: bool = False,
) -> list[str]:
    lines: list[str] = []
    for position, port in enumerate(excitations, start=1):
        block = _sweep_block(port, position, len(excitations), frequencies_hz)
        lines.extend(block[1:] if omit_headers else block)
    return lines


def _write_port_info(
    dir_path: Path, ports: list[tuple[int, str]], z0: float = 50.0
) -> None:
    (dir_path / "port_information.json").write_text(
        json.dumps({
            "ports": [
                {"portnumber": number, "name": name, "Z0": z0} for number, name in ports
            ]
        })
    )


def _write_port_csv(
    dir_path: Path, matrix: jax.Array, frequency_ghz: float = 1.0
) -> None:
    ports = matrix.shape[0]
    columns = ["f (GHz)"]
    row = [str(frequency_ghz)]
    for i in range(ports):
        for j in range(ports):
            columns.extend((
                f"|S[{i + 1}][{j + 1}]| (dB)",
                f"arg(S[{i + 1}][{j + 1}]) (deg.)",
            ))
            row.extend((
                str(float(20 * jnp.log10(jnp.abs(matrix[i, j])))),
                str(float(jnp.angle(matrix[i, j], deg=True))),
            ))
    (dir_path / "port-S.csv").write_text(
        ",".join(columns) + "\n" + ",".join(row) + "\n"
    )


@pytest.fixture
def driven(monkeypatch: pytest.MonkeyPatch):
    scripts = Path(__file__).resolve().parents[2] / "qpdk/models/datasets/recipes"
    monkeypatch.syspath_prepend(str(scripts))
    module = importlib.import_module("_driven")
    monkeypatch.setattr(module, "_run_palace", Mock())
    return module


@pytest.mark.parametrize(
    "frequencies",
    [[], [0.0], [-1.0], [float("nan")], [float("inf")], [2e9, 1e9], [1e9, 1e9]],
)
def test_invalid_frequency_grids_fail_before_preparation(
    driven, frequencies: list[float]
) -> None:
    prepare = Mock()
    with pytest.raises(ValueError, match="Frequencies"):
        driven.Recipe(
            name="fixture",
            script=Path(__file__),
            grid={"width": [2.0]},
            frequencies=frequencies,
            terminals=("o1",),
            prepare=prepare,
            description="Preflight fixture",
            provenance={"reference_impedance_ohm": 50.0, "reference_planes": "Fixture"},
        )
    prepare.assert_not_called()


def test_cli_preview_generation_and_merge(
    driven, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    recipe = driven.Recipe(
        name="fixture",
        script=Path(__file__),
        grid={"width": [2.0, 4.0]},
        frequencies=[1e9, 2e9],
        terminals=("o1",),
        prepare=Mock(),
        description="CLI fixture",
        provenance={"reference_impedance_ohm": 50.0, "reference_planes": "Fixture"},
    )
    app = typer.Typer()
    monkeypatch.setattr(driven.typer, "run", app.command())
    generate, merge = Mock(), Mock()
    monkeypatch.setattr(driven, "generate", generate)
    monkeypatch.setattr(driven, "merge", merge)
    driven.run_cli(recipe)
    runner = CliRunner()
    assert runner.invoke(app, ["--dry-run"]).exit_code == 0
    generate.assert_not_called()
    result = runner.invoke(app, ["--shard", "1", "--shards", "2", "--processes", "8"])
    assert result.exit_code == 0, result.output
    assert generate.call_args.kwargs["grid"] == {"width": [4.0]}
    assert generate.call_args.kwargs["processes"] == 8
    assert generate.call_args.kwargs["output"] == Path("build/datasets/fixture")
    result = runner.invoke(app, ["--executable", "palace", "--sif", "palace.sif"])
    assert result.exit_code != 0
    assert "Choose --executable or --sif" in unstyle(result.output)
    result = runner.invoke(
        app,
        ["--merge-shards", str(tmp_path / "a"), "--merge-shards", str(tmp_path / "b")],
    )
    assert result.exit_code == 0, result.output
    assert merge.call_args.args[0] == [tmp_path / "a", tmp_path / "b"]
    assert merge.call_args.kwargs["grid"] == {
        "width": [2.0, 4.0],
        "frequency": [1e9, 2e9],
    }


@pytest.mark.parametrize("ports", [1, 3, 5])
def test_full_sweep_shards_and_resume(
    driven, ports: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    terminals = tuple(f"terminal_{i}" for i in reversed(range(ports)))
    frequencies = [1e9, 3e9, 5e9]
    prepare = Mock(return_value=Mock())
    recipe = driven.Recipe(
        name="fixture",
        script=Path(__file__),
        grid={"width": [2.0, 4.0]},
        frequencies=frequencies,
        variants={"turns": ["3", "5"]},
        terminals=terminals,
        prepare=prepare,
        description="Algebra fixture, not simulated data",
        provenance={
            "test_fixture": True,
            "reference_impedance_ohm": 50.0,
            "reference_planes": "Fixture",
        },
    )
    monkeypatch.setattr(driven, "runtime", lambda *_args: ({}, {}))
    monkeypatch.setattr(driven, "fingerprint", lambda _path: {})

    def response(run: Path, *_args, **_kwargs):
        point = json.loads((run / "inputs.json").read_text())["point"]
        values = (
            (jnp.asarray(frequencies) / 1e10 + 1j * point["width"] / 100)
            * int(point["turns"])
            / 10
        )
        return values[:, None, None] * jnp.eye(ports)

    monkeypatch.setattr(driven, "response", response)
    paths = [tmp_path / str(shard) for shard in range(2)]
    for shard, path in enumerate(paths):
        driven.generate(
            recipe,
            grid=partition_grid(recipe.grid, shard=shard, shards=2),
            output=path,
            workdir=tmp_path / "runs",
        )
    assert prepare.call_count == 4
    assert driven._run_palace.call_count == 4
    data = merge(
        paths,
        tmp_path / "merged",
        grid={**recipe.grid, "frequency": frequencies},
        variants=recipe.variants,
    )
    grid = data.grid("s_parameters", turns="3", allow_missing=False)
    assert grid.values.shape == (2, 3, ports, ports)
    assert grid.terminals == terminals
    model = s_parameters_model(data, turns="3")
    values = jax.jit(model)(f=jnp.asarray([2e9, 4e9]), width=3.0)
    np.testing.assert_allclose(
        values[terminals[0], terminals[0]], jnp.asarray([0.06 + 0.009j, 0.12 + 0.009j])
    )
    assert len(values) == ports**2
    assert jnp.isnan(model(f=6e9, width=3.0)[terminals[0], terminals[0]])

    prepare.reset_mock()
    driven.generate(
        recipe, grid=recipe.grid, output=tmp_path / "resumed", workdir=tmp_path / "runs"
    )
    prepare.assert_not_called()
    driven.generate(
        replace(recipe, provenance={**recipe.provenance, "film": "changed"}),
        grid=recipe.grid,
        output=tmp_path / "changed",
        workdir=tmp_path / "runs",
    )
    assert prepare.call_count == 4


def test_interrupted_sweep_resumes_only_unfinished_geometry(
    driven, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sim = Mock()
    driven._run_palace.side_effect = [None, RuntimeError("solver interrupted"), None]
    prepare = Mock(return_value=sim)
    recipe = driven.Recipe(
        name="interrupted-fixture",
        script=Path(__file__),
        grid={"width": [2.0, 4.0]},
        frequencies=[1e9, 2e9],
        terminals=("o1",),
        prepare=prepare,
        description="Recovery fixture, not simulated data",
        provenance={
            "test_fixture": True,
            "linear_initial_guess": False,
            "reference_impedance_ohm": 50.0,
            "reference_planes": "Fixture",
        },
    )
    monkeypatch.setattr(driven, "runtime", lambda *_args: ({}, {}))
    monkeypatch.setattr(driven, "fingerprint", lambda _path: {})
    monkeypatch.setattr(
        driven,
        "response",
        lambda *_args, **_kwargs: jnp.zeros((2, 1, 1), dtype=complex),
    )
    arguments = dict(
        grid=recipe.grid, output=tmp_path / "data", workdir=tmp_path / "runs"
    )
    with pytest.raises(RuntimeError, match="interrupted"):
        driven.generate(recipe, **arguments)
    assert len(list((tmp_path / "runs").glob("*/complete.json"))) == 1
    data = driven.generate(recipe, **arguments)
    assert prepare.call_count == 3
    assert len(list((tmp_path / "runs").glob("*/complete.json"))) == 2
    assert data.grid("s_parameters", allow_missing=False).values.shape == (2, 2, 1, 1)


@pytest.mark.palace
@pytest.mark.parametrize("ports", [1, 3, 5])
def test_native_matrix_order_and_quality(
    driven, ports: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    checks = pytest.importorskip("gsim.palace._validation_log")
    monkeypatch.setattr(
        checks,
        "solver_checks",
        lambda *_args, **_kwargs: (SimpleNamespace(status="passed"), None),
    )
    terminals = tuple(f"p{i}" for i in range(ports))
    port_entries = [(i + 1, name) for i, name in enumerate(terminals)]
    _write_port_info(tmp_path, port_entries[::-1])
    frequencies = [1e9]
    (tmp_path / "solver.log").write_text(
        "\n".join(
            _log_lines(
                list(reversed(range(1, ports + 1))),
                frequencies,
                omit_headers=ports == 1,
            )
        )
        + "\n"
    )
    expected = jnp.diag(jnp.arange(1, ports + 1) / 10).astype(complex) + 0.01j
    _write_port_csv(tmp_path, expected)
    matrix = driven.response(
        tmp_path, terminals[::-1], frequencies, reference_impedance_ohm=50.0
    )
    np.testing.assert_allclose(matrix[0], expected[::-1, ::-1], atol=1e-12)
    for missing_column in (1, 2):
        _write_port_csv(tmp_path, expected)
        path = tmp_path / "port-S.csv"
        rows = [line.split(",") for line in path.read_text().splitlines()]
        path.write_text(
            "\n".join(
                ",".join(row[:missing_column] + row[missing_column + 1 :])
                for row in rows
            )
            + "\n"
        )
        with pytest.raises(ValueError, match="Incomplete complex"):
            driven.response(
                tmp_path, terminals, frequencies, reference_impedance_ohm=50.0
            )
    _write_port_csv(tmp_path, expected)
    with pytest.raises(ValueError, match="ports"):
        driven.response(
            tmp_path,
            (*terminals, "absent"),
            frequencies,
            reference_impedance_ohm=50.0,
        )
    with pytest.raises(ValueError, match="frequency"):
        driven.response(tmp_path, terminals, [2e9], reference_impedance_ohm=50.0)
    _write_port_csv(tmp_path, jnp.eye(ports) * 1.1)
    with pytest.raises(ValueError, match="passivity"):
        driven.response(tmp_path, terminals, frequencies, reference_impedance_ohm=50.0)
    _write_port_csv(tmp_path, expected.at[0, 0].set(jnp.nan))
    with pytest.raises(ValueError, match="Invalid numeric value"):
        driven.response(tmp_path, terminals, frequencies, reference_impedance_ohm=50.0)
    if ports > 1:
        asymmetric = expected.at[0, 1].set(0.03j)
        _write_port_csv(tmp_path, asymmetric)
        with pytest.raises(ValueError, match="reciprocity"):
            driven.response(
                tmp_path, terminals, frequencies, reference_impedance_ohm=50.0
            )
        driven.response(
            tmp_path,
            terminals,
            frequencies,
            reference_impedance_ohm=50.0,
            reciprocal=False,
        )
    monkeypatch.setattr(
        checks,
        "solver_checks",
        lambda *_args, **_kwargs: (SimpleNamespace(status="failed"), None),
    )
    with pytest.raises(ValueError, match="did not converge"):
        driven.response(tmp_path, terminals, frequencies, reference_impedance_ohm=50.0)


@pytest.mark.parametrize(
    "provenance",
    [
        {},
        {"reference_planes": "Fixture"},
        {"reference_impedance_ohm": 50.0},
        {"reference_impedance_ohm": 0.0, "reference_planes": "Fixture"},
        {"reference_impedance_ohm": -50.0, "reference_planes": "Fixture"},
        {"reference_impedance_ohm": float("nan"), "reference_planes": "Fixture"},
        {"reference_impedance_ohm": float("inf"), "reference_planes": "Fixture"},
        {"reference_impedance_ohm": 50 + 0j, "reference_planes": "Fixture"},
        {"reference_impedance_ohm": True, "reference_planes": "Fixture"},
        {"reference_impedance_ohm": "50", "reference_planes": "Fixture"},
        {"reference_impedance_ohm": 50.0, "reference_planes": "   "},
    ],
)
def test_recipe_requires_impedance_and_reference_planes(
    driven, provenance: dict[str, object]
) -> None:
    prepare = Mock()
    with pytest.raises(ValueError, match=r"reference_impedance_ohm|reference_planes"):
        driven.Recipe(
            name="fixture",
            script=Path(__file__),
            grid={"width": [2.0]},
            frequencies=[1e9],
            terminals=("o1",),
            prepare=prepare,
            description="Provenance fixture",
            provenance=provenance,
        )
    prepare.assert_not_called()


def test_generate_rechecks_provenance_before_running(driven, tmp_path: Path) -> None:
    prepare = Mock()
    recipe = driven.Recipe(
        name="fixture",
        script=Path(__file__),
        grid={"width": [2.0]},
        frequencies=[1e9],
        terminals=("o1",),
        prepare=prepare,
        description="Provenance fixture",
        provenance={"reference_impedance_ohm": 50.0, "reference_planes": "Fixture"},
    )
    recipe.provenance["reference_planes"] = " "
    with pytest.raises(ValueError, match="reference_planes"):
        driven.generate(
            recipe, grid=recipe.grid, output=tmp_path / "out", workdir=tmp_path / "runs"
        )
    prepare.assert_not_called()


@pytest.mark.palace
def test_single_convergence_line_with_complete_csv_is_rejected(
    driven, tmp_path: Path
) -> None:
    pytest.importorskip("gsim.palace._validation_log")
    _write_port_info(tmp_path, [(1, "o1")])
    _write_port_csv(tmp_path, jnp.array([[0.1 + 0.01j]]))
    (tmp_path / "solver.log").write_text("GMRES solver converged in 11 iterations\n")
    with pytest.raises(ValueError, match=r"frequency|excitation"):
        driven.response(tmp_path, ("o1",), [1e9], reference_impedance_ohm=50.0)


@pytest.mark.palace
@pytest.mark.parametrize(
    ("log_lines", "match"),
    [
        (_sweep_block(1, 1, 2, [1e9, 2e9]), "excitation"),
        (_log_lines([1, 2], [1e9], omit_headers=True), "header"),
        (_log_lines([1, 1], [1e9, 2e9]), "Duplicate excitation"),
        (
            [
                *_sweep_block(1, 1, 2, [1e9, 2e9])[:3],
                *_sweep_block(1, 1, 2, [1e9, 2e9])[1:3],
            ],
            "Duplicate frequency",
        ),
        (_log_lines([1, 2], [1e9, 2e9])[:-1], "convergence"),
    ],
)
def test_fixed_sweep_rejects_missing_duplicate_or_truncated_blocks(
    driven, tmp_path: Path, log_lines: list[str], match: str
) -> None:
    pytest.importorskip("gsim.palace._validation_log")
    terminals = ("o1", "o2")
    frequencies = [1e9, 2e9]
    matrix = jnp.eye(2, dtype=complex) * 0.1
    _write_port_info(tmp_path, [(1, "o1"), (2, "o2")])
    _write_port_csv(tmp_path, matrix, frequency_ghz=frequencies[0] / 1e9)
    (tmp_path / "solver.log").write_text("\n".join(log_lines) + "\n")
    with pytest.raises(ValueError, match=match):
        driven.response(tmp_path, terminals, frequencies, reference_impedance_ohm=50.0)


@pytest.mark.palace
def test_reordered_excitations_are_keyed_by_portnumber(driven, tmp_path: Path) -> None:
    pytest.importorskip("gsim.palace._validation_log")
    terminals = ("o1", "o2")
    matrix = jnp.array([
        [0.1 + 0.01j, 0.02 - 0.01j],
        [0.02 - 0.01j, 0.3 + 0.02j],
    ])
    _write_port_info(tmp_path, [(2, "o2"), (1, "o1")])
    _write_port_csv(tmp_path, matrix)
    (tmp_path / "solver.log").write_text("\n".join(_log_lines([2, 1], [1e9])) + "\n")
    result = driven.response(tmp_path, terminals, [1e9], reference_impedance_ohm=50.0)
    np.testing.assert_allclose(result[0], matrix, atol=1e-12)


@pytest.mark.palace
def test_single_excitation_may_omit_sweeping_header(driven, tmp_path: Path) -> None:
    pytest.importorskip("gsim.palace._validation_log")
    matrix = jnp.array([[0.1 + 0.01j]])
    _write_port_info(tmp_path, [(1, "o1")])
    _write_port_csv(tmp_path, matrix)
    (tmp_path / "solver.log").write_text(
        "\n".join(_log_lines([1], [1e9], omit_headers=True)) + "\n"
    )
    result = driven.response(tmp_path, ("o1",), [1e9], reference_impedance_ohm=50.0)
    np.testing.assert_allclose(result[0], matrix, atol=1e-12)


@pytest.mark.palace
def test_fixed_sweep_requires_aggregate_convergence(driven, tmp_path: Path) -> None:
    pytest.importorskip("gsim.palace._validation_log")
    _write_port_info(tmp_path, [(1, "o1")])
    _write_port_csv(tmp_path, jnp.array([[0.1 + 0.01j]]))
    log_lines = [
        "GMRES solver did NOT converge in 40 iterations",
        *_log_lines([1], [1e9]),
    ]
    (tmp_path / "solver.log").write_text("\n".join(log_lines) + "\n")
    with pytest.raises(ValueError, match="did not converge"):
        driven.response(tmp_path, ("o1",), [1e9], reference_impedance_ohm=50.0)


@pytest.mark.palace
@pytest.mark.parametrize(
    ("ports", "terminals", "match"),
    [
        (
            [{"portnumber": 1, "name": "o1", "Z0": 75.0}],
            ("o1",),
            "Z0",
        ),
        (
            [{"portnumber": 1, "name": "o1"}],
            ("o1",),
            "Z0",
        ),
        (
            [{"portnumber": 1, "name": "wrong", "Z0": 50.0}],
            ("o1",),
            "ports",
        ),
        (
            [
                {"portnumber": 1, "name": "o1", "Z0": 50.0},
                {"portnumber": 2, "name": "o1", "Z0": 50.0},
            ],
            ("o1", "o2"),
            "port name",
        ),
    ],
)
def test_port_metadata_must_match_named_terminals_and_z0(
    driven,
    tmp_path: Path,
    ports: list[dict[str, object]],
    terminals: tuple[str, ...],
    match: str,
) -> None:
    pytest.importorskip("gsim.palace._validation_log")
    frequencies = [1e9]
    (tmp_path / "port_information.json").write_text(json.dumps({"ports": ports}))
    _write_port_csv(tmp_path, jnp.eye(len(terminals), dtype=complex) * 0.1)
    (tmp_path / "solver.log").write_text(
        "\n".join(_log_lines(list(range(1, len(terminals) + 1)), frequencies)) + "\n"
    )
    with pytest.raises(ValueError, match=match):
        driven.response(tmp_path, terminals, frequencies, reference_impedance_ohm=50.0)


def test_dense_frequency_grid(driven) -> None:
    frequencies = [5e9, 5.0001e9]
    blocks = driven._fixed_sweep_blocks(_log_lines([1], frequencies), {1}, frequencies)
    assert set(blocks) == {(1, 0), (1, 1)}
