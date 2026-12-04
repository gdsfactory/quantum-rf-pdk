"""The hyperbolic vertex coupler recipe builds valid, symmetric, open-ended geometry."""

import importlib.util
import json
import math
import sys
from collections.abc import Callable
from itertools import product
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import gdsfactory as gf
import pytest
import typer
from typer.testing import CliRunner

from qpdk.models.datasets.generate import partition_grid
from qpdk.tech import LAYER

SCRIPTS = Path(__file__).resolve().parents[2] / "qpdk/models/datasets/recipes"


@pytest.fixture
def recipe(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the recipe as a module; patching its attributes affects its functions."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    name = "hyperbolic_vertex_coupler_recipe"
    spec = importlib.util.spec_from_file_location(
        name, SCRIPTS / "hyperbolic_vertex_coupler.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def corners(recipe: ModuleType) -> list[dict[str, float]]:
    """Return the eight extreme points of the grid."""
    return [
        dict(zip(recipe.GRID, values, strict=True))
        for values in product(*((axis[0], axis[-1]) for axis in recipe.GRID.values()))
    ]


@pytest.mark.parametrize("q", [3, 4])
def test_corners_have_one_electrode_per_port_and_open_ends(
    recipe: ModuleType, q: int
) -> None:
    for point in corners(recipe):
        geometry = recipe.geometry(point, recipe.SETTINGS, 1, q=q)
        component = geometry.component
        dbu = component.kcl.dbu
        metal = component.get_region(LAYER.M1_DRAW).merged()
        assert metal.count() == q + 1
        assert tuple(geometry.terminal_ports) == tuple(f"o{k}" for k in range(1, q + 1))
        assert [port.name for port in component.ports] == list(geometry.terminal_ports)
        assert {port.port_type for port in component.ports} == {"electrical"}
        ground = metal
        for port in component.ports:
            x, y = (round(value / dbu) for value in port.center)
            pin = metal.interacting(
                gf.kdb.Region(gf.kdb.Box(x - 2, y - 2, x + 2, y + 2))
            )
            assert pin.count() == 1
            ground = ground - pin
        assert ground.count() == 1
        for port in component.ports:
            # Nothing of the ground within SLOT of the lead end.
            reach = recipe.SLOT - dbu
            x, y = port.center
            guard = gf.kdb.Region(
                gf.kdb.DPolygon
                .ellipse(gf.kdb.DBox(2 * reach, 2 * reach), 256)
                .moved(x, y)
                .to_itype(dbu)
            )
            assert (guard & ground).is_empty()
        # The domain is the footprint plus the pad, and centred on the cell.
        left, bottom, right, top = geometry.bounds
        radius = point["pin_radius"] + recipe.LEAD_LENGTH + recipe.SLOT
        radius += recipe.GROUND_MARGIN
        pad = recipe.SETTINGS.domain_pad
        assert (left, bottom, right, top) == pytest.approx(
            (-radius - pad, -radius - pad, radius + pad, radius + pad), abs=2 * dbu
        )


@pytest.mark.parametrize("q", [3, 4])
def test_every_grid_point_builds_and_is_symmetric(recipe: ModuleType, q: int) -> None:
    worst = 0.0
    for point in recipe.points(recipe.GRID):
        metal = (
            recipe
            .geometry(point, recipe.SETTINGS, 1, q=q)
            .component.get_region(LAYER.M1_DRAW)
            .merged()
        )
        assert metal.count() == q + 1
        rotated = metal.transformed(gf.kdb.ICplxTrans(1.0, 360.0 / q, False, 0, 0))
        worst = max(worst, (metal ^ rotated).area() / metal.area())
    # Not exactly zero: the cell's 128-gon disk is not 3-fold symmetric.
    assert worst < 1e-3


def test_missing_open_end_cut_is_rejected(recipe: ModuleType) -> None:
    # Without the slot beyond a lead, its pin would short to ground at the port.
    recipe.PDK.activate()
    device = gf.Component()
    strip = device.add_ref(gf.components.straight(length=100, cross_section="cpw"))
    ports = {"short": strip.ports["o1"]}
    dbu = device.kcl.dbu
    footprint = gf.kdb.Region(gf.kdb.DBox(-200, -100, 300, 100).to_itype(dbu))
    # The device has no ports of its own, so no slot is cut.
    with pytest.raises(ValueError, match="metal polygons"):
        recipe._assemble(
            footprint, device, ports, width=10.0, expected=2, settings=recipe.SETTINGS
        )


def test_short_slot_is_rejected(
    recipe: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def short_cuts(ports: list, width: float, dbu: float) -> gf.kdb.Region:
        """Slots only 2 um long, as wide as the clearance."""
        cuts = gf.kdb.Region()
        for port in ports:
            angle = math.radians(port.orientation)
            x, y = port.center
            path = gf.kdb.DPath(
                [
                    gf.kdb.DPoint(x, y),
                    gf.kdb.DPoint(x + 2 * math.cos(angle), y + 2 * math.sin(angle)),
                ],
                width + 12.0,
            )
            cuts.insert(path.polygon().to_itype(dbu))
        return cuts

    monkeypatch.setattr(recipe, "_cuts", short_cuts)
    point = {"pin_radius": 40.0, "pin_gap": 4.0, "ground_gap": 6.0}
    with pytest.raises(ValueError, match="closer than"):
        recipe.geometry(point, recipe.SETTINGS, 1, q=3)


def test_coupon_has_two_strips_and_ground(recipe: ModuleType) -> None:
    geometry = recipe.coupon_geometry(recipe.SETTINGS)
    assert geometry.component.get_region(LAYER.M1_DRAW).merged().count() == 3
    assert tuple(geometry.terminal_ports) == ("short", "long")


def test_grid_and_settings_match_the_plan(recipe: ModuleType) -> None:
    assert recipe.GRID == {
        "pin_radius": [25.0, 32.0, 40.0, 50.0, 60.0, 80.0],
        "pin_gap": [2.0, 4.0, 8.0],
        "ground_gap": [3.0, 6.0, 12.0],
    }
    assert len(recipe.points(recipe.GRID)) == 54
    assert recipe.PHASE_A_GRID["pin_radius"] == [32.0, 40.0, 50.0]
    assert recipe.SETTINGS.permittivity == pytest.approx(11.45)
    assert recipe.dataset_name(4) == "hyperbolic_vertex_coupler_q4_palace"


def test_phase_a_and_b_split_the_grid(recipe: ModuleType) -> None:
    both = {
        tuple(point.values())
        for phase in ("a", "b")
        for point in recipe.points(recipe.phase_grid(phase))
    }
    assert both == {tuple(point.values()) for point in recipe.points(recipe.GRID)}
    with pytest.raises(ValueError, match="Phase"):
        recipe.phase_grid("c")


def test_job_counts_after_sharing_runs(recipe: ModuleType) -> None:
    pilot = recipe.unique_jobs(recipe.pilot_jobs())
    assert len(pilot) == 13
    seen = {job.key for job in pilot}
    new_counts = []
    for q, phase in [(3, "a"), (4, "a"), (None, "held-out"), (3, "b"), (4, "b")]:
        jobs = (
            recipe.production_jobs(3, phase) + recipe.production_jobs(4, phase)
            if q is None
            else recipe.production_jobs(q, phase)
        )
        new = [job for job in recipe.unique_jobs(jobs) if job.key not in seen]
        seen |= {job.key for job in new}
        new_counts.append(len(new))
    # The pilot already holds three phase A points and one phase B point.
    assert new_counts == [25, 26, 2, 26, 27]
    assert len(seen) == 119


def test_job_identity_ignores_grid_and_label(recipe: ModuleType) -> None:
    point = {"pin_radius": 40.0, "pin_gap": 4.0, "ground_gap": 6.0}
    first = recipe.coupler_job(3, point)
    assert first.key == recipe.coupler_job(3, dict(point)).key
    assert first.key != recipe.coupler_job(4, point).key
    assert first.key != recipe.coupler_job(3, point, lead_length=60.0).key
    inputs = json.dumps(first.inputs)
    assert "grid" not in first.inputs
    for forbidden in ("Users", "alisa", "C:"):
        assert forbidden not in inputs


def test_submit_and_pilot_do_not_reach_the_cloud_without_execute(
    recipe: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Boom:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("cloud backend constructed")

    monkeypatch.setattr(sys.modules["_cloud"], "GsimBackend", Boom)
    runner = CliRunner()
    work = ["--workdir", str(tmp_path)]
    for args in (
        ["pilot", *work],
        ["submit", "--q", "3", "--phase", "a", *work],
        ["submit", "--q", "4", "--phase", "held-out", *work],
        ["dry-run", "--q", "4", "--phase", "b", *work],
    ):
        result = runner.invoke(recipe.app, args)
        assert result.exit_code == 0, result.output
        assert "batches of at most 5" in result.output
    result = runner.invoke(recipe.app, ["submit", "--q", "5", *work])
    assert result.exit_code != 0


# --- Command line: the options of the Slurm wrapper and of coupling_pad.py ----------

# Every phase grid has at most three values on its longest axis, so at most three
# shards (six for phase "all"): partition_grid refuses more.
WRAPPER_PREVIEW = ["--dry-run", "--shard", "1", "--shards", "3", "--q", "4"]
WRAPPER_RUN = [
    "--shard",
    "1",
    "--shards",
    "3",
    "--processes",
    "2",
    "--output",
    "out/shard-1",
    "--workdir",
    "runs/shard-1",
    "--q",
    "4",
    "--phase",
    "b",
]


def run_local(
    recipe: ModuleType, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> tuple[list, Mock, Mock]:
    """Call ``main(args)`` with the shared runner's parsing and a recording solver.

    Returns:
        The click results of ``run_cli``, and the mocks for ``generate`` and
        ``merge``, which would start Palace and write datasets.
    """
    experiment = sys.modules["_experiment"]
    generate, merge = Mock(), Mock()
    monkeypatch.setattr(experiment, "generate", generate)
    monkeypatch.setattr(experiment, "merge", merge)
    results = []

    def invoke(main: Callable[..., None]) -> None:
        app = typer.Typer()
        app.command()(main)
        results.append(CliRunner().invoke(app, sys.argv[1:]))

    monkeypatch.setattr(typer, "run", invoke)
    recipe.main(args)
    return results, generate, merge


def test_cloud_commands_are_the_registered_commands(recipe: ModuleType) -> None:
    assert {command.name for command in recipe.app.registered_commands} == set(
        recipe.COMMANDS
    )


def test_dry_run_flag_of_the_slurm_wrapper_is_accepted(
    recipe: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = sys.argv
    results, generate, merge = run_local(recipe, monkeypatch, WRAPPER_PREVIEW)
    assert results[0].exit_code == 0, results[0].output
    generate.assert_not_called()  # a preview solves nothing
    merge.assert_not_called()
    assert sys.argv is argv  # run_cli's argv is only borrowed


def test_shard_options_reach_the_local_runner(
    recipe: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    results, generate, _ = run_local(recipe, monkeypatch, WRAPPER_RUN)
    assert results[0].exit_code == 0, results[0].output
    (local,) = generate.call_args.args
    assert local.name == "hyperbolic_vertex_coupler_q4_palace_with_leads"
    assert local.terminals == ("o1", "o2", "o3", "o4")
    assert local.grid == recipe.PHASE_B_GRID
    kwargs = generate.call_args.kwargs
    assert kwargs["grid"] == partition_grid(local.grid, shard=1, shards=3)
    assert kwargs["processes"] == 2
    assert kwargs["output"] == Path("out/shard-1")
    assert kwargs["workdir"] == Path("runs/shard-1")


def test_merge_shards_and_runtime_options_are_the_shared_ones(
    recipe: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, generate, merge = run_local(
        recipe,
        monkeypatch,
        ["--merge-shards", "a", "--merge-shards", "b", "--q", "3", "--phase", "all"],
    )
    generate.assert_not_called()
    assert merge.call_args.args[0] == [Path("a"), Path("b")]
    assert merge.call_args.kwargs["grid"] == recipe.GRID
    results, _, _ = run_local(
        recipe, monkeypatch, ["--sif", "image.sif", "--executable", "palace"]
    )
    assert results[0].exit_code == 2  # the shared check: one of --executable, --sif


def test_local_recipe_matches_the_cloud_geometry(recipe: ModuleType) -> None:
    local = recipe.local_recipe(3, "held-out")
    assert local.grid == {"pin_radius": [36.0], "pin_gap": [2.83], "ground_gap": [4.24]}
    point = {axis: values[0] for axis, values in local.grid.items()}
    geometry = local.geometry(point, local.settings, 1)
    assert tuple(geometry.terminal_ports) == local.terminals
    assert local.variants == {}  # so that --chunk works
    assert local.settings == recipe.SETTINGS


def test_bad_pin_count_or_phase_is_rejected_before_anything_runs(
    recipe: ModuleType,
) -> None:
    for args in (["--q", "5"], ["--phase", "c"]):
        with pytest.raises(SystemExit) as excinfo:
            recipe.main(["--dry-run", *args])
        assert excinfo.value.code == 2


def test_commands_and_no_arguments_go_to_the_cloud_app(
    recipe: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = Mock()
    local = Mock()
    monkeypatch.setattr(recipe, "app", app)
    monkeypatch.setattr(recipe, "local_main", local)
    for args in (["submit", "--q", "3"], ["dry-run"], ["--help"], []):
        recipe.main(args)
    assert [call.kwargs["args"] for call in app.call_args_list] == [
        ["submit", "--q", "3"],
        ["dry-run"],
        ["--help"],
        [],
    ]
    local.assert_not_called()
    recipe.main(["--shard", "0", "--shards", "2"])
    local.assert_called_once_with(["--shard", "0", "--shards", "2"])


def test_dry_run_flag_on_the_cloud_commands_never_reaches_the_cloud(
    recipe: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Boom:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("cloud backend constructed")

    monkeypatch.setattr(sys.modules["_cloud"], "GsimBackend", Boom)
    runner = CliRunner()
    base = ["submit", "--q", "3", "--phase", "held-out", "--workdir", str(tmp_path)]
    result = runner.invoke(recipe.app, [*base, "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "batches of at most 5" in result.output
    result = runner.invoke(recipe.app, [*base, "--dry-run", "--execute"])
    assert result.exit_code == 2
    assert "exclude each other" in result.output


def test_plan_shows_a_saved_but_unstarted_job_as_created(
    recipe: ModuleType, tmp_path: Path
) -> None:
    job = recipe.coupon_job()
    run = tmp_path / job.key
    run.mkdir()
    assert recipe._status(job, tmp_path) == "pending"
    (run / "job.json").write_text(json.dumps({"job_id": "x"}), encoding="utf-8")
    assert recipe._status(job, tmp_path) == "submitted"  # a file from before
    (run / "job.json").write_text(
        json.dumps({"job_id": "x", "status": "created"}), encoding="utf-8"
    )
    assert recipe._status(job, tmp_path) == "created"
    (run / "complete.json").write_text("{}", encoding="utf-8")
    assert recipe._status(job, tmp_path) == "complete"
