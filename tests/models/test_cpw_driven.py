"""Straight CPW reference geometry and driven port checks."""

import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from qpdk import cells
from qpdk.models.datasets import Dataset, s_parameters_model
from qpdk.simulation import FEM_LAYERS


@pytest.fixture
def line(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "qpdk/models/datasets/recipes")
    )
    return importlib.import_module("cpw_driven")


def test_open_slots(line) -> None:
    device = line.coupon(cells.straight(length=200))
    metal = device.get_region(FEM_LAYERS["SUPERCONDUCTOR"]).merged()
    boxes = sorted(
        (p.bbox().to_dtype(device.kcl.dbu) for p in metal.each()),
        key=lambda b: b.bottom,
    )
    assert [(b.left, b.bottom, b.right, b.top) for b in boxes] == [
        (0, -111, 200, -11),
        (0, -5, 200, 5),
        (0, 11, 200, 111),
    ]
    assert tuple(p.name for p in device.ports) == line.PORTS


@pytest.mark.palace
def test_cpw_config(line, tmp_path: Path) -> None:
    palace = pytest.importorskip("gsim.palace")
    if "outer_boundary" not in palace.DrivenSim.model_fields:
        with pytest.raises(RuntimeError, match="PMC support"):
            line.prepare({"length": 200}, tmp_path, 1)
        return
    line.prepare({"length": 200}, tmp_path, 1)
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["Boundaries"]["PMC"]["Attributes"]
    assert "Absorbing" not in config["Boundaries"]
    ports = config["Boundaries"]["LumpedPort"]
    assert [port["Excitation"] for port in ports] == [1, 2]
    for port in ports:
        assert port["R"] == 50
        assert {e["Direction"] for e in port["Elements"]} == {"+Y", "-Y"}


def test_stored_line_delay(line) -> None:
    data = Dataset(line.RECIPE.name)
    grid = data.grid("s_parameters", allow_missing=False)
    assert grid.terminals == ("o1", "o2")
    assert grid.values.shape == (2, 3, 2, 2)
    assert data.metadata.provenance["validation"]["admission_status"] == "pilot"
    f = np.asarray(line.FREQUENCIES)
    model = s_parameters_model(data)
    short, long = [model(f=f, length=length)["o2", "o1"] for length in (200, 400)]
    delay = -np.angle(long / short) / (2 * np.pi * f)
    expected = 200e-6 * np.sqrt((1 + 11.45) / 2) / 299792458
    np.testing.assert_allclose(delay, expected, rtol=0.02, atol=0)
    assert np.min(np.abs([short, long])) > 0.99


@pytest.mark.palace
@pytest.mark.parametrize(
    ("flags", "steps"), [([], 0), (["--amr"], 3), (["--amr-steps", "6"], 6)]
)
def test_local_launch_mesh(
    flags: list[str], steps: int, line, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    palace = pytest.importorskip("gsim.palace")
    if "outer_boundary" not in palace.DrivenSim.model_fields:
        pytest.skip("Use the standalone gsim pin for PMC walls")
    local = importlib.import_module("cpw_local_mesh")
    assert local.cpw_driven is line
    output = tmp_path / "local"
    monkeypatch.setattr("sys.argv", ["cpw_local_mesh", str(output), *flags])
    local.main()
    config = json.loads((output / "config.json").read_text())
    assert config["Boundaries"]["PEC"]["Attributes"] == [3]
    assert config["Boundaries"]["PMC"]["Attributes"] == [8, 10]
    refinement = config["Model"]["Refinement"]
    assert refinement["MaxIts"] == steps
    if steps:
        assert refinement["MaxSize"] == (1_500_000 if steps <= 3 else 1_700_000)
        assert refinement["SaveAdaptIterations"]
        assert config["Solver"]["Driven"]["Samples"][0]["Freq"] == [8]
        assert config["Solver"]["Linear"]["EstimatorTol"] == pytest.approx(1e-6)
    mesh = (output / "palace.msh").read_text()
    nodes = np.loadtxt(mesh.split("$Nodes\n")[1].split("$EndNodes")[0].splitlines()[1:])
    x, y, z = nodes[:, 1:].T
    for side in (-5, 5):
        edge = np.sort(x[np.isclose(y, side) & np.isclose(z, 300)])
        assert np.diff(edge).max() < 1.1
        assert np.diff(edge[edge <= 5.00001]).max() < 0.8


def test_local_line_data() -> None:
    data = Dataset("cpw_local_palace")
    assert data.metadata.provenance["validation"]["admission_status"] == "pilot"
    model = s_parameters_model(data)
    through = [model(f=8e9, length=length)["o2", "o1"] for length in (200, 400)]
    delay_ps = -np.angle(through[1] / through[0]) / (2 * np.pi * 8e-3)
    np.testing.assert_allclose(delay_ps, 1.67157, atol=1e-5)
