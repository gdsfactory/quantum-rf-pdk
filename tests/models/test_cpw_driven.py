"""Straight CPW reference geometry and driven port checks."""

import importlib
import json
from pathlib import Path

import pytest

from qpdk import cells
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
