"""Four independent CPW excitations and the central return strip."""

import importlib
import json
from pathlib import Path

import pytest

from qpdk import cells
from qpdk.simulation import FEM_LAYERS


@pytest.fixture
def coupled(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "qpdk/models/datasets/recipes")
    )
    return importlib.import_module("coupler_driven")


@pytest.mark.parametrize("length", [200, 400])
def test_launch_geometry(coupled, length: int) -> None:
    device = coupled.cpw_driven.coupon(cells.coupler_straight(length=length, gap=20))
    assert [tuple(device.ports[name].center) for name in coupled.PORTS] == [
        (0, 0),
        (0, 30),
        (length, 30),
        (length, 0),
    ]
    metal = device.get_region(FEM_LAYERS["SUPERCONDUCTOR"]).merged()
    boxes = sorted(
        (p.bbox().to_dtype(device.kcl.dbu) for p in metal.each()),
        key=lambda b: b.bottom,
    )
    assert [(b.bottom, b.top) for b in boxes] == [
        (-111, -11),
        (-5, 5),
        (11, 19),
        (25, 35),
        (41, 141),
    ]
    assert all((b.left, b.right) == (0, length) for b in boxes)


def test_missing_strip(coupled, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="ground strip"):
        coupled.prepare({"length": 200, "gap": 12}, tmp_path, 1)


@pytest.mark.palace
def test_coupler_config(coupled, tmp_path: Path) -> None:
    palace = pytest.importorskip("gsim.palace")
    if "outer_boundary" not in palace.DrivenSim.model_fields:
        pytest.skip("Use the standalone gsim pin for PMC walls")
    coupled.prepare({"length": 200, "gap": 20}, tmp_path, 1)
    config = json.loads((tmp_path / "config.json").read_text())
    ports = config["Boundaries"]["LumpedPort"]
    assert [p["Excitation"] for p in ports] == [1, 2, 3, 4]
    assert all(p["R"] == 50 and len(p["Elements"]) == 2 for p in ports)
    assert len({a for p in ports for e in p["Elements"] for a in e["Attributes"]}) == 8
    info = json.loads((tmp_path / "port_information.json").read_text())
    indices = {port["name"]: port["portnumber"] for port in info["ports"]}
    assert [indices[name] for name in coupled.PORTS] == [1, 3, 4, 2]
