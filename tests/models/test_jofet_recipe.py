"""The JoFET recipes separate drain, source, gate and back gate as drawn."""

import runpy
from pathlib import Path

import pytest

from qpdk import PDK
from qpdk.cells import jofet, jofet_gate_access
from qpdk.tech import LAYER

SCRIPTS = Path(__file__).resolve().parents[2] / "qpdk/models/datasets/recipes"
POINT = {"channel_length": 0.35, "channel_width": 20.0}


@pytest.fixture
def module(monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return runpy.run_path(str(SCRIPTS / "jofet.py"))


@pytest.mark.parametrize("layout", ["intrinsic", "access"])
def test_layout_matches_default_cell(module: dict, layout: str) -> None:
    """The recipe's default point is the default cell, contacts split d/s."""
    PDK.activate()
    cell = (jofet if layout == "intrinsic" else jofet_gate_access)()
    parts = module["layout"]({**POINT, "layout": layout})
    contacts = cell.get_region(LAYER.GRAPHENE_CONTACT).merged()
    assert ((parts["d"] + parts["s"]) ^ contacts).is_empty()
    assert parts["d"].bbox().center().x > 0 > parts["s"].bbox().center().x
    assert (parts["gate"] ^ cell.get_region(LAYER.TOP_GATE).merged()).is_empty()
    # The sheet is the graphene outside the contacts, touching both
    graphene = cell.get_region(LAYER.GRAPHENE).merged()
    assert (parts["sheet"] ^ (graphene - contacts)).is_empty()
    assert (parts["sheet"] & contacts).is_empty()
    assert not parts["sheet"].interacting(parts["d"]).interacting(parts["s"]).is_empty()
    # The stem stays inside the gate and clear of both contacts
    assert (parts["stem"] - parts["gate"]).is_empty()
    assert (parts["stem"] & contacts).is_empty()
    assert not parts["stem"].is_empty()


@pytest.mark.parametrize("name", ["RECIPE", "CHANNEL_RECIPE"])
@pytest.mark.parametrize("layout", ["intrinsic", "access"])
def test_terminals(module: dict, name: str, layout: str) -> None:
    recipe = module[name]
    geometry = recipe.geometry({**POINT, "layout": layout}, recipe.settings, 1)
    assert tuple(geometry.terminal_ports) == recipe.terminals
    stack = geometry.mesh_inputs["stack"]
    assert {"sio2", "al2o3"} <= set(stack["materials"])
    layers = stack["layers"]
    # Back gate under the oxide, gate stem between the contacts and top gate
    assert layers["backgate"]["zmax"] == pytest.approx(
        min(d["zmin"] for d in stack["dielectrics"])
    )
    assert layers["stem"]["zmax"] == pytest.approx(layers["g"]["zmin"])
    if recipe.name == "jofet_channel_palace":
        assert layers["sheet"]["zmin"] == pytest.approx(layers["channel"]["zmin"])
        assert geometry.mesh_inputs["joined_layers"] == {
            "stem": "g",
            "sheet": "channel",
        }


@pytest.mark.parametrize("channel", [False, True], ids=["excluded", "ideal_channel"])
def test_silicon_control_moves_ground_below_substrate(
    module: dict, channel: bool
) -> None:
    point = {**POINT, "layout": "access"}
    settings = module["SETTINGS"]
    geometry = module["geometry"]
    baseline = geometry(point, settings, 1, channel=channel)
    zero = geometry(point, settings, 1, channel=channel, silicon_depth=0.0)
    assert zero.mesh_inputs == baseline.mesh_inputs
    reference = baseline.mesh_inputs["stack"]
    reference_oxide = next(d for d in reference["dielectrics"] if d["name"] == "oxide")
    assert all(d["name"] != "silicon" for d in reference["dielectrics"])
    assert reference["layers"]["backgate"]["zmax"] == pytest.approx(
        reference_oxide["zmin"]
    )

    depth = 2.0
    control = geometry(point, settings, 1, channel=channel, silicon_depth=depth)
    assert control.terminal_ports == baseline.terminal_ports
    assert control.mesh_inputs["silicon_depth_um"] == depth
    stack = control.mesh_inputs["stack"]
    silicon = next(d for d in stack["dielectrics"] if d["name"] == "silicon")
    ground = stack["layers"]["backgate"]
    assert silicon["material"] == "silicon"
    assert stack["materials"]["silicon"]["permittivity"] == pytest.approx(
        settings.permittivity
    )
    assert silicon["zmax"] == pytest.approx(reference_oxide["zmin"])
    assert silicon["zmax"] - silicon["zmin"] == pytest.approx(depth)
    assert ground["zmax"] == pytest.approx(silicon["zmin"])
    assert ground["thickness"] == pytest.approx(
        reference["layers"]["backgate"]["thickness"]
    )


@pytest.mark.parametrize("depth", [-0.1, float("inf"), float("nan")])
def test_rejects_invalid_silicon_depth(module: dict, depth: float) -> None:
    with pytest.raises(ValueError, match="silicon_depth"):
        module["geometry"](
            {**POINT, "layout": "intrinsic"}, module["SETTINGS"], 1, silicon_depth=depth
        )


def test_rejects_nonpositive(module: dict) -> None:
    recipe = module["RECIPE"]
    with pytest.raises(ValueError, match="positive"):
        recipe.geometry(
            {**POINT, "channel_length": 0.0, "layout": "intrinsic"}, recipe.settings, 1
        )


def test_rejects_unknown_layout(module: dict) -> None:
    with pytest.raises(ValueError, match="layout"):
        module["layout"]({**POINT, "layout": "bent"})


class _Sim:
    def __init__(self, groups: dict) -> None:
        self._last_mesh_result = type("Mesh", (), {"groups": groups})()


def test_joined_layers_move_to_their_terminal(module: dict) -> None:
    """Shell and planar groups of an extra layer are renamed onto its terminal."""
    groups = {
        "conductor_surfaces": {"g_xy": 1, "stem_xy": 2, "stem_z": 3},
        "pec_surfaces": {"sheet": 4},
    }
    mesh = module["_with_joined"](lambda _: None, {"stem": "g", "sheet": "channel"})
    mesh(_Sim(groups))
    shells = groups["conductor_surfaces"]
    assert shells == {"g_xy": 1, "g_stemxy": 2, "g_stemz": 3, "channel_sheet": 4}
    assert not groups["pec_surfaces"]
    assert {key.rsplit("_", 1)[0] for key in shells} == {"g", "channel"}


def test_joined_layer_must_exist(module: dict) -> None:
    mesh = module["_with_joined"](lambda _: None, {"stem": "g"})
    with pytest.raises(RuntimeError, match="stem"):
        mesh(_Sim({"conductor_surfaces": {"g_xy": 1}}))
