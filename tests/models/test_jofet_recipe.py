"""The JoFET recipes separate drain, source, gate and back gate as drawn."""

import runpy
from pathlib import Path
from typing import Any

import gdsfactory as gf
import pytest

from qpdk import PDK
from qpdk.cells import jofet, jofet_gate_access
from qpdk.tech import LAYER

SCRIPTS = Path(__file__).resolve().parents[2] / "qpdk/models/datasets/recipes"
POINT = {"channel_length": 0.35, "channel_width": 20.0}
PROBE = (999, 0)


def _shape_component(
    shape: Any, layer: tuple[int, int], *, dbu: float = 1.0
) -> gf.Component:
    """Return a flat component holding a recipe shape's polygons on one layer."""
    result = gf.Component()
    if isinstance(shape, gf.Component):
        polygons = [
            polygon
            for group in shape.get_polygons(merge=True, by="tuple").values()
            for polygon in group
        ]
    elif hasattr(shape, "each"):
        # KLayout regions hold integer database-unit coordinates.
        polygons = [
            [(point.x * dbu, point.y * dbu) for point in polygon.each_point_hull()]
            for polygon in shape.each()
        ]
    else:
        items = list(shape)
        if items and (
            isinstance(items[0], (int, float))
            or (
                isinstance(items[0], (tuple, list))
                and items[0]
                and isinstance(items[0][0], (int, float))
            )
        ):
            polygon_items = [items]
        else:
            polygon_items = items
        polygons = [
            [
                (point.x, point.y) if hasattr(point, "x") else (point[0], point[1])
                for point in polygon
            ]
            for polygon in polygon_items
        ]
    for polygon in polygons:
        result.add_polygon([(float(x), float(y)) for x, y in polygon], layer=layer)
    return result


def _layer_component(
    component: gf.Component, layer: Any, target: tuple[int, int]
) -> gf.Component:
    """Return a flat component holding one mask layer on a target layer."""
    result = gf.Component()
    for polygon in component.get_polygons(merge=True, by="tuple").get(layer, []):
        result.add_polygon(polygon, layer=target)
    return result


def _boolean(
    left: gf.Component, right: gf.Component, operation: str, layer: tuple[int, int]
) -> gf.Component:
    """Return a native boolean operation between two flat components."""
    return gf.boolean(
        left, right, operation=operation, layer=layer, layer1=layer, layer2=layer
    )


def _same_region(
    left: gf.Component, right: gf.Component, layer: tuple[int, int]
) -> bool:
    """Return whether two flat components hold the same polygons on a layer."""
    return not _boolean(left, right, "xor", layer).polygons(layer)


def _is_empty(component: gf.Component, layer: tuple[int, int]) -> bool:
    """Return whether a flat component has no polygons on a layer."""
    return not component.polygons(layer)


def _touches(left: gf.Component, right: gf.Component, layer: tuple[int, int]) -> bool:
    """Return whether two flat components touch or overlap on a layer."""
    grown = right.copy()
    grown.offset(layer, 0.002)
    return not _is_empty(_boolean(left, grown, "and", layer), layer)


@pytest.fixture
def module(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Load the JoFET recipe module with its helper imports available."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return runpy.run_path(str(SCRIPTS / "jofet.py"))


@pytest.mark.parametrize("layout", ["intrinsic", "access"])
def test_layout_matches_default_cell(module: dict, layout: str) -> None:
    """The recipe's default point is the default cell, contacts split d/s."""
    PDK.activate()
    cell = (jofet if layout == "intrinsic" else jofet_gate_access)()
    parts = module["layout"]({**POINT, "layout": layout})
    d = _shape_component(parts["d"], PROBE, dbu=cell.kcl.dbu)
    s = _shape_component(parts["s"], PROBE, dbu=cell.kcl.dbu)
    gate = _shape_component(parts["gate"], PROBE, dbu=cell.kcl.dbu)
    sheet = _shape_component(parts["sheet"], PROBE, dbu=cell.kcl.dbu)
    stem = _shape_component(parts["stem"], PROBE, dbu=cell.kcl.dbu)
    contacts = _layer_component(cell, LAYER.GRAPHENE_CONTACT, PROBE)
    assert _same_region(_boolean(d, s, "or", PROBE), contacts, PROBE)
    d_box, s_box = d.dbbox(PROBE), s.dbbox(PROBE)
    assert (d_box.left + d_box.right) / 2 > 0 > (s_box.left + s_box.right) / 2
    assert _same_region(gate, _layer_component(cell, LAYER.TOP_GATE, PROBE), PROBE)
    # The sheet is the graphene outside the contacts, touching both
    graphene = _layer_component(cell, LAYER.GRAPHENE, PROBE)
    remaining = _boolean(graphene, contacts, "not", PROBE)
    assert _same_region(sheet, remaining, PROBE)
    assert _is_empty(_boolean(sheet, contacts, "and", PROBE), PROBE)
    assert _touches(sheet, d, PROBE)
    assert _touches(sheet, s, PROBE)
    # The stem stays inside the gate and clear of both contacts
    assert _is_empty(_boolean(stem, gate, "not", PROBE), PROBE)
    assert _is_empty(_boolean(stem, contacts, "and", PROBE), PROBE)
    assert not _is_empty(stem, PROBE)


@pytest.mark.parametrize("name", ["RECIPE", "CHANNEL_RECIPE"])
@pytest.mark.parametrize("layout", ["intrinsic", "access"])
def test_terminals(module: dict, name: str, layout: str) -> None:
    """The recipes expose their declared terminals and layer stack."""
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
    """A silicon control layer moves the ground plate below the substrate."""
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
    """Reject negative, infinite and NaN silicon depths."""
    with pytest.raises(ValueError, match="silicon_depth"):
        module["geometry"](
            {**POINT, "layout": "intrinsic"}, module["SETTINGS"], 1, silicon_depth=depth
        )


def test_rejects_nonpositive(module: dict) -> None:
    """Reject nonpositive channel dimensions."""
    recipe = module["RECIPE"]
    with pytest.raises(ValueError, match="positive"):
        recipe.geometry(
            {**POINT, "channel_length": 0.0, "layout": "intrinsic"}, recipe.settings, 1
        )


def test_rejects_unknown_layout(module: dict) -> None:
    """Reject an unknown layout variant name."""
    with pytest.raises(ValueError, match="layout"):
        module["layout"]({**POINT, "layout": "bent"})


class _Sim:
    def __init__(self, groups: dict) -> None:
        """Store the groups returned by the last mesh call."""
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
    """Reject a joined layer that has no surface groups."""
    mesh = module["_with_joined"](lambda _: None, {"stem": "g"})
    with pytest.raises(RuntimeError, match="stem"):
        mesh(_Sim({"conductor_surfaces": {"g_xy": 1}}))
