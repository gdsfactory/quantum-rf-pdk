"""Mask previews and physical simulation geometry use separate stacks."""

import runpy
from io import BytesIO
from math import dist
from pathlib import Path

import gdsfactory as gf
import pytest
import trimesh
from gdsfactory._gdsf import kernel
from gdsfactory.export import to_3d
from gdsfactory.technology import LayerStack, LayerView, LayerViews, LogicalLayer
from gdsfactory.typings import ComponentFactory, LayerSpec

from qpdk import PDK, cells
from qpdk.samples.sample_to_3d import sample_to_3d
from qpdk.simulation.layout import prepare_metal_layout
from qpdk.tech import (
    CHIP_LAYERS,
    LAYER,
    LAYER_STACK,
    LAYER_STACK_3D,
    LAYER_STACK_FLIP_CHIP,
    LAYER_STACK_FLIP_CHIP_BACKSIDE_NO_VACUUM,
    LAYER_VIEWS,
    Chip,
    get_level_geometry,
)


def _box_region(x0: int, y0: int, x1: int, y1: int) -> kernel.Region:
    """Return a box region from database-unit bounds."""
    return kernel.Region([kernel.Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])])


def _add_region(
    component: gf.Component, layer: LayerSpec, region: kernel.Region
) -> None:
    """Add a kernel region's polygons to a component in micrometres."""
    dbu = float(component.kcl.dbu)
    for polygon in region.each():
        component.add_polygon(
            [(x * dbu, y * dbu) for x, y in polygon.outer.points()],
            layer=layer,
        )


def _region(component: gf.Component, layer: LayerSpec) -> kernel.Region:
    """Return a component's flattened geometry on a layer in database units."""
    layer_tuple = gf.get_layer_tuple(layer)
    dbu = float(component.kcl.dbu)
    region = kernel.Region()
    for polygon in component.get_polygons(by="tuple").get(layer_tuple, []):
        points = [(round(float(x) / dbu), round(float(y) / dbu)) for x, y in polygon]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        if len(points) >= 3:
            region.insert(kernel.Polygon(points))
    return region


def _ibox(component: gf.Component) -> tuple[int, int, int, int]:
    """Return a component's bounding box in database units."""
    bounds = component.dbbox()
    to_dbu = component.kcl.to_dbu
    return (
        round(to_dbu(bounds.left)),
        round(to_dbu(bounds.bottom)),
        round(to_dbu(bounds.right)),
        round(to_dbu(bounds.top)),
    )


def _derived_component(component: gf.Component, stack: LayerStack) -> gf.Component:
    """Return a flattened copy with every stack level's derived geometry evaluated.

    QPDK expressions combine layers, so evaluation goes through the QPDK
    evaluator rather than gdsfactory's per-layer derived-layer helper.
    """
    flat = component.copy()
    flat.flatten()
    derived = gf.Component()
    for level in stack.layers.values():
        shapes = get_level_geometry(flat, level)
        for layer, polygons in shapes.get_polygons(by="tuple").items():
            for polygon in polygons:
                derived.add_polygon(polygon, layer=layer)
    return derived


def _find_layer_view(
    layer_views: LayerViews, layer: tuple[int, int]
) -> LayerView | None:
    """Return the view for a layer tuple, searching nested group members."""
    # LayerViewsMap has no values() method, so keep the item traversal.
    pending = [view for _, view in layer_views.layer_views.items()]  # ruff: ignore[incorrect-dict-iterator]
    while pending:
        view = pending.pop()
        if view.layer == layer:
            return view
        pending.extend(member for _, member in view.group_members.items())  # ruff: ignore[incorrect-dict-iterator]
    return None


def _preview_scene(component: gf.Component, stack: LayerStack) -> trimesh.Scene:
    """Render a stack preview with derived layers evaluated and metadata hidden."""
    derived = _derived_component(component, stack)
    return to_3d(
        derived,
        layer_stack=stack,
        exclude_layers=(gf.get_layer_tuple(LAYER.SIM_AREA),),
    )


def _has_level(scene: trimesh.Scene, name: str) -> bool:
    """Return whether the scene contains geometry for a stack level."""
    return any(key == name or key.startswith(f"{name}_") for key in scene.geometry)


def _qdk_layer_stack() -> LayerStack:
    """Return the QPDK preview layer stack for the standalone sample."""
    return LAYER_STACK_3D


@pytest.mark.parametrize("metal", ["M1", "M2"])
@pytest.mark.parametrize("with_sim_area", [False, True])
def test_ground_and_additive_metal_are_disjoint(
    metal: str, with_sim_area: bool
) -> None:
    """Rendering and simulation masks both preserve additive priority."""
    component = gf.Component()
    draw = getattr(LAYER, f"{metal}_DRAW")
    etch = getattr(LAYER, f"{metal}_ETCH")
    drawn = _box_region(2000, 2000, 12000, 12000)
    etched = _box_region(0, 0, 8000, 8000)
    _add_region(component, draw, drawn)
    _add_region(component, etch, etched)
    domain = _box_region(-1000, -1000, 15000, 15000)
    if with_sim_area:
        _add_region(component, gf.get_layer(LAYER.SIM_AREA), domain)
    before = component.get_polygons()

    stack = LAYER_STACK_FLIP_CHIP
    physical = _derived_component(component, stack)
    positive = _region(physical, draw)
    ground = _region(physical, etch)
    assert (positive & ground).is_empty()
    expected = domain - (etched - drawn) if with_sim_area else drawn
    assert ((positive | ground) ^ expected).is_empty()

    scene = _preview_scene(component, stack)
    volume = sum(
        mesh.volume
        for name, mesh in scene.geometry.items()
        if name == metal or name.startswith(f"{metal}_")
    )
    assert volume / stack.layers[metal].thickness == pytest.approx(
        expected.area() * component.kcl.dbu**2
    )
    assert component.get_polygons() == before


@pytest.mark.parametrize("stack", [LAYER_STACK, LAYER_STACK_FLIP_CHIP])
def test_backgrounds_keep_physical_stack_dimensions(stack: LayerStack) -> None:
    """Rendering backgrounds share the film and substrate process dimensions."""
    for name, level in stack.layers.items():
        if name.endswith("_ground"):
            film = stack.layers[name.removesuffix("_ground")]
            assert not level.background
            assert level.thickness == film.thickness
            assert level.zmin == film.zmin
            assert level.material == film.material
        elif name.startswith("Substrate"):
            assert level.background
    layer_views = PDK.get_layer_views()
    if layer_views is None:
        layer_views = LAYER_VIEWS
    view = _find_layer_view(layer_views, gf.get_layer_tuple(LAYER.SIM_AREA))
    assert view is not None
    assert not view.visible


@pytest.mark.parametrize("factory", [cells.straight, cells.double_pad_transmon])
def test_ordinary_layout_has_a_3d_preview(factory: ComponentFactory) -> None:
    """Ordinary components render through the standard gdsfactory API."""
    component = factory()
    assert gf.get_layer(LAYER.SIM_AREA) not in component.get_polygons()
    scene = _preview_scene(component, LAYER_STACK_3D)
    assert _has_level(scene, "M1")
    assert _has_level(scene, "Substrate")
    assert not _has_level(scene, "Vacuum")


@pytest.mark.parametrize("with_sim_area", [False, True])
def test_default_preview_preserves_additive_priority(with_sim_area: bool) -> None:
    """The default preview renders ground outside the etch and draw masks."""
    component = gf.Component()
    drawn = _box_region(2000, 2000, 12000, 12000)
    etched = _box_region(0, 0, 8000, 8000)
    _add_region(component, gf.get_layer(LAYER.M1_DRAW), drawn)
    _add_region(component, gf.get_layer(LAYER.M1_ETCH), etched)
    if with_sim_area:
        _add_region(
            component,
            gf.get_layer(LAYER.SIM_AREA),
            _box_region(-1000, -1000, 15000, 15000),
        )
    before = component.get_polygons()
    expected_ground = _box_region(*_ibox(component)) - (etched | drawn)

    scene = _preview_scene(component, LAYER_STACK_3D)
    for prefix, expected in (("M1", drawn), ("M1_ground", expected_ground)):
        volume = sum(
            mesh.volume for name, mesh in scene.geometry.items() if name == prefix
        )
        assert volume / LAYER_STACK_3D.layers[prefix].thickness == pytest.approx(
            expected.area() * component.kcl.dbu**2
        )
    assert component.get_polygons() == before


def test_gatemon_preview_renders_hybrid_films() -> None:
    """The preview renders the gatemon contact, dielectric and gate films."""
    component = cells.gatemon()
    scene = _preview_scene(component, LAYER_STACK_3D)
    for name in ("ContactNb", "ContactAu", "hBN", "TopGate", "Reconnection"):
        assert _has_level(scene, name), name


def test_prepared_solver_geometry_keeps_its_gaps() -> None:
    """3D viewing does not fill the etch gaps of an already inverted mask."""
    component = prepare_metal_layout(cells.straight(), margin_draw=10)
    metal = _region(component, LAYER.M1_DRAW)
    assert metal.area() < _box_region(*_ibox(component)).area()
    scene = _preview_scene(component, LAYER_STACK)
    volume = sum(
        mesh.volume
        for name, mesh in scene.geometry.items()
        if name == "M1" or name.startswith("M1_")
    )
    assert volume / LAYER_STACK.layers["M1"].thickness == pytest.approx(
        metal.area() * component.kcl.dbu**2
    )


def test_standalone_3d_sample_exports_a_complete_scene() -> None:
    """The sample's default-stack mesh survives a glTF viewer round trip."""
    component = sample_to_3d()
    scene = _preview_scene(component, LAYER_STACK_3D)
    assert _has_level(scene, "M1_ground")
    assert _has_level(scene, "Substrate")
    assert not _has_level(scene, "Vacuum")
    restored = trimesh.load_scene(
        BytesIO(scene.export(file_type="glb")), file_type="glb"
    )
    assert set(restored.geometry) == set(scene.geometry)
    assert restored.bounds == pytest.approx(scene.bounds)


def test_standalone_sample_camera_contains_the_chip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Micrometre chip coordinates must fit inside the viewer clipping planes."""
    scenes: list[trimesh.Scene] = []

    def capture(scene: trimesh.Scene) -> None:
        """Record the scene passed to the viewer."""
        scenes.append(scene)

    monkeypatch.setattr(trimesh.Scene, "show", capture)
    monkeypatch.setattr("gdsfactory.pdk.get_layer_stack", _qdk_layer_stack)
    sample = Path(__file__).parents[1] / "qpdk/samples/sample_to_3d.py"
    runpy.run_path(str(sample), run_name="__main__")
    (scene,) = scenes
    eye = scene.camera_transform[:3, 3]
    distances = [dist(eye, vertex) for vertex in scene.bounding_box.vertices]
    assert 0 < scene.camera.z_near < min(distances)
    assert scene.camera.z_far > max(distances)


@pytest.mark.parametrize("chip", ["bottom", "top"])
def test_tsv_transition_previews_both_faces(chip: Chip) -> None:
    """The default preview renders a TSV and the drawn metal on both chip faces."""
    layers = CHIP_LAYERS[chip]
    scene = _preview_scene(cells.tsv_transition(chip=chip), LAYER_STACK_3D)
    names = {
        level.name
        for level in LAYER_STACK_3D.layers.values()
        if (
            level.layer.layer
            if isinstance(level.layer, LogicalLayer)
            else level.derived_layer and level.derived_layer.layer
        )
        in {layers.front_draw, layers.back_draw, layers.tsv}
    }
    assert len(names) == 3
    for name in names:
        assert name in scene.geometry, name


def test_flip_chip_backside_stack_renders_backside_ground() -> None:
    """With SIM_AREA, the physical stack fills both backside ground planes."""
    component = gf.Component()
    for chip in ("bottom", "top"):
        component << cells.tsv_transition(chip=chip)
    x0, y0, x1, y1 = _ibox(component)
    grow = round(50.0 / component.kcl.dbu)
    _add_region(
        component,
        gf.get_layer(LAYER.SIM_AREA),
        _box_region(x0 - grow, y0 - grow, x1 + grow, y1 + grow),
    )
    scene = _preview_scene(component, LAYER_STACK_FLIP_CHIP_BACKSIDE_NO_VACUUM)
    for name in ("MB", "MB2", "TSV", "TSV2", "M1_ground", "M2_ground"):
        assert name in scene.geometry, name


def test_die_footprints_bound_the_other_chip_faces() -> None:
    """``SUBSTRATE_TOP`` and ``SUBSTRATE`` place each chip's substrate and ground planes."""
    component = gf.Component()
    component << cells.chip_edge(
        size=(1000, 1000), width=20, footprint_layer="SUBSTRATE"
    )
    top = component << cells.chip_edge(
        size=(400, 400), width=20, layer="M2_ETCH", footprint_layer="SUBSTRATE_TOP"
    )
    top.move((300, 300))
    scene = _preview_scene(component, LAYER_STACK_3D)
    for name in ("Substrate", "Substrate_top", "M2_ground", "MB", "MB2"):
        meshes = [mesh for key, mesh in scene.geometry.items() if key == name]
        assert meshes, name
        (xmin, ymin, _), (xmax, ymax, _) = trimesh.util.concatenate(meshes).bounds
        expected = (
            (0, 0, 1000, 1000) if name in {"Substrate", "MB"} else (300, 300, 700, 700)
        )
        if name == "M2_ground":  # inside the etched chip-edge frame
            expected = (320, 320, 680, 680)
        assert (xmin, ymin, xmax, ymax) == pytest.approx(expected), name
    for name in ("Substrate", "Substrate_top"):
        assert LAYER_STACK_3D.layers[name].info["opacity"] == pytest.approx(0.3)


def test_preview_omits_other_chip_ground_without_footprints() -> None:
    """Without die footprints, only drawn metal renders on the other chip faces."""
    scene = _preview_scene(cells.tsv_transition(chip="top"), LAYER_STACK_3D)
    names = set(scene.geometry)
    assert "Substrate_top" not in names
    assert "M2_ground" not in names
