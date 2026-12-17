"""Layer stack structure, materials, and derived geometry tests for QPDK v10."""

from __future__ import annotations

import importlib

import gdsfactory as gf
import pytest
from gdsfactory.technology import DerivedLayer, LayerLevel, LayerStack, LogicalLayer

import qpdk
from qpdk._v10 import LAYER, stack as stack_module
from qpdk._v10.stack import (
    LAYER_STACK,
    LAYER_STACK_3D,
    LAYER_STACK_BACKSIDE,
    LAYER_STACK_BACKSIDE_NO_VACUUM,
    LAYER_STACK_FLIP_CHIP,
    LAYER_STACK_FLIP_CHIP_BACKSIDE,
    LAYER_STACK_FLIP_CHIP_BACKSIDE_NO_VACUUM,
    LAYER_STACK_FLIP_CHIP_NO_VACUUM,
    LAYER_STACK_GATEMON,
    LAYER_STACK_GATEMON_NO_VACUUM,
    LAYER_STACK_JOFET,
    LAYER_STACK_JOFET_NO_VACUUM,
    LAYER_STACK_NO_VACUUM,
    get_gatemon_layer_stack,
    get_jofet_layer_stack,
    get_layer_material_properties,
    get_layer_stack,
    get_layer_stack_3d,
    get_level_geometry,
    get_vacuum_gap,
    material_properties,
)

# Expected (thickness, zmin) in µm for each level of LAYER_STACK.
_EXPECTED_GEOMETRY_UM: dict[str, tuple[float, float]] = {
    "M1": (0.2, 0.0),
    "M1_ground": (0.2, 0.0),
    "NbTiN": (0.015, 0.0),
    "Substrate": (500, -500),
    "Vacuum": (500, 0.2),
    "Airbridge": (0.2, 0.3),
    "Airbridge_Via": (0.1, 0.2),
    "JosephsonJunction": (0.07, 0.0),
    "TSV": (500, -500),
    "IndiumBump": (10, 0.2),
    "VacuumGap_Top": (0.12, 0.27),
    "VacuumGap_Post": (0.07, 0.2),
}

# Levels unique to the flip-chip stack (the rest are shared with LAYER_STACK).
_FLIP_CHIP_EXTRA_GEOMETRY_UM: dict[str, tuple[float, float]] = {
    "M2": (0.2, 10.0),
    "M2_ground": (0.2, 10.0),
    "Substrate_top": (500, 10.2),
}

# Backside metal and vacuum under the bottom chip.
_BACKSIDE_EXTRA_GEOMETRY_UM: dict[str, tuple[float, float]] = {
    "MB": (0.2, -500.2),
    "Vacuum_bottom": (500, -1000.2),
}

# The top chip's vias, backside metal and vacuum above it.
_TOP_BACKSIDE_EXTRA_GEOMETRY_UM: dict[str, tuple[float, float]] = {
    "TSV2": (500, 10.2),
    "MB2": (0.2, 510.2),
    "Vacuum_top": (500, 510.4),
}


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    """Return a rectangle's corners in counter-clockwise order."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _add_rect(
    component: gf.Component,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    layer: tuple[int, int],
) -> None:
    """Add one rectangle polygon to a component on a layer."""
    component.add_polygon(_rect(x0, y0, x1, y1), layer)


def _derived_geometry(component: gf.Component, level: LayerLevel) -> gf.Component:
    """Return the component with one stack level's derived geometry drawn."""
    return qpdk.tech.get_level_geometry(component, level)


def _layer_tuple(layer: LogicalLayer) -> tuple[int, int]:
    """Return the concrete (layer, datatype) pair of a LogicalLayer."""
    return tuple(layer.layer)


def _collect_operations(layer: object) -> list[str]:
    """Return every boolean operation in a layer expression."""
    if isinstance(layer, DerivedLayer):
        return [
            layer.operation,
            *_collect_operations(layer.layer1),
            *_collect_operations(layer.layer2),
        ]
    return []


def _check_geometry(
    layer_stack: LayerStack, expected: dict[str, tuple[float, float]]
) -> None:
    """Check that every level has the expected thickness and zmin in µm."""
    assert set(layer_stack.layers.keys()) == set(expected)
    for name, level in layer_stack.layers.items():
        thickness, zmin = expected[name]
        assert level.thickness == pytest.approx(thickness), name
        assert level.zmin == pytest.approx(zmin), name
        assert level.bounds == pytest.approx((zmin, zmin + thickness)), name


def test_direct_imports_and_types() -> None:
    """Check stack symbols import directly from qpdk._v10.stack."""
    assert importlib.import_module("qpdk._v10.stack") is stack_module
    for name in (
        "LAYER_STACK",
        "LAYER_STACK_NO_VACUUM",
        "LAYER_STACK_FLIP_CHIP",
        "LAYER_STACK_FLIP_CHIP_NO_VACUUM",
        "LAYER_STACK_BACKSIDE",
        "LAYER_STACK_BACKSIDE_NO_VACUUM",
        "LAYER_STACK_FLIP_CHIP_BACKSIDE",
        "LAYER_STACK_FLIP_CHIP_BACKSIDE_NO_VACUUM",
        "LAYER_STACK_GATEMON",
        "LAYER_STACK_GATEMON_NO_VACUUM",
        "LAYER_STACK_JOFET",
        "LAYER_STACK_JOFET_NO_VACUUM",
        "LAYER_STACK_3D",
    ):
        stack = getattr(stack_module, name)
        assert isinstance(stack, LayerStack), name
        assert stack is getattr(stack_module, name), name
    assert callable(get_layer_stack)
    assert callable(get_gatemon_layer_stack)
    assert callable(get_jofet_layer_stack)
    assert callable(get_layer_stack_3d)
    assert callable(get_vacuum_gap)
    assert callable(get_layer_material_properties)
    assert callable(get_level_geometry)
    assert get_layer_stack() is LAYER_STACK
    assert isinstance(material_properties, dict)
    assert isinstance(get_layer_stack_3d(), LayerStack)


def test_public_registration() -> None:
    """Check qpdk exports the stacks and registers the preview stack on the PDK."""
    assert qpdk.LAYER_STACK is LAYER_STACK
    assert qpdk.LAYER_STACK_3D is LAYER_STACK_3D
    assert "LAYER_STACK" in qpdk.__all__
    assert "LAYER_STACK_3D" in qpdk.__all__
    assert qpdk.PDK.layer_stack is LAYER_STACK_3D
    assert qpdk.PDK.get_layer_stack() is LAYER_STACK_3D
    assert qpdk.tech.get_level_geometry is get_level_geometry
    for name in (
        "LAYER_STACK",
        "LAYER_STACK_3D",
        "LAYER_STACK_NO_VACUUM",
        "LAYER_STACK_FLIP_CHIP",
        "LAYER_STACK_FLIP_CHIP_NO_VACUUM",
        "LAYER_STACK_BACKSIDE",
        "LAYER_STACK_BACKSIDE_NO_VACUUM",
        "LAYER_STACK_FLIP_CHIP_BACKSIDE",
        "LAYER_STACK_FLIP_CHIP_BACKSIDE_NO_VACUUM",
        "LAYER_STACK_GATEMON",
        "LAYER_STACK_GATEMON_NO_VACUUM",
        "LAYER_STACK_JOFET",
        "LAYER_STACK_JOFET_NO_VACUUM",
        "get_layer_stack",
        "get_gatemon_layer_stack",
        "get_jofet_layer_stack",
        "get_layer_stack_3d",
        "get_level_geometry",
        "get_vacuum_gap",
        "get_layer_material_properties",
        "material_properties",
    ):
        assert getattr(qpdk.tech, name) is getattr(stack_module, name), name


def test_stack_layers_use_concrete_layer_pairs() -> None:
    """Every plain and derived layer resolves to concrete LAYER pairs."""
    known_pairs = {tuple(item[1]) for item in LAYER.items()}
    for layer_stack in (
        LAYER_STACK,
        LAYER_STACK_FLIP_CHIP,
        LAYER_STACK_BACKSIDE,
        LAYER_STACK_FLIP_CHIP_BACKSIDE,
        LAYER_STACK_GATEMON,
        LAYER_STACK_JOFET,
        LAYER_STACK_3D,
    ):
        for name, level in layer_stack.layers.items():
            if isinstance(level.layer, LogicalLayer):
                assert _layer_tuple(level.layer) in known_pairs, name
            else:
                assert isinstance(level.layer, DerivedLayer), name
            if level.derived_layer is not None:
                assert _layer_tuple(level.derived_layer) in known_pairs, name


@pytest.mark.parametrize(
    ("layer_stack", "expected"),
    [
        (LAYER_STACK, _EXPECTED_GEOMETRY_UM),
        (
            LAYER_STACK_FLIP_CHIP,
            {**_EXPECTED_GEOMETRY_UM, **_FLIP_CHIP_EXTRA_GEOMETRY_UM},
        ),
        (
            LAYER_STACK_BACKSIDE,
            {**_EXPECTED_GEOMETRY_UM, **_BACKSIDE_EXTRA_GEOMETRY_UM},
        ),
        (
            LAYER_STACK_FLIP_CHIP_BACKSIDE,
            {
                **_EXPECTED_GEOMETRY_UM,
                **_FLIP_CHIP_EXTRA_GEOMETRY_UM,
                **_BACKSIDE_EXTRA_GEOMETRY_UM,
                **_TOP_BACKSIDE_EXTRA_GEOMETRY_UM,
            },
        ),
    ],
    ids=["default", "flip_chip", "backside", "flip_chip_backside"],
)
def test_layer_stack_geometry(
    layer_stack: LayerStack, expected: dict[str, tuple[float, float]]
) -> None:
    """Every layer thickness and zmin matches its expected value in µm."""
    _check_geometry(layer_stack, expected)


@pytest.mark.parametrize(
    ("stack", "parent", "dropped"),
    [
        (LAYER_STACK_NO_VACUUM, LAYER_STACK, {"Vacuum"}),
        (LAYER_STACK_FLIP_CHIP_NO_VACUUM, LAYER_STACK_FLIP_CHIP, {"Vacuum"}),
        (
            LAYER_STACK_BACKSIDE_NO_VACUUM,
            LAYER_STACK_BACKSIDE,
            {"Vacuum", "Vacuum_bottom", "VacuumGap_Top", "VacuumGap_Post"},
        ),
        (
            LAYER_STACK_FLIP_CHIP_BACKSIDE_NO_VACUUM,
            LAYER_STACK_FLIP_CHIP_BACKSIDE,
            {
                "Vacuum",
                "Vacuum_bottom",
                "VacuumGap_Top",
                "VacuumGap_Post",
                "Vacuum_top",
            },
        ),
        (
            LAYER_STACK_GATEMON_NO_VACUUM,
            LAYER_STACK_GATEMON,
            {"Vacuum"},
        ),
        (LAYER_STACK_JOFET_NO_VACUUM, LAYER_STACK_JOFET, {"Vacuum"}),
    ],
    ids=[
        "default",
        "flip_chip",
        "backside",
        "flip_chip_backside",
        "gatemon",
        "jofet",
    ],
)
def test_no_vacuum_variants(
    stack: LayerStack, parent: LayerStack, dropped: set[str]
) -> None:
    """No-vacuum stacks contain every other parent level unchanged."""
    assert set(stack.layers.keys()) == set(parent.layers.keys()) - dropped
    for name, level in stack.layers.items():
        original = parent.layers[name]
        assert level.thickness == pytest.approx(original.thickness), name
        assert level.zmin == pytest.approx(original.zmin), name
        assert level.material == original.material, name
        assert level.mesh_order == original.mesh_order, name
        if isinstance(level.layer, LogicalLayer):
            assert isinstance(original.layer, LogicalLayer), name
            assert _layer_tuple(level.layer) == _layer_tuple(original.layer), name
        else:
            assert isinstance(original.layer, DerivedLayer), name
            assert level.layer.operation == original.layer.operation, name


@pytest.mark.parametrize(
    "layer_stack",
    [
        LAYER_STACK,
        LAYER_STACK_FLIP_CHIP,
        LAYER_STACK_BACKSIDE,
        LAYER_STACK_FLIP_CHIP_BACKSIDE,
        LAYER_STACK_GATEMON,
        LAYER_STACK_JOFET,
        LAYER_STACK_3D,
    ],
    ids=[
        "default",
        "flip_chip",
        "backside",
        "flip_chip_backside",
        "gatemon",
        "jofet",
        "preview",
    ],
)
def test_every_layer_material_has_properties(layer_stack: LayerStack) -> None:
    """Every level's material resolves to its material_properties entry."""
    for name, level in layer_stack.layers.items():
        assert level.material is not None, name
        assert (
            get_layer_material_properties(name, layer_stack)
            is material_properties[level.material]
        ), name


def test_layer_material_properties_rejects_unknown_material() -> None:
    """An unknown level material raises KeyError naming the material."""
    stack = LAYER_STACK.model_copy()
    substrate = stack.layers["Substrate"]
    stack.layers["Substrate"] = LayerLevel(
        name=substrate.name,
        layer=substrate.layer,
        thickness=substrate.thickness,
        zmin=substrate.zmin,
        material="unobtainium",
        mesh_order=substrate.mesh_order,
        background=substrate.background,
    )
    with pytest.raises(KeyError, match="unobtainium"):
        get_layer_material_properties("Substrate", stack)


def test_viewer_operation_names() -> None:
    """Derived layer expressions use the operations the viewer accepts."""
    allowed = {"and", "or", "xor", "not"}
    for layer_stack in (
        LAYER_STACK,
        LAYER_STACK_NO_VACUUM,
        LAYER_STACK_FLIP_CHIP,
        LAYER_STACK_BACKSIDE,
        LAYER_STACK_FLIP_CHIP_BACKSIDE,
        LAYER_STACK_GATEMON,
        LAYER_STACK_JOFET,
        LAYER_STACK_3D,
    ):
        for name, level in layer_stack.layers.items():
            operations = _collect_operations(level.layer)
            assert set(operations) <= allowed, name


def test_preview_stack_does_not_modify_simulation_stacks() -> None:
    """Editing the returned preview stack leaves the module stacks intact."""
    stack = get_layer_stack_3d()
    m1 = stack.layers["M1"]
    stack.layers["M1"] = LayerLevel(
        name=m1.name,
        layer=m1.layer,
        thickness=1,
        zmin=m1.zmin,
        material=m1.material,
        mesh_order=m1.mesh_order,
    )
    hbn = stack.layers["hBN"]
    stack.layers["hBN"] = LayerLevel(
        name=hbn.name,
        layer=hbn.layer,
        thickness=1,
        zmin=hbn.zmin,
        material=hbn.material,
        mesh_order=hbn.mesh_order,
    )
    assert LAYER_STACK.layers["M1"].thickness == pytest.approx(0.2)
    assert LAYER_STACK_GATEMON.layers["hBN"].thickness == pytest.approx(0.03)
    assert not LAYER_STACK.layers["M1_ground"].background


def test_gatemon_stack_isolates_gate_from_contacts() -> None:
    """HBN separates the contact films from the gate, with no PEC tube."""
    stack = get_gatemon_layer_stack(hbn_thickness=0.04)
    layers = stack.layers
    assert layers["Substrate"].zmin == pytest.approx(-500.15)
    assert layers["Oxide"].bounds == pytest.approx((-0.15, 0.0))
    assert layers["Oxide"].material == "SiO2"
    assert layers["M1"].thickness == pytest.approx(0.155)
    assert layers["ContactNb"].thickness == pytest.approx(0.035)
    assert layers["ContactAu"].thickness == pytest.approx(0.01)
    assert layers["TopGate"].thickness == pytest.approx(0.1)
    assert layers["Reconnection"].thickness == pytest.approx(0.1)
    assert layers["ContactNb"].bounds[1] == pytest.approx(layers["ContactAu"].zmin)
    assert layers["ContactAu"].bounds[1] == pytest.approx(layers["hBN"].zmin)
    assert layers["hBN"].thickness == pytest.approx(0.04)
    assert layers["hBN"].bounds[1] == pytest.approx(layers["TopGate"].zmin)
    assert layers["Oxide"].bounds[1] == pytest.approx(layers["M1"].zmin)
    assert layers["Substrate"].bounds[1] == pytest.approx(layers["Oxide"].zmin)
    assert layers["Vacuum"].zmin == pytest.approx(0)
    assert "JosephsonJunction" not in layers
    assert "CNT" not in layers
    assert LAYER_STACK.layers["M1"].thickness == pytest.approx(0.2)
    assert LAYER_STACK_GATEMON.layers["hBN"].thickness == pytest.approx(0.03)


def test_gatemon_stack_rejects_missing_dielectric() -> None:
    """A non-positive hBN thickness raises ValueError."""
    with pytest.raises(ValueError, match="positive"):
        get_gatemon_layer_stack(hbn_thickness=0)


def test_jofet_stack_geometry_and_order() -> None:
    """The JoFET stack carries the exact film thicknesses and planar order."""
    stack = LAYER_STACK_JOFET.layers
    expected = {
        "Substrate": (500, -500.09, "Si", 4),
        "Oxide": (0.09, -0.09, "SiO2", 3),
        "GrapheneContact": (0.035, 0.0, "Al", 1),
        "GateOxide": (0.065, 0.0, "Al2O3", 2),
        "TopGate": (0.055, 0.065, "Al", 1),
        "TopGateChannel": (0.033, 0.032, "Al", 1),
        "Vacuum": (500, 0.0, "vacuum", 99),
    }
    assert set(stack.keys()) == set(expected)
    for name, (thickness, zmin, material, mesh_order) in expected.items():
        level = stack[name]
        assert level.thickness == pytest.approx(thickness), name
        assert level.zmin == pytest.approx(zmin), name
        assert level.material == material, name
        assert level.mesh_order == mesh_order, name
    assert stack["Substrate"].bounds[1] == pytest.approx(stack["Oxide"].zmin)
    assert stack["Oxide"].bounds[1] == pytest.approx(stack["GrapheneContact"].zmin)
    assert stack["GateOxide"].bounds[1] == pytest.approx(stack["TopGate"].zmin)
    assert stack["TopGateChannel"].bounds[1] == pytest.approx(stack["TopGate"].zmin)
    assert stack["GateOxide"].mesh_order > stack["GrapheneContact"].mesh_order
    assert all(
        not (
            isinstance(level.layer, LogicalLayer)
            and _layer_tuple(level.layer) == (26, 0)
        )
        for level in stack.values()
    )


def test_jofet_stack_rejects_bad_dbu() -> None:
    """A non-positive or non-finite database unit raises ValueError."""
    for dbu in (0, -0.001, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="positive and finite"):
            get_jofet_layer_stack(dbu=dbu)


def test_derived_layer_expressions() -> None:
    """Derived levels keep their exact boolean operation nesting."""
    m1_ground = LAYER_STACK.layers["M1_ground"]
    assert isinstance(m1_ground.layer, DerivedLayer)
    assert m1_ground.layer.operation == "not"
    assert isinstance(m1_ground.layer.layer1, LogicalLayer)
    assert _layer_tuple(m1_ground.layer.layer1) == (98, 0)
    assert isinstance(m1_ground.layer.layer2, DerivedLayer)
    assert m1_ground.layer.layer2.operation == "or"
    assert _layer_tuple(m1_ground.layer.layer2.layer1) == (1, 1)
    assert _layer_tuple(m1_ground.layer.layer2.layer2) == (1, 0)
    assert isinstance(m1_ground.derived_layer, LogicalLayer)
    assert _layer_tuple(m1_ground.derived_layer) == (1, 1)

    m2_ground = LAYER_STACK_FLIP_CHIP.layers["M2_ground"]
    assert isinstance(m2_ground.layer, DerivedLayer)
    assert m2_ground.layer.operation == "not"
    assert isinstance(m2_ground.layer.layer2, DerivedLayer)
    assert m2_ground.layer.layer2.operation == "or"
    assert _layer_tuple(m2_ground.layer.layer2.layer1) == (2, 1)
    assert _layer_tuple(m2_ground.layer.layer2.layer2) == (2, 0)
    assert _layer_tuple(m2_ground.derived_layer) == (2, 1)

    post = LAYER_STACK.layers["VacuumGap_Post"]
    assert isinstance(post.layer, DerivedLayer)
    assert post.layer.operation == "not"
    assert _layer_tuple(post.layer.layer1) == (40, 0)
    assert _layer_tuple(post.layer.layer2) == (40, 1)
    assert _layer_tuple(post.derived_layer) == (40, 0)

    mb = LAYER_STACK_BACKSIDE.layers["MB"]
    assert isinstance(mb.layer, DerivedLayer)
    assert mb.layer.operation == "not"
    assert isinstance(mb.layer.layer2, DerivedLayer)
    assert mb.layer.layer2.operation == "not"
    assert _layer_tuple(mb.layer.layer2.layer1) == (3, 1)
    assert _layer_tuple(mb.layer.layer2.layer2) == (3, 0)
    assert _layer_tuple(mb.derived_layer) == (3, 0)

    mb2 = LAYER_STACK_FLIP_CHIP_BACKSIDE.layers["MB2"]
    assert isinstance(mb2.layer, DerivedLayer)
    assert mb2.layer.operation == "not"
    assert _layer_tuple(mb2.layer.layer1) == (98, 0)
    assert isinstance(mb2.layer.layer2, DerivedLayer)
    assert mb2.layer.layer2.operation == "not"
    assert _layer_tuple(mb2.layer.layer2.layer1) == (4, 1)
    assert _layer_tuple(mb2.layer.layer2.layer2) == (4, 0)
    assert _layer_tuple(mb2.derived_layer) == (4, 0)

    top_channel = LAYER_STACK_JOFET.layers["TopGateChannel"]
    assert isinstance(top_channel.layer, DerivedLayer)
    assert top_channel.layer.operation == "not"
    assert isinstance(top_channel.layer.layer1, LogicalLayer)
    assert _layer_tuple(top_channel.layer.layer1) == (22, 0)
    assert isinstance(top_channel.layer.layer2, LogicalLayer)
    assert _layer_tuple(top_channel.layer.layer2) == (27, 0)
    assert top_channel.layer.layer2.sizings_xoffsets == [30]
    assert top_channel.layer.layer2.sizings_yoffsets == [30]
    assert top_channel.layer.layer2.sizings_modes == [2]
    assert _layer_tuple(top_channel.derived_layer) == (22, 0)
    other_dbu = get_jofet_layer_stack(dbu=0.002).layers["TopGateChannel"]
    assert isinstance(other_dbu.layer, DerivedLayer)
    assert isinstance(other_dbu.layer.layer2, LogicalLayer)
    assert other_dbu.layer.layer2.sizings_xoffsets == [15]
    assert other_dbu.layer.layer2.sizings_yoffsets == [15]


def test_preview_junction_patches_use_the_base_datum() -> None:
    """The preview reconnection shares the base junction datum, not gatemon's."""
    assert LAYER_STACK_3D.layers["Reconnection"].zmin == pytest.approx(
        LAYER_STACK.layers["JosephsonJunction"].zmin
    )
    assert LAYER_STACK_GATEMON.layers["Reconnection"].zmin == pytest.approx(0.045)


def test_preview_stack_ground_and_chip_faces() -> None:
    """The preview stack bounds its grounds and chip faces by footprints."""
    m1_ground = LAYER_STACK_3D.layers["M1_ground"]
    assert isinstance(m1_ground.layer, LogicalLayer)
    assert _layer_tuple(m1_ground.layer) == (1, 1)
    assert m1_ground.derived_layer is None
    assert m1_ground.background
    assert m1_ground.background_exclude_layers == [(1, 1), (1, 0)]

    substrate = LAYER_STACK_3D.layers["Substrate"]
    assert isinstance(substrate.layer, LogicalLayer)
    assert _layer_tuple(substrate.layer) == (95, 0)
    assert substrate.background
    assert substrate.info == {"opacity": 0.3}

    top_substrate = LAYER_STACK_3D.layers["Substrate_top"]
    assert isinstance(top_substrate.layer, LogicalLayer)
    assert _layer_tuple(top_substrate.layer) == (96, 0)
    assert not top_substrate.background
    assert top_substrate.info == {"opacity": 0.3}

    m2_ground = LAYER_STACK_3D.layers["M2_ground"]
    assert isinstance(m2_ground.layer, DerivedLayer)
    assert m2_ground.layer.operation == "not"
    assert isinstance(m2_ground.layer.layer1, LogicalLayer)
    assert _layer_tuple(m2_ground.layer.layer1) == (96, 0)
    assert isinstance(m2_ground.layer.layer2, DerivedLayer)
    assert m2_ground.layer.layer2.operation == "or"
    assert _layer_tuple(m2_ground.layer.layer2.layer1) == (2, 1)
    assert _layer_tuple(m2_ground.layer.layer2.layer2) == (2, 0)
    assert _layer_tuple(m2_ground.derived_layer) == (2, 1)

    for name, footprint, draw, etch in (
        ("MB", (95, 0), (3, 0), (3, 1)),
        ("MB2", (96, 0), (4, 0), (4, 1)),
    ):
        level = LAYER_STACK_3D.layers[name]
        assert isinstance(level.layer, DerivedLayer), name
        assert level.layer.operation == "or", name
        assert isinstance(level.layer.layer1, DerivedLayer), name
        assert level.layer.layer1.operation == "not", name
        assert _layer_tuple(level.layer.layer1.layer1) == footprint, name
        assert isinstance(level.layer.layer1.layer2, DerivedLayer), name
        assert level.layer.layer1.layer2.operation == "not", name
        assert _layer_tuple(level.layer.layer1.layer2.layer1) == etch, name
        assert _layer_tuple(level.layer.layer1.layer2.layer2) == draw, name
        assert isinstance(level.layer.layer2, LogicalLayer), name
        assert _layer_tuple(level.layer.layer2) == draw, name
        assert _layer_tuple(level.derived_layer) == draw, name


@pytest.mark.parametrize(
    ("layer_stack", "name", "draw", "etch", "output"),
    [
        (LAYER_STACK, "M1_ground", (1, 0), (1, 1), (1, 1)),
        (LAYER_STACK_FLIP_CHIP, "M2_ground", (2, 0), (2, 1), (2, 1)),
    ],
    ids=["M1_ground", "M2_ground"],
)
def test_ground_layer_geometry(
    layer_stack: LayerStack,
    name: str,
    draw: tuple[int, int],
    etch: tuple[int, int],
    output: tuple[int, int],
) -> None:
    """Ground is SIM_AREA minus the union of the etch and draw masks."""
    c = gf.Component()
    _add_rect(c, 0, 0, 10, 10, (98, 0))
    _add_rect(c, 0, 0, 4, 10, etch)
    _add_rect(c, 2, 0, 6, 10, draw)
    derived = _derived_geometry(c, layer_stack.layers[name])
    assert derived.area(output) == pytest.approx(40.0)
    (xmin, ymin), (xmax, ymax) = derived.dbbox_bounds(output)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((6.0, 0.0, 10.0, 10.0))


def test_vacuum_gap_post_geometry() -> None:
    """Membrane posts are VG_TOP outside the VG_SAC release region."""
    c = gf.Component()
    _add_rect(c, 0, 0, 10, 4, (40, 0))
    _add_rect(c, 2, 0, 8, 4, (40, 1))
    derived = _derived_geometry(c, LAYER_STACK.layers["VacuumGap_Post"])
    assert derived.area((40, 0)) == pytest.approx(16.0)
    (xmin, ymin), (xmax, ymax) = derived.dbbox_bounds((40, 0))
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, 0.0, 10.0, 4.0))


@pytest.mark.parametrize(
    ("layer_stack", "name", "draw", "etch", "output"),
    [
        (LAYER_STACK_BACKSIDE, "MB", (3, 0), (3, 1), (3, 0)),
        (
            LAYER_STACK_FLIP_CHIP_BACKSIDE,
            "MB2",
            (4, 0),
            (4, 1),
            (4, 0),
        ),
    ],
    ids=["MB", "MB2"],
)
def test_backside_metal_geometry(
    layer_stack: LayerStack,
    name: str,
    draw: tuple[int, int],
    etch: tuple[int, int],
    output: tuple[int, int],
) -> None:
    """Backside metal is SIM_AREA minus the etched region left by draw."""
    c = gf.Component()
    _add_rect(c, 0, 0, 10, 5, (98, 0))
    _add_rect(c, 0, 0, 4, 5, etch)
    _add_rect(c, 0, 0, 1, 5, draw)
    derived = _derived_geometry(c, layer_stack.layers[name])
    assert derived.area(output) == pytest.approx(35.0)
    (xmin, ymin), (xmax, ymax) = derived.dbbox_bounds(output)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, 0.0, 10.0, 5.0))


def test_preview_ground_geometries() -> None:
    """Preview ground planes combine the die footprint with drawn metal."""
    m2 = gf.Component()
    _add_rect(m2, 0, 0, 10, 10, (96, 0))
    _add_rect(m2, 0, 0, 4, 10, (2, 1))
    _add_rect(m2, 2, 0, 6, 10, (2, 0))
    derived_m2 = _derived_geometry(m2, LAYER_STACK_3D.layers["M2_ground"])
    assert derived_m2.area((2, 1)) == pytest.approx(40.0)
    (xmin, ymin), (xmax, ymax) = derived_m2.dbbox_bounds((2, 1))
    assert (xmin, ymin, xmax, ymax) == pytest.approx((6.0, 0.0, 10.0, 10.0))

    for name, footprint, draw, etch, output in (
        ("MB", (95, 0), (3, 0), (3, 1), (3, 0)),
        ("MB2", (96, 0), (4, 0), (4, 1), (4, 0)),
    ):
        c = gf.Component()
        _add_rect(c, 0, 0, 10, 5, footprint)
        _add_rect(c, 0, 0, 4, 5, etch)
        _add_rect(c, 0, 0, 1, 5, draw)
        derived = _derived_geometry(c, LAYER_STACK_3D.layers[name])
        assert derived.area(output) == pytest.approx(35.0)
        (xmin, ymin), (xmax, ymax) = derived.dbbox_bounds(output)
        assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, 0.0, 10.0, 5.0))


def test_hierarchical_cpw_straight_geometry() -> None:
    """Evaluate stack geometry for a referenced CPW straight in a simulation box."""
    gf.open_store(gf.store_path())
    c = gf.Component()
    _add_rect(c, 0, -20, 100, 20, (98, 0))
    c << qpdk.cells.straight(length=100)
    m1 = qpdk.tech.get_level_geometry(c, LAYER_STACK.layers["M1"])
    ground = qpdk.tech.get_level_geometry(c, LAYER_STACK.layers["M1_ground"])
    assert m1.area((1, 0)) == pytest.approx(1000.0)
    assert ground.area((1, 1)) == pytest.approx(1800.0)


def test_top_gate_channel_geometry() -> None:
    """TopGateChannel removes graphene contacts from TOP_GATE."""
    c = gf.Component()
    _add_rect(c, 0, 0, 1, 1, (22, 0))
    _add_rect(c, 2, 0, 3, 1, (27, 0))
    derived = _derived_geometry(c, LAYER_STACK_JOFET.layers["TopGateChannel"])
    assert derived.area((22, 0)) == pytest.approx(1.0)
    (xmin, ymin), (xmax, ymax) = derived.dbbox_bounds((22, 0))
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, 0.0, 1.0, 1.0))


def test_top_gate_channel_overlapping_contact_geometry() -> None:
    """A contact overlapping the gate is grown by 30 nm before subtraction."""
    c = gf.Component()
    _add_rect(c, 0, 0, 1, 1, (22, 0))
    _add_rect(c, 0.5, -1, 2, 2, (27, 0))
    derived = _derived_geometry(c, LAYER_STACK_JOFET.layers["TopGateChannel"])
    assert derived.area((22, 0)) == pytest.approx(0.47)
    (xmin, ymin), (xmax, ymax) = derived.dbbox_bounds((22, 0))
    assert xmin == pytest.approx(0.0)
    assert ymin == pytest.approx(0.0)
    assert xmax == pytest.approx(0.47)
    assert ymax == pytest.approx(1.0)


def test_vacuum_gap_default_and_rejections() -> None:
    """The vacuum gap comes from M1 and the membrane; bad stacks raise."""
    assert get_vacuum_gap() == pytest.approx(0.07)
    assert get_vacuum_gap(LAYER_STACK) == pytest.approx(0.07)
    stack = LAYER_STACK.model_copy()
    membrane = stack.layers["VacuumGap_Top"]
    stack.layers["VacuumGap_Top"] = LayerLevel(
        name=membrane.name,
        layer=membrane.layer,
        thickness=membrane.thickness,
        zmin=0.2,
        material=membrane.material,
        mesh_order=membrane.mesh_order,
    )
    with pytest.raises(ValueError, match="above the top of M1"):
        get_vacuum_gap(stack)
    del stack.layers["VacuumGap_Top"]
    with pytest.raises(ValueError, match="VacuumGap_Top"):
        get_vacuum_gap(stack)
