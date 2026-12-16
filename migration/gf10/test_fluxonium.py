"""Geometry, port, info, and validation tests for the v10 fluxonium cells."""

import math
from functools import partial
from typing import Any, Literal

import gdsfactory as gf
import klayout.db as kdb
import pytest

from qpdk import LAYER, PDK, cells

fluxonium = cells.fluxonium
fluxonium_with_bbox = cells.fluxonium_with_bbox
josephson_junction_array = cells.josephson_junction_array

JUNCTION_WIDTH = 20.684


def _flattened(component: gf.Component) -> gf.Component:
    """Return a flattened copy of a component for geometry checks."""
    geometry = component.copy()
    geometry.flatten()
    return geometry


def _bounds(
    geometry: gf.Component,
    layer: gf.typings.LayerSpec,
) -> tuple[float, float, float, float]:
    """Return xmin, ymin, xmax and ymax of geometry on a layer."""
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(layer)
    return xmin, ymin, xmax, ymax


def _check_port(
    port: gf.Port,
    *,
    center: tuple[float, float],
    orientation: float,
    width: float,
    layer: tuple[int, int],
    port_type: str,
    abs_tol: float = 1e-6,
) -> None:
    """Check a port's placement, size, layer, and type."""
    assert port.center == pytest.approx(center, abs=abs_tol)
    assert port.orientation % 360 == pytest.approx(orientation % 360)
    assert port.width == pytest.approx(width)
    assert tuple(port.layer) == layer
    assert port.port_type == port_type


def _layer_region(component: gf.Component, layer: gf.typings.LayerSpec) -> kdb.Region:
    """Return a flattened layer's geometry as a KLayout region in dbu."""
    region = kdb.Region()
    for polygon in _flattened(component).polygons(tuple(layer)):
        points = [kdb.Point(round(x * 1000), round(y * 1000)) for x, y in polygon]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        region.insert(kdb.Polygon(points))
    return region


def _box_region(x0: float, y0: float, x1: float, y1: float) -> kdb.Region:
    """Return a KLayout region in dbu for a box given in µm."""
    return kdb.Region(kdb.DBox(x0, y0, x1, y1).to_itype(0.001))


def _assert_physical_connectivity(
    component: gf.Component, contacts_per_network: int
) -> None:
    """Assert isolated M1 pad networks with positive-area junction contacts."""
    metal = _layer_region(component, LAYER.M1_DRAW).merged()
    assert metal.count() == 2
    left_network = metal.interacting(_box_region(-138.0, -1.0, -137.0, 1.0))
    right_network = metal.interacting(_box_region(137.0, -1.0, 138.0, 1.0))
    assert left_network.count() == 1
    assert right_network.count() == 1
    assert (left_network & right_network).is_empty()

    junction = _layer_region(component, LAYER.JJ_AREA).merged()
    for network in (left_network, right_network):
        contact = (network & junction).merged()
        assert contact.count() == contacts_per_network
        assert contact.area() > 0


def test_public_names() -> None:
    """Check the fluxonium factories are exposed through qpdk.cells and PDK.cells."""
    for name, factory in (
        ("fluxonium", fluxonium),
        ("fluxonium_with_bbox", fluxonium_with_bbox),
    ):
        assert getattr(cells, name) is factory
        assert PDK.cells[name] is factory
    assert callable(cells.superinductor_cross_section)


def test_factory_tags() -> None:
    """Check the qubit and inductor tags are preserved on the factories."""
    assert set(fluxonium.tags) == {"qubits", "inductors"}
    assert set(fluxonium_with_bbox.tags) == {"qubits", "inductors"}


def test_fluxonium_defaults() -> None:
    """Check default fluxonium geometry, ports, info, and settings."""
    component = fluxonium()
    geometry = _flattened(component)

    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(0.0)
    assert geometry.area(LAYER.JJ_PATCH) == pytest.approx(3.001038, abs=1e-6)
    assert _bounds(geometry, LAYER.M1_DRAW) == pytest.approx(
        (-262.5, -209.790, 262.5, 200.0), abs=1e-3
    )
    assert _bounds(geometry, LAYER.NbTiN) == pytest.approx(
        (-14.5, -250.545, 14.5, -209.313), abs=1e-3
    )

    ports = component.ports
    assert set(ports.names()) == {
        "left_pad",
        "left_pad_inner",
        "right_pad",
        "right_pad_inner",
        "junction",
    }
    assert len(ports) == 5
    _check_port(
        ports["left_pad"],
        center=(-262.5, 0.0),
        orientation=180.0,
        width=400.0,
        layer=(1, 0),
        port_type="electrical",
    )
    _check_port(
        ports["left_pad_inner"],
        center=(-12.5, 0.0),
        orientation=0.0,
        width=400.0,
        layer=(1, 0),
        port_type="placement",
    )
    _check_port(
        ports["right_pad"],
        center=(262.5, 0.0),
        orientation=0.0,
        width=400.0,
        layer=(1, 0),
        port_type="electrical",
    )
    _check_port(
        ports["right_pad_inner"],
        center=(12.5, 0.0),
        orientation=180.0,
        width=400.0,
        layer=(1, 0),
        port_type="placement",
    )
    _check_port(
        ports["junction"],
        center=(0.0, -208.313),
        orientation=90.0,
        width=JUNCTION_WIDTH,
        layer=(20, 0),
        port_type="placement",
        abs_tol=1e-6,
    )

    assert component.info["qubit_type"] == "fluxonium"
    assert component.info["inductor_n_turns"] == 155
    assert component.info["inductor_total_wire_length"] == pytest.approx(3592.72)
    assert set(component.settings) == {
        "pad_size",
        "pad_gap",
        "junction_spec",
        "junction_displacement",
        "junction_margin",
        "inductor_n_turns",
        "inductor_margin_x",
        "inductor_cross_section",
        "connection_wire_width",
        "layer_metal",
        "inductor",
        "inductor_array_spec",
    }
    assert tuple(component.settings["pad_size"]) == pytest.approx((250.0, 400.0))
    assert component.settings["pad_gap"] == pytest.approx(25.0)
    assert component.settings["junction_displacement"] is None
    assert component.settings["inductor"] == "meander"


def test_fluxonium_custom_geometry() -> None:
    """Check a fluxonium with custom pads, layers, and meander settings."""
    component = fluxonium(
        pad_size=(100.0, 80.0),
        pad_gap=10.0,
        inductor_n_turns=3,
        inductor_margin_x=1.0,
        layer_metal=LAYER.M2_DRAW,
    )
    geometry = _flattened(component)

    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(0.0)
    assert geometry.area(LAYER.M2_DRAW) > 0
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(0.0)
    assert geometry.area(LAYER.NbTiN) > 0
    assert _bounds(geometry, LAYER.M2_DRAW) == pytest.approx(
        (-105.0, -49.790, 105.0, 40.0), abs=1e-3
    )
    _check_port(
        component.ports["left_pad"],
        center=(-105.0, 0.0),
        orientation=180.0,
        width=80.0,
        layer=(2, 0),
        port_type="electrical",
    )
    _check_port(
        component.ports["right_pad_inner"],
        center=(5.0, 0.0),
        orientation=180.0,
        width=80.0,
        layer=(2, 0),
        port_type="placement",
    )
    _check_port(
        component.ports["junction"],
        center=(0.0, -48.313),
        orientation=90.0,
        width=JUNCTION_WIDTH,
        layer=(20, 0),
        port_type="placement",
        abs_tol=1e-6,
    )
    assert component.info["inductor_n_turns"] == 3
    assert component.info["inductor_total_wire_length"] == pytest.approx(24.36)


def test_fluxonium_junction_translation() -> None:
    """Check tuple translation moves the junction and stays physically connected.

    The right terminal lies outside the pad gap but overlaps the bus bar, so
    both terminals remain contacted without an extra outward lead.
    """
    dx, dy = 5.0, -7.0
    baseline = fluxonium(inductor_n_turns=3)
    translated = fluxonium(inductor_n_turns=3, junction_displacement=(dx, dy))
    base_port = baseline.ports["junction"]
    port = translated.ports["junction"]
    assert port.center == pytest.approx(
        (base_port.center[0] + dx, base_port.center[1] + dy), abs=1e-3
    )
    assert port.orientation % 360 == pytest.approx(base_port.orientation % 360)
    assert port.width == pytest.approx(base_port.width)

    baseline_geometry = _flattened(baseline)
    translated_geometry = _flattened(translated)
    for layer in (LAYER.JJ_AREA, LAYER.JJ_PATCH):
        bounds = _bounds(baseline_geometry, layer)
        assert _bounds(translated_geometry, layer) == pytest.approx(
            (bounds[0] + dx, bounds[1] + dy, bounds[2] + dx, bounds[3] + dy),
            abs=2e-3,
        )
    _assert_physical_connectivity(translated, contacts_per_network=1)


def test_fluxonium_junction_affine_transform() -> None:
    """Check a mirrored affine transform places the junction in place."""
    magnification, angle, mirror_x, dx, dy = 1.0, 180.0, True, 0.0, 0.0
    baseline = fluxonium(inductor_n_turns=3)
    transformed = fluxonium(
        inductor_n_turns=3,
        junction_displacement=(magnification, angle, mirror_x, dx, dy),
    )
    base_port = baseline.ports["junction"]
    port = transformed.ports["junction"]
    bx, by = base_port.center
    mirrored_y = -by if mirror_x else by
    radians = math.radians(angle)
    expected_center = (
        magnification * (bx * math.cos(radians) - mirrored_y * math.sin(radians)) + dx,
        magnification * (bx * math.sin(radians) + mirrored_y * math.cos(radians)) + dy,
    )
    assert port.center == pytest.approx(expected_center, abs=2e-3)
    assert port.orientation % 360 == pytest.approx(90.0)
    assert port.width > 0
    geometry = _flattened(transformed)
    assert geometry.area(LAYER.JJ_PATCH) == pytest.approx(
        3.0 * magnification**2, abs=0.01
    )


def test_fluxonium_junction_rotation() -> None:
    """Check numeric junction displacement rotates in place."""
    baseline = fluxonium(inductor_n_turns=3)
    rotated = fluxonium(inductor_n_turns=3, junction_displacement=90.0)
    base_port = baseline.ports["junction"]
    port = rotated.ports["junction"]
    assert port.center == pytest.approx(base_port.center, abs=1e-3)
    assert port.orientation % 360 == pytest.approx(90.0)
    assert port.width > 0


def test_fluxonium_array_inductor() -> None:
    """Check the array option replaces the meander and records array info."""
    meander = fluxonium(inductor_n_turns=3)
    array = fluxonium(inductor="array")
    assert "inductor_n_turns" in meander.info
    assert array.info["inductor"] == "array"
    assert array.info["n_junctions"] == 43
    assert array.info["array_inductance_nH"] == pytest.approx(
        josephson_junction_array().info["array_inductance_nH"]
    )
    assert set(array.ports.names()) == set(meander.ports.names())
    array_geometry = _flattened(array)
    assert array_geometry.area(LAYER.JJ_AREA) > _flattened(meander).area(LAYER.JJ_AREA)
    assert _bounds(array_geometry, LAYER.M1_DRAW) == pytest.approx(
        (-262.5, -221.904, 262.5, 200.0), abs=1e-3
    )
    assert _bounds(array_geometry, LAYER.JJ_AREA) == pytest.approx(
        (-11.148, -221.904, 11.147, -199.212), abs=1e-3
    )
    assert _bounds(array_geometry, LAYER.JJ_PATCH) == pytest.approx(
        (-11.398, -222.154, 11.397, -208.171), abs=1e-3
    )


@pytest.mark.parametrize("inductor", ["meander", "array"])
@pytest.mark.parametrize(
    "displacement",
    [
        30.0,
        45.0,
        90.0,
        (5.0, -7.0),
        (1.0, 0.0, True, 0.0, -416.625),
        (1.0, 180.0, True, 0.0, 0.0),
    ],
)
def test_fluxonium_physical_connectivity(
    inductor: Literal["meander", "array"], displacement: Any
) -> None:
    """Check pad isolation, terminal contacts, and connectivity with KLayout."""
    component = fluxonium(inductor=inductor, junction_displacement=displacement)
    contacts_per_network = 1 if inductor == "meander" else 2
    _assert_physical_connectivity(component, contacts_per_network)


def test_fluxonium_grid_equality_bus_extension() -> None:
    """Check rounded-equal lead and bus edges still extend the bus for contact."""
    component = fluxonium(
        inductor_n_turns=3,
        connection_wire_width=0.4774,
        junction_displacement=0.0,
    )
    _assert_physical_connectivity(component, contacts_per_network=1)
    metal = _layer_region(component, LAYER.M1_DRAW).merged()
    assert not (metal & _box_region(-12.9, -209.0, -12.6, -208.65)).is_empty()


@pytest.mark.parametrize("inductor", ["meander", "array"])
@pytest.mark.parametrize(
    "displacement",
    [
        (1.5, 30.0, True, 10.0, -4.0),
        (20.0, 0.0),
        (1.0, 0.0, True, 0.0, 0.0),
    ],
)
def test_fluxonium_rejects_unsupported_displacements(
    inductor: Literal["meander", "array"], displacement: Any
) -> None:
    """Check transforms that short or disconnect the pads are rejected."""
    with pytest.raises(ValueError, match="Unsupported junction_displacement"):
        fluxonium(inductor=inductor, junction_displacement=displacement)


def test_fluxonium_validation() -> None:
    """Check invalid fluxonium settings raise the v9 errors."""
    with pytest.raises(ValueError, match="Unknown inductor"):
        fluxonium(inductor="coil")
    with pytest.raises(ValueError, match="must be odd"):
        fluxonium(inductor_n_turns=2)
    with pytest.raises(ValueError, match="too small"):
        fluxonium(pad_gap=2.0)
    with pytest.raises(ValueError, match="at least 1 turn"):
        fluxonium(inductor_n_turns=-1)
    with pytest.raises(ValueError, match="o1 facing west"):
        fluxonium(
            inductor="array",
            inductor_array_spec=partial(josephson_junction_array, n_folds=1),
        )
    with pytest.raises(ValueError, match="does not fit"):
        fluxonium(
            inductor="array",
            inductor_array_spec=partial(josephson_junction_array, n_junctions=100),
        )


def test_fluxonium_with_bbox_defaults() -> None:
    """Check the default fluxonium bounding box, ports, and settings."""
    component = fluxonium_with_bbox()
    reference = fluxonium()
    geometry = _flattened(component)
    reference_geometry = _flattened(reference)

    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(
        reference_geometry.area(LAYER.M1_DRAW)
    )
    assert _bounds(geometry, LAYER.M1_DRAW) == pytest.approx(
        _bounds(reference_geometry, LAYER.M1_DRAW)
    )
    assert _bounds(geometry, LAYER.M1_ETCH) == pytest.approx(
        (-462.5, -425.273, 462.5, 425.273), abs=1e-3
    )
    assert geometry.area(LAYER.M1_ETCH) > 0

    for name in reference.ports.names():
        reference_port = reference.ports[name]
        port = component.ports[name]
        assert port.center == pytest.approx(reference_port.center)
        assert port.orientation % 360 == pytest.approx(reference_port.orientation % 360)
        assert port.width == pytest.approx(reference_port.width)
        assert tuple(port.layer) == tuple(reference_port.layer)
        assert port.port_type == reference_port.port_type

    assert "qubit_type" not in component.info
    assert set(component.settings) == {
        "bbox_extension",
        "pad_size",
        "pad_gap",
        "junction_spec",
        "junction_displacement",
        "junction_margin",
        "inductor_n_turns",
        "inductor_margin_x",
        "inductor_cross_section",
        "connection_wire_width",
        "layer_metal",
        "inductor",
        "inductor_array_spec",
    }
    assert component.settings["bbox_extension"] == pytest.approx(200.0)


def test_fluxonium_with_bbox_custom() -> None:
    """Check a 75-turn fluxonium bounding box with a 160 um extension."""
    component = fluxonium_with_bbox(bbox_extension=160.0, inductor_n_turns=75)
    geometry = _flattened(component)
    assert _bounds(geometry, LAYER.M1_ETCH) == pytest.approx(
        (-422.5, -376.472, 422.5, 376.472), abs=1e-6
    )
    assert _bounds(geometry, LAYER.NbTiN) == pytest.approx(
        (-14.5, -232.945, 14.5, -209.313), abs=1e-3
    )


def test_fluxonium_with_bbox_array_inductor() -> None:
    """Check the bounding-box variant passes the array option through."""
    meander = fluxonium_with_bbox()
    array = fluxonium_with_bbox(inductor="array")
    assert _flattened(array).area(LAYER.JJ_AREA) > _flattened(meander).area(
        LAYER.JJ_AREA
    )


def test_fluxonium_child_placements() -> None:
    """Check pads, junction, and superinductor are live child references."""
    meander_factories = sorted(
        inst.cell.factory_name for inst in fluxonium(inductor_n_turns=3).insts
    )
    assert meander_factories == sorted([
        gf.components.rectangle.cell_name,
        gf.components.rectangle.cell_name,
        cells.meander_inductor.cell_name,
        cells.josephson_junction.cell_name,
    ])
    assert cells.josephson_junction_array.cell_name not in meander_factories

    array_factories = sorted(
        inst.cell.factory_name for inst in fluxonium(inductor="array").insts
    )
    assert array_factories == sorted([
        gf.components.rectangle.cell_name,
        gf.components.rectangle.cell_name,
        cells.josephson_junction_array.cell_name,
        cells.josephson_junction.cell_name,
    ])
    assert cells.meander_inductor.cell_name not in array_factories

    bbox_factories = [
        inst.cell.factory_name for inst in fluxonium_with_bbox(inductor_n_turns=3).insts
    ]
    assert bbox_factories == [cells.fluxonium.cell_name]
