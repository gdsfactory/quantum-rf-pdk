"""Geometry, port, and hierarchy tests for the QPDK v10 shape helpers."""

import math
from pathlib import Path

import gdsfactory as gf
import pytest

import qpdk
from qpdk import LAYER, PDK, cells

chip_edge = cells.chip_edge
circle = cells.circle
ring = cells.ring
transform_component = cells.transform_component


@pytest.fixture
def _gds_store(temporary_store: Path) -> Path:
    """Open a temporary v10 store and restore the previous store."""
    return temporary_store


def _flattened(component: gf.Component) -> gf.Component:
    """Return a flattened copy of a component for geometry checks."""
    geometry = component.copy()
    geometry.flatten()
    return geometry


def _bounds(
    geometry: gf.Component, layer: tuple[int, int]
) -> tuple[float, float, float, float]:
    """Return xmin, ymin, xmax, and ymax of geometry on a layer."""
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(layer)
    return xmin, ymin, xmax, ymax


def test_public_names() -> None:
    """Check the shape factory exports and PDK registration."""
    assert qpdk.cells is cells
    for name, factory in (
        ("chip_edge", chip_edge),
        ("circle", circle),
        ("ring", ring),
    ):
        assert getattr(cells, name) is factory
        assert PDK.cells[name] is factory
    assert cells.transform_component is transform_component
    assert callable(transform_component)


def test_chip_edge_defaults() -> None:
    """Check the default chip edge frame geometry and hierarchy."""
    component = chip_edge()
    size = 10000.0
    width = 200.0
    frame_area = size**2 - (size - 2 * width) ** 2
    geometry = _flattened(component)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(frame_area)
    assert _bounds(geometry, (1, 1)) == pytest.approx((0.0, 0.0, size, size))
    assert len(component.ports) == 0
    assert len(list(component.insts)) == 4
    assert set(component.settings) == {"size", "width", "layer", "footprint_layer"}
    assert component.settings["width"] == pytest.approx(width)
    assert component.settings["layer"] == "M1_ETCH"
    assert component.settings["footprint_layer"] is None


def test_chip_edge_custom_footprint() -> None:
    """Check a custom chip edge with a substrate footprint."""
    size = (100.0, 80.0)
    width = 10.0
    component = chip_edge(
        size=size,
        width=width,
        layer="M1_ETCH",
        footprint_layer="SUBSTRATE",
    )
    geometry = _flattened(component)
    frame_area = size[0] * size[1] - (size[0] - 2 * width) * (size[1] - 2 * width)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(frame_area)
    assert geometry.area(LAYER.SUBSTRATE) == pytest.approx(size[0] * size[1])
    assert _bounds(geometry, (1, 1)) == pytest.approx((0.0, 0.0, 100.0, 80.0))
    assert _bounds(geometry, (95, 0)) == pytest.approx((0.0, 0.0, 100.0, 80.0))
    assert len(list(component.insts)) == 5
    assert component.settings["footprint_layer"] == "SUBSTRATE"


def test_circle_defaults_and_custom() -> None:
    """Check circle layer resolution, geometry, and parameters."""
    component = circle()
    geometry = _flattened(component)
    radius = 10.0
    n_sides = 144
    expected_area = 0.5 * n_sides * radius**2 * math.sin(2 * math.pi / n_sides)
    assert geometry.area(LAYER.WG) == pytest.approx(expected_area, rel=1e-3)
    assert _bounds(geometry, (102, 0)) == pytest.approx((-10.0, -10.0, 10.0, 10.0))
    assert len(component.ports) == 0
    assert set(component.settings) == {"radius", "angle_resolution", "layer"}

    custom = circle(radius=3.0, angle_resolution=10.0, layer=(2, 0))
    custom_geometry = _flattened(custom)
    assert custom_geometry.area((2, 0)) > 0.0
    assert custom_geometry.area(LAYER.WG) == pytest.approx(0.0)
    assert _bounds(custom_geometry, (2, 0)) == pytest.approx((-3.0, -3.0, 3.0, 3.0))
    assert custom.settings["angle_resolution"] == pytest.approx(10.0)
    assert tuple(custom.settings["layer"]) == (2, 0)


def test_ring_defaults_and_custom() -> None:
    """Check ring layer resolution, geometry, and parameters."""
    component = ring()
    geometry = _flattened(component)
    radius = 10.0
    width = 0.5
    outer = radius + width / 2
    inner = radius - width / 2
    expected_area = math.pi * (outer**2 - inner**2)
    assert geometry.area(LAYER.WG) == pytest.approx(expected_area, rel=1e-3)
    assert _bounds(geometry, (102, 0)) == pytest.approx((-outer, -outer, outer, outer))
    assert len(component.ports) == 0
    assert set(component.settings) == {
        "radius",
        "width",
        "angle_resolution",
        "layer",
        "angle",
        "distance_resolution",
    }

    custom = ring(
        radius=4.0,
        width=1.0,
        angle=180.0,
        layer=(2, 0),
    )
    custom_geometry = _flattened(custom)
    half_area = 0.5 * math.pi * (4.5**2 - 3.5**2)
    assert custom_geometry.area((2, 0)) == pytest.approx(half_area, rel=1e-3)
    assert custom_geometry.area(LAYER.WG) == pytest.approx(0.0)
    assert _bounds(custom_geometry, (2, 0)) == pytest.approx((-4.5, 0.0, 4.5, 4.5))
    assert custom.settings["angle"] == pytest.approx(180.0)


@pytest.mark.usefixtures("_gds_store")
def test_transform_component_translation_preserves_hierarchy() -> None:
    """Check a translation moves geometry and ports without flattening."""
    component = gf.Component()
    component.add_polygon([(0, 0), (4, 0), (4, 2), (0, 2)], layer=(1, 0))
    child = component << cells.rectangle(
        size=(1.0, 1.0), layer=(2, 0), centered=True, port_type=None
    )
    child.move((1.0, 1.0))
    component.add_port(
        "o1",
        center=(0.0, 0.0),
        orientation=180.0,
        width=2.0,
        layer=(1, 0),
        port_type="electrical",
    )
    component.info["tag"] = "keep"
    baseline = _flattened(component)
    base_child = _bounds(baseline, (2, 0))

    result = transform_component(component, gf.kdb.DTrans(3.0, -1.0))

    assert result is not component
    assert result.info["tag"] == "keep"
    assert len(list(result.insts)) == 1
    source_geometry = _flattened(component)
    assert source_geometry.area((1, 0)) == pytest.approx(baseline.area((1, 0)))
    assert _bounds(source_geometry, (1, 0)) == pytest.approx((0.0, 0.0, 4.0, 2.0))
    assert _bounds(source_geometry, (2, 0)) == pytest.approx(base_child)
    geometry = _flattened(result)
    assert geometry.area((1, 0)) == pytest.approx(baseline.area((1, 0)))
    assert _bounds(geometry, (1, 0)) == pytest.approx((3.0, -1.0, 7.0, 1.0))
    assert _bounds(geometry, (2, 0)) == pytest.approx((
        base_child[0] + 3.0,
        base_child[1] - 1.0,
        base_child[2] + 3.0,
        base_child[3] - 1.0,
    ))
    port = result.ports["o1"]
    assert port.center == pytest.approx((3.0, -1.0))
    assert port.orientation % 360 == pytest.approx(180.0)
    assert port.width == pytest.approx(2.0)
    assert tuple(port.layer) == (1, 0)
    assert port.port_type == "electrical"


@pytest.mark.usefixtures("_gds_store")
def test_transform_component_child_hierarchy() -> None:
    """Check a translated child reference preserves its hierarchy."""
    component = gf.Component()
    component << cells.rectangle(
        size=(4.0, 2.0),
        layer=(1, 1),
        port_type=None,
    )
    result = transform_component(component, gf.kdb.DTrans(-2.0, -1.0))
    assert result is not component
    assert len(list(result.insts)) == 1
    source_geometry = _flattened(component)
    assert _bounds(source_geometry, (1, 1)) == pytest.approx((0.0, 0.0, 4.0, 2.0))
    geometry = _flattened(result)
    assert geometry.area((1, 1)) == pytest.approx(8.0)
    assert _bounds(geometry, (1, 1)) == pytest.approx((-2.0, -1.0, 2.0, 1.0))


@pytest.mark.usefixtures("_gds_store")
def test_transform_component_preserves_child_magnification() -> None:
    """Check translating a magnified child preserves composed magnification."""
    component = gf.Component()
    component.add_ref(cells.straight(length=10.0), mag=2.0)
    result = transform_component(component, gf.kdb.DTrans(1.0, 2.0))
    assert len(list(result.insts)) == 1
    geometry = _flattened(result)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(400.0)
    assert _bounds(geometry, LAYER.M1_DRAW) == pytest.approx((1.0, -8.0, 21.0, 12.0))


@pytest.mark.usefixtures("_gds_store")
def test_transform_component_affine_with_scale() -> None:
    """Check mirroring, rotation, magnification, and port transformation."""
    component = gf.Component()
    component.add_polygon([(0, 0), (2, 0), (2, 1), (0, 1)], layer=(1, 0))
    child = component << cells.rectangle(
        size=(1.0, 1.0), layer=(2, 0), centered=True, port_type=None
    )
    child.move((10.0, 0.0))
    component.add_port(
        "o1",
        center=(0.0, 0.0),
        orientation=0.0,
        width=2.0,
        layer=(1, 0),
        port_type="electrical",
    )

    result = transform_component(component, (2.0, 90.0, True, 1.0, -2.0))

    assert result is not component
    geometry = _flattened(result)
    assert geometry.area((1, 0)) == pytest.approx(8.0)
    assert _bounds(geometry, (1, 0)) == pytest.approx((1.0, -2.0, 3.0, 2.0))
    assert geometry.area((2, 0)) == pytest.approx(4.0)
    assert _bounds(geometry, (2, 0)) == pytest.approx((0.0, 17.0, 2.0, 19.0))
    assert len(list(result.insts)) == 1
    port = result.ports["o1"]
    assert port.center == pytest.approx((1.0, -2.0))
    assert port.orientation % 360 == pytest.approx(90.0)
    assert port.width == pytest.approx(4.0)
    assert port.mirror is True


def test_transform_component_realized_cell_copy() -> None:
    """Check a realized cell returns a transformed copy and leaves the source."""
    source = circle(radius=2.0, layer="M1_DRAW")
    result = transform_component(source, gf.kdb.DTrans(3.0, -1.0))
    assert result is not source
    assert _bounds(_flattened(source), (1, 0)) == pytest.approx((-2.0, -2.0, 2.0, 2.0))
    assert _bounds(_flattened(result), (1, 0)) == pytest.approx((1.0, -3.0, 5.0, 1.0))
