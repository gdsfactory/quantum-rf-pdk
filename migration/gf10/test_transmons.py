"""Geometry, port, connectivity, and metadata tests for the v10 transmon cells."""

import math
from collections.abc import Callable

import gdsfactory as gf
import pytest

import qpdk
from qpdk import LAYER, PDK, cells
from qpdk.helper import get_circuit_netlist

double_pad_transmon = cells.double_pad_transmon
double_pad_transmon_with_bbox = cells.double_pad_transmon_with_bbox
flipmon = cells.flipmon
flipmon_with_bbox = cells.flipmon_with_bbox
squid_junction_long = cells.squid_junction_long
xmon_transmon = cells.xmon_transmon

SQUID_HEIGHT = 23.65
SQUID_LONG_HEIGHT = 31.05


def _flattened(component: gf.Component) -> gf.Component:
    """Return a flattened copy of a component for geometry checks."""
    geometry = component.copy()
    geometry.flatten()
    return geometry


def _bounds(
    geometry: gf.Component, layer: tuple[int, int]
) -> tuple[float, float, float, float]:
    """Return the xmin, ymin, xmax, and ymax bounds of a layer."""
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(layer)
    return xmin, ymin, xmax, ymax


def _regular_polygon_area(radius: float, sides: int = 144) -> float:
    """Return the area of an inscribed regular polygon."""
    return 0.5 * sides * radius**2 * math.sin(2 * math.pi / sides)


def _junction_width(bbox_height: float) -> float:
    """Return the snapped placement port width of a rotated square junction."""
    return gf.snap.snap_to_grid(bbox_height * math.sqrt(2), grid_factor=2)


def _junction_instances(component: gf.Component) -> list[gf.Instance]:
    """Return junction references found in a component hierarchy."""
    found = []
    for instance in component.insts:
        if instance.cell.name.startswith(("squid_junction", "josephson_junction")):
            found.append(instance)
        else:
            found.extend(_junction_instances(instance.cell))
    return found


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
    """Check a port's placement, size, layer, type, and domain."""
    assert port.center == pytest.approx(center, abs=abs_tol)
    assert port.orientation % 360 == pytest.approx(orientation % 360)
    assert port.width == pytest.approx(width)
    assert tuple(port.layer) == layer
    assert port.port_type == port_type
    assert port.domain == ("electrical" if port_type == "electrical" else "unspecified")


def _check_same_ports(
    component: gf.Component, reference: gf.Component, *, abs_tol: float = 1e-3
) -> None:
    """Check that two components expose the same ports."""
    assert set(component.ports.names()) == set(reference.ports.names())
    assert len(component.ports) == len(reference.ports)
    for name in reference.ports.names():
        actual = component.ports[name]
        expected = reference.ports[name]
        assert actual.center == pytest.approx(expected.center, abs=abs_tol)
        assert actual.orientation % 360 == pytest.approx(expected.orientation % 360)
        assert actual.width == pytest.approx(expected.width)
        assert tuple(actual.layer) == tuple(expected.layer)
        assert actual.port_type == expected.port_type
        assert actual.domain == expected.domain


def test_public_names() -> None:
    """Check the transmon factories through qpdk.cells and PDK.cells."""
    assert qpdk.cells is cells
    for name, factory in (
        ("double_pad_transmon", double_pad_transmon),
        ("double_pad_transmon_with_bbox", double_pad_transmon_with_bbox),
        ("flipmon", flipmon),
        ("flipmon_with_bbox", flipmon_with_bbox),
        ("xmon_transmon", xmon_transmon),
    ):
        assert getattr(cells, name) is factory
        assert PDK.cells[name] is factory


def test_factory_tags() -> None:
    """Check the qubit and flip-chip tags are preserved on the factories."""
    assert set(double_pad_transmon.tags) == {"qubits", "transmons"}
    assert set(double_pad_transmon_with_bbox.tags) == {"qubits", "transmons"}
    assert set(flipmon.tags) == {"qubits", "transmons", "flip-chip"}
    assert set(flipmon_with_bbox.tags) == {"qubits", "transmons", "flip-chip"}
    assert set(xmon_transmon.tags) == {"qubits", "transmons"}


def test_double_pad_transmon_defaults() -> None:
    """Check the default double pad transmon geometry, ports, info, and settings."""
    component = double_pad_transmon()
    geometry = _flattened(component)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(200000.0)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(0.0)
    assert _bounds(geometry, LAYER.M1_DRAW) == pytest.approx((
        -257.5,
        -200.0,
        257.5,
        200.0,
    ))
    assert geometry.area(LAYER.JJ_AREA) > 0
    assert geometry.area(LAYER.JJ_PATCH) > 0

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
        center=(-257.5, 0.0),
        orientation=180.0,
        width=400.0,
        layer=(1, 0),
        port_type="electrical",
    )
    _check_port(
        ports["left_pad_inner"],
        center=(-7.5, 0.0),
        orientation=0.0,
        width=400.0,
        layer=(1, 0),
        port_type="placement",
    )
    _check_port(
        ports["right_pad"],
        center=(257.5, 0.0),
        orientation=0.0,
        width=400.0,
        layer=(1, 0),
        port_type="electrical",
    )
    _check_port(
        ports["right_pad_inner"],
        center=(7.5, 0.0),
        orientation=180.0,
        width=400.0,
        layer=(1, 0),
        port_type="placement",
    )
    _check_port(
        ports["junction"],
        center=(0.0, 0.0),
        orientation=90.0,
        width=_junction_width(SQUID_HEIGHT),
        layer=(20, 0),
        port_type="placement",
        abs_tol=1e-3,
    )

    assert component.info["qubit_type"] == "transmon"
    assert set(component.settings) == {
        "pad_size",
        "pad_gap",
        "junction_spec",
        "junction_displacement",
        "layer_metal",
    }
    assert tuple(component.settings["pad_size"]) == pytest.approx((250.0, 400.0))
    assert component.settings["pad_gap"] == pytest.approx(15.0)
    assert component.settings["junction_displacement"] is None


def test_double_pad_transmon_custom_geometry() -> None:
    """Check a custom double pad transmon on another metal layer."""
    component = double_pad_transmon(
        pad_size=(100.0, 80.0),
        pad_gap=10.0,
        layer_metal=LAYER.M2_DRAW,
    )
    geometry = _flattened(component)
    assert geometry.area(LAYER.M2_DRAW) == pytest.approx(16000.0)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(0.0)
    assert _bounds(geometry, LAYER.M2_DRAW) == pytest.approx((
        -105.0,
        -40.0,
        105.0,
        40.0,
    ))

    ports = component.ports
    _check_port(
        ports["left_pad"],
        center=(-105.0, 0.0),
        orientation=180.0,
        width=80.0,
        layer=(2, 0),
        port_type="electrical",
    )
    _check_port(
        ports["right_pad"],
        center=(105.0, 0.0),
        orientation=0.0,
        width=80.0,
        layer=(2, 0),
        port_type="electrical",
    )
    _check_port(
        ports["left_pad_inner"],
        center=(-5.0, 0.0),
        orientation=0.0,
        width=80.0,
        layer=(2, 0),
        port_type="placement",
    )
    _check_port(
        ports["right_pad_inner"],
        center=(5.0, 0.0),
        orientation=180.0,
        width=80.0,
        layer=(2, 0),
        port_type="placement",
    )
    _check_port(
        ports["junction"],
        center=(0.0, 0.0),
        orientation=90.0,
        width=_junction_width(SQUID_HEIGHT),
        layer=(20, 0),
        port_type="placement",
        abs_tol=1e-3,
    )
    assert tuple(component.settings["pad_size"]) == pytest.approx((100.0, 80.0))
    assert component.settings["pad_gap"] == pytest.approx(10.0)


def test_double_pad_transmon_custom_junction() -> None:
    """Check a double pad transmon using the long SQUID junction."""
    component = double_pad_transmon(junction_spec=squid_junction_long)
    _check_port(
        component.ports["junction"],
        center=(0.0, 0.0),
        orientation=90.0,
        width=_junction_width(SQUID_LONG_HEIGHT),
        layer=(20, 0),
        port_type="placement",
        abs_tol=1e-3,
    )
    assert component.info["qubit_type"] == "transmon"


@pytest.mark.parametrize("factory", [double_pad_transmon, flipmon, xmon_transmon])
@pytest.mark.parametrize("angle", [0.0, 90.0, 180.0, 270.0])
def test_junction_displacement_rotates_in_place(
    factory: Callable[..., gf.Component], angle: float
) -> None:
    """Check numeric junction displacement rotates about the junction center."""
    baseline = factory()
    rotated = factory(junction_displacement=angle)
    baseline_port = baseline.ports["junction"]
    rotated_port = rotated.ports["junction"]
    assert rotated_port.center == pytest.approx(baseline_port.center, abs=1e-2)
    assert rotated_port.orientation % 360 == pytest.approx(
        (baseline_port.orientation + angle) % 360
    )
    assert rotated_port.width > 0


@pytest.mark.parametrize("factory", [double_pad_transmon, flipmon, xmon_transmon])
def test_junction_translation_displacement(
    factory: Callable[..., gf.Component],
) -> None:
    """Check tuple translation moves junction geometry and placement anchor."""
    dx, dy = 5.0, -7.0
    baseline = factory()
    translated = factory(junction_displacement=(dx, dy))
    base_port = baseline.ports["junction"]
    port = translated.ports["junction"]
    assert port.center == pytest.approx(
        (base_port.center[0] + dx, base_port.center[1] + dy), abs=1e-6
    )
    assert port.orientation % 360 == pytest.approx(base_port.orientation % 360)
    assert port.width == pytest.approx(base_port.width)

    baseline_geometry = _flattened(baseline)
    translated_geometry = _flattened(translated)
    for layer in (LAYER.JJ_AREA, LAYER.JJ_PATCH):
        baseline_polygons = sorted(
            tuple((round(1000 * float(x)), round(1000 * float(y))) for x, y in polygon)
            for polygon in baseline_geometry.polygons(tuple(layer))
        )
        translated_polygons = sorted(
            tuple(
                (
                    round(1000 * (float(x) - dx)),
                    round(1000 * (float(y) - dy)),
                )
                for x, y in polygon
            )
            for polygon in translated_geometry.polygons(tuple(layer))
        )
        assert translated_polygons == baseline_polygons
        bounds = _bounds(baseline_geometry, layer)
        assert _bounds(translated_geometry, layer) == pytest.approx(
            (bounds[0] + dx, bounds[1] + dy, bounds[2] + dx, bounds[3] + dy),
            abs=1e-3,
        )


@pytest.mark.parametrize("factory", [double_pad_transmon, flipmon, xmon_transmon])
def test_junction_mirror_displacement(
    factory: Callable[..., gf.Component],
) -> None:
    """Check mirrored affine tuple transforms geometry, anchor, width, and angle."""
    magnification, angle, mirror_x, dx, dy = 1.5, 0.0, True, 10.0, -4.0
    baseline = factory()
    transformed = factory(
        junction_displacement=(magnification, angle, mirror_x, dx, dy)
    )
    base_port = baseline.ports["junction"]
    port = transformed.ports["junction"]
    bx, by = base_port.center
    assert port.center == pytest.approx(
        (magnification * bx + dx, -magnification * by + dy), abs=1e-2
    )
    radians = math.radians(base_port.orientation)
    direction_x = magnification * math.cos(radians)
    direction_y = -magnification * math.sin(radians)
    expected_orientation = math.degrees(math.atan2(direction_y, direction_x)) % 360
    assert port.orientation % 360 == pytest.approx(expected_orientation)
    assert port.width == pytest.approx(magnification * base_port.width, abs=0.003)

    baseline_geometry = _flattened(baseline)
    transformed_geometry = _flattened(transformed)
    for layer in (LAYER.JJ_AREA, LAYER.JJ_PATCH):
        xmin, ymin, xmax, ymax = _bounds(baseline_geometry, layer)
        assert _bounds(transformed_geometry, layer) == pytest.approx(
            (
                magnification * xmin + dx,
                -magnification * ymax + dy,
                magnification * xmax + dx,
                -magnification * ymin + dy,
            ),
            abs=1e-2,
        )


def test_flipmon_rotated_mirrored_junction_width() -> None:
    """Check transformed bounds round before snapping the junction port width."""
    component = flipmon(junction_displacement=(1.0, 90.0, True, 3.0, 7.0))
    assert component.ports["junction"].width == pytest.approx(43.91)


def test_double_pad_transmon_with_bbox_defaults() -> None:
    """Check the default double pad transmon with an etched bounding box."""
    component = double_pad_transmon_with_bbox()
    reference = double_pad_transmon()
    geometry = _flattened(component)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(200000.0)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(532000.0)
    assert _bounds(geometry, LAYER.M1_DRAW) == pytest.approx((
        -257.5,
        -200.0,
        257.5,
        200.0,
    ))
    assert _bounds(geometry, LAYER.M1_ETCH) == pytest.approx((
        -457.5,
        -400.0,
        457.5,
        400.0,
    ))
    _check_same_ports(component, reference)
    assert "qubit_type" not in component.info
    assert set(component.settings) == {
        "bbox_extension",
        "pad_size",
        "pad_gap",
        "junction_spec",
        "junction_displacement",
        "layer_metal",
        "layer_etch",
    }
    assert component.settings["bbox_extension"] == pytest.approx(200.0)


def test_double_pad_transmon_with_bbox_custom() -> None:
    """Check a custom double pad transmon bounding box on M2 layers."""
    component = double_pad_transmon_with_bbox(
        bbox_extension=10.0,
        pad_size=(80.0, 60.0),
        pad_gap=5.0,
        layer_metal=LAYER.M2_DRAW,
        layer_etch=LAYER.M2_ETCH,
    )
    geometry = _flattened(component)
    assert geometry.area(LAYER.M2_DRAW) == pytest.approx(9600.0)
    assert geometry.area(LAYER.M2_ETCH) == pytest.approx(5200.0)
    assert _bounds(geometry, LAYER.M2_DRAW) == pytest.approx((-82.5, -30.0, 82.5, 30.0))
    assert _bounds(geometry, LAYER.M2_ETCH) == pytest.approx((-92.5, -40.0, 92.5, 40.0))
    _check_port(
        component.ports["left_pad"],
        center=(-82.5, 0.0),
        orientation=180.0,
        width=60.0,
        layer=(2, 0),
        port_type="electrical",
    )
    _check_port(
        component.ports["right_pad_inner"],
        center=(2.5, 0.0),
        orientation=180.0,
        width=60.0,
        layer=(2, 0),
        port_type="placement",
    )
    _check_port(
        component.ports["junction"],
        center=(0.0, 0.0),
        orientation=90.0,
        width=_junction_width(SQUID_HEIGHT),
        layer=(20, 0),
        port_type="placement",
        abs_tol=1e-3,
    )
    assert "qubit_type" not in component.info


def test_flipmon_defaults() -> None:
    """Check the default flipmon geometry, ports, and settings."""
    component = flipmon()
    geometry = _flattened(component)
    m1_area = (
        _regular_polygon_area(60.0)
        + _regular_polygon_area(140.0)
        - _regular_polygon_area(80.0)
    )
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(m1_area, rel=1e-3)
    assert geometry.area(LAYER.M2_DRAW) == pytest.approx(
        _regular_polygon_area(110.0), rel=1e-3
    )
    assert geometry.area(LAYER.IND) == pytest.approx(
        _regular_polygon_area(7.5), rel=1e-3
    )
    assert _bounds(geometry, LAYER.M1_DRAW) == pytest.approx((
        -140.0,
        -140.0,
        140.0,
        140.0,
    ))
    assert _bounds(geometry, LAYER.M2_DRAW) == pytest.approx((
        -110.0,
        -110.0,
        110.0,
        110.0,
    ))
    assert _bounds(geometry, LAYER.IND) == pytest.approx((-7.5, -7.5, 7.5, 7.5))

    ports = component.ports
    assert set(ports.names()) == {
        "center",
        "inner_ring_near_junction",
        "outer_ring_near_junction",
        "outer_ring_outside",
        "junction",
    }
    assert len(ports) == 5
    _check_port(
        ports["center"],
        center=(0.0, 0.0),
        orientation=0.0,
        width=15.0,
        layer=(30, 0),
        port_type="placement",
    )
    _check_port(
        ports["inner_ring_near_junction"],
        center=(30.0, 0.0),
        orientation=0.0,
        width=60.0,
        layer=(1, 0),
        port_type="placement",
    )
    _check_port(
        ports["outer_ring_near_junction"],
        center=(80.0, 0.0),
        orientation=180.0,
        width=60.0,
        layer=(1, 0),
        port_type="placement",
    )
    _check_port(
        ports["outer_ring_outside"],
        center=(140.0, 0.0),
        orientation=0.0,
        width=60.0,
        layer=(1, 0),
        port_type="electrical",
    )
    _check_port(
        ports["junction"],
        center=(67.416, 0.0),
        orientation=90.0,
        width=_junction_width(SQUID_LONG_HEIGHT),
        layer=(20, 0),
        port_type="placement",
        abs_tol=1e-6,
    )
    assert "qubit_type" not in component.info
    assert set(component.settings) == {
        "inner_circle_radius",
        "outer_ring_radius",
        "outer_ring_width",
        "top_circle_radius",
        "junction_spec",
        "junction_displacement",
        "layer_metal",
        "layer_metal_top",
        "junction_position_rotation",
        "bump_diameter",
    }
    assert component.settings["inner_circle_radius"] == pytest.approx(60.0)
    assert component.settings["bump_diameter"] == pytest.approx(15.0)
    assert component.settings["junction_position_rotation"] == pytest.approx(0.0)


def test_flipmon_custom_radius_placement() -> None:
    """Check the junction anchor for a custom inner radius of 55 um."""
    component = flipmon(inner_circle_radius=55.0)
    _check_port(
        component.ports["junction"],
        center=(65.648, 0.0),
        orientation=90.0,
        width=_junction_width(SQUID_LONG_HEIGHT),
        layer=(20, 0),
        port_type="placement",
        abs_tol=1e-6,
    )


@pytest.mark.parametrize("angle", [90.0, 180.0, 270.0])
def test_flipmon_position_rotation_moves_junction_around_ring(angle: float) -> None:
    """Check junction position rotation moves the placement anchor around the ring."""
    baseline = flipmon()
    rotated = flipmon(junction_position_rotation=angle)
    baseline_port = baseline.ports["junction"]
    rotated_port = rotated.ports["junction"]
    radians = math.radians(angle)
    bx, by = baseline_port.center
    expected = (
        bx * math.cos(radians) - by * math.sin(radians),
        bx * math.sin(radians) + by * math.cos(radians),
    )
    assert rotated_port.center == pytest.approx(expected, abs=1e-2)
    assert rotated_port.orientation % 360 == pytest.approx((90.0 + angle) % 360)


def test_flipmon_custom_geometry() -> None:
    """Check a custom flipmon geometry, bump diameter, and layers."""
    component = flipmon(
        inner_circle_radius=50.0,
        outer_ring_radius=100.0,
        outer_ring_width=40.0,
        top_circle_radius=90.0,
        bump_diameter=20.0,
        layer_metal=LAYER.M2_DRAW,
        layer_metal_top=LAYER.M1_DRAW,
    )
    geometry = _flattened(component)
    m2_area = (
        _regular_polygon_area(50.0)
        + _regular_polygon_area(120.0)
        - _regular_polygon_area(80.0)
    )
    assert geometry.area(LAYER.M2_DRAW) == pytest.approx(m2_area, rel=1e-3)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(
        _regular_polygon_area(90.0), rel=1e-3
    )
    assert geometry.area(LAYER.IND) == pytest.approx(
        _regular_polygon_area(10.0), rel=1e-3
    )
    assert _bounds(geometry, LAYER.M2_DRAW) == pytest.approx((
        -120.0,
        -120.0,
        120.0,
        120.0,
    ))
    assert _bounds(geometry, LAYER.M1_DRAW) == pytest.approx((-90.0, -90.0, 90.0, 90.0))
    assert _bounds(geometry, LAYER.IND) == pytest.approx((-10.0, -10.0, 10.0, 10.0))

    ports = component.ports
    _check_port(
        ports["center"],
        center=(0.0, 0.0),
        orientation=0.0,
        width=20.0,
        layer=(30, 0),
        port_type="placement",
    )
    _check_port(
        ports["inner_ring_near_junction"],
        center=(25.0, 0.0),
        orientation=0.0,
        width=40.0,
        layer=(2, 0),
        port_type="placement",
    )
    _check_port(
        ports["outer_ring_near_junction"],
        center=(80.0, 0.0),
        orientation=180.0,
        width=40.0,
        layer=(2, 0),
        port_type="placement",
    )
    _check_port(
        ports["outer_ring_outside"],
        center=(120.0, 0.0),
        orientation=0.0,
        width=40.0,
        layer=(2, 0),
        port_type="electrical",
    )
    expected_x = -16.2 + (65.0 + SQUID_LONG_HEIGHT + 17.2) / math.sqrt(2)
    _check_port(
        ports["junction"],
        center=(expected_x, 0.0),
        orientation=90.0,
        width=_junction_width(SQUID_LONG_HEIGHT),
        layer=(20, 0),
        port_type="placement",
        abs_tol=1e-2,
    )


def test_flipmon_with_bbox_defaults() -> None:
    """Check the default flipmon geometry with M1 and M2 etched boxes."""
    component = flipmon_with_bbox()
    reference = flipmon()
    geometry = _flattened(component)
    m1_draw_area = (
        _regular_polygon_area(60.0)
        + _regular_polygon_area(140.0)
        - _regular_polygon_area(80.0)
    )
    m2_draw_area = _regular_polygon_area(110.0)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(m1_draw_area, rel=1e-3)
    assert geometry.area(LAYER.M2_DRAW) == pytest.approx(m2_draw_area, rel=1e-3)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(
        _regular_polygon_area(170.0) - m1_draw_area, rel=1e-3
    )
    assert geometry.area(LAYER.M2_ETCH) == pytest.approx(
        _regular_polygon_area(150.0) - m2_draw_area, rel=1e-3
    )
    assert geometry.area(LAYER.IND) == pytest.approx(
        _regular_polygon_area(7.5), rel=1e-3
    )
    assert _bounds(geometry, LAYER.M1_ETCH) == pytest.approx((
        -170.0,
        -170.0,
        170.0,
        170.0,
    ))
    assert _bounds(geometry, LAYER.M2_ETCH) == pytest.approx((
        -150.0,
        -150.0,
        150.0,
        150.0,
    ))
    _check_same_ports(component, reference)
    assert "qubit_type" not in component.info
    assert set(component.settings) == {
        "inner_circle_radius",
        "outer_ring_radius",
        "outer_ring_width",
        "top_circle_radius",
        "junction_spec",
        "junction_displacement",
        "layer_metal",
        "layer_metal_top",
        "layer_etch",
        "layer_etch_top",
        "m1_etch_extension_gap",
        "m2_etch_extension_gap",
        "junction_position_rotation",
        "bump_diameter",
    }
    assert component.settings["m1_etch_extension_gap"] == pytest.approx(30.0)
    assert component.settings["m2_etch_extension_gap"] == pytest.approx(40.0)


def test_flipmon_with_bbox_custom() -> None:
    """Check custom flipmon bounding boxes, layers, bump, and junction rotation."""
    component = flipmon_with_bbox(
        inner_circle_radius=50.0,
        outer_ring_radius=100.0,
        outer_ring_width=40.0,
        top_circle_radius=90.0,
        bump_diameter=20.0,
        layer_metal=LAYER.M2_DRAW,
        layer_metal_top=LAYER.M1_DRAW,
        layer_etch=LAYER.M2_ETCH,
        layer_etch_top=LAYER.M1_ETCH,
        m1_etch_extension_gap=20.0,
        m2_etch_extension_gap=30.0,
        junction_position_rotation=180.0,
    )
    geometry = _flattened(component)
    m2_draw_area = (
        _regular_polygon_area(50.0)
        + _regular_polygon_area(120.0)
        - _regular_polygon_area(80.0)
    )
    m1_draw_area = _regular_polygon_area(90.0)
    assert geometry.area(LAYER.M2_DRAW) == pytest.approx(m2_draw_area, rel=1e-3)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(m1_draw_area, rel=1e-3)
    assert geometry.area(LAYER.M2_ETCH) == pytest.approx(
        _regular_polygon_area(140.0) - m2_draw_area, rel=1e-3
    )
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(
        _regular_polygon_area(120.0) - m1_draw_area, rel=1e-3
    )
    assert _bounds(geometry, LAYER.M2_ETCH) == pytest.approx((
        -140.0,
        -140.0,
        140.0,
        140.0,
    ))
    assert _bounds(geometry, LAYER.M1_ETCH) == pytest.approx((
        -120.0,
        -120.0,
        120.0,
        120.0,
    ))
    assert _bounds(geometry, LAYER.IND) == pytest.approx((-10.0, -10.0, 10.0, 10.0))
    _check_port(
        component.ports["center"],
        center=(0.0, 0.0),
        orientation=0.0,
        width=20.0,
        layer=(30, 0),
        port_type="placement",
    )
    _check_port(
        component.ports["outer_ring_outside"],
        center=(120.0, 0.0),
        orientation=0.0,
        width=40.0,
        layer=(2, 0),
        port_type="electrical",
    )
    expected_x = -16.2 + (65.0 + SQUID_LONG_HEIGHT + 17.2) / math.sqrt(2)
    _check_port(
        component.ports["junction"],
        center=(-expected_x, 0.0),
        orientation=270.0,
        width=_junction_width(SQUID_LONG_HEIGHT),
        layer=(20, 0),
        port_type="placement",
        abs_tol=1e-2,
    )


def test_xmon_transmon_defaults() -> None:
    """Check the default Xmon geometry, ports, info, and settings."""
    component = xmon_transmon()
    geometry = _flattened(component)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(13800.0)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(11600.0)
    assert _bounds(geometry, LAYER.M1_DRAW) == pytest.approx((
        -120.0,
        -160.0,
        120.0,
        160.0,
    ))
    assert _bounds(geometry, LAYER.M1_ETCH) == pytest.approx((
        -130.0,
        -170.0,
        130.0,
        170.0,
    ))

    ports = component.ports
    assert set(ports.names()) == {
        "top_arm",
        "right_arm",
        "bottom_arm",
        "left_arm",
        "junction",
    }
    assert len(ports) == 5
    _check_port(
        ports["top_arm"],
        center=(0.0, 160.0),
        orientation=90.0,
        width=30.0,
        layer=(1, 0),
        port_type="electrical",
    )
    _check_port(
        ports["right_arm"],
        center=(120.0, 0.0),
        orientation=0.0,
        width=20.0,
        layer=(1, 0),
        port_type="electrical",
    )
    _check_port(
        ports["bottom_arm"],
        center=(0.0, -160.0),
        orientation=270.0,
        width=30.0,
        layer=(1, 0),
        port_type="electrical",
    )
    _check_port(
        ports["left_arm"],
        center=(-120.0, 0.0),
        orientation=180.0,
        width=20.0,
        layer=(1, 0),
        port_type="electrical",
    )
    _check_port(
        ports["junction"],
        center=(0.0, -165.0),
        orientation=90.0,
        width=_junction_width(SQUID_HEIGHT),
        layer=(20, 0),
        port_type="placement",
        abs_tol=1e-3,
    )
    assert component.info["qubit_type"] == "xmon"
    assert set(component.settings) == {
        "arm_width",
        "arm_lengths",
        "gap_width",
        "junction_spec",
        "junction_displacement",
        "layer_metal",
        "layer_etch",
    }
    assert tuple(component.settings["arm_width"]) == pytest.approx((
        30.0,
        20.0,
        30.0,
        20.0,
    ))
    assert tuple(component.settings["arm_lengths"]) == pytest.approx((
        160.0,
        120.0,
        160.0,
        120.0,
    ))
    assert component.settings["gap_width"] == pytest.approx(10.0)
    assert component.settings["junction_displacement"] is None


def test_xmon_transmon_custom_geometry() -> None:
    """Check a custom asymmetric Xmon on M2 layers."""
    component = xmon_transmon(
        arm_width=(20.0, 10.0, 40.0, 30.0),
        arm_lengths=(100.0, 80.0, 120.0, 60.0),
        gap_width=5.0,
        layer_metal=LAYER.M2_DRAW,
        layer_etch=LAYER.M2_ETCH,
    )
    geometry = _flattened(component)
    assert geometry.area(LAYER.M2_DRAW) == pytest.approx(8800.0)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(0.0)
    assert _bounds(geometry, LAYER.M2_DRAW) == pytest.approx((
        -60.0,
        -120.0,
        80.0,
        100.0,
    ))
    assert _bounds(geometry, LAYER.M2_ETCH) == pytest.approx((
        -65.0,
        -125.0,
        85.0,
        105.0,
    ))

    ports = component.ports
    _check_port(
        ports["top_arm"],
        center=(0.0, 100.0),
        orientation=90.0,
        width=20.0,
        layer=(2, 0),
        port_type="electrical",
    )
    _check_port(
        ports["right_arm"],
        center=(80.0, 0.0),
        orientation=0.0,
        width=10.0,
        layer=(2, 0),
        port_type="electrical",
    )
    _check_port(
        ports["bottom_arm"],
        center=(0.0, -120.0),
        orientation=270.0,
        width=40.0,
        layer=(2, 0),
        port_type="electrical",
    )
    _check_port(
        ports["left_arm"],
        center=(-60.0, 0.0),
        orientation=180.0,
        width=30.0,
        layer=(2, 0),
        port_type="electrical",
    )
    _check_port(
        ports["junction"],
        center=(0.0, -122.5),
        orientation=90.0,
        width=_junction_width(SQUID_HEIGHT),
        layer=(20, 0),
        port_type="placement",
        abs_tol=1e-3,
    )
    assert tuple(component.settings["arm_width"]) == pytest.approx((
        20.0,
        10.0,
        40.0,
        30.0,
    ))
    assert tuple(component.settings["arm_lengths"]) == pytest.approx((
        100.0,
        80.0,
        120.0,
        60.0,
    ))
    assert component.settings["gap_width"] == pytest.approx(5.0)


def test_junctions_keep_live_references() -> None:
    """Check junction geometry stays a live child reference in every qubit."""
    for factory in (
        double_pad_transmon,
        double_pad_transmon_with_bbox,
        flipmon,
        flipmon_with_bbox,
        xmon_transmon,
    ):
        component = factory()
        junctions = _junction_instances(component)
        assert len(junctions) == 1
        assert junctions[0].cell.name.startswith("squid_junction")


def test_wrapper_ports_link_to_child_instances() -> None:
    """Check wrapper ports keep their recorded links to the child cell."""
    for factory in (double_pad_transmon_with_bbox, flipmon_with_bbox):
        component = factory()
        netlist = component.get_netlist(on_dangling_port="ignore")
        assert set(netlist["ports"]) == set(component.ports.names())
        for name in component.ports.names():
            assert netlist["ports"][name].endswith(f",{name}")


def test_electrical_ports_survive_circuit_netlist() -> None:
    """Check placement anchors are dropped while electrical ports remain."""
    double_pad_netlist = get_circuit_netlist(
        double_pad_transmon_with_bbox(),
        on_dangling_port="ignore",
    )
    assert set(double_pad_netlist["ports"]) == {"left_pad", "right_pad"}
    flipmon_netlist = get_circuit_netlist(
        flipmon_with_bbox(),
        on_dangling_port="ignore",
    )
    assert set(flipmon_netlist["ports"]) == {"outer_ring_outside"}


def test_transmon_ports_connect() -> None:
    """Check the electrical pad ports connect and record a net."""
    component = gf.Component()
    left = component.add_ref(double_pad_transmon(), name="left")
    right = component.add_ref(double_pad_transmon(), name="right")
    right.connect("left_pad", left.ports["right_pad"])
    netlist = component.get_netlist(on_dangling_port="ignore")
    nets = {frozenset(net.values()) for net in netlist["nets"]}
    assert frozenset({"left,right_pad", "right,left_pad"}) in nets
