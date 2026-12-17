"""Geometry, port, and settings tests for the QPDK v10 bend cells."""

import math

import gdsfactory as gf
import pytest

import qpdk
from qpdk import LAYER, PDK, cells

coplanar_waveguide = cells.coplanar_waveguide
bend_circular = cells.bend_circular
bend_euler = cells.bend_euler
bend_s = cells.bend_s


def test_public_names() -> None:
    """Check the bend factories through qpdk.cells and PDK.cells."""
    assert qpdk.cells is cells
    for name, factory in (
        ("bend_circular", bend_circular),
        ("bend_euler", bend_euler),
        ("bend_s", bend_s),
    ):
        assert getattr(cells, name) is factory
        assert PDK.cells[name] is factory


def _flattened(component: gf.Component) -> gf.Component:
    """Return a flattened copy of a component for geometry checks."""
    geometry = component.copy()
    geometry.flatten()
    return geometry


def _check_signal_ports(
    component: gf.Component,
    *,
    o1_center: tuple[float, float],
    o2_center: tuple[float, float],
    o1_orientation: float,
    o2_orientation: float,
    width: float,
) -> None:
    """Check the two electrical signal ports and their dimensions."""
    assert set(component.ports.names()) == {"o1", "o2"}
    assert len(component.ports) == 2
    o1 = component.ports["o1"]
    o2 = component.ports["o2"]
    assert o1.center == pytest.approx(o1_center)
    assert o2.center == pytest.approx(o2_center)
    assert o1.orientation == pytest.approx(o1_orientation)
    assert o2.orientation == pytest.approx(o2_orientation)
    for port in (o1, o2):
        assert port.width == pytest.approx(width)
        assert tuple(port.layer) == (1, 0)
        assert port.domain == "electrical"
        assert port.port_type == "electrical"


def _check_layer_areas(
    component: gf.Component,
    *,
    length: float,
    width: float,
    gap: float,
    rel: float = 1e-4,
) -> None:
    """Check the draw, etch, and waveguide layer areas along the path."""
    geometry = _flattened(component)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(width * length, rel=rel)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(2 * gap * length, rel=rel)
    assert geometry.area(LAYER.WG) == pytest.approx(width * length, rel=rel)


def test_bend_euler_defaults() -> None:
    """Check the default Euler bend geometry, ports, and settings."""
    component = bend_euler()
    geometry = _flattened(component)
    length = component.info["length"]

    _check_layer_areas(component, length=length, width=10.0, gap=6.0)
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_DRAW)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -5.0, 105.0, 100.0))
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_ETCH)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -11.0, 111.0, 100.0))

    _check_signal_ports(
        component,
        o1_center=(0.0, 0.0),
        o2_center=(100.0, 100.0),
        o1_orientation=180.0,
        o2_orientation=90.0,
        width=10.0,
    )
    assert set(component.settings) == {
        "angle",
        "p",
        "with_arc_floorplan",
        "npoints",
        "cross_section",
        "allow_min_radius_violation",
        "radius",
        "angular_step",
        "layer",
        "width",
    }
    assert component.settings["angle"] == pytest.approx(90.0)
    assert component.settings["p"] == pytest.approx(0.5)
    assert component.settings["with_arc_floorplan"] is True
    assert component.settings["npoints"] == 720
    assert component.settings["allow_min_radius_violation"] is True
    assert component.settings["radius"] == pytest.approx(100.0)
    assert component.settings["angular_step"] is None
    assert component.settings["layer"] is None
    assert component.settings["width"] is None


def test_bend_euler_custom_radius() -> None:
    """Check that an explicit Euler radius scales the geometry and ports."""
    component = bend_euler(radius=125.0)
    geometry = _flattened(component)
    length = component.info["length"]

    _check_layer_areas(component, length=length, width=10.0, gap=6.0)
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_DRAW)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -5.0, 130.0, 125.0))
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_ETCH)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -11.0, 136.0, 125.0))

    _check_signal_ports(
        component,
        o1_center=(0.0, 0.0),
        o2_center=(125.0, 125.0),
        o1_orientation=180.0,
        o2_orientation=90.0,
        width=10.0,
    )
    assert component.settings["radius"] == pytest.approx(125.0)


def test_bend_euler_width_override() -> None:
    """Check a width override keeps the CPW gap and moves etch slots."""
    component = bend_euler(width=8.0)
    geometry = _flattened(component)
    length = component.info["length"]

    _check_layer_areas(component, length=length, width=8.0, gap=6.0)
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_DRAW)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -4.0, 104.0, 100.0))
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_ETCH)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -10.0, 110.0, 100.0))
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.WG)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -4.0, 104.0, 100.0))

    _check_signal_ports(
        component,
        o1_center=(0.0, 0.0),
        o2_center=(100.0, 100.0),
        o1_orientation=180.0,
        o2_orientation=90.0,
        width=8.0,
    )


def test_bend_euler_custom() -> None:
    """Check an Euler bend with a custom angle, sampling, and cross-section."""
    xs = coplanar_waveguide(width=8.0, gap=5.0)
    component = bend_euler(
        angle=180.0,
        p=0.25,
        with_arc_floorplan=True,
        npoints=360,
        cross_section=xs,
    )
    length = component.info["length"]

    _check_layer_areas(component, length=length, width=8.0, gap=5.0)
    _check_signal_ports(
        component,
        o1_center=(0.0, 0.0),
        o2_center=(0.0, 200.0),
        o1_orientation=180.0,
        o2_orientation=180.0,
        width=8.0,
    )
    assert component.settings["angle"] == pytest.approx(180.0)
    assert component.settings["p"] == pytest.approx(0.25)
    assert component.settings["npoints"] == 360


def test_bend_circular_defaults() -> None:
    """Check the default circular bend geometry, ports, and settings."""
    component = bend_circular()
    geometry = _flattened(component)
    length = math.pi * 100.0 / 2.0

    _check_layer_areas(component, length=length, width=10.0, gap=6.0)
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_DRAW)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -5.0, 105.0, 100.0))
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_ETCH)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -11.0, 111.0, 100.0))

    _check_signal_ports(
        component,
        o1_center=(0.0, 0.0),
        o2_center=(100.0, 100.0),
        o1_orientation=180.0,
        o2_orientation=90.0,
        width=10.0,
    )
    assert set(component.settings) == {
        "angle",
        "radius",
        "npoints",
        "cross_section",
        "allow_min_radius_violation",
        "angular_step",
        "layer",
        "width",
    }
    assert component.settings["angle"] == pytest.approx(90.0)
    assert component.settings["radius"] == pytest.approx(100.0)
    assert component.settings["npoints"] is None
    assert component.settings["allow_min_radius_violation"] is True
    assert component.settings["angular_step"] is None
    assert component.settings["layer"] is None
    assert component.settings["width"] is None


def test_bend_circular_width_override() -> None:
    """Check a width override keeps the CPW gap and moves etch slots."""
    component = bend_circular(width=8.0)
    geometry = _flattened(component)
    length = math.pi * 100.0 / 2.0

    _check_layer_areas(component, length=length, width=8.0, gap=6.0)
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_DRAW)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -4.0, 104.0, 100.0))
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_ETCH)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -10.0, 110.0, 100.0))
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.WG)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -4.0, 104.0, 100.0))

    _check_signal_ports(
        component,
        o1_center=(0.0, 0.0),
        o2_center=(100.0, 100.0),
        o1_orientation=180.0,
        o2_orientation=90.0,
        width=8.0,
    )


def test_bend_circular_custom() -> None:
    """Check a semicircular bend with a custom radius and cross-section."""
    xs = coplanar_waveguide(width=8.0, gap=5.0)
    component = bend_circular(angle=180.0, radius=60.0, cross_section=xs)
    geometry = _flattened(component)
    length = math.pi * 60.0

    _check_layer_areas(component, length=length, width=8.0, gap=5.0)
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_DRAW)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -4.0, 64.0, 124.0))
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_ETCH)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -9.0, 69.0, 129.0))

    _check_signal_ports(
        component,
        o1_center=(0.0, 0.0),
        o2_center=(0.0, 120.0),
        o1_orientation=180.0,
        o2_orientation=180.0,
        width=8.0,
    )
    assert component.settings["angle"] == pytest.approx(180.0)
    assert component.settings["radius"] == pytest.approx(60.0)


def test_bend_circular_clamps_small_radius() -> None:
    """Check that a radius below the cross-section minimum is clamped."""
    component = bend_circular(radius=0.1)
    _check_signal_ports(
        component,
        o1_center=(0.0, 0.0),
        o2_center=(11.0, 11.0),
        o1_orientation=180.0,
        o2_orientation=90.0,
        width=10.0,
    )


def test_bend_s_defaults() -> None:
    """Check the default S bend geometry, ports, and settings."""
    component = bend_s()
    geometry = _flattened(component)
    length = component.info["length"]

    _check_layer_areas(component, length=length, width=10.0, gap=6.0, rel=1e-3)
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_DRAW)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -5.0, 20.0, 8.0))
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_ETCH)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -11.0, 20.0, 14.0))

    _check_signal_ports(
        component,
        o1_center=(0.0, 0.0),
        o2_center=(20.0, 3.0),
        o1_orientation=180.0,
        o2_orientation=0.0,
        width=10.0,
    )
    assert set(component.settings) == {
        "size",
        "npoints",
        "cross_section",
        "allow_min_radius_violation",
        "width",
    }
    assert tuple(component.settings["size"]) == pytest.approx((20.0, 3.0))
    assert component.settings["npoints"] == 99
    assert component.settings["allow_min_radius_violation"] is True
    assert component.settings["width"] is None


def test_bend_s_width_override() -> None:
    """Check a width override keeps the CPW gap and moves etch slots."""
    component = bend_s(width=8.0)
    geometry = _flattened(component)
    length = component.info["length"]

    _check_layer_areas(component, length=length, width=8.0, gap=6.0, rel=1e-3)
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_DRAW)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -4.0, 20.0, 7.0))
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_ETCH)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -10.0, 20.0, 13.0))
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.WG)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -4.0, 20.0, 7.0))

    _check_signal_ports(
        component,
        o1_center=(0.0, 0.0),
        o2_center=(20.0, 3.0),
        o1_orientation=180.0,
        o2_orientation=0.0,
        width=8.0,
    )


def test_bend_s_custom() -> None:
    """Check an S bend with a custom size, sampling, and cross-section."""
    xs = coplanar_waveguide(width=8.0, gap=5.0)
    component = bend_s(size=(30.0, 4.0), npoints=51, cross_section=xs)
    geometry = _flattened(component)
    length = component.info["length"]

    _check_layer_areas(component, length=length, width=8.0, gap=5.0, rel=1e-3)
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_DRAW)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -4.0, 30.0, 8.0))
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_ETCH)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -9.0, 30.0, 13.0))

    _check_signal_ports(
        component,
        o1_center=(0.0, 0.0),
        o2_center=(30.0, 4.0),
        o1_orientation=180.0,
        o2_orientation=0.0,
        width=8.0,
    )
    assert tuple(component.settings["size"]) == pytest.approx((30.0, 4.0))
    assert component.settings["npoints"] == 51
