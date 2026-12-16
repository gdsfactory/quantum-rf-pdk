"""Geometry, port, and materializer tests for the QPDK v10 bridge cells."""

import gdsfactory as gf
import numpy as np
import pytest

from qpdk import LAYER, cells

airbridge = cells.airbridge
coplanar_waveguide = cells.coplanar_waveguide
cpw_with_airbridges = cells.cpw_with_airbridges

gf.open_store(gf.store_path())


def _flattened(component: gf.Component) -> gf.Component:
    """Return a flattened copy of a component for geometry checks."""
    geometry = component.copy()
    geometry.flatten()
    return geometry


def _check_airbridge(
    component: gf.Component,
    *,
    bridge_length: float,
    bridge_width: float,
    pad_width: float,
    pad_length: float,
    bridge_layer: tuple[int, int],
    pad_layer: tuple[int, int],
) -> None:
    """Check airbridge geometry, rotated placement, and ports."""
    geometry = _flattened(component)
    pad_area = pad_width * pad_length
    assert geometry.area(bridge_layer) == pytest.approx(bridge_length * bridge_width)
    assert geometry.area(pad_layer) == pytest.approx(2 * pad_area)

    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(bridge_layer)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((
        -bridge_width / 2,
        -bridge_length / 2,
        bridge_width / 2,
        bridge_length / 2,
    ))
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(pad_layer)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((
        -pad_width / 2,
        -(bridge_length / 2 + pad_length),
        pad_width / 2,
        bridge_length / 2 + pad_length,
    ))

    assert set(component.ports.names()) == {"o1", "o2", "e1", "e2"}
    assert len(component.ports) == 4
    o1 = component.ports["o1"]
    o2 = component.ports["o2"]
    e1 = component.ports["e1"]
    e2 = component.ports["e2"]
    assert o1.center == pytest.approx((-bridge_width / 2, 0.0))
    assert o2.center == pytest.approx((bridge_width / 2, 0.0))
    assert o1.orientation == pytest.approx(180.0)
    assert o2.orientation == pytest.approx(0.0)
    assert o1.width == pytest.approx(bridge_width)
    assert o2.width == pytest.approx(bridge_width)
    assert tuple(o1.layer) == bridge_layer
    assert tuple(o2.layer) == bridge_layer
    assert o1.port_type == "placement"
    assert o2.port_type == "placement"
    assert o1.domain == "unspecified"
    assert o2.domain == "unspecified"

    pad_offset = bridge_length / 2 + pad_length
    assert e1.center == pytest.approx((0.0, -pad_offset))
    assert e2.center == pytest.approx((0.0, pad_offset))
    assert e1.orientation == pytest.approx(270.0)
    assert e2.orientation == pytest.approx(90.0)
    assert e1.width == pytest.approx(pad_width)
    assert e2.width == pytest.approx(pad_width)
    assert tuple(e1.layer) == pad_layer
    assert tuple(e2.layer) == pad_layer
    assert e1.port_type == "electrical"
    assert e2.port_type == "electrical"
    assert e1.domain == "electrical"
    assert e2.domain == "electrical"


def test_airbridge_defaults() -> None:
    """Check the default airbridge geometry and ports."""
    _check_airbridge(
        airbridge(),
        bridge_length=30.0,
        bridge_width=8.0,
        pad_width=15.0,
        pad_length=12.0,
        bridge_layer=(10, 0),
        pad_layer=(10, 1),
    )


def test_airbridge_custom_geometry() -> None:
    """Check a custom airbridge geometry on its own metal layers."""
    _check_airbridge(
        airbridge(
            bridge_length=40.0,
            bridge_width=10.0,
            pad_width=20.0,
            pad_length=8.0,
            bridge_layer=(2, 0),
            pad_layer=(2, 1),
        ),
        bridge_length=40.0,
        bridge_width=10.0,
        pad_width=20.0,
        pad_length=8.0,
        bridge_layer=(2, 0),
        pad_layer=(2, 1),
    )


def test_cpw_with_airbridges_defaults() -> None:
    """Check the default CPW materializer places spaced airbridges."""
    materializer = cpw_with_airbridges()
    xs = coplanar_waveguide()
    component = gf.Component()
    spine = gf.Spine([(0.0, 0.0), (250.0, 0.0)], xs, xs)
    assert materializer(component, [spine]) == []

    geometry = _flattened(component)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(10.0 * 250.0)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(2 * 6.0 * 250.0)
    assert geometry.area(LAYER.AB_DRAW) == pytest.approx(3 * 30.0 * 8.0)
    assert geometry.area(LAYER.AB_VIA) == pytest.approx(3 * 2 * 15.0 * 12.0)
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_DRAW)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -5.0, 250.0, 5.0))


def test_cpw_with_airbridges_custom_geometry() -> None:
    """Check custom CPW geometry, airbridge spacing, and padding."""
    materializer = cpw_with_airbridges(
        airbridge_spacing=50.0,
        airbridge_padding=5.0,
        width=12.0,
        gap=7.0,
    )
    xs = coplanar_waveguide(width=12.0, gap=7.0)
    component = gf.Component()
    spine = gf.Spine([(0.0, 0.0), (120.0, 0.0)], xs, xs)
    assert materializer(component, [spine]) == []

    geometry = _flattened(component)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(12.0 * 120.0)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(2 * 7.0 * 120.0)
    assert geometry.area(LAYER.AB_DRAW) == pytest.approx(3 * 30.0 * 8.0)
    assert geometry.area(LAYER.AB_VIA) == pytest.approx(3 * 2 * 15.0 * 12.0)
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_DRAW)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((0.0, -6.0, 120.0, 6.0))


@pytest.mark.parametrize(
    "spacing",
    [0.0, -1.0, float("nan"), float("inf"), float("-inf")],
)
def test_cpw_with_airbridges_invalid_spacing(spacing: float) -> None:
    """Check nonfinite or nonpositive spacing is rejected."""
    with pytest.raises(ValueError, match="airbridge_spacing"):
        cpw_with_airbridges(airbridge_spacing=spacing)


@pytest.mark.parametrize(
    "padding",
    [-1.0, float("nan"), float("inf"), float("-inf")],
)
def test_cpw_with_airbridges_invalid_padding(padding: float) -> None:
    """Check nonfinite or negative padding is rejected."""
    with pytest.raises(ValueError, match="airbridge_padding"):
        cpw_with_airbridges(airbridge_padding=padding)


def test_cpw_with_airbridges_90_degree_route() -> None:
    """Check a 90 degree route rotates bridges along both straight runs."""
    materializer = cpw_with_airbridges()
    xs = coplanar_waveguide()
    component = gf.Component()
    spine = gf.Spine([(0.0, 0.0), (200.0, 0.0), (200.0, 200.0)], xs, xs)
    assert materializer(component, [spine]) == []

    geometry = _flattened(component)
    assert geometry.area(LAYER.AB_DRAW) == pytest.approx(4 * 30.0 * 8.0)
    assert geometry.area(LAYER.AB_VIA) == pytest.approx(4 * 2 * 15.0 * 12.0)

    draw_polygons = geometry.polygons(tuple(LAYER.AB_DRAW))
    assert len(draw_polygons) == 4
    horizontal_run = []
    vertical_run = []
    for polygon in draw_polygons:
        actual = np.asarray(polygon, dtype=float)
        width = float(actual[:, 0].max() - actual[:, 0].min())
        height = float(actual[:, 1].max() - actual[:, 1].min())
        center = (
            float(actual[:, 0].max() + actual[:, 0].min()) / 2,
            float(actual[:, 1].max() + actual[:, 1].min()) / 2,
        )
        if width < height:
            assert (width, height) == pytest.approx((8.0, 30.0))
            horizontal_run.append(center)
        else:
            assert (width, height) == pytest.approx((30.0, 8.0))
            vertical_run.append(center)
    assert len(horizontal_run) == 2
    assert len(vertical_run) == 2
    for x, y in horizontal_run:
        assert y == pytest.approx(0.0)
        assert 0.0 < x < 200.0
    for x, y in vertical_run:
        assert x == pytest.approx(200.0)
        assert 0.0 < y < 200.0


def test_cpw_with_airbridges_declines_short_corner() -> None:
    """Check an unplaceable 90 degree route leaves no bridges or metal."""
    materializer = cpw_with_airbridges()
    xs = coplanar_waveguide()
    component = gf.Component()
    spine = gf.Spine([(0.0, 0.0), (200.0, 0.0), (200.0, 1.0)], xs, xs)
    leftover = materializer(component, [spine])
    assert len(leftover) == 1
    np.testing.assert_allclose(
        leftover[0].points,
        [(0.0, 0.0), (200.0, 0.0), (200.0, 1.0)],
    )

    geometry = _flattened(component)
    assert geometry.area(LAYER.AB_DRAW) == pytest.approx(0.0)
    assert geometry.area(LAYER.AB_VIA) == pytest.approx(0.0)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(0.0)
