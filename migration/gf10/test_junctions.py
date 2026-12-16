"""Geometry and port tests for the QPDK v10 junction cells."""

import gdsfactory as gf
import numpy as np
import pytest

from qpdk import LAYER, cells

josephson_junction = cells.josephson_junction
josephson_junction_long = cells.josephson_junction_long
single_josephson_junction_wire = cells.single_josephson_junction_wire
squid_junction = cells.squid_junction
squid_junction_long = cells.squid_junction_long


def _flattened(component: gf.Component) -> gf.Component:
    """Return a flattened copy of a component for geometry checks."""
    geometry = component.copy()
    geometry.flatten()
    return geometry


def _check_bounds(
    geometry: gf.Component,
    layer: gf.typings.LayerSpec,
    expected: tuple[float, float, float, float],
) -> None:
    """Check flattened geometry bounds on a layer."""
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(layer)
    np.testing.assert_allclose((xmin, ymin, xmax, ymax), expected)


def _check_signal_port(
    port: gf.Port,
    *,
    center: tuple[float, float],
    orientation: float,
    width: float,
    layer: tuple[int, int] = (20, 0),
) -> None:
    """Check a signal port's geometry, layer and electrical domain."""
    assert port.center == pytest.approx(center)
    assert port.orientation % 360 == pytest.approx(orientation % 360)
    assert port.width == pytest.approx(width)
    assert tuple(port.layer) == layer
    assert port.domain == "electrical"
    assert port.port_type == "electrical"


def _check_placement_port(
    port: gf.Port,
    *,
    center: tuple[float, float],
    orientation: float,
    width: float,
    layer: tuple[int, int] = (20, 0),
) -> None:
    """Check a placement port's geometry and unspecified domain."""
    assert port.center == pytest.approx(center)
    assert port.orientation % 360 == pytest.approx(orientation % 360)
    assert port.width == pytest.approx(width)
    assert tuple(port.layer) == layer
    assert port.domain == "unspecified"
    assert port.port_type == "placement"


def test_single_josephson_junction_wire_defaults() -> None:
    """Check the default single junction wire geometry and ports."""
    component = single_josephson_junction_wire()
    geometry = _flattened(component)
    assert geometry.area(LAYER.JJ_AREA) == pytest.approx(2.3865)
    assert geometry.area(LAYER.JJ_PATCH) == pytest.approx(1.5)
    _check_bounds(geometry, LAYER.JJ_AREA, (0.0, -0.1, 13.5, 0.1))
    _check_bounds(geometry, LAYER.JJ_PATCH, (-1.125, -0.5, 0.375, 0.5))
    assert set(component.ports.names()) == {"o1", "o2"}
    _check_signal_port(
        component.ports["o1"], center=(0.0, 0.0), orientation=180, width=0.2
    )
    _check_signal_port(
        component.ports["o2"], center=(13.5, 0.0), orientation=0, width=0.09
    )


def test_single_josephson_junction_wire_custom() -> None:
    """Check a wire with custom lengths and patch size."""
    component = single_josephson_junction_wire(
        wide_straight_length=10.0,
        narrow_straight_length=1.0,
        taper_length=2.0,
        size_patch=(2.0, 1.0),
    )
    geometry = _flattened(component)
    assert geometry.area(LAYER.JJ_AREA) == pytest.approx(2.38)
    assert geometry.area(LAYER.JJ_PATCH) == pytest.approx(2.0)
    _check_bounds(geometry, LAYER.JJ_AREA, (0.0, -0.1, 13.0, 0.1))
    _check_bounds(geometry, LAYER.JJ_PATCH, (-1.5, -0.5, 0.5, 0.5))
    _check_signal_port(
        component.ports["o1"], center=(0.0, 0.0), orientation=180, width=0.2
    )
    _check_signal_port(
        component.ports["o2"], center=(13.0, 0.0), orientation=0, width=0.09
    )


def test_josephson_junction_defaults() -> None:
    """Check the default junction placement and ports."""
    component = josephson_junction()
    geometry = _flattened(component)
    assert geometry.area(LAYER.JJ_PATCH) == pytest.approx(3.0)
    _check_bounds(geometry, LAYER.JJ_AREA, (1.8, -11.7, 15.3, 1.8))
    _check_bounds(geometry, LAYER.JJ_PATCH, (0.675, -12.825, 14.0, 0.5))
    assert set(component.ports.names()) == {"left_wide", "right_wide", "overlap"}
    _check_signal_port(
        component.ports["left_wide"],
        center=(13.5, -11.7),
        orientation=270,
        width=0.2,
    )
    _check_signal_port(
        component.ports["right_wide"],
        center=(1.8, 0.0),
        orientation=180,
        width=0.2,
    )
    _check_placement_port(
        component.ports["overlap"],
        center=(13.5, 0.0),
        orientation=90,
        width=0.09,
    )


def test_josephson_junction_custom() -> None:
    """Check a junction with custom wire geometry and overlap."""
    component = josephson_junction(
        junction_overlap_displacement=2.0,
        wide_straight_length=10.0,
        narrow_straight_length=1.0,
        taper_length=2.0,
        size_patch=(2.0, 1.0),
    )
    geometry = _flattened(component)
    assert geometry.area(LAYER.JJ_PATCH) == pytest.approx(4.0)
    _check_bounds(geometry, LAYER.JJ_AREA, (2.0, -11.0, 15.0, 2.0))
    _check_bounds(geometry, LAYER.JJ_PATCH, (0.5, -12.5, 13.5, 0.5))
    _check_signal_port(
        component.ports["left_wide"],
        center=(13.0, -11.0),
        orientation=270,
        width=0.2,
    )
    _check_signal_port(
        component.ports["right_wide"],
        center=(2.0, 0.0),
        orientation=180,
        width=0.2,
    )
    _check_placement_port(
        component.ports["overlap"],
        center=(13.0, 0.0),
        orientation=90,
        width=0.09,
    )


def test_josephson_junction_long_defaults() -> None:
    """Check the long junction geometry and port placement."""
    component = josephson_junction_long()
    _check_signal_port(
        component.ports["left_wide"],
        center=(17.2, -15.4),
        orientation=270,
        width=0.2,
    )
    _check_signal_port(
        component.ports["right_wide"],
        center=(1.8, 0.0),
        orientation=180,
        width=0.2,
    )
    _check_placement_port(
        component.ports["overlap"],
        center=(17.2, 0.0),
        orientation=90,
        width=0.09,
    )


def test_squid_junction_defaults() -> None:
    """Check the default SQUID placement and ports."""
    component = squid_junction()
    assert set(component.ports.names()) == {
        "left_left_wide",
        "left_right_wide",
        "right_left_wide",
        "right_right_wide",
        "left_overlap",
        "right_overlap",
        "loop_center",
    }
    _check_signal_port(
        component.ports["left_left_wide"],
        center=(13.5, -11.7),
        orientation=270,
        width=0.2,
    )
    _check_signal_port(
        component.ports["left_right_wide"],
        center=(1.8, 0.0),
        orientation=180,
        width=0.2,
    )
    _check_signal_port(
        component.ports["right_left_wide"],
        center=(11.5, 9.7),
        orientation=90,
        width=0.2,
    )
    _check_signal_port(
        component.ports["right_right_wide"],
        center=(23.2, -2.0),
        orientation=0,
        width=0.2,
    )
    _check_placement_port(
        component.ports["left_overlap"],
        center=(13.5, 0.0),
        orientation=90,
        width=0.09,
    )
    _check_placement_port(
        component.ports["right_overlap"],
        center=(11.5, -2.0),
        orientation=270,
        width=0.09,
    )
    _check_placement_port(
        component.ports["loop_center"],
        center=(12.5, -1.0),
        orientation=0,
        width=0.09,
    )


def test_squid_junction_long_defaults() -> None:
    """Check the long SQUID placement and ports."""
    component = squid_junction_long()
    _check_signal_port(
        component.ports["left_left_wide"],
        center=(17.2, -15.4),
        orientation=270,
        width=0.2,
    )
    _check_signal_port(
        component.ports["left_right_wide"],
        center=(1.8, 0.0),
        orientation=180,
        width=0.2,
    )
    _check_signal_port(
        component.ports["right_left_wide"],
        center=(15.2, 13.4),
        orientation=90,
        width=0.2,
    )
    _check_signal_port(
        component.ports["right_right_wide"],
        center=(30.6, -2.0),
        orientation=0,
        width=0.2,
    )
    _check_placement_port(
        component.ports["left_overlap"],
        center=(17.2, 0.0),
        orientation=90,
        width=0.09,
    )
    _check_placement_port(
        component.ports["right_overlap"],
        center=(15.2, -2.0),
        orientation=270,
        width=0.09,
    )
    _check_placement_port(
        component.ports["loop_center"],
        center=(16.2, -1.0),
        orientation=0,
        width=0.09,
    )


def test_squid_junction_custom_geometry() -> None:
    """Check a SQUID with a long junction and custom loop area."""
    component = squid_junction(junction_spec=josephson_junction_long, loop_area=9)
    _check_signal_port(
        component.ports["right_left_wide"],
        center=(14.2, 12.4),
        orientation=90,
        width=0.2,
    )
    _check_signal_port(
        component.ports["right_right_wide"],
        center=(29.6, -3.0),
        orientation=0,
        width=0.2,
    )
    _check_placement_port(
        component.ports["right_overlap"],
        center=(14.2, -3.0),
        orientation=270,
        width=0.09,
    )
    _check_placement_port(
        component.ports["loop_center"],
        center=(15.7, -1.5),
        orientation=0,
        width=0.09,
    )
