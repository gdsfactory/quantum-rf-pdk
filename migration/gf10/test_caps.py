"""Geometry and port tests for the QPDK v10 capacitor cells."""

import gdsfactory as gf
import pytest

from qpdk import LAYER, cells

coplanar_waveguide = cells.coplanar_waveguide
interdigital_capacitor = cells.interdigital_capacitor
interdigital_capacitor_half = cells.interdigital_capacitor_half
plate_capacitor = cells.plate_capacitor


def _flattened(component: gf.Component) -> gf.Component:
    """Return a flattened copy of a component for geometry checks."""
    geometry = component.copy()
    geometry.flatten()
    return geometry


def _check_bounds(
    component: gf.Component,
    layer,
    expected: tuple[float, float, float, float],
) -> None:
    """Check a layer's geometry bounding box."""
    (xmin, ymin), (xmax, ymax) = component.dbbox_bounds(layer)
    assert (xmin, ymin, xmax, ymax) == pytest.approx(expected)


def _check_ports(
    component: gf.Component,
    ports: dict[str, tuple[tuple[float, float], float, float]],
    *,
    port_layer: tuple[int, int] = (1, 0),
) -> None:
    """Check signal port names, locations, orientations, widths, and types."""
    assert set(component.ports.names()) == set(ports)
    assert len(component.ports) == len(ports)
    for name, (center, orientation, width) in ports.items():
        port = component.ports[name]
        assert port.center == pytest.approx(center)
        assert port.orientation == pytest.approx(orientation)
        assert port.width == pytest.approx(width)
        assert tuple(port.layer) == port_layer
        assert port.domain == "electrical"
        assert port.port_type == "electrical"


def _check_interdigital(
    component: gf.Component,
    *,
    metal_layer,
    etch_layer,
    draw_area: float,
    etch_area: float,
    draw_bounds: tuple[float, float, float, float],
    etch_bounds: tuple[float, float, float, float],
    ports: dict[str, tuple[tuple[float, float], float, float]],
    port_layer: tuple[int, int] = (1, 0),
) -> None:
    """Check an interdigital capacitor's layers, bounds, and ports."""
    geometry = _flattened(component)
    assert geometry.area(metal_layer) == pytest.approx(draw_area)
    assert geometry.area(etch_layer) == pytest.approx(etch_area)
    assert geometry.area(LAYER.WG) == pytest.approx(0.0)
    _check_bounds(geometry, metal_layer, draw_bounds)
    _check_bounds(geometry, etch_layer, etch_bounds)
    _check_ports(component, ports, port_layer=port_layer)


def _check_plate_capacitor(
    component: gf.Component,
    *,
    draw_area: float,
    etch_area: float,
    coupling_area: float,
    draw_bounds: tuple[float, float, float, float],
    etch_bounds: tuple[float, float, float, float],
    coupling_bounds: tuple[float, float, float, float],
    ports: dict[str, tuple[tuple[float, float], float, float]],
) -> None:
    """Check a plate capacitor's frame, etch, coupling marker, and ports."""
    geometry = _flattened(component)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(draw_area)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(etch_area)
    assert geometry.area(LAYER.COUPLING) == pytest.approx(coupling_area)
    assert geometry.area(LAYER.WG) == pytest.approx(0.0)
    _check_bounds(geometry, LAYER.M1_DRAW, draw_bounds)
    _check_bounds(geometry, LAYER.M1_ETCH, etch_bounds)
    _check_bounds(geometry, LAYER.COUPLING, coupling_bounds)
    _check_ports(component, ports)


def test_interdigital_capacitor_defaults() -> None:
    """Check default interdigital capacitor geometry and signal ports."""
    component = interdigital_capacitor()
    _check_interdigital(
        component,
        metal_layer=LAYER.M1_DRAW,
        etch_layer=LAYER.M1_ETCH,
        draw_area=700.0,
        etch_area=380.0,
        draw_bounds=(-18.0, -13.0, 18.0, 13.0),
        etch_bounds=(-18.0, -15.0, 18.0, 15.0),
        ports={
            "o1": ((-18.0, 0.0), 180.0, 10.0),
            "o2": ((18.0, 0.0), 0.0, 10.0),
        },
    )
    assert set(component.settings) == {
        "fingers",
        "finger_length",
        "finger_gap",
        "thickness",
        "layer_metal",
        "etch_layer",
        "etch_bbox_margin",
        "cross_section",
    }
    assert component.settings["fingers"] == 4
    assert component.settings["finger_length"] == pytest.approx(20.0)


def test_interdigital_capacitor_custom() -> None:
    """Check a custom interdigital capacitor with custom layers and CPW."""
    component = interdigital_capacitor(
        fingers=3,
        finger_length=15.0,
        finger_gap=3.0,
        thickness=4.0,
        layer_metal=(2, 0),
        etch_layer=(2, 1),
        etch_bbox_margin=1.5,
        cross_section=coplanar_waveguide(width=8.0, gap=5.0),
    )
    _check_interdigital(
        component,
        metal_layer=LAYER.M2_DRAW,
        etch_layer=LAYER.M2_ETCH,
        draw_area=348.0,
        etch_area=261.0,
        draw_bounds=(-14.5, -9.0, 14.5, 9.0),
        etch_bounds=(-14.5, -10.5, 14.5, 10.5),
        ports={
            "o1": ((-14.5, 0.0), 180.0, 8.0),
            "o2": ((14.5, 0.0), 0.0, 8.0),
        },
    )
    assert component.settings["fingers"] == 3
    assert component.settings["thickness"] == pytest.approx(4.0)


def test_interdigital_capacitor_m2_layers() -> None:
    """Check the interdigital capacitor draws and ports on M2 only."""
    component = interdigital_capacitor(
        layer_metal=LAYER.M2_DRAW,
        etch_layer=LAYER.M2_ETCH,
        cross_section=cells.cpw(
            waveguide_layer=LAYER.M2_DRAW,
            etch_layer=LAYER.M2_ETCH,
        ),
    )
    _check_interdigital(
        component,
        metal_layer=LAYER.M2_DRAW,
        etch_layer=LAYER.M2_ETCH,
        draw_area=700.0,
        etch_area=380.0,
        draw_bounds=(-18.0, -13.0, 18.0, 13.0),
        etch_bounds=(-18.0, -15.0, 18.0, 15.0),
        ports={
            "o1": ((-18.0, 0.0), 180.0, 10.0),
            "o2": ((18.0, 0.0), 0.0, 10.0),
        },
        port_layer=(2, 0),
    )
    geometry = _flattened(component)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(0.0)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(0.0)


def test_interdigital_capacitor_half_defaults() -> None:
    """Check default single-sided interdigital capacitor geometry and port."""
    component = interdigital_capacitor_half()
    _check_interdigital(
        component,
        metal_layer=LAYER.M1_DRAW,
        etch_layer=LAYER.M1_ETCH,
        draw_area=350.0,
        etch_area=520.0,
        draw_bounds=(-14.5, -13.0, 12.5, 13.0),
        etch_bounds=(-14.5, -15.0, 14.5, 15.0),
        ports={"o1": ((-14.5, 0.0), 180.0, 10.0)},
    )
    assert set(component.settings) == {
        "fingers",
        "finger_length",
        "finger_gap",
        "thickness",
        "layer_metal",
        "etch_layer",
        "etch_bbox_margin",
        "cross_section",
    }


def test_interdigital_capacitor_half_custom() -> None:
    """Check a custom single-sided interdigital capacitor."""
    component = interdigital_capacitor_half(
        fingers=3,
        finger_length=15.0,
        finger_gap=3.0,
        thickness=4.0,
        layer_metal=(2, 0),
        etch_layer=(2, 1),
        etch_bbox_margin=1.5,
        cross_section=coplanar_waveguide(width=8.0, gap=5.0),
    )
    _check_interdigital(
        component,
        metal_layer=LAYER.M2_DRAW,
        etch_layer=LAYER.M2_ETCH,
        draw_area=204.0,
        etch_area=258.0,
        draw_bounds=(-11.0, -9.0, 9.5, 9.0),
        etch_bounds=(-11.0, -10.5, 11.0, 10.5),
        ports={"o1": ((-11.0, 0.0), 180.0, 8.0)},
    )
    assert component.settings["fingers"] == 3


def test_interdigital_capacitor_half_m2_layers() -> None:
    """Check the single-sided interdigital capacitor draws and ports on M2 only."""
    component = interdigital_capacitor_half(
        layer_metal=LAYER.M2_DRAW,
        etch_layer=LAYER.M2_ETCH,
        cross_section=cells.cpw(
            waveguide_layer=LAYER.M2_DRAW,
            etch_layer=LAYER.M2_ETCH,
        ),
    )
    _check_interdigital(
        component,
        metal_layer=LAYER.M2_DRAW,
        etch_layer=LAYER.M2_ETCH,
        draw_area=350.0,
        etch_area=520.0,
        draw_bounds=(-14.5, -13.0, 12.5, 13.0),
        etch_bounds=(-14.5, -15.0, 14.5, 15.0),
        ports={"o1": ((-14.5, 0.0), 180.0, 10.0)},
        port_layer=(2, 0),
    )
    geometry = _flattened(component)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(0.0)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(0.0)


def test_plate_capacitor_defaults() -> None:
    """Check default plate capacitor frame, etch, marker, and ports."""
    component = plate_capacitor()
    _check_plate_capacitor(
        component,
        draw_area=23330.0,
        etch_area=3460.0,
        coupling_area=560.0,
        draw_bounds=(-62.0, -95.0, 79.0, 95.0),
        etch_bounds=(-17.0, -50.0, 34.0, 50.0),
        coupling_bounds=(5.0, -40.0, 12.0, 40.0),
        ports={
            "o1": ((-7.0, 0.0), 180.0, 10.0),
            "o2": ((24.0, 0.0), 0.0, 10.0),
        },
    )
    assert set(component.settings) == {"length", "width", "gap", "offset"}
    assert component.settings["length"] == pytest.approx(80.0)
    assert component.settings["offset"] == pytest.approx(0.0)


def test_plate_capacitor_custom() -> None:
    """Check a custom plate capacitor with an offset second pad."""
    component = plate_capacitor(length=40.0, width=8.0, gap=5.0, offset=3.0)
    _check_plate_capacitor(
        component,
        draw_area=18500.0,
        etch_area=2155.0,
        coupling_area=215.0,
        draw_bounds=(-61.0, -75.0, 74.0, 78.0),
        etch_bounds=(-16.0, -30.0, 29.0, 33.0),
        coupling_bounds=(4.0, -20.0, 9.0, 23.0),
        ports={
            "o1": ((-6.0, 0.0), 180.0, 10.0),
            "o2": ((19.0, 3.0), 0.0, 10.0),
        },
    )
    assert component.settings["length"] == pytest.approx(40.0)
    assert component.settings["width"] == pytest.approx(8.0)
    assert component.settings["gap"] == pytest.approx(5.0)
    assert component.settings["offset"] == pytest.approx(3.0)
