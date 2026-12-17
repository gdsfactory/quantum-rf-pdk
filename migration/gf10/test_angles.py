"""Geometry, mask, port, and connection tests for the QPDK v10 all-angle cells."""

from __future__ import annotations

import inspect
import math

import gdsfactory as gf
import pytest

import qpdk
from qpdk import LAYER, PDK, cells

coplanar_waveguide = cells.coplanar_waveguide
straight_all_angle = cells.straight_all_angle
bend_euler_all_angle = cells.bend_euler_all_angle
bend_circular_all_angle = cells.bend_circular_all_angle

_STRAIGHT_PARAMS = {"length", "npoints", "cross_section"}
_EULER_PARAMS = {
    "radius",
    "angle",
    "p",
    "with_arc_floorplan",
    "npoints",
    "layer",
    "cross_section",
    "allow_min_radius_violation",
}
_CIRCULAR_PARAMS = {
    "radius",
    "angle",
    "npoints",
    "layer",
    "cross_section",
    "allow_min_radius_violation",
}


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


def _check_signal_port(
    port: gf.Port,
    *,
    center: tuple[float, float],
    orientation: float,
    width: float,
    layer: tuple[int, int] = (1, 0),
) -> None:
    """Check a signal port's geometry, layer and electrical domain."""
    assert port.center == pytest.approx(center)
    assert port.orientation % 360 == pytest.approx(orientation % 360)
    assert port.width == pytest.approx(width)
    assert tuple(port.layer) == layer
    assert port.domain == "electrical"
    assert port.port_type == "electrical"


def _check_masks(
    geometry: gf.Component,
    *,
    length: float,
    width: float = 10.0,
    gap: float = 6.0,
    rel: float = 1e-4,
) -> None:
    """Check the draw, etch and waveguide band areas along the path."""
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(width * length, rel=rel)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(2 * gap * length, rel=rel)
    assert geometry.area(LAYER.WG) == pytest.approx(width * length, rel=rel)


def _check_straight(
    component: gf.Component,
    *,
    length: float,
    width: float = 10.0,
    gap: float = 6.0,
) -> None:
    """Check straight_all_angle geometry, masks, ports and leaf hierarchy."""
    geometry = _flattened(component)
    _check_masks(geometry, length=length, width=width, gap=gap)
    assert _bounds(geometry, LAYER.M1_DRAW) == pytest.approx((
        0.0,
        -width / 2,
        length,
        width / 2,
    ))
    assert _bounds(geometry, LAYER.M1_ETCH) == pytest.approx((
        0.0,
        -(width / 2 + gap),
        length,
        width / 2 + gap,
    ))
    assert set(component.ports.names()) == {"o1", "o2"}
    _check_signal_port(
        component.ports["o1"],
        center=(0.0, 0.0),
        orientation=180.0,
        width=width,
    )
    _check_signal_port(
        component.ports["o2"],
        center=(length, 0.0),
        orientation=0.0,
        width=width,
    )
    assert len(component.insts) == 0


def test_public_names() -> None:
    """Check the all-angle factories through qpdk.cells and PDK.cells."""
    assert qpdk.cells is cells
    for name, factory, tags in (
        ("straight_all_angle", straight_all_angle, {"waveguides"}),
        (
            "bend_euler_all_angle",
            bend_euler_all_angle,
            {"waveguides", "bend", "euler"},
        ),
        (
            "bend_circular_all_angle",
            bend_circular_all_angle,
            {"waveguides", "bend", "circular"},
        ),
    ):
        assert getattr(cells, name) is factory
        assert PDK.cells[name] is factory
        assert factory.__name__ == name
        assert factory.cell_name == f"qpdk.cells._all_angle.{name}"
        assert set(factory.tags) == tags


def test_v9_parameters() -> None:
    """Check the v9 parameter sets, defaults and the absence of width."""
    straight = inspect.signature(straight_all_angle).parameters
    assert set(straight) == _STRAIGHT_PARAMS
    assert straight["length"].default == pytest.approx(10.0)
    assert straight["npoints"].default == 2
    assert straight["cross_section"].default is cells.cpw

    euler = inspect.signature(bend_euler_all_angle).parameters
    assert set(euler) == _EULER_PARAMS
    assert euler["radius"].default is None
    assert euler["angle"].default == pytest.approx(90.0)
    assert euler["p"].default == pytest.approx(0.5)
    assert euler["with_arc_floorplan"].default is True
    assert euler["npoints"].default is None
    assert euler["layer"].default is None
    assert euler["cross_section"].default is cells.cpw
    assert euler["allow_min_radius_violation"].default is True

    circular = inspect.signature(bend_circular_all_angle).parameters
    assert set(circular) == _CIRCULAR_PARAMS
    assert circular["radius"].default == pytest.approx(100.0)
    assert circular["angle"].default == pytest.approx(90.0)
    assert circular["npoints"].default is None
    assert circular["layer"].default is None
    assert circular["cross_section"].default is cells.cpw
    assert circular["allow_min_radius_violation"].default is True


def test_straight_all_angle_defaults() -> None:
    """Check the default straight geometry, masks, ports and settings."""
    component = straight_all_angle()
    _check_straight(component, length=10.0)
    assert set(component.settings) == _STRAIGHT_PARAMS
    assert component.settings["length"] == pytest.approx(10.0)
    assert component.settings["npoints"] == 2
    assert component.off_grid is False


def test_straight_all_angle_custom() -> None:
    """Check a custom length, sampling and CPW cross-section."""
    xs = coplanar_waveguide(width=8.0, gap=5.0)
    _check_straight(
        straight_all_angle(length=25.0, npoints=3, cross_section=xs),
        length=25.0,
        width=8.0,
        gap=5.0,
    )


def test_straight_all_angle_cross_section_specs() -> None:
    """Check string, dict and custom-layer cross-section specifications."""
    for spec in ("cpw", "coplanar_waveguide"):
        _check_straight(
            straight_all_angle(length=7.0, cross_section=spec),
            length=7.0,
        )

    dict_spec = {
        "cross_section": "cpw",
        "settings": {"width": 8.0, "gap": 5.0},
    }
    _check_straight(
        straight_all_angle(length=9.0, cross_section=dict_spec),
        length=9.0,
        width=8.0,
        gap=5.0,
    )

    xs_m2 = coplanar_waveguide(
        width=8.0,
        gap=5.0,
        waveguide_layer=LAYER.M2_DRAW,
        etch_layer=LAYER.M2_ETCH,
    )
    component = straight_all_angle(length=12.0, cross_section=xs_m2)
    geometry = _flattened(component)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(0.0)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(0.0)
    assert geometry.area(LAYER.M2_DRAW) == pytest.approx(96.0)
    assert geometry.area(LAYER.M2_ETCH) == pytest.approx(120.0)
    assert geometry.area(LAYER.WG) == pytest.approx(96.0)
    _check_signal_port(
        component.ports["o1"],
        center=(0.0, 0.0),
        orientation=180.0,
        width=8.0,
        layer=(2, 0),
    )


def test_bend_euler_all_angle_defaults() -> None:
    """Check the default Euler bend geometry, masks, ports and settings."""
    component = bend_euler_all_angle()
    geometry = _flattened(component)
    expected_length = 166.369
    _check_masks(geometry, length=expected_length, rel=1e-3)
    assert _bounds(geometry, LAYER.M1_DRAW) == pytest.approx(
        (0.0, -5.0, 105.0, 100.0), abs=1e-3
    )
    assert _bounds(geometry, LAYER.M1_ETCH) == pytest.approx(
        (0.0, -11.0, 111.0, 100.0), abs=1e-3
    )
    _check_signal_port(
        component.ports["o1"],
        center=(0.0, 0.0),
        orientation=180.0,
        width=10.0,
    )
    _check_signal_port(
        component.ports["o2"],
        center=(100.0, 100.0),
        orientation=90.0,
        width=10.0,
    )
    assert len(component.insts) == 0
    assert set(component.settings) == _EULER_PARAMS
    assert component.settings["radius"] is None
    assert component.settings["angle"] == pytest.approx(90.0)
    assert component.settings["p"] == pytest.approx(0.5)
    assert component.settings["with_arc_floorplan"] is True
    assert component.settings["npoints"] is None


def test_bend_euler_all_angle_arbitrary_angle() -> None:
    """Check an arbitrary-angle Euler bend keeps its exact port angle."""
    angle = 37.0
    xs = coplanar_waveguide(width=8.0, gap=5.0)
    kwargs = {
        "radius": 80.0,
        "angle": angle,
        "p": 0.25,
        "with_arc_floorplan": False,
        "npoints": 360,
    }
    component = bend_euler_all_angle(cross_section=xs, **kwargs)
    reference = cells.bend_euler(cross_section=xs, **kwargs)
    geometry = _flattened(component)
    length = reference.info["length"]
    _check_masks(geometry, length=length, width=8.0, gap=5.0, rel=1e-3)
    _check_signal_port(
        component.ports["o1"],
        center=(0.0, 0.0),
        orientation=180.0,
        width=8.0,
    )
    o2 = component.ports["o2"]
    assert o2.center == pytest.approx(reference.ports["o2"].center, abs=1e-3)
    _check_signal_port(o2, center=o2.center, orientation=angle, width=8.0)
    assert len(component.insts) == 0
    assert component.off_grid is True
    assert component.settings["angle"] == pytest.approx(angle)
    assert component.settings["radius"] == pytest.approx(80.0)


def test_bend_circular_all_angle_defaults() -> None:
    """Check the default circular bend geometry, masks, ports and settings."""
    component = bend_circular_all_angle()
    geometry = _flattened(component)
    length = math.pi * 100.0 / 2.0
    _check_masks(geometry, length=length)
    assert _bounds(geometry, LAYER.M1_DRAW) == pytest.approx((0.0, -5.0, 105.0, 100.0))
    assert _bounds(geometry, LAYER.M1_ETCH) == pytest.approx((
        0.0,
        -11.0,
        111.0,
        100.0,
    ))
    _check_signal_port(
        component.ports["o1"],
        center=(0.0, 0.0),
        orientation=180.0,
        width=10.0,
    )
    _check_signal_port(
        component.ports["o2"],
        center=(100.0, 100.0),
        orientation=90.0,
        width=10.0,
    )
    assert len(component.insts) == 0
    assert set(component.settings) == _CIRCULAR_PARAMS
    assert component.settings["radius"] == pytest.approx(100.0)
    assert component.settings["angle"] == pytest.approx(90.0)
    assert component.settings["npoints"] is None


def test_bend_circular_all_angle_arbitrary_angles() -> None:
    """Check arbitrary positive and negative circular bend angles and ports."""
    xs = coplanar_waveguide(width=8.0, gap=5.0)
    for angle in (37.0, -53.0):
        radius = 64.0
        component = bend_circular_all_angle(
            radius=radius,
            angle=angle,
            cross_section=xs,
        )
        geometry = _flattened(component)
        length = radius * abs(math.radians(angle))
        _check_masks(geometry, length=length, width=8.0, gap=5.0)
        _check_signal_port(
            component.ports["o1"],
            center=(0.0, 0.0),
            orientation=180.0,
            width=8.0,
        )
        radians = math.radians(angle)
        sign = 1.0 if angle >= 0 else -1.0
        _check_signal_port(
            component.ports["o2"],
            center=(
                radius * sign * math.sin(radians),
                radius * sign * (1.0 - math.cos(radians)),
            ),
            orientation=angle,
            width=8.0,
        )
        assert component.off_grid is True


@pytest.mark.parametrize("factory", [bend_euler_all_angle, bend_circular_all_angle])
def test_bend_layer_override(factory) -> None:
    """Check a layer override moves only the core band and its ports."""
    component = factory(angle=90.0, radius=100.0, layer="M2_DRAW")
    geometry = _flattened(component)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(0.0)
    assert geometry.area(LAYER.M2_DRAW) > 0.0
    length = geometry.area(LAYER.M2_DRAW) / 10.0
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(12.0 * length, rel=1e-4)
    assert geometry.area(LAYER.WG) == pytest.approx(10.0 * length, rel=1e-4)
    for name in ("o1", "o2"):
        port = component.ports[name]
        assert tuple(port.layer) == (2, 0)
        assert port.domain == "electrical"
    assert component.settings["layer"] == "M2_DRAW"


def test_connect_chain_at_variable_angles() -> None:
    """Check variable-angle connections keep exact joints and hierarchy."""
    angle = 37.0
    bend_cell = bend_euler_all_angle(angle=angle)
    component = gf.Component()
    first = component.add_ref(straight_all_angle(length=20.0))
    bend = component.add_ref(bend_cell)
    bend.connect("o1", first.ports["o2"])
    last = component.add_ref(straight_all_angle(length=15.0))
    last.connect("o1", bend.ports["o2"])
    component.add_port("o1", port=first.ports["o1"])
    component.add_port("o2", port=last.ports["o2"])

    assert len(component.insts) == 3
    assert component.off_grid is True
    assert bend.ports["o1"].center == pytest.approx(first.ports["o2"].center)
    assert (
        bend.ports["o1"].orientation - first.ports["o2"].orientation
    ) % 360 == pytest.approx(180.0)
    assert last.ports["o1"].center == pytest.approx(bend.ports["o2"].center)
    assert (
        last.ports["o1"].orientation - bend.ports["o2"].orientation
    ) % 360 == pytest.approx(180.0)

    radians = math.radians(angle)
    joint = bend.ports["o2"].center
    expected = (
        joint[0] + 15.0 * math.cos(radians),
        joint[1] + 15.0 * math.sin(radians),
    )
    _check_signal_port(
        component.ports["o2"],
        center=expected,
        orientation=angle,
        width=10.0,
    )


@pytest.mark.parametrize("angle", [37.0, -53.0])
def test_connect_circular_bend_at_variable_angle(angle: float) -> None:
    """Check circular bends connect exactly at positive and negative angles."""
    component = gf.Component()
    first = component.add_ref(straight_all_angle(length=12.0))
    bend = component.add_ref(bend_circular_all_angle(angle=angle, radius=100.0))
    bend.connect("o1", first.ports["o2"])
    last = component.add_ref(straight_all_angle(length=8.0))
    last.connect("o1", bend.ports["o2"])
    component.add_port("o1", port=first.ports["o1"])
    component.add_port("o2", port=last.ports["o2"])

    assert len(component.insts) == 3
    assert component.off_grid is True
    assert bend.ports["o1"].center == pytest.approx(first.ports["o2"].center)
    assert last.ports["o1"].center == pytest.approx(bend.ports["o2"].center)
    assert (
        last.ports["o1"].orientation - bend.ports["o2"].orientation
    ) % 360 == pytest.approx(180.0)

    radians = math.radians(angle)
    joint = bend.ports["o2"].center
    expected = (
        joint[0] + 8.0 * math.cos(radians),
        joint[1] + 8.0 * math.sin(radians),
    )
    _check_signal_port(
        component.ports["o2"],
        center=expected,
        orientation=angle,
        width=10.0,
    )
