"""Geometry and port tests for the QPDK v10 line cells."""

import gdsfactory as gf
import pytest

from qpdk import LAYER
from qpdk.cells import coplanar_waveguide, nxn, open, rectangle, short, tee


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
    layer: tuple[int, int],
) -> None:
    """Check a signal port's geometry, layer and electrical domain."""
    assert port.center == pytest.approx(center)
    assert port.orientation % 360 == pytest.approx(orientation % 360)
    assert port.width == pytest.approx(width)
    assert tuple(port.layer) == layer
    assert port.domain == "electrical"
    assert port.port_type == "electrical"


def _check_rectangle(
    component: gf.Component,
    *,
    size: tuple[float, float],
    layer: str,
    layer_tuple: tuple[int, int],
    centered: bool,
) -> None:
    """Check rectangle geometry, edge ports and settings."""
    width, height = size
    geometry = _flattened(component)
    assert geometry.area(layer_tuple) == pytest.approx(width * height)
    xmin = -width / 2 if centered else 0.0
    ymin = -height / 2 if centered else 0.0
    assert _bounds(geometry, layer_tuple) == pytest.approx((
        xmin,
        ymin,
        xmin + width,
        ymin + height,
    ))

    assert set(component.ports.names()) == {"e1", "e2", "e3", "e4"}
    assert len(component.ports) == 4
    _check_signal_port(
        component.ports["e1"],
        center=(xmin, ymin + height / 2),
        orientation=180,
        width=height,
        layer=layer_tuple,
    )
    _check_signal_port(
        component.ports["e2"],
        center=(xmin + width / 2, ymin + height),
        orientation=90,
        width=width,
        layer=layer_tuple,
    )
    _check_signal_port(
        component.ports["e3"],
        center=(xmin + width, ymin + height / 2),
        orientation=0,
        width=height,
        layer=layer_tuple,
    )
    _check_signal_port(
        component.ports["e4"],
        center=(xmin + width / 2, ymin),
        orientation=270,
        width=width,
        layer=layer_tuple,
    )

    assert set(component.settings) == {
        "size",
        "layer",
        "centered",
        "port_type",
        "port_orientations",
    }
    assert tuple(component.settings["size"]) == pytest.approx(size)
    assert component.settings["layer"] == layer
    assert component.settings["centered"] == centered
    assert component.settings["port_type"] == "electrical"
    assert tuple(component.settings["port_orientations"]) == (180, 90, 0, -90)


def _check_tee(component: gf.Component, *, width: float, gap: float) -> None:
    """Check tee geometry, three signal ports and settings."""
    geometry = _flattened(component)
    reach = width / 2 + gap
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(
        width * width + 3 * width * gap
    )
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(4 * gap * gap + width * gap)
    assert geometry.area(LAYER.WG) == pytest.approx(3 * width * gap)
    assert _bounds(geometry, LAYER.M1_DRAW) == pytest.approx((
        -reach,
        -width / 2,
        reach,
        reach,
    ))
    assert _bounds(geometry, LAYER.M1_ETCH) == pytest.approx((
        -reach,
        -reach,
        reach,
        reach,
    ))
    assert _bounds(geometry, LAYER.WG) == pytest.approx((
        -reach,
        -width / 2,
        reach,
        reach,
    ))

    assert set(component.ports.names()) == {"o1", "o2", "o3"}
    assert len(component.ports) == 3
    _check_signal_port(
        component.ports["o1"],
        center=(-reach, 0.0),
        orientation=180,
        width=width,
        layer=(1, 0),
    )
    _check_signal_port(
        component.ports["o2"],
        center=(0.0, reach),
        orientation=90,
        width=width,
        layer=(1, 0),
    )
    _check_signal_port(
        component.ports["o3"],
        center=(reach, 0.0),
        orientation=0,
        width=width,
        layer=(1, 0),
    )
    assert set(component.settings) == {"cross_section"}


def test_rectangle_defaults() -> None:
    """Check the default rectangle geometry, ports and settings."""
    _check_rectangle(
        rectangle(),
        size=(4.0, 2.0),
        layer="M1_DRAW",
        layer_tuple=(1, 0),
        centered=False,
    )


def test_rectangle_custom() -> None:
    """Check a centered rectangle on a custom layer."""
    _check_rectangle(
        rectangle(size=(6.0, 3.0), layer="M2_DRAW", centered=True),
        size=(6.0, 3.0),
        layer="M2_DRAW",
        layer_tuple=(2, 0),
        centered=True,
    )


def test_open_and_short_defaults() -> None:
    """Check the layout-free open and short cells and their electrical ports."""
    for factory in (open, short):
        component = factory()
        geometry = _flattened(component)
        assert geometry.area(LAYER.M1_DRAW) == pytest.approx(0.0)
        assert set(component.ports.names()) == {"o1"}
        assert len(component.ports) == 1
        _check_signal_port(
            component.ports["o1"],
            center=(0.0, 0.0),
            orientation=180,
            width=10.0,
            layer=(1, 0),
        )
        assert set(component.settings) == set()


def test_nxn_defaults() -> None:
    """Check the default nxn geometry, ports and settings."""
    component = nxn()
    geometry = _flattened(component)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(100.0)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(0.0)
    assert _bounds(geometry, LAYER.M1_DRAW) == pytest.approx((0.0, 0.0, 10.0, 10.0))

    assert set(component.ports.names()) == {"o1", "o2", "o3", "o4"}
    assert len(component.ports) == 4
    for name, center, orientation in (
        ("o1", (0.0, 5.0), 180),
        ("o2", (5.0, 10.0), 90),
        ("o3", (10.0, 5.0), 0),
        ("o4", (5.0, 0.0), 270),
    ):
        _check_signal_port(
            component.ports[name],
            center=center,
            orientation=orientation,
            width=10.0,
            layer=(1, 0),
        )

    assert set(component.settings) == {
        "xsize",
        "ysize",
        "wg_width",
        "layer",
        "wg_margin",
        "north",
        "east",
        "south",
        "west",
        "cross_section",
    }
    assert component.settings["xsize"] == pytest.approx(10.0)
    assert component.settings["ysize"] == pytest.approx(10.0)
    assert component.settings["wg_width"] == pytest.approx(10.0)
    assert component.settings["wg_margin"] == pytest.approx(0.0)
    assert component.settings["north"] == 1
    assert component.settings["east"] == 1
    assert component.settings["south"] == 1
    assert component.settings["west"] == 1


def test_nxn_custom() -> None:
    """Check a custom nxn with several ports per side."""
    component = nxn(
        xsize=20.0,
        ysize=12.0,
        wg_width=4.0,
        layer="M2_DRAW",
        wg_margin=2.0,
        north=2,
        east=2,
        south=2,
        west=2,
    )
    geometry = _flattened(component)
    assert geometry.area((2, 0)) == pytest.approx(240.0)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(0.0)
    assert _bounds(geometry, (2, 0)) == pytest.approx((0.0, 0.0, 20.0, 12.0))

    assert set(component.ports.names()) == {f"o{i}" for i in range(1, 9)}
    assert len(component.ports) == 8
    expected = {
        "o1": ((0.0, 4.0), 180),
        "o2": ((0.0, 8.0), 180),
        "o3": ((4.0, 12.0), 90),
        "o4": ((16.0, 12.0), 90),
        "o5": ((20.0, 8.0), 0),
        "o6": ((20.0, 4.0), 0),
        "o7": ((16.0, 0.0), 270),
        "o8": ((4.0, 0.0), 270),
    }
    for name, (center, orientation) in expected.items():
        _check_signal_port(
            component.ports[name],
            center=center,
            orientation=orientation,
            width=4.0,
            layer=(2, 0),
        )
    assert component.settings["layer"] == "M2_DRAW"


def test_tee_defaults() -> None:
    """Check the default tee geometry, ports and settings."""
    _check_tee(tee(), width=10.0, gap=6.0)


def test_tee_custom() -> None:
    """Check a tee built on a custom coplanar waveguide."""
    _check_tee(
        tee(cross_section=coplanar_waveguide(width=6.0, gap=4.0)),
        width=6.0,
        gap=4.0,
    )
