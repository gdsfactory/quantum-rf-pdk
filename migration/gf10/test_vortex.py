"""Geometry, port, metadata, and validation tests for the v10 vortex cells."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import gdsfactory as gf
import numpy as np
import pytest

import qpdk
from qpdk import PDK, cells, tech

cpw_bulge = cells.cpw_bulge
neck_termination = cells.neck_termination
resonator_half_wave_bulge = cells.resonator_half_wave_bulge
resonator_quarter_wave_neck = cells.resonator_quarter_wave_neck
vortex_trapping_threshold = cells.vortex_trapping_threshold

_FLUX_QUANTUM = 2.067833848e-15
M1_DRAW = (1, 0)
M1_ETCH = (1, 1)
M2_DRAW = (2, 0)
M2_ETCH = (2, 1)
WG = (102, 0)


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


def _point_in_polygon(
    point: tuple[float, float], polygon: Sequence[Sequence[float]]
) -> bool:
    """Return whether a point lies inside a polygon by ray casting."""
    x, y = point
    inside = False
    previous = polygon[-1]
    for current in polygon:
        x0, y0 = previous
        x1, y1 = current
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            inside = not inside
        previous = current
    return inside


def _contains(
    geometry: gf.Component, layer: tuple[int, int], point: tuple[float, float]
) -> bool:
    """Return whether a flattened component covers a point on a layer."""
    polygons = geometry.get_polygons(merge=True, by="tuple").get(layer, [])
    return any(_point_in_polygon(point, polygon) for polygon in polygons)


def _polygon_area(polygon: Sequence[Sequence[float]]) -> float:
    """Return the area of one polygon with the shoelace formula."""
    points = np.asarray(polygon, dtype=float)
    x = points[:, 0]
    y = points[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _check_signal_port(
    port: gf.Port,
    *,
    center: tuple[float, float],
    orientation: float,
    width: float,
    layer: tuple[int, int],
    tolerance: float = 0.01,
) -> None:
    """Check an electrical signal port's geometry, layer, and domain."""
    assert port.center == pytest.approx(center, abs=tolerance)
    assert port.orientation % 360 == pytest.approx(orientation % 360, abs=1e-6)
    assert port.width == pytest.approx(width)
    assert tuple(port.layer) == layer
    assert port.domain == "electrical"
    assert port.port_type == "electrical"


def test_public_exports() -> None:
    """Check the vortex cells and threshold helper through public qpdk modules."""
    assert qpdk.cells is cells
    assert qpdk.tech is tech
    for name in (
        "cpw_bulge",
        "neck_termination",
        "resonator_half_wave_bulge",
        "resonator_quarter_wave_neck",
    ):
        factory = getattr(cells, name)
        assert getattr(tech, name) is factory
        assert PDK.cells[name] is factory
    assert cells.vortex_trapping_threshold is vortex_trapping_threshold
    assert tech.vortex_trapping_threshold is vortex_trapping_threshold
    assert cells.cpw_bulge is cpw_bulge
    assert cells.neck_termination is neck_termination
    assert cells.resonator_half_wave_bulge is resonator_half_wave_bulge
    assert cells.resonator_quarter_wave_neck is resonator_quarter_wave_neck


def test_trapping_threshold_kuit_value() -> None:
    """A 2 µm strip traps above about 0.85 mT for the Kuit prefactor."""
    assert vortex_trapping_threshold(2) == pytest.approx(1.65 * _FLUX_QUANTUM / 4e-12)
    assert vortex_trapping_threshold(2) == pytest.approx(0.853e-3, rel=1e-3)


def test_trapping_threshold_scales_as_inverse_width_squared() -> None:
    """Doubling the width quarters the threshold."""
    assert vortex_trapping_threshold(4) == pytest.approx(
        vortex_trapping_threshold(2) / 4
    )


@pytest.mark.parametrize(
    ("width", "prefactor"), [(0, 1.65), (-1, 1.65), (2, 0), (2, -1)]
)
def test_trapping_threshold_invalid_arguments_raise(
    width: float, prefactor: float
) -> None:
    """Non-positive arguments are rejected."""
    with pytest.raises(ValueError, match="must be positive"):
        vortex_trapping_threshold(width, prefactor)


def test_neck_termination_defaults() -> None:
    """Check the neck termination port, metadata, settings, and hierarchy."""
    component = neck_termination()
    assert set(component.ports.names()) == {"o1"}
    _check_signal_port(
        component.ports["o1"],
        center=(0.0, 0.0),
        orientation=180.0,
        width=10.0,
        layer=M1_DRAW,
    )
    assert component.info["taper_length"] == pytest.approx(100.0)
    assert component.info["taper_shape"] == "linear"
    assert component.info["neck_width"] == pytest.approx(2.0)
    assert component.info["neck_length"] == pytest.approx(325.0)
    assert component.info["window_width"] == pytest.approx(380.0)
    assert component.info["window_length"] == pytest.approx(425.0)
    assert component.info["neck_trapping_threshold"] == pytest.approx(
        vortex_trapping_threshold(2.0)
    )
    assert set(component.settings) == {
        "cross_section",
        "taper_length",
        "taper_shape",
        "neck_width",
        "neck_length",
        "window_width",
        "trap_hole_rows",
        "trap_hole_size",
        "trap_hole_pitch",
        "trap_hole_offset",
        "trap_hole_keepout",
    }
    assert component.settings["taper_shape"] == "linear"
    assert not component.has_bare_children


def test_neck_termination_masks_without_holes() -> None:
    """Check the linear taper conductor and window masks without trap holes."""
    component = neck_termination(trap_hole_rows=0)
    geometry = _flattened(component)

    assert set(geometry.get_polygons(by="tuple")) == {M1_DRAW, M1_ETCH, WG}
    assert geometry.area(M1_DRAW) == pytest.approx(1250.0)
    assert geometry.area(WG) == pytest.approx(1250.0)
    assert geometry.area(M1_ETCH) == pytest.approx(425.0 * 380.0)
    assert _bounds(geometry, M1_DRAW) == pytest.approx((0.0, -5.0, 425.0, 5.0))
    assert _bounds(geometry, M1_ETCH) == pytest.approx((0.0, -190.0, 425.0, 190.0))
    assert _contains(geometry, M1_DRAW, (0.5, 0.0))
    assert _contains(geometry, M1_DRAW, (424.5, 0.9))
    assert not _contains(geometry, M1_DRAW, (424.5, 1.1))
    assert _contains(geometry, M1_ETCH, (200.0, 10.0))


def test_neck_termination_smooth_taper_preserves_bounds_and_metadata() -> None:
    """The smooth raised-cosine taper changes the outline but keeps metadata."""
    linear = neck_termination(trap_hole_rows=0)
    smooth_component = neck_termination(taper_shape="smooth", trap_hole_rows=0)
    smooth = _flattened(smooth_component)
    linear_geometry = _flattened(linear)

    assert smooth_component.info["taper_shape"] == "smooth"
    assert smooth_component.info["taper_length"] == pytest.approx(100.0)
    assert smooth_component.settings["taper_shape"] == "smooth"
    assert smooth_component.settings["taper_length"] == pytest.approx(100.0)
    assert smooth.area(M1_ETCH) == pytest.approx(linear_geometry.area(M1_ETCH))
    assert smooth.area(M1_DRAW) == pytest.approx(
        linear_geometry.area(M1_DRAW), rel=1e-3
    )
    assert smooth.area(WG) == pytest.approx(linear_geometry.area(WG), rel=1e-3)
    assert _bounds(smooth, M1_DRAW) == pytest.approx(_bounds(linear_geometry, M1_DRAW))
    # The raised cosine stays wider than the linear taper near the port end.
    assert _contains(smooth, M1_DRAW, (25.0, 4.2))
    assert not _contains(linear_geometry, M1_DRAW, (25.0, 4.2))
    assert _contains(linear_geometry, M1_DRAW, (25.0, 3.9))


def test_neck_termination_trap_hole_ring() -> None:
    """Holes surround the window on both long sides and the far end."""
    bare = _flattened(neck_termination(trap_hole_rows=0))
    component = neck_termination()
    geometry = _flattened(component)

    assert component.info["window_length"] == pytest.approx(425.0)
    assert geometry.area(M1_ETCH) > bare.area(M1_ETCH)
    assert geometry.area(M1_DRAW) == pytest.approx(bare.area(M1_DRAW))
    assert _bounds(geometry, M1_ETCH)[0] == pytest.approx(0.0)
    assert _bounds(geometry, M1_ETCH)[2] > 425.0 + 6.0
    _, ymin, _, ymax = _bounds(geometry, M1_ETCH)
    assert ymin == pytest.approx(-ymax)
    assert ymax > 190.0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"neck_width": 0}, "neck_width must be positive"),
        ({"neck_length": -1}, "neck_length must be positive"),
        ({"taper_length": 0}, "taper_length must be positive"),
        ({"neck_width": 20}, "smaller than the CPW width"),
        ({"neck_width": 10}, "smaller than the CPW width"),
        ({"window_width": 10}, "at least the CPW footprint"),
        ({"taper_shape": "cubic"}, "taper_shape"),
        ({"trap_hole_rows": -1}, "trap_hole_rows"),
        ({"trap_hole_size": 6.0}, "trap_hole_size"),
        ({"trap_hole_offset": -1}, "trap_hole_offset"),
        ({"trap_hole_keepout": 2}, "trap_hole_keepout"),
    ],
)
def test_neck_termination_invalid_arguments_raise(
    kwargs: dict[str, object], match: str
) -> None:
    """Out-of-range dimensions are rejected."""
    with pytest.raises(ValueError, match=match):
        neck_termination(**kwargs)


def test_cpw_bulge_defaults() -> None:
    """Check the default bulge ports, masks, metadata, and settings."""
    component = cpw_bulge()
    assert set(component.ports.names()) == {"o1", "o2"}
    _check_signal_port(
        component.ports["o1"],
        center=(0.0, 0.0),
        orientation=180.0,
        width=10.0,
        layer=M1_DRAW,
    )
    _check_signal_port(
        component.ports["o2"],
        center=(90.0, 0.0),
        orientation=0.0,
        width=10.0,
        layer=M1_DRAW,
    )
    assert component.info["length"] == pytest.approx(90.0)
    assert component.info["bulge_width"] == pytest.approx(25.0)
    assert component.info["bulge_length"] == pytest.approx(50.0)
    assert component.info["taper_length"] == pytest.approx(20.0)
    assert component.info["bulge_trapping_threshold"] == pytest.approx(
        vortex_trapping_threshold(25.0)
    )
    assert component.info["line_trapping_threshold"] == pytest.approx(
        vortex_trapping_threshold(10.0)
    )
    assert component.info["bulge_flux_step"] == pytest.approx(
        _FLUX_QUANTUM / (25.0 * 50.0 * 1e-12)
    )
    assert set(component.settings) == {
        "cross_section",
        "bulge_width",
        "bulge_length",
        "taper_length",
    }
    assert not component.has_bare_children

    geometry = _flattened(component)
    assert set(geometry.get_polygons(by="tuple")) == {M1_DRAW, M1_ETCH, WG}
    assert geometry.area(M1_DRAW) == pytest.approx(1950.0)
    assert geometry.area(WG) == pytest.approx(1950.0)
    assert geometry.area(M1_ETCH) == pytest.approx(1080.0)
    assert _bounds(geometry, M1_DRAW) == pytest.approx((0.0, -12.5, 90.0, 12.5))
    assert _bounds(geometry, M1_ETCH) == pytest.approx((0.0, -18.5, 90.0, 18.5))
    assert _contains(geometry, M1_DRAW, (45.0, 12.4))
    assert not _contains(geometry, M1_DRAW, (45.0, 12.6))


def test_cpw_bulge_paper_cross_section() -> None:
    """The 8 µm x 50 µm bulge on a 3 µm line steps by about 5 µT per vortex."""
    xs = cells.coplanar_waveguide(width=3.0, gap=2.0)
    component = cpw_bulge(
        cross_section=xs,
        bulge_width=8.0,
        bulge_length=50.0,
    )
    assert component.info["bulge_flux_step"] == pytest.approx(5.17e-6, rel=1e-2)
    assert component.info["line_trapping_threshold"] == pytest.approx(
        vortex_trapping_threshold(3.0)
    )
    _check_signal_port(
        component.ports["o1"],
        center=(0.0, 0.0),
        orientation=180.0,
        width=3.0,
        layer=M1_DRAW,
    )
    _check_signal_port(
        component.ports["o2"],
        center=(90.0, 0.0),
        orientation=0.0,
        width=3.0,
        layer=M1_DRAW,
    )
    geometry = _flattened(component)
    assert _bounds(geometry, M1_ETCH) == pytest.approx((0.0, -6.0, 90.0, 6.0))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"bulge_width": 10}, "must exceed the CPW width"),
        ({"bulge_length": 0}, "bulge_length must be positive"),
        ({"taper_length": -5}, "taper_length must be positive"),
    ],
)
def test_cpw_bulge_invalid_arguments_raise(
    kwargs: dict[str, object], match: str
) -> None:
    """Out-of-range dimensions are rejected."""
    with pytest.raises(ValueError, match=match):
        cpw_bulge(**kwargs)


def test_resonator_quarter_wave_neck_defaults() -> None:
    """The quarter-wave neck exposes its coupling port and neck metadata."""
    component = resonator_quarter_wave_neck()
    assert set(component.ports.names()) == {"o1"}
    _check_signal_port(
        component.ports["o1"],
        center=(285.764, -1200.0),
        orientation=0.0,
        width=22.0,
        layer=M1_ETCH,
    )
    assert component.info["length"] == pytest.approx(4000.0)
    assert component.info["resonator_type"] == "quarter_wave"
    assert component.info["cross_section_name"] == "coplanar_waveguide"
    assert component.info["taper_length"] == pytest.approx(100.0)
    assert component.info["taper_shape"] == "linear"
    assert component.info["neck_width"] == pytest.approx(2.0)
    assert component.info["neck_length"] == pytest.approx(325.0)
    assert component.info["window_width"] == pytest.approx(380.0)
    assert component.info["window_length"] == pytest.approx(425.0)
    assert component.info["neck_trapping_threshold"] == pytest.approx(
        vortex_trapping_threshold(2.0)
    )
    assert set(component.settings) == {
        "length",
        "meanders",
        "bend_spec",
        "cross_section",
        "taper_length",
        "taper_shape",
        "neck_width",
        "neck_length",
        "window_width",
        "trap_hole_rows",
        "trap_hole_size",
        "trap_hole_pitch",
        "trap_hole_offset",
        "trap_hole_keepout",
    }
    assert not component.has_bare_children


def test_resonator_quarter_wave_neck_smooth_taper_metadata() -> None:
    """The resonator forwards the smooth taper choice to the neck."""
    component = resonator_quarter_wave_neck(
        taper_shape="smooth", neck_width=3.0, trap_hole_rows=0
    )
    assert component.info["taper_shape"] == "smooth"
    assert component.info["neck_width"] == pytest.approx(3.0)
    assert component.info["neck_trapping_threshold"] == pytest.approx(
        vortex_trapping_threshold(3.0)
    )
    assert component.settings["taper_shape"] == "smooth"
    assert component.settings["neck_width"] == pytest.approx(3.0)


def test_resonator_half_wave_bulge_defaults() -> None:
    """The half-wave bulge exposes two open ports and the bulge metadata."""
    component = resonator_half_wave_bulge()
    assert set(component.ports.names()) == {"o1", "o2"}
    _check_signal_port(
        component.ports["o1"],
        center=(-6.0, 0.0),
        orientation=180.0,
        width=22.0,
        layer=M1_ETCH,
    )
    _check_signal_port(
        component.ports["o2"],
        center=(879.634, -1200.0),
        orientation=0.0,
        width=22.0,
        layer=M1_ETCH,
    )
    assert component.info["length"] == pytest.approx(8000.0)
    assert component.info["resonator_type"] == "half_wave"
    assert component.info["cross_section_name"] == "coplanar_waveguide"
    assert component.info["bulge_width"] == pytest.approx(25.0)
    assert component.info["bulge_length"] == pytest.approx(50.0)
    assert component.info["taper_length"] == pytest.approx(20.0)
    assert component.info["bulge_trapping_threshold"] == pytest.approx(
        vortex_trapping_threshold(25.0)
    )
    assert component.info["line_trapping_threshold"] == pytest.approx(
        vortex_trapping_threshold(10.0)
    )
    assert component.info["bulge_flux_step"] == pytest.approx(
        _FLUX_QUANTUM / (25.0 * 50.0 * 1e-12)
    )
    assert set(component.settings) == {
        "length",
        "meanders",
        "bend_spec",
        "cross_section",
        "bulge_width",
        "bulge_length",
        "taper_length",
    }
    assert not component.has_bare_children

    geometry = _flattened(component)
    assert {M1_DRAW, M1_ETCH, WG} <= set(geometry.get_polygons(by="tuple"))
    assert _contains(geometry, M1_ETCH, (-5.0, 0.0))
    assert _contains(geometry, M1_ETCH, (876.0, -1200.0))


def test_resonator_half_wave_bulge_custom() -> None:
    """Check a custom half-wave bulge length, dimensions, and cross-section."""
    xs = cells.coplanar_waveguide(width=6.0, gap=4.0)
    component = resonator_half_wave_bulge(
        length=6000.0,
        meanders=4,
        cross_section=xs,
        bulge_width=14.0,
        bulge_length=40.0,
        taper_length=10.0,
    )
    assert component.info["length"] == pytest.approx(6000.0)
    assert component.info["bulge_width"] == pytest.approx(14.0)
    assert component.info["bulge_length"] == pytest.approx(40.0)
    assert component.info["taper_length"] == pytest.approx(10.0)
    assert component.info["line_trapping_threshold"] == pytest.approx(
        vortex_trapping_threshold(6.0)
    )


def test_resonator_half_wave_bulge_odd_meanders_raise() -> None:
    """The bulge can only be centred with an even number of meanders."""
    with pytest.raises(ValueError, match="meanders must be even"):
        resonator_half_wave_bulge(meanders=5)


def test_resonator_half_wave_bulge_too_short_raises() -> None:
    """A length too short for the meanders and bulge is rejected."""
    with pytest.raises(ValueError, match="too short"):
        resonator_half_wave_bulge(length=500.0)


@pytest.mark.parametrize(
    ("factory", "kwargs"),
    [
        (neck_termination, {"trap_hole_rows": 0}),
        (cpw_bulge, {}),
        (resonator_quarter_wave_neck, {"trap_hole_rows": 0}),
        (resonator_half_wave_bulge, {}),
    ],
)
def test_vortex_cells_have_no_bare_children(
    factory: Callable[..., gf.Component], kwargs: dict[str, object]
) -> None:
    """Every child placement references a named cell, not an anonymous one."""
    component = factory(**kwargs)
    assert not component.has_bare_children


def _m2_cross_section() -> gf.CrossSection:
    """Return a default-dimension CPW cross-section drawn on M2."""
    return cells.coplanar_waveguide(
        width=10.0,
        gap=6.0,
        waveguide_layer=M2_DRAW,
        etch_layer=M2_ETCH,
    )


@pytest.mark.parametrize(
    ("factory", "kwargs"),
    [
        (neck_termination, {}),
        (cpw_bulge, {}),
        (resonator_quarter_wave_neck, {}),
        (resonator_half_wave_bulge, {}),
    ],
)
def test_vortex_cells_propagate_m2_layers(
    factory: Callable[..., gf.Component], kwargs: dict[str, object]
) -> None:
    """Check all vortex cells move draw, etch, ports, and masks to M2."""
    m1_component = factory(**kwargs)
    m2_component = factory(cross_section=_m2_cross_section(), **kwargs)
    m1_geometry = _flattened(m1_component)
    m2_geometry = _flattened(m2_component)
    m1_polygons = m1_geometry.get_polygons(merge=True, by="tuple")
    m2_polygons = m2_geometry.get_polygons(merge=True, by="tuple")

    assert m2_geometry.area(M1_DRAW) == pytest.approx(0.0)
    assert m2_geometry.area(M1_ETCH) == pytest.approx(0.0)
    assert set(m2_polygons) == {M2_DRAW, M2_ETCH, WG}
    assert m2_geometry.area(M2_DRAW) == pytest.approx(
        m1_geometry.area(M1_DRAW), rel=1e-4
    )
    assert m2_geometry.area(M2_ETCH) == pytest.approx(
        m1_geometry.area(M1_ETCH), rel=1e-4
    )
    assert m2_geometry.area(WG) == pytest.approx(m1_geometry.area(WG), rel=1e-4)
    assert _bounds(m2_geometry, M2_DRAW) == pytest.approx(_bounds(m1_geometry, M1_DRAW))
    assert _bounds(m2_geometry, M2_ETCH) == pytest.approx(_bounds(m1_geometry, M1_ETCH))
    assert len(m2_polygons[M2_DRAW]) == len(m1_polygons[M1_DRAW])
    assert len(m2_polygons[M2_ETCH]) == len(m1_polygons[M1_ETCH])

    for name in m1_component.ports.names():
        m1_port = m1_component.ports[name]
        m2_port = m2_component.ports[name]
        assert tuple(m1_port.layer) in {M1_DRAW, M1_ETCH}
        expected_layer = M2_ETCH if tuple(m1_port.layer) == M1_ETCH else M2_DRAW
        assert tuple(m2_port.layer) == expected_layer
        assert m2_port.center == pytest.approx(m1_port.center)
        assert m2_port.orientation == pytest.approx(m1_port.orientation)
        assert m2_port.width == pytest.approx(m1_port.width)
        assert m2_port.domain == "electrical"
        assert m2_port.port_type == "electrical"


def test_neck_smooth_and_linear_differ() -> None:
    """The raised-cosine profile changes the conductor outline."""
    linear = _flattened(neck_termination(trap_hole_rows=0))
    smooth = _flattened(neck_termination(taper_shape="smooth", trap_hole_rows=0))
    linear_polygons = linear.get_polygons(merge=True, by="tuple").get(M1_DRAW, [])
    smooth_polygons = smooth.get_polygons(merge=True, by="tuple").get(M1_DRAW, [])
    assert len(linear_polygons) == 1
    assert len(smooth_polygons) == 1
    assert _polygon_area(linear_polygons[0]) == pytest.approx(
        _polygon_area(smooth_polygons[0]), rel=1e-3
    )
    assert len(smooth_polygons[0]) > len(linear_polygons[0])
