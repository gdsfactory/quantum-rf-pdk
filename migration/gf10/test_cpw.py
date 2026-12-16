"""Geometry and port tests for the QPDK v10 CPW straight."""

import functools

import gdsfactory as gf
import pytest
from qpdk_v10 import LAYER, PDK, coplanar_waveguide, straight


def _check_cross_section(xs: gf.CrossSection, *, width: float, gap: float) -> None:
    """Check CPW bands, width, bend radius, and electrical domain."""
    assert xs.width == pytest.approx(width)
    assert xs.layer == (1, 0)
    assert xs.radius_min == pytest.approx((width + 2 * gap) / 2)
    assert xs.domain == "electrical"

    expected = [
        ((1, 0), -width / 2, width / 2),
        ((1, 1), width / 2, width / 2 + gap),
        ((1, 1), -width / 2 - gap, -width / 2),
        ((102, 0), -width / 2, width / 2),
    ]
    bands = xs.bands()
    assert len(bands) == len(expected)
    for band, (layer, low, high) in zip(bands, expected, strict=True):
        assert band[0] == layer
        assert band[1] == pytest.approx(low)
        assert band[2] == pytest.approx(high)


def _check_straight(
    component: gf.Component, *, length: float, width: float, gap: float
) -> None:
    """Check straight geometry and port placement."""
    assert component.area(LAYER.M1_DRAW) == pytest.approx(width * length)
    assert component.area(LAYER.M1_ETCH) == pytest.approx(2 * gap * length)
    assert component.area(LAYER.WG) == pytest.approx(width * length)

    (xmin, ymin), (xmax, ymax) = component.dbbox_bounds(LAYER.M1_DRAW)
    assert xmin == pytest.approx(0.0)
    assert ymin == pytest.approx(-width / 2)
    assert xmax == pytest.approx(length)
    assert ymax == pytest.approx(width / 2)

    (xmin, ymin), (xmax, ymax) = component.dbbox_bounds(LAYER.M1_ETCH)
    assert xmin == pytest.approx(0.0)
    assert ymin == pytest.approx(-(width / 2 + gap))
    assert xmax == pytest.approx(length)
    assert ymax == pytest.approx(width / 2 + gap)

    assert set(component.ports.names()) == {"o1", "o2"}
    assert len(component.ports) == 2
    o1 = component.ports["o1"]
    o2 = component.ports["o2"]
    assert o1.center == pytest.approx((0.0, 0.0))
    assert o2.center == pytest.approx((length, 0.0))
    assert o1.orientation == pytest.approx(180.0)
    assert o2.orientation == pytest.approx(0.0)
    for port in (o1, o2):
        assert port.width == pytest.approx(width)
        assert port.domain == "electrical"
        assert port.port_type == "electrical"
        assert tuple(port.layer) == (1, 0)


def test_defaults() -> None:
    xs = coplanar_waveguide()
    _check_cross_section(xs, width=10.0, gap=6.0)
    _check_straight(straight(), length=10.0, width=10.0, gap=6.0)


@pytest.mark.parametrize(
    ("length", "width", "gap"),
    [(7.5, 12.0, 7.0), (30.0, 4.0, 2.5)],
)
def test_custom_width_gap_length(length: float, width: float, gap: float) -> None:
    xs = coplanar_waveguide(width=width, gap=gap)
    _check_cross_section(xs, width=width, gap=gap)
    component = straight(length=length, cross_section=xs)
    _check_straight(component, length=length, width=width, gap=gap)


def test_custom_via_partial() -> None:
    xs = functools.partial(coplanar_waveguide, width=8.0, gap=5.0)
    component = straight(length=20.0, cross_section=xs)
    _check_straight(component, length=20.0, width=8.0, gap=5.0)


def test_pdk_prefix() -> None:
    assert PDK.prefix == "qpdk_v10"
    assert PDK.get_layer("M1_DRAW") == (1, 0)
    assert PDK.get_layer("M1_ETCH") == (1, 1)
    assert PDK.get_layer("WG") == (102, 0)
    assert "coplanar_waveguide" in PDK.cross_sections
    assert "straight" in PDK.cells
    resolved = PDK.get_cross_section("coplanar_waveguide")
    _check_cross_section(resolved, width=10.0, gap=6.0)
    component = PDK.cells["straight"](length=15.0)
    _check_straight(component, length=15.0, width=10.0, gap=6.0)
