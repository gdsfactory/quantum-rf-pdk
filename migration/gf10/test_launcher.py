"""Geometry, port, and cross-section tests for the QPDK v10 launcher cell."""

import gdsfactory as gf
import pytest

from qpdk import LAYER, cells

coplanar_waveguide = cells.coplanar_waveguide
LAUNCHER_CROSS_SECTION_BIG = cells.LAUNCHER_CROSS_SECTION_BIG
LAUNCHER_CROSS_SECTION_SMALL = cells.LAUNCHER_CROSS_SECTION_SMALL
launcher = cells.launcher


def _flattened(component: gf.Component) -> gf.Component:
    """Return a flattened copy of a component for geometry checks."""
    geometry = component.copy()
    geometry.flatten()
    return geometry


def _check_cross_section(xs: gf.CrossSection, *, width: float, gap: float) -> None:
    """Check a launcher CPW cross-section width, slots, and domain."""
    assert xs.width == pytest.approx(width)
    assert xs.domain == "electrical"

    bands = xs.bands()
    assert len(bands) == 4
    assert tuple(bands[0][0]) == (1, 0)
    assert bands[0][1] == pytest.approx(-width / 2)
    assert bands[0][2] == pytest.approx(width / 2)

    etch_bands = sorted(
        (low, high) for layer, low, high in bands if tuple(layer) == (1, 1)
    )
    expected_etch = [
        (-width / 2 - gap, -width / 2),
        (width / 2, width / 2 + gap),
    ]
    for (low, high), (expected_low, expected_high) in zip(
        etch_bands, expected_etch, strict=True
    ):
        assert low == pytest.approx(expected_low)
        assert high == pytest.approx(expected_high)

    assert tuple(bands[3][0]) == (102, 0)
    assert bands[3][1] == pytest.approx(-width / 2)
    assert bands[3][2] == pytest.approx(width / 2)


def _check_launcher(
    component: gf.Component,
    *,
    straight_length: float,
    taper_length: float,
    big_width: float,
    big_gap: float,
    small_width: float,
    small_gap: float,
) -> None:
    """Check launcher geometry, ports, and recorded settings."""
    geometry = _flattened(component)
    total_length = straight_length + taper_length
    core_area = (
        big_width * straight_length + taper_length * (big_width + small_width) / 2
    )
    etch_area = 2 * big_gap * straight_length + taper_length * (big_gap + small_gap)

    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(core_area)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(etch_area)
    assert geometry.area(LAYER.WG) == pytest.approx(core_area)

    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_DRAW)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((
        0.0,
        -big_width / 2,
        total_length,
        big_width / 2,
    ))
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_ETCH)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((
        0.0,
        -(big_width / 2 + big_gap),
        total_length,
        big_width / 2 + big_gap,
    ))
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.WG)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((
        0.0,
        -big_width / 2,
        total_length,
        big_width / 2,
    ))

    assert set(component.ports.names()) == {"o1", "waveport"}
    assert len(component.ports) == 2
    o1 = component.ports["o1"]
    waveport = component.ports["waveport"]
    assert o1.center == pytest.approx((total_length, 0.0))
    assert o1.orientation == pytest.approx(0.0)
    assert o1.width == pytest.approx(small_width)
    assert tuple(o1.layer) == (1, 0)
    assert o1.domain == "electrical"
    assert o1.port_type == "electrical"
    assert waveport.center == pytest.approx((0.0, 0.0))
    assert waveport.orientation == pytest.approx(180.0)
    assert waveport.width == pytest.approx(big_width)
    assert tuple(waveport.layer) == (1, 0)
    assert waveport.domain == "electrical"
    assert waveport.port_type == "electrical"

    assert set(component.settings) == {
        "straight_length",
        "taper_length",
        "cross_section_big",
        "cross_section_small",
    }
    assert component.settings["straight_length"] == pytest.approx(straight_length)
    assert component.settings["taper_length"] == pytest.approx(taper_length)


def test_launcher_cross_sections() -> None:
    """Check the public large and small launcher cross-section constants."""
    _check_cross_section(
        gf.get_cross_section(LAUNCHER_CROSS_SECTION_BIG),
        width=200.0,
        gap=110.0,
    )
    _check_cross_section(
        gf.get_cross_section(LAUNCHER_CROSS_SECTION_SMALL),
        width=10.0,
        gap=6.0,
    )


def test_launcher_defaults() -> None:
    """Check the default launcher geometry, ports, and settings."""
    _check_launcher(
        launcher(),
        straight_length=200.0,
        taper_length=100.0,
        big_width=200.0,
        big_gap=110.0,
        small_width=10.0,
        small_gap=6.0,
    )


@pytest.mark.parametrize(
    (
        "straight_length",
        "taper_length",
        "big_width",
        "big_gap",
        "small_width",
        "small_gap",
    ),
    [
        (50.0, 25.0, 120.0, 60.0, 6.0, 3.0),
        (12.0, 40.0, 60.0, 30.0, 4.0, 2.0),
    ],
)
def test_launcher_custom(
    straight_length: float,
    taper_length: float,
    big_width: float,
    big_gap: float,
    small_width: float,
    small_gap: float,
) -> None:
    """Check launchers with custom lengths and CPW cross-sections."""
    component = launcher(
        straight_length=straight_length,
        taper_length=taper_length,
        cross_section_big=coplanar_waveguide(width=big_width, gap=big_gap),
        cross_section_small=coplanar_waveguide(width=small_width, gap=small_gap),
    )
    _check_launcher(
        component,
        straight_length=straight_length,
        taper_length=taper_length,
        big_width=big_width,
        big_gap=big_gap,
        small_width=small_width,
        small_gap=small_gap,
    )
