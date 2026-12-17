"""Geometry, port, info and validation tests for the QPDK v10 membrane cells."""

from __future__ import annotations

import math

import gdsfactory as gf
import pytest

import qpdk
from qpdk import PDK, cells, tech

coplanar_waveguide = cells.coplanar_waveguide
drum_lc_resonator = cells.drum_lc_resonator
nanowire_resonator = cells.nanowire_resonator
vacuum_gap_capacitor = cells.vacuum_gap_capacitor
validate_nanowire_layout = tech.validate_nanowire_layout
NANOWIRE_WIDTH_RANGE = tech.NANOWIRE_WIDTH_RANGE

M1_DRAW = (1, 0)
M1_ETCH = (1, 1)
M2_DRAW = (2, 0)
M2_ETCH = (2, 1)
VG_TOP = (40, 0)
VG_SAC = (40, 1)
WG = (102, 0)
NBTIN = (25, 0)


def _flattened(component: gf.Component) -> gf.Component:
    """Return a flattened copy of a component for geometry checks."""
    geometry = component.copy()
    geometry.flatten()
    return geometry


def _bounds(
    geometry: gf.Component, layer: tuple[int, int]
) -> tuple[float, float, float, float]:
    """Return xmin, ymin, xmax and ymax of geometry on a layer."""
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(layer)
    return xmin, ymin, xmax, ymax


def _point_in_polygon(
    point: tuple[float, float], polygon: list[tuple[float, float]]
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


def _disc_area(radius: float) -> float:
    """Return the area of the 128-sided disc used by the drum geometry."""
    return 0.5 * 128 * radius**2 * math.sin(2 * math.pi / 128)


def test_public_names() -> None:
    """Check the membrane factories and validator through qpdk's public modules."""
    assert qpdk.cells is cells
    assert qpdk.tech is tech
    for name in (
        "drum_lc_resonator",
        "nanowire_resonator",
        "vacuum_gap_capacitor",
    ):
        factory = getattr(cells, name)
        assert getattr(tech, name) is factory
        assert PDK.cells[name] is factory
    for name in ("validate_nanowire_layout", "NANOWIRE_WIDTH_RANGE"):
        assert getattr(tech, name) is getattr(cells, name)
    assert NANOWIRE_WIDTH_RANGE == (0.05, 1.0)
    assert cells.validate_nanowire_layout is validate_nanowire_layout


def test_vacuum_gap_capacitor_defaults() -> None:
    """Check the default rim-supported drum geometry, ports, info and settings."""
    component = vacuum_gap_capacitor()
    geometry = _flattened(component)

    assert set(geometry.get_polygons(by="tuple")) == {
        M1_DRAW,
        M1_ETCH,
        VG_TOP,
        VG_SAC,
    }
    assert _bounds(geometry, M1_DRAW) == pytest.approx((-14.5, -12.5, 14.5, 12.5))
    assert _bounds(geometry, M1_ETCH) == pytest.approx((-14.5, -14.5, 14.5, 14.5))
    assert _bounds(geometry, VG_TOP) == pytest.approx((-11.0, -11.0, 11.0, 11.0))
    assert _bounds(geometry, VG_SAC) == pytest.approx((-11.0, -9.5, 9.5, 9.5))
    assert geometry.area(VG_TOP) == pytest.approx(_disc_area(11.0), rel=1e-4)
    assert geometry.area(M1_DRAW) == pytest.approx(383.754541, abs=1e-6)
    assert geometry.area(M1_ETCH) == pytest.approx(277.787436, abs=1e-6)
    assert geometry.area(VG_SAC) == pytest.approx(293.387048, abs=1e-6)

    assert _contains(geometry, M1_DRAW, (0.0, 0.0))
    assert not _contains(geometry, M1_ETCH, (0.0, 0.0))
    assert _contains(geometry, VG_TOP, (0.0, 0.0))
    assert _contains(geometry, VG_SAC, (0.0, 0.0))
    assert not _contains(geometry, M1_DRAW, (8.0, 0.0))
    assert _contains(geometry, M1_ETCH, (8.0, 0.0))
    assert _contains(geometry, VG_TOP, (8.0, 0.0))
    assert _contains(geometry, VG_SAC, (8.0, 0.0))
    assert _contains(geometry, M1_DRAW, (10.5, 0.0))
    assert not _contains(geometry, M1_ETCH, (10.5, 0.0))
    assert _contains(geometry, VG_TOP, (10.5, 0.0))
    assert not _contains(geometry, VG_SAC, (10.5, 0.0))
    assert _contains(geometry, M1_DRAW, (13.5, 0.0))
    assert not _contains(geometry, VG_TOP, (13.5, 0.0))
    assert _contains(geometry, M1_ETCH, (0.0, 14.0))
    assert not _contains(geometry, M1_DRAW, (0.0, 14.0))

    assert set(component.ports.names()) == {"o1", "o2"}
    assert len(component.ports) == 2
    _check_signal_port(
        component.ports["o1"],
        center=(-14.5, 0.0),
        orientation=180.0,
        width=2.0,
        layer=M1_DRAW,
    )
    _check_signal_port(
        component.ports["o2"],
        center=(14.5, 0.0),
        orientation=0.0,
        width=2.0,
        layer=M1_DRAW,
    )

    assert component.info["vacuum_gap"] == pytest.approx(0.07)
    assert component.info["overlap_area"] == pytest.approx(math.pi * 7.5**2)
    assert set(component.settings) == {
        "radius",
        "support",
        "etch_gap",
        "rim_width",
        "n_legs",
        "leg_width",
        "cross_section",
    }
    assert component.settings["radius"] == pytest.approx(7.5)
    assert component.settings["support"] == "rim"
    assert component.settings["etch_gap"] == pytest.approx(2.0)
    assert component.settings["rim_width"] == pytest.approx(3.0)
    assert component.settings["n_legs"] == 4
    assert component.settings["leg_width"] == pytest.approx(2.0)


def test_vacuum_gap_capacitor_custom_legs() -> None:
    """Check a custom leg-supported drum with a custom lead cross-section."""
    xs = coplanar_waveguide(width=2.0, gap=2.0)
    component = vacuum_gap_capacitor(
        radius=5.0,
        support="legs",
        etch_gap=2.0,
        rim_width=2.0,
        n_legs=3,
        leg_width=1.5,
        cross_section=xs,
    )
    geometry = _flattened(component)

    assert set(geometry.get_polygons(by="tuple")) == {
        M1_DRAW,
        M1_ETCH,
        VG_TOP,
        VG_SAC,
    }
    assert _bounds(geometry, M1_DRAW) == pytest.approx((-11.0, -9.0, 11.0, 9.0))
    assert _bounds(geometry, M1_ETCH) == pytest.approx((-11.0, -11.0, 11.0, 11.0))
    assert _contains(geometry, VG_TOP, (0.0, 0.0))
    assert _contains(geometry, VG_TOP, (7.0, 0.0))
    assert not _contains(geometry, VG_TOP, (-7.0, 0.0))
    assert _contains(geometry, VG_SAC, (0.0, 0.0))
    assert _contains(geometry, M1_DRAW, (8.5, 0.0))

    assert set(component.ports.names()) == {"o1", "o2"}
    _check_signal_port(
        component.ports["o1"],
        center=(-11.0, 0.0),
        orientation=180.0,
        width=2.0,
        layer=M1_DRAW,
    )
    _check_signal_port(
        component.ports["o2"],
        center=(11.0, 0.0),
        orientation=0.0,
        width=2.0,
        layer=M1_DRAW,
    )
    assert component.info["vacuum_gap"] == pytest.approx(0.07)
    assert component.info["overlap_area"] == pytest.approx(math.pi * 5.0**2)
    assert component.settings["support"] == "legs"
    assert component.settings["n_legs"] == 3
    assert component.settings["radius"] == pytest.approx(5.0)
    assert component.settings["leg_width"] == pytest.approx(1.5)


def test_vacuum_gap_capacitor_validation() -> None:
    """Check rejected drum dimensions, support modes and leg placement."""
    with pytest.raises(ValueError, match="radius must be positive"):
        vacuum_gap_capacitor(radius=0.0)
    with pytest.raises(ValueError, match="etch_gap must be positive"):
        vacuum_gap_capacitor(etch_gap=-1.0)
    with pytest.raises(ValueError, match="rim_width must be positive"):
        vacuum_gap_capacitor(rim_width=0.0)
    with pytest.raises(ValueError, match="leg_width must be positive"):
        vacuum_gap_capacitor(leg_width=0.0)
    with pytest.raises(ValueError, match="support must be"):
        vacuum_gap_capacitor(support="posts")
    with pytest.raises(ValueError, match="n_legs must be at least 1"):
        vacuum_gap_capacitor(support="legs", n_legs=0)
    with pytest.raises(ValueError, match="lead slot"):
        vacuum_gap_capacitor(support="legs", n_legs=12)


def test_drum_lc_resonator_defaults() -> None:
    """Check the default resonator layers, bounds, ports, info and settings."""
    component = drum_lc_resonator()
    geometry = _flattened(component)

    assert set(geometry.get_polygons(by="tuple")) == {
        M1_DRAW,
        M1_ETCH,
        VG_TOP,
        VG_SAC,
        WG,
    }
    assert _bounds(geometry, M1_DRAW) == pytest.approx((-170.0, -487.0, 199.0, 5.0))
    assert _bounds(geometry, M1_ETCH) == pytest.approx((-170.0, -497.0, 199.0, 11.0))
    assert _bounds(geometry, WG) == pytest.approx((-170.0, -5.0, 199.0, 5.0))
    assert _bounds(geometry, VG_TOP) == pytest.approx((163.5, -53.0, 185.5, -31.0))
    assert _bounds(geometry, VG_SAC) == pytest.approx((163.5, -51.5, 184.0, -32.5))
    assert geometry.area(M1_DRAW) == pytest.approx(50125.754541, abs=1e-6)
    assert geometry.area(M1_ETCH) == pytest.approx(121311.460484, abs=1e-6)
    assert _contains(geometry, M1_DRAW, (0.0, 0.0))
    assert _contains(geometry, WG, (0.0, 0.0))
    assert not _contains(geometry, M1_ETCH, (0.0, 0.0))
    assert _contains(geometry, M1_DRAW, (140.0, -20.0))
    assert _contains(geometry, M1_ETCH, (-155.0, -100.0))
    assert not _contains(geometry, M1_DRAW, (-155.0, -100.0))
    assert _contains(geometry, M1_DRAW, (174.5, -42.0))
    assert _contains(geometry, VG_TOP, (174.5, -42.0))
    assert _contains(geometry, VG_SAC, (174.5, -42.0))

    assert set(component.ports.names()) == {"o1", "o2"}
    assert len(component.ports) == 2
    _check_signal_port(
        component.ports["o1"],
        center=(-170.0, 0.0),
        orientation=180.0,
        width=10.0,
        layer=M1_DRAW,
    )
    _check_signal_port(
        component.ports["o2"],
        center=(199.0, 0.0),
        orientation=0.0,
        width=10.0,
        layer=M1_DRAW,
    )

    assert component.info["vacuum_gap"] == pytest.approx(0.07)
    assert component.info["total_wire_length"] == pytest.approx(22796.0)
    assert component.info["n_squares"] == pytest.approx(11398.0)
    assert set(component.settings) == {
        "radius",
        "support",
        "n_turns",
        "turn_length",
        "inductor_cross_section",
        "coupling_gap",
        "coupling_pad_size",
        "margin",
        "cross_section",
    }
    assert component.settings["radius"] == pytest.approx(7.5)
    assert component.settings["support"] == "rim"
    assert component.settings["n_turns"] == 75
    assert component.settings["turn_length"] == pytest.approx(300.0)
    assert component.settings["coupling_gap"] == pytest.approx(6.0)
    assert component.settings["coupling_pad_size"] == pytest.approx(20.0)
    assert component.settings["margin"] == pytest.approx(10.0)
    assert component.settings["cross_section"] == "cpw"


def test_drum_lc_resonator_custom() -> None:
    """Check a small leg-supported resonator with custom cross-sections."""
    component = drum_lc_resonator(
        radius=4.0,
        support="legs",
        n_turns=3,
        turn_length=40.0,
        inductor_cross_section=coplanar_waveguide(width=2.0, gap=2.0),
        coupling_gap=5.0,
        coupling_pad_size=10.0,
        margin=8.0,
        cross_section=coplanar_waveguide(width=6.0, gap=4.0),
    )
    geometry = _flattened(component)

    assert set(geometry.get_polygons(by="tuple")) == {
        M1_DRAW,
        M1_ETCH,
        VG_TOP,
        VG_SAC,
        WG,
    }
    assert _bounds(geometry, M1_DRAW) == pytest.approx((-36.0, -40.0, 58.0, 3.0))
    assert _bounds(geometry, M1_ETCH) == pytest.approx((-36.0, -48.0, 58.0, 7.0))
    assert _bounds(geometry, WG) == pytest.approx((-36.0, -3.0, 58.0, 3.0))
    assert _contains(geometry, VG_TOP, (39.0, -27.0))
    assert _contains(geometry, VG_SAC, (39.0, -27.0))

    _check_signal_port(
        component.ports["o1"],
        center=(-36.0, 0.0),
        orientation=180.0,
        width=6.0,
        layer=M1_DRAW,
    )
    _check_signal_port(
        component.ports["o2"],
        center=(58.0, 0.0),
        orientation=0.0,
        width=6.0,
        layer=M1_DRAW,
    )
    assert component.info["vacuum_gap"] == pytest.approx(0.07)
    assert component.info["total_wire_length"] == pytest.approx(128.0)
    assert component.info["n_squares"] == pytest.approx(64.0)
    assert component.settings["n_turns"] == 3
    assert component.settings["turn_length"] == pytest.approx(40.0)
    assert component.settings["support"] == "legs"
    assert component.settings["radius"] == pytest.approx(4.0)


def test_drum_lc_resonator_m2_same_layer() -> None:
    """Check M2 feeds and inductors draw metal, etch and ports on M2."""
    xs = coplanar_waveguide(
        width=6.0,
        gap=4.0,
        waveguide_layer=M2_DRAW,
        etch_layer=M2_ETCH,
    )
    inductor_xs = coplanar_waveguide(
        width=2.0,
        gap=2.0,
        waveguide_layer=M2_DRAW,
        etch_layer=M2_ETCH,
    )
    component = drum_lc_resonator(
        radius=4.0,
        support="legs",
        n_turns=3,
        turn_length=40.0,
        inductor_cross_section=inductor_xs,
        coupling_gap=5.0,
        coupling_pad_size=10.0,
        margin=8.0,
        cross_section=xs,
    )
    geometry = _flattened(component)

    assert set(geometry.get_polygons(by="tuple")) == {
        M2_DRAW,
        M2_ETCH,
        VG_TOP,
        VG_SAC,
        WG,
    }
    assert _bounds(geometry, M2_DRAW) == pytest.approx((-36.0, -40.0, 58.0, 3.0))
    assert _bounds(geometry, M2_ETCH) == pytest.approx((-36.0, -48.0, 58.0, 7.0))
    assert _bounds(geometry, WG) == pytest.approx((-36.0, -3.0, 58.0, 3.0))
    assert _contains(geometry, M2_DRAW, (0.0, 0.0))
    assert _contains(geometry, M2_ETCH, (-25.0, -20.0))
    assert not _contains(geometry, M2_DRAW, (-25.0, -20.0))
    assert _contains(geometry, VG_TOP, (39.0, -27.0))
    assert _contains(geometry, VG_SAC, (39.0, -27.0))

    _check_signal_port(
        component.ports["o1"],
        center=(-36.0, 0.0),
        orientation=180.0,
        width=6.0,
        layer=M2_DRAW,
    )
    _check_signal_port(
        component.ports["o2"],
        center=(58.0, 0.0),
        orientation=0.0,
        width=6.0,
        layer=M2_DRAW,
    )
    assert component.info["vacuum_gap"] == pytest.approx(0.07)
    assert component.info["total_wire_length"] == pytest.approx(128.0)
    assert component.info["n_squares"] == pytest.approx(64.0)


def test_drum_lc_resonator_validation() -> None:
    """Check rejected turn counts, spacings and mixed conductor layers."""
    with pytest.raises(ValueError, match="n_turns must be odd"):
        drum_lc_resonator(n_turns=70)
    with pytest.raises(ValueError, match="coupling_gap must be positive"):
        drum_lc_resonator(coupling_gap=0.0)
    with pytest.raises(ValueError, match="coupling_pad_size must be positive"):
        drum_lc_resonator(coupling_pad_size=-1.0)
    with pytest.raises(ValueError, match="margin must be positive"):
        drum_lc_resonator(margin=0.0)
    with pytest.raises(ValueError, match="same conductor layer"):
        drum_lc_resonator(
            n_turns=3,
            turn_length=40.0,
            cross_section=coplanar_waveguide(width=6.0, gap=4.0),
            inductor_cross_section=coplanar_waveguide(
                width=2.0,
                gap=2.0,
                waveguide_layer=M2_DRAW,
                etch_layer=M2_ETCH,
            ),
        )
    with pytest.raises(ValueError, match="same conductor layer"):
        drum_lc_resonator(
            n_turns=3,
            turn_length=40.0,
            cross_section=coplanar_waveguide(
                waveguide_layer=M2_DRAW,
                etch_layer=M2_ETCH,
            ),
            inductor_cross_section=coplanar_waveguide(width=2.0, gap=2.0),
        )


def test_nanowire_resonator_defaults() -> None:
    """Check the default straight nanowire resonator geometry, ports and info."""
    component = nanowire_resonator()
    geometry = _flattened(component)

    assert set(geometry.get_polygons(by="tuple")) == {M1_DRAW, M1_ETCH, WG, NBTIN}
    assert _bounds(geometry, M1_DRAW) == pytest.approx((-250.0, -349.2, 250.0, 5.0))
    assert _bounds(geometry, M1_ETCH) == pytest.approx((-250.0, -349.2, 250.0, 11.0))
    assert _bounds(geometry, WG) == pytest.approx((-250.0, -5.0, 250.0, 5.0))
    assert _bounds(geometry, NBTIN) == pytest.approx((-0.05, -201.2, 0.05, -157.0))
    assert _contains(geometry, M1_DRAW, (0.0, -100.0))
    assert _contains(geometry, M1_ETCH, (0.0, -100.0))
    assert not _contains(geometry, M1_DRAW, (0.0, -180.0))
    assert _contains(geometry, M1_ETCH, (0.0, -180.0))
    assert _contains(geometry, M1_DRAW, (0.0, -250.0))
    assert _contains(geometry, NBTIN, (0.0, -180.0))
    assert not _contains(geometry, NBTIN, (1.0, -180.0))

    assert set(component.ports.names()) == {"o1", "o2"}
    assert len(component.ports) == 2
    _check_signal_port(
        component.ports["o1"],
        center=(-250.0, 0.0),
        orientation=180.0,
        width=10.0,
        layer=M1_DRAW,
    )
    _check_signal_port(
        component.ports["o2"],
        center=(250.0, 0.0),
        orientation=0.0,
        width=10.0,
        layer=M1_DRAW,
    )

    assert component.info["n_squares"] == pytest.approx(402.0)
    assert component.info["wire_gap"] == pytest.approx(0.1)
    assert component.info["lead_length"] == pytest.approx(0.1)
    assert "Hagedorn-Hall" in component.info["n_squares_convention"]
    assert set(component.settings) == {
        "wire_width",
        "wire_length",
        "n_turns",
        "wire_gap",
        "lead_length",
        "corner_style",
        "radius",
        "pad_width",
        "pad_height",
        "pad_ground_gap",
        "coupling_gap",
        "contact_overlap",
        "feedline_length",
        "cross_section",
        "wire_layer",
    }
    assert component.settings["wire_width"] == pytest.approx(0.1)
    assert component.settings["wire_length"] == pytest.approx(40.0)
    assert component.settings["n_turns"] == 1
    assert component.settings["wire_gap"] is None
    assert component.settings["lead_length"] is None
    assert component.settings["corner_style"] == "sharp"
    assert component.settings["radius"] is None
    assert component.settings["pad_width"] == pytest.approx(300.0)
    assert component.settings["pad_height"] == pytest.approx(150.0)
    assert component.settings["pad_ground_gap"] == pytest.approx(50.0)
    assert component.settings["coupling_gap"] == pytest.approx(4.0)
    assert component.settings["contact_overlap"] == pytest.approx(2.0)
    assert component.settings["feedline_length"] == pytest.approx(500.0)
    assert component.settings["cross_section"] == "cpw"


def test_nanowire_resonator_custom() -> None:
    """Check a custom nanowire resonator with its own pads and CPW feedline."""
    xs = coplanar_waveguide(width=8.0, gap=5.0)
    component = nanowire_resonator(
        wire_width=0.2,
        wire_length=30.0,
        n_turns=1,
        wire_gap=0.5,
        lead_length=0.4,
        pad_width=200.0,
        pad_height=100.0,
        pad_ground_gap=30.0,
        coupling_gap=3.0,
        contact_overlap=1.5,
        feedline_length=300.0,
        cross_section=xs,
        wire_layer=NBTIN,
    )
    geometry = _flattened(component)

    assert set(geometry.get_polygons(by="tuple")) == {M1_DRAW, M1_ETCH, WG, NBTIN}
    assert _bounds(geometry, M1_DRAW) == pytest.approx((-150.0, -237.8, 150.0, 4.0))
    assert _bounds(geometry, M1_ETCH) == pytest.approx((-150.0, -237.8, 150.0, 9.0))
    assert _bounds(geometry, WG) == pytest.approx((-150.0, -4.0, 150.0, 4.0))
    assert _bounds(geometry, NBTIN) == pytest.approx((-0.1, -139.3, 0.1, -105.5))
    assert _contains(geometry, M1_DRAW, (0.0, -50.0))
    assert _contains(geometry, M1_ETCH, (0.0, -180.0))
    assert _contains(geometry, NBTIN, (0.0, -122.0))

    _check_signal_port(
        component.ports["o1"],
        center=(-150.0, 0.0),
        orientation=180.0,
        width=8.0,
        layer=M1_DRAW,
    )
    _check_signal_port(
        component.ports["o2"],
        center=(150.0, 0.0),
        orientation=0.0,
        width=8.0,
        layer=M1_DRAW,
    )
    assert component.info["n_squares"] == pytest.approx(154.0)
    assert component.info["wire_gap"] == pytest.approx(0.5)
    assert component.info["lead_length"] == pytest.approx(0.4)
    assert "Hagedorn-Hall" in component.info["n_squares_convention"]
    assert component.settings["wire_width"] == pytest.approx(0.2)
    assert component.settings["wire_gap"] == pytest.approx(0.5)
    assert component.settings["lead_length"] == pytest.approx(0.4)
    assert component.settings["pad_width"] == pytest.approx(200.0)
    assert component.settings["feedline_length"] == pytest.approx(300.0)


def test_nanowire_resonator_validation() -> None:
    """Check rejected nanowire dimensions, overlaps and feedlines."""
    with pytest.raises(ValueError, match="contact_overlap must be positive"):
        nanowire_resonator(contact_overlap=0.0)
    with pytest.raises(ValueError, match="must not exceed pad_height"):
        nanowire_resonator(contact_overlap=200.0, pad_height=150.0)
    with pytest.raises(ValueError, match="wire_width"):
        nanowire_resonator(wire_width=0.02)
    with pytest.raises(ValueError, match="wire_width"):
        nanowire_resonator(wire_width=2.0)
    with pytest.raises(ValueError, match="n_turns"):
        nanowire_resonator(n_turns=2)
    with pytest.raises(ValueError, match="n_turns"):
        nanowire_resonator(n_turns=0)
    with pytest.raises(ValueError, match="feedline_length"):
        nanowire_resonator(feedline_length=300.0)


def test_validate_nanowire_layout() -> None:
    """Check the shared layout validation accepts valid sizes and skips feedline."""
    validate_nanowire_layout(
        wire_width=0.1,
        n_turns=1,
        wire_gap=0.1,
        wire_length=40.0,
        lead_length=0.1,
        pad_width=300.0,
        pad_height=150.0,
        pad_ground_gap=50.0,
        coupling_gap=4.0,
        feedline_length=500.0,
    )
    validate_nanowire_layout(
        wire_width=0.1,
        n_turns=3,
        wire_gap=0.2,
        wire_length=10.0,
        lead_length=0.2,
        pad_width=1.0,
        pad_height=1.0,
        pad_ground_gap=100.0,
        coupling_gap=1.0,
        feedline_length=None,
    )
    with pytest.raises(ValueError, match="wire_width"):
        validate_nanowire_layout(
            wire_width=0.01,
            n_turns=1,
            wire_gap=0.1,
            wire_length=40.0,
            lead_length=0.1,
            pad_width=300.0,
            pad_height=150.0,
            pad_ground_gap=50.0,
            coupling_gap=4.0,
        )
    with pytest.raises(ValueError, match="n_turns"):
        validate_nanowire_layout(
            wire_width=0.1,
            n_turns=2,
            wire_gap=0.1,
            wire_length=40.0,
            lead_length=0.1,
            pad_width=300.0,
            pad_height=150.0,
            pad_ground_gap=50.0,
            coupling_gap=4.0,
        )
    with pytest.raises(ValueError, match="wire_gap must be positive"):
        validate_nanowire_layout(
            wire_width=0.1,
            n_turns=1,
            wire_gap=0.0,
            wire_length=40.0,
            lead_length=0.1,
            pad_width=300.0,
            pad_height=150.0,
            pad_ground_gap=50.0,
            coupling_gap=4.0,
        )
    with pytest.raises(ValueError, match="meander"):
        validate_nanowire_layout(
            wire_width=0.5,
            n_turns=3,
            wire_gap=0.5,
            wire_length=40.0,
            lead_length=0.1,
            pad_width=1.0,
            pad_height=150.0,
            pad_ground_gap=50.0,
            coupling_gap=4.0,
            feedline_length=None,
        )
    with pytest.raises(ValueError, match="feedline_length"):
        validate_nanowire_layout(
            wire_width=0.1,
            n_turns=1,
            wire_gap=0.1,
            wire_length=40.0,
            lead_length=0.1,
            pad_width=300.0,
            pad_height=150.0,
            pad_ground_gap=50.0,
            coupling_gap=4.0,
            feedline_length=399.0,
        )
