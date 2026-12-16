"""Geometry, port, settings, and validation tests for the QPDK v10 inductor cells."""

from __future__ import annotations

import gdsfactory as gf
import pytest

import qpdk
from qpdk import LAYER, PDK, cells, tech

coplanar_waveguide = cells.coplanar_waveguide
meander_inductor = cells.meander_inductor
lumped_element_resonator = cells.lumped_element_resonator
meander_inductor_cross_section = cells.meander_inductor_cross_section
CHAMFER_CORNER_SQUARES = tech.CHAMFER_CORNER_SQUARES
MEANDER_SQUARES_CONVENTIONS = tech.MEANDER_SQUARES_CONVENTIONS
SHARP_CORNER_SQUARES = tech.SHARP_CORNER_SQUARES
get_etch_section = tech.get_etch_section
get_etch_sections = tech.get_etch_sections
get_meander_wire_gap = tech.get_meander_wire_gap
meander_n_squares_drawn = tech.meander_n_squares_drawn
meander_round_radius = tech.meander_round_radius
optimal_hairpin_arm_length = tech.optimal_hairpin_arm_length
optimal_hairpin_tip_x = tech.optimal_hairpin_tip_x


def _flattened(component: gf.Component) -> gf.Component:
    """Return a flattened copy of a component for geometry checks."""
    geometry = component.copy()
    geometry.flatten()
    return geometry


def _wire_xs(width: float, layer: tuple[int, int] = (25, 0)) -> gf.CrossSection:
    """Return a bare wire cross-section without an etch band."""
    return gf.CrossSection(
        "wire",
        [(layer, -width / 2, width / 2)],
        domain="unspecified",
    )


def _bounds(
    geometry: gf.Component, layer: tuple[int, int]
) -> tuple[float, float, float, float]:
    """Return xmin, ymin, xmax, and ymax of geometry on a layer."""
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(layer)
    return xmin, ymin, xmax, ymax


def _check_signal_ports(
    component: gf.Component,
    ports: dict[str, tuple[tuple[float, float], float, float]],
    *,
    port_layer: tuple[int, int] = (1, 0),
) -> None:
    """Check electrical port names, centers, orientations, widths, and layers."""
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


def _lumped_areas(
    *,
    fingers: int,
    finger_length: float,
    finger_gap: float,
    finger_thickness: float,
    n_turns: int,
    bus_bar_spacing: float,
    wire_width: float,
    etch_width: float,
    etch_bbox_margin: float,
) -> tuple[float, float]:
    """Return the metal and etch areas of a lumped-element resonator."""
    overlap = 0.1
    cap_width = 2 * finger_thickness + finger_length + finger_gap
    short_length = cap_width - 4 * wire_width
    wire_gap = 2 * etch_width
    metal_height = n_turns * wire_width + (n_turns - 1) * wire_gap
    inductor_height = metal_height + 2 * etch_width
    cap_height = fingers * finger_thickness + (fingers - 1) * finger_gap
    total_height = cap_height + bus_bar_spacing + inductor_height
    margin = etch_width + etch_bbox_margin

    inductor_area = (
        n_turns * short_length * wire_width + (n_turns - 1) * wire_width * wire_gap
    )
    fingers_area = fingers * finger_length * finger_thickness
    wide_bus_area = 2 * finger_thickness * cap_height
    narrow_bus_area = (
        metal_height + 2 * etch_width + 2 * bus_bar_spacing + wire_width + 2 * overlap
    ) * wire_width
    tab_area = 2 * (wire_width + 2 * overlap) * wire_width
    straight_area = 2 * margin * wire_width
    overlap_area = 6 * overlap * wire_width
    metal_area = (
        inductor_area
        + fingers_area
        + wide_bus_area
        + narrow_bus_area
        + tab_area
        + straight_area
        - overlap_area
    )
    outer_width = cap_width + 2 * margin
    outer_height = total_height + 2 * margin
    etch_area = outer_width * outer_height - metal_area
    return metal_area, etch_area


def test_public_names() -> None:
    """Check the inductor factories and helpers through qpdk's public modules."""
    assert qpdk.cells is cells
    assert qpdk.tech is tech
    for name, factory in (
        ("meander_inductor", meander_inductor),
        ("lumped_element_resonator", lumped_element_resonator),
    ):
        assert getattr(cells, name) is factory
    assert cells.meander_inductor_cross_section is meander_inductor_cross_section
    assert tech.meander_inductor_cross_section is meander_inductor_cross_section
    for name in ("meander_inductor", "lumped_element_resonator"):
        assert PDK.cells[name] is getattr(cells, name)
    for name in (
        "get_etch_section",
        "get_etch_sections",
        "get_meander_wire_gap",
        "meander_n_squares_drawn",
        "meander_round_radius",
        "optimal_hairpin_arm_length",
        "optimal_hairpin_tip_x",
    ):
        assert getattr(tech, name) is getattr(cells, name)


def test_meander_inductor_cross_section() -> None:
    """Check the meander cross-section matches the v9 CPW dimensions."""
    xs = meander_inductor_cross_section()
    assert xs.width == pytest.approx(2.0)
    assert xs.domain == "electrical"
    assert tuple(xs.layer) == (1, 0)
    etch = get_etch_section(xs)
    assert etch.width == pytest.approx(2.0)
    assert etch.offset == pytest.approx(2.0)
    assert tuple(etch.layer) == (1, 1)
    assert get_etch_section("cpw").width == pytest.approx(6.0)


def test_get_etch_section_without_etch() -> None:
    """Check a cross-section without an etch band raises ValueError."""
    with pytest.raises(ValueError, match="etch"):
        get_etch_section(_wire_xs(1.0))


def test_etch_section_ignores_marker_and_ground() -> None:
    """Check offset marker and ground bands are not taken as etch."""
    xs = gf.CrossSection(
        "with_markers",
        [
            (LAYER.M1_DRAW, -1.0, 1.0),
            (LAYER.WG, 3.0, 4.0),
            (LAYER.COUPLING, -4.0, -3.0),
            (LAYER.M1_ETCH, 1.0, 2.0),
        ],
        domain="electrical",
    )
    etch = get_etch_section(xs)
    assert tuple(etch.layer) == (1, 1)
    assert etch.width == pytest.approx(1.0)
    assert etch.offset == pytest.approx(1.5)
    assert [section.width for section in get_etch_sections(xs)] == pytest.approx([1.0])
    marker_only = gf.CrossSection(
        "with_marker_only",
        [
            (LAYER.M1_DRAW, -1.0, 1.0),
            (LAYER.WG, 3.0, 4.0),
            (LAYER.M1_DRAW, -4.0, -3.0),
        ],
        domain="electrical",
    )
    with pytest.raises(ValueError, match="etch"):
        get_etch_section(marker_only)


def test_meander_wire_gap_negative_jax_scalar() -> None:
    """Check a concrete negative JAX scalar gap is rejected."""
    jnp = pytest.importorskip("jax.numpy")
    xs = meander_inductor_cross_section()
    with pytest.raises(ValueError, match="wire_gap must be positive"):
        get_meander_wire_gap(xs, jnp.asarray(-3.0))
    assert float(get_meander_wire_gap(xs, jnp.asarray(1.5))) == pytest.approx(1.5)


def test_meander_wire_gap_inference_and_validation() -> None:
    """Check wire-gap inference, fallback, explicit values, and validation."""
    xs = meander_inductor_cross_section()
    assert get_meander_wire_gap(xs) == pytest.approx(4.0)
    assert get_meander_wire_gap(xs, 1.5) == pytest.approx(1.5)
    assert get_meander_wire_gap(_wire_xs(1.5)) == pytest.approx(1.5)
    for bad_gap in (0.0, -3.0, float("nan")):
        with pytest.raises(ValueError, match="wire_gap must be positive"):
            get_meander_wire_gap(xs, bad_gap)


def test_meander_geometry_helpers() -> None:
    """Check rounding, square-count, and hairpin helper values."""
    assert pytest.approx(0.559) == SHARP_CORNER_SQUARES
    assert pytest.approx(0.577) == CHAMFER_CORNER_SQUARES
    assert set(MEANDER_SQUARES_CONVENTIONS) == {
        "sharp",
        "chamfer",
        "round",
        "optimal",
    }

    assert meander_round_radius(2.0, 4.0) == pytest.approx(3.0)
    assert meander_round_radius(2.0, 4.0, 2.5) == pytest.approx(2.5)
    for bad_radius in (1.0, 3.5):
        with pytest.raises(ValueError, match="radius"):
            meander_round_radius(2.0, 4.0, bad_radius)

    assert meander_n_squares_drawn(1, 40.0, 0.1, 0.1) == pytest.approx(400.0)
    for style in ("sharp", "chamfer", "round", "optimal"):
        assert meander_n_squares_drawn(1, 0.5, 1.0, 1.0, style) == pytest.approx(0.5)

    w, g, length, n = 1.0, 1.0, 14.0, 3
    centreline = n * length / w + (n - 1) * g / w
    assert meander_n_squares_drawn(n, length, w, g, "sharp") == pytest.approx(
        centreline - 2 * (n - 1) * (1 - SHARP_CORNER_SQUARES)
    )
    assert get_meander_wire_gap(_wire_xs(w), g) == pytest.approx(g)

    tip = optimal_hairpin_tip_x(w, 2.0)
    assert tip > 0
    assert optimal_hairpin_arm_length(14.0, w, 2.0) > 0
    with pytest.raises(ValueError, match="optimal"):
        optimal_hairpin_arm_length(4.0, w, 2.0)
    with pytest.raises(ValueError, match="corner_style"):
        meander_n_squares_drawn(n, length, w, g, "bevel")


def test_meander_inductor_defaults() -> None:
    """Check default meander_inductor geometry, ports, settings, and info."""
    component = meander_inductor()
    geometry = _flattened(component)
    assert geometry.area((1, 0)) == pytest.approx(2032.0)
    assert geometry.area((1, 1)) == pytest.approx(5040.0)
    assert geometry.area((102, 0)) == pytest.approx(0.0)
    assert _bounds(geometry, (1, 0)) == pytest.approx((-100.0, -13.0, 100.0, 13.0))
    assert _bounds(geometry, (1, 1)) == pytest.approx((-104.0, -17.0, 104.0, 17.0))

    _check_signal_ports(
        component,
        {
            "o1": ((-100.0, -12.0), 180.0, 2.0),
            "o2": ((100.0, 12.0), 0.0, 2.0),
        },
    )
    assert set(component.settings) == {
        "n_turns",
        "turn_length",
        "cross_section",
        "wire_gap",
        "etch_bbox_margin",
        "add_etch",
        "corner_style",
        "radius",
    }
    assert component.settings["n_turns"] == 5
    assert component.settings["turn_length"] == pytest.approx(200.0)
    assert component.settings["wire_gap"] is None
    assert component.settings["etch_bbox_margin"] == pytest.approx(2.0)
    assert component.settings["add_etch"] is True
    assert component.settings["corner_style"] == "sharp"
    assert component.settings["radius"] is None

    assert set(component.info.keys()) == {
        "total_wire_length",
        "n_squares",
        "n_squares_drawn",
        "n_squares_convention",
        "cross_section_name",
    }
    assert component.info["total_wire_length"] == pytest.approx(1016.0)
    assert component.info["n_squares"] == pytest.approx(508.0)
    assert component.info["n_squares_drawn"] == pytest.approx(504.472)
    assert (
        component.info["n_squares_convention"] == MEANDER_SQUARES_CONVENTIONS["sharp"]
    )
    assert component.info["cross_section_name"] == "meander_inductor_cross_section"


def test_meander_inductor_custom() -> None:
    """Check a custom cross-section, explicit gap, and both port sides."""
    xs = coplanar_waveguide(width=8.0, gap=5.0)
    component = meander_inductor(
        n_turns=3,
        turn_length=50.0,
        cross_section=xs,
        add_etch=False,
    )
    geometry = _flattened(component)
    assert geometry.area((1, 0)) == pytest.approx(1360.0)
    assert geometry.area((1, 1)) == pytest.approx(0.0)
    assert _bounds(geometry, (1, 0)) == pytest.approx((-25.0, -22.0, 25.0, 22.0))
    _check_signal_ports(
        component,
        {
            "o1": ((-25.0, -18.0), 180.0, 8.0),
            "o2": ((25.0, 18.0), 0.0, 8.0),
        },
    )
    assert component.info["total_wire_length"] == pytest.approx(170.0)
    assert component.info["n_squares_drawn"] == pytest.approx(
        meander_n_squares_drawn(3, 50.0, 8.0, 10.0, "sharp")
    )
    assert component.info["cross_section_name"] == "coplanar_waveguide"

    etched = meander_inductor(
        n_turns=3,
        turn_length=50.0,
        cross_section=xs,
        etch_bbox_margin=1.0,
    )
    geometry = _flattened(etched)
    assert geometry.area((1, 0)) == pytest.approx(1360.0)
    assert geometry.area((1, 1)) == pytest.approx(62.0 * 56.0 - 1360.0)
    assert _bounds(geometry, (1, 1)) == pytest.approx((-31.0, -28.0, 31.0, 28.0))

    even = meander_inductor(
        n_turns=2,
        turn_length=40.0,
        cross_section=xs,
        wire_gap=6.0,
        add_etch=False,
    )
    _check_signal_ports(
        even,
        {
            "o1": ((-20.0, -7.0), 180.0, 8.0),
            "o2": ((-20.0, 7.0), 180.0, 8.0),
        },
    )


def test_meander_inductor_corner_styles() -> None:
    """Check all corner styles draw inside the sharp bounding box."""
    xs = _wire_xs(1.0)
    base_area = 3 * 14.0 * 1.0 + 2 * 1.0 * 1.0
    for style in ("sharp", "chamfer", "round", "optimal"):
        component = meander_inductor(
            n_turns=3,
            turn_length=14.0,
            cross_section=xs,
            wire_gap=1.0,
            add_etch=False,
            corner_style=style,
        )
        geometry = _flattened(component)
        assert geometry.area((25, 0)) > 0.0
        assert geometry.area((1, 0)) == pytest.approx(0.0)
        assert _bounds(geometry, (25, 0)) == pytest.approx(
            (-7.0, -2.5, 7.0, 2.5), abs=0.01
        )
        _check_signal_ports(
            component,
            {
                "o1": ((-7.0, -2.0), 180.0, 1.0),
                "o2": ((7.0, 2.0), 0.0, 1.0),
            },
            port_layer=(25, 0),
        )
        assert component.info["n_squares_drawn"] == pytest.approx(
            meander_n_squares_drawn(3, 14.0, 1.0, 1.0, style, None)
        )
        if style == "sharp":
            assert geometry.area((25, 0)) == pytest.approx(base_area)
        elif style == "chamfer":
            cut = (2 - 2**0.5) * 1.0
            assert geometry.area((25, 0)) == pytest.approx(
                base_area - 2 * cut**2, rel=1e-3
            )


def test_meander_inductor_single_run_all_styles() -> None:
    """Check a single run ignores corner style and draws a straight wire."""
    for style in ("sharp", "chamfer", "round", "optimal"):
        component = meander_inductor(
            n_turns=1,
            turn_length=0.5,
            cross_section=_wire_xs(1.0),
            add_etch=False,
            corner_style=style,
        )
        geometry = _flattened(component)
        assert geometry.area((25, 0)) == pytest.approx(0.5)
        assert component.info["n_squares_drawn"] == pytest.approx(0.5)
        _check_signal_ports(
            component,
            {
                "o1": ((-0.25, 0.0), 180.0, 1.0),
                "o2": ((0.25, 0.0), 0.0, 1.0),
            },
            port_layer=(25, 0),
        )


def test_meander_inductor_hairpin_continuity_all_styles() -> None:
    """Check every corner style draws one connected conductor between the ports."""
    xs = _wire_xs(1.0)
    for style in ("sharp", "chamfer", "round", "optimal"):
        component = meander_inductor(
            n_turns=3,
            turn_length=14.0,
            cross_section=xs,
            wire_gap=1.0,
            add_etch=False,
            corner_style=style,
        )
        geometry = _flattened(component)
        merged = gf.merge(geometry, layer=(25, 0))
        polygons = merged.get_polygons(by="tuple").get((25, 0), [])
        assert len(polygons) == 1, style


def _assert_settings_rebuild(factory, component: gf.Component) -> None:
    """Check a component rebuilt from its settings matches the original."""
    rebuilt = factory(**component.settings.model_dump())
    assert rebuilt.settings.model_dump() == component.settings.model_dump()
    assert rebuilt.info.copy() == component.info.copy()
    assert set(rebuilt.ports.names()) == set(component.ports.names())
    for name in component.ports.names():
        assert rebuilt.ports[name].center == pytest.approx(component.ports[name].center)
        assert rebuilt.ports[name].orientation == pytest.approx(
            component.ports[name].orientation
        )
        assert rebuilt.ports[name].width == pytest.approx(component.ports[name].width)
    original_geometry = _flattened(component)
    rebuilt_geometry = _flattened(rebuilt)
    for layer in original_geometry.layer_pairs():
        assert rebuilt_geometry.area(layer) == pytest.approx(
            original_geometry.area(layer)
        )


def test_inductor_settings_rebuild() -> None:
    """Check recorded settings recreate both inductor cells."""
    _assert_settings_rebuild(meander_inductor, meander_inductor())
    _assert_settings_rebuild(lumped_element_resonator, lumped_element_resonator())
    _assert_settings_rebuild(
        meander_inductor,
        meander_inductor(
            n_turns=3,
            turn_length=40.0,
            corner_style="optimal",
            add_etch=False,
        ),
    )
    _assert_settings_rebuild(
        lumped_element_resonator,
        lumped_element_resonator(
            fingers=3,
            finger_length=10.0,
            finger_gap=2.0,
            finger_thickness=3.0,
            n_turns=5,
            bus_bar_spacing=3.0,
            etch_bbox_margin=1.0,
        ),
    )


def test_meander_inductor_validation() -> None:
    """Check invalid meander parameters raise ValueError."""
    with pytest.raises(ValueError, match="at least 1 turn"):
        meander_inductor(n_turns=0)
    with pytest.raises(ValueError, match="turn_length must be positive"):
        meander_inductor(turn_length=0.0)
    with pytest.raises(ValueError, match="wire_gap must be positive"):
        meander_inductor(wire_gap=0.0)
    with pytest.raises(ValueError, match="corner_style"):
        meander_inductor(corner_style="bevel")

    base = {
        "n_turns": 3,
        "turn_length": 14.0,
        "cross_section": _wire_xs(1.0),
        "wire_gap": 1.0,
        "add_etch": False,
    }
    with pytest.raises(ValueError, match="radius"):
        meander_inductor(**base, corner_style="round", radius=0.4)
    with pytest.raises(ValueError, match="radius"):
        meander_inductor(**base, corner_style="round", radius=1.5)
    with pytest.raises(ValueError, match="optimal"):
        meander_inductor(**(base | {"corner_style": "optimal", "turn_length": 4.0}))
    with pytest.raises(ValueError, match="chamfer"):
        meander_inductor(**(base | {"corner_style": "chamfer", "turn_length": 0.5}))
    with pytest.raises(ValueError, match="round"):
        meander_inductor(**(base | {"corner_style": "round", "turn_length": 1.0}))


def test_lumped_element_resonator_defaults() -> None:
    """Check default lumped_element_resonator geometry, ports, settings, and info."""
    component = lumped_element_resonator()
    geometry = _flattened(component)
    assert geometry.area((1, 0)) == pytest.approx(4436.0)
    assert geometry.area((1, 1)) == pytest.approx(5164.0)
    assert geometry.area((102, 0)) == pytest.approx(0.0)
    assert _bounds(geometry, (1, 0)) == pytest.approx((-20.0, -114.0, 20.0, 116.0))
    assert _bounds(geometry, (1, 1)) == pytest.approx((-20.0, -120.0, 20.0, 120.0))
    _check_signal_ports(
        component,
        {
            "o1": ((-20.0, 0.0), 180.0, 2.0),
            "o2": ((20.0, 0.0), 0.0, 2.0),
        },
    )
    assert set(component.settings) == {
        "fingers",
        "finger_length",
        "finger_gap",
        "finger_thickness",
        "n_turns",
        "bus_bar_spacing",
        "cross_section",
        "etch_bbox_margin",
    }
    assert component.settings["fingers"] == 20
    assert component.settings["finger_length"] == pytest.approx(20.0)
    assert component.settings["finger_gap"] == pytest.approx(2.0)
    assert component.settings["finger_thickness"] == pytest.approx(5.0)
    assert component.settings["n_turns"] == 15
    assert component.settings["bus_bar_spacing"] == pytest.approx(4.0)
    assert component.settings["etch_bbox_margin"] == pytest.approx(2.0)

    assert set(component.info.keys()) == {
        "total_wire_length",
        "inductor_n_squares",
        "capacitor_fingers",
        "capacitor_finger_length",
    }
    assert component.info["total_wire_length"] == pytest.approx(420.0)
    assert component.info["inductor_n_squares"] == pytest.approx(210.0)
    assert component.info["capacitor_fingers"] == 20
    assert component.info["capacitor_finger_length"] == pytest.approx(20.0)


def test_lumped_element_resonator_custom() -> None:
    """Check a custom lumped-element resonator geometry and ports."""
    xs = coplanar_waveguide(width=2.0, gap=3.0)
    kwargs = {
        "fingers": 3,
        "finger_length": 10.0,
        "finger_gap": 2.0,
        "finger_thickness": 3.0,
        "n_turns": 5,
        "bus_bar_spacing": 3.0,
        "cross_section": xs,
        "etch_bbox_margin": 1.0,
    }
    component = lumped_element_resonator(**kwargs)
    geometry = _flattened(component)
    metal_area, etch_area = _lumped_areas(
        fingers=3,
        finger_length=10.0,
        finger_gap=2.0,
        finger_thickness=3.0,
        n_turns=5,
        bus_bar_spacing=3.0,
        wire_width=2.0,
        etch_width=3.0,
        etch_bbox_margin=1.0,
    )
    assert geometry.area((1, 0)) == pytest.approx(metal_area, rel=1e-4)
    assert geometry.area((1, 1)) == pytest.approx(etch_area, rel=1e-4)
    assert _bounds(geometry, (1, 0)) == pytest.approx((-13.0, -25.0, 13.0, 28.0))
    assert _bounds(geometry, (1, 1)) == pytest.approx((-13.0, -32.0, 13.0, 32.0))
    _check_signal_ports(
        component,
        {
            "o1": ((-13.0, 0.0), 180.0, 2.0),
            "o2": ((13.0, 0.0), 0.0, 2.0),
        },
    )
    assert component.settings["fingers"] == 3
    assert component.settings["n_turns"] == 5
    assert component.info["total_wire_length"] == pytest.approx(78.0)
    assert component.info["inductor_n_squares"] == pytest.approx(39.0)
    assert component.info["capacitor_fingers"] == 3
    assert component.info["capacitor_finger_length"] == pytest.approx(10.0)


def test_lumped_element_resonator_m2_layers() -> None:
    """Check a lumped-element resonator on M2 draws and ports on M2 only."""
    xs = coplanar_waveguide(
        width=2.0,
        gap=3.0,
        waveguide_layer=(2, 0),
        etch_layer=(2, 1),
    )
    component = lumped_element_resonator(
        fingers=3,
        finger_length=10.0,
        finger_gap=2.0,
        finger_thickness=3.0,
        n_turns=5,
        bus_bar_spacing=3.0,
        cross_section=xs,
        etch_bbox_margin=1.0,
    )
    geometry = _flattened(component)
    assert geometry.area((1, 0)) == pytest.approx(0.0)
    assert geometry.area((1, 1)) == pytest.approx(0.0)
    assert geometry.area((2, 0)) > 0.0
    assert geometry.area((2, 1)) > 0.0
    _check_signal_ports(
        component,
        {
            "o1": ((-13.0, 0.0), 180.0, 2.0),
            "o2": ((13.0, 0.0), 0.0, 2.0),
        },
        port_layer=(2, 0),
    )


def test_lumped_element_resonator_validation() -> None:
    """Check invalid lumped-element resonator parameters raise ValueError."""
    with pytest.raises(ValueError, match="odd"):
        lumped_element_resonator(n_turns=4)
    with pytest.raises(ValueError, match="bus_bar_spacing must be positive"):
        lumped_element_resonator(bus_bar_spacing=0.0)
    with pytest.raises(ValueError, match="non-positive"):
        lumped_element_resonator(
            fingers=1,
            finger_length=1.0,
            finger_gap=1.0,
            finger_thickness=1.0,
            n_turns=3,
        )
    with pytest.raises(ValueError, match="etch"):
        lumped_element_resonator(cross_section=_wire_xs(1.0))
