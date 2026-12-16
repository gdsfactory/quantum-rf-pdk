"""Geometry, port, metadata, validation, and continuity tests for the v10 JPA cells."""

from __future__ import annotations

import math
from functools import partial

import gdsfactory as gf
import pytest

from qpdk import cells

cpw_jpa = cells.cpw_jpa
squid_termination = cells.squid_termination
squid_junction = cells.squid_junction
coplanar_waveguide = cells.coplanar_waveguide

M1_DRAW = (1, 0)
M1_ETCH = (1, 1)
WG = (102, 0)
JJ_AREA = (20, 0)
JJ_PATCH = (20, 1)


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


def _check_port(
    port: gf.Port,
    *,
    center: tuple[float, float],
    orientation: float,
    width: float,
    layer: tuple[int, int],
    port_type: str = "electrical",
    abs_tol: float = 1e-6,
) -> None:
    """Check a port's placement, width, layer, type and domain."""
    assert port.center == pytest.approx(center, abs=abs_tol)
    assert port.orientation % 360 == pytest.approx(orientation % 360)
    assert port.width == pytest.approx(width)
    assert tuple(port.layer) == layer
    assert port.port_type == port_type
    assert port.domain == ("unspecified" if port_type == "placement" else "electrical")


def _layer_component(
    component: gf.Component, layer: tuple[int, int], *, target: tuple[int, int]
) -> gf.Component:
    """Return a flat component holding one layer's polygons on a probe layer."""
    result = gf.Component()
    for polygon in component.polygons(layer):
        points = [(float(x), float(y)) for x, y in polygon]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        result.add_polygon(points, layer=target)
    return result


def _empty_junction() -> gf.Component:
    """Return a junction stand-in with no JJ_PATCH contacts."""
    return gf.Component()


def _asymmetric_squid() -> gf.Component:
    """Return a SQUID stand-in whose lead-side contacts are unevenly spaced.

    The contacts are drawn at -45 degrees so they line up along x once
    :func:`squid_termination` rotates the SQUID by 45 degrees.
    """
    component = gf.Component()
    angle = math.radians(-45.0)
    cos_angle = math.cos(angle)
    sin_angle = math.sin(angle)
    for x in (-6.0, -1.0, 3.5):
        corners = (
            (x - 0.5, -0.5),
            (x + 0.5, -0.5),
            (x + 0.5, 0.5),
            (x - 0.5, 0.5),
        )
        component.add_polygon(
            [
                (
                    px * cos_angle - py * sin_angle,
                    px * sin_angle + py * cos_angle,
                )
                for px, py in corners
            ],
            layer=JJ_PATCH,
        )
    return component


def test_factory_tags() -> None:
    """Check the JPA factory tags are preserved."""
    assert set(squid_termination.tags) == {"junctions", "terminations"}
    assert set(cpw_jpa.tags) == {"resonators", "junctions"}


def test_squid_termination_defaults() -> None:
    """Check the default SQUID termination masks, ports, info and settings."""
    component = squid_termination()
    assert not component.has_bare_children
    junction_instances = [
        instance
        for instance in component.insts
        if instance.cell.name.startswith("squid_junction")
    ]
    assert len(junction_instances) == 1
    assert set(component.settings) == {"length", "cross_section", "junction_spec"}
    assert component.settings["length"] == pytest.approx(10.0)
    assert component.settings["cross_section"] == "cpw"

    assert set(component.ports.names()) == {"o1", "squid"}
    assert len(component.ports) == 2
    _check_port(
        component.ports["o1"],
        center=(0.0, 0.0),
        orientation=180.0,
        width=10.0,
        layer=M1_DRAW,
    )
    _check_port(
        component.ports["squid"],
        center=(15.002, 0.0),
        orientation=0.0,
        width=19.304,
        layer=JJ_AREA,
        port_type="placement",
        abs_tol=1e-3,
    )

    assert set(component.info.keys()) == {
        "length",
        "pocket_width",
        "junction_gap",
        "loop_area",
        "squid_bbox_xmax",
    }
    assert component.info["length"] == pytest.approx(10.0)
    assert component.info["pocket_width"] == pytest.approx(22.0)
    assert component.info["junction_gap"] == pytest.approx(10.005)
    assert component.info["loop_area"] == 4
    assert component.info["squid_bbox_xmax"] == pytest.approx(24.654)

    geometry = _flattened(component)
    assert set(geometry.get_polygons(by="tuple")) == {
        M1_DRAW,
        M1_ETCH,
        WG,
        JJ_AREA,
        JJ_PATCH,
    }
    assert geometry.area(M1_DRAW) == pytest.approx(100.0)
    assert geometry.area(M1_ETCH) == pytest.approx(340.132)
    assert geometry.area(WG) == pytest.approx(100.0)
    assert geometry.area(JJ_AREA) > 0.0
    assert geometry.area(JJ_PATCH) == pytest.approx(6.0, abs=0.01)
    assert _bounds(geometry, M1_DRAW) == pytest.approx((0.0, -5.0, 10.0, 5.0))
    assert _bounds(geometry, M1_ETCH) == pytest.approx((0.0, -11.0, 20.006, 11.0))
    assert _bounds(geometry, WG) == pytest.approx((0.0, -5.0, 10.0, 5.0))
    assert _bounds(geometry, JJ_PATCH) == pytest.approx(
        (9.116, -4.472, 20.889, 4.473), abs=1e-2
    )


def test_squid_termination_custom_cross_section() -> None:
    """Check a custom cross-section and lead length propagate to the masks."""
    xs = coplanar_waveguide(width=12.0, gap=7.0)
    component = squid_termination(length=20.0, cross_section=xs)
    _check_port(
        component.ports["o1"],
        center=(0.0, 0.0),
        orientation=180.0,
        width=12.0,
        layer=M1_DRAW,
    )
    _check_port(
        component.ports["squid"],
        center=(25.002, 0.0),
        orientation=0.0,
        width=19.304,
        layer=JJ_AREA,
        port_type="placement",
        abs_tol=1e-3,
    )
    assert component.info["length"] == pytest.approx(20.0)
    assert component.info["pocket_width"] == pytest.approx(26.0)
    assert component.info["junction_gap"] == pytest.approx(10.005)
    assert component.info["squid_bbox_xmax"] == pytest.approx(34.654)

    geometry = _flattened(component)
    assert geometry.area(M1_DRAW) == pytest.approx(240.0)
    assert geometry.area(M1_ETCH) == pytest.approx(540.156)
    assert _bounds(geometry, M1_DRAW) == pytest.approx((0.0, -6.0, 20.0, 6.0))
    assert _bounds(geometry, M1_ETCH) == pytest.approx((0.0, -13.0, 30.006, 13.0))


def test_squid_termination_shorts_lead_to_ground() -> None:
    """Every SQUID contact patch lands on either the lead or the ground plane."""
    geometry = _flattened(squid_termination())
    probe = (901, 0)
    lead = _layer_component(geometry, M1_DRAW, target=probe)
    etch = _layer_component(geometry, M1_ETCH, target=probe)
    patch_polygons = geometry.get_polygons(layer=JJ_PATCH, merge=True)
    assert len(patch_polygons) == 4
    on_lead = 0
    on_ground = 0
    for polygon in patch_polygons:
        patch = gf.Component()
        points = [(float(x), float(y)) for x, y in polygon]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        patch.add_polygon(points, layer=probe)
        patch_area = patch.area(probe)
        lead_overlap = gf.boolean(patch, lead, operation="and", layer=probe).area(probe)
        etch_overlap = gf.boolean(patch, etch, operation="and", layer=probe).area(probe)
        touches_lead = lead_overlap > 1e-6
        touches_ground = patch_area - lead_overlap - etch_overlap > 1e-6
        assert touches_lead != touches_ground
        on_lead += int(touches_lead)
        on_ground += int(touches_ground)
    assert on_lead > 0
    assert on_ground > 0


def test_squid_termination_validation() -> None:
    """Check invalid SQUID contacts are rejected with the documented errors."""
    with pytest.raises(ValueError, match="contacts on both sides"):
        squid_termination(junction_spec=_empty_junction)
    with pytest.raises(ValueError, match="centre conductor width"):
        squid_termination(junction_spec=squid_junction)
    with pytest.raises(ValueError, match="wholly over the etched pocket"):
        squid_termination(junction_spec=_asymmetric_squid)


def test_cpw_jpa_defaults() -> None:
    """Check the default JPA ports, masks, info and settings."""
    component = cpw_jpa()
    assert not component.has_bare_children
    assert set(component.settings) == {
        "length",
        "meanders",
        "bend_spec",
        "cross_section",
        "coupling_capacitor_spec",
        "termination_spec",
        "pump_length",
        "pump_gap",
        "pump_offset",
    }
    assert component.settings["length"] == pytest.approx(4680.0)
    assert component.settings["meanders"] == 6
    assert component.settings["cross_section"] == "cpw"
    assert component.settings["pump_length"] == pytest.approx(200.0)
    assert component.settings["pump_gap"] == pytest.approx(2.0)
    assert component.settings["pump_offset"] == pytest.approx(20.0)

    assert set(component.ports.names()) == {"o1", "o2"}
    assert len(component.ports) == 2
    _check_port(
        component.ports["o1"],
        center=(-33.0, 0.0),
        orientation=180.0,
        width=10.0,
        layer=M1_DRAW,
    )
    _check_port(
        component.ports["o2"],
        center=(468.573, -1380.0),
        orientation=270.0,
        width=10.0,
        layer=M1_DRAW,
        abs_tol=1e-3,
    )

    assert set(component.info.keys()) == {
        "length",
        "cross_section",
        "resonator_type",
        "coupling_fingers",
        "coupling_finger_length",
        "coupling_finger_gap",
        "coupling_thickness",
        "squid_loop_area",
        "pump_gap",
        "pump_offset",
    }
    assert component.info["length"] == pytest.approx(4680.0)
    assert component.info["cross_section"] == "coplanar_waveguide"
    assert component.info["resonator_type"] == "quarter_wave"
    assert component.info["coupling_fingers"] == 8
    assert component.info["coupling_finger_length"] == pytest.approx(50.0)
    assert component.info["coupling_finger_gap"] == pytest.approx(2.0)
    assert component.info["coupling_thickness"] == pytest.approx(5.0)
    assert component.info["squid_loop_area"] == 4
    assert component.info["pump_gap"] == pytest.approx(2.0)
    assert component.info["pump_offset"] == pytest.approx(20.0)

    geometry = _flattened(component)
    assert set(geometry.get_polygons(by="tuple")) == {
        M1_DRAW,
        M1_ETCH,
        WG,
        JJ_AREA,
        JJ_PATCH,
    }


def test_pump_runs_past_ground_side_of_squid() -> None:
    """The pump slot is ``pump_gap`` past the SQUID, its short ``pump_offset`` up."""
    pump_length, pump_gap, pump_offset = 200.0, 2.0, 20.0
    component = cpw_jpa(
        pump_length=pump_length, pump_gap=pump_gap, pump_offset=pump_offset
    )
    termination = next(
        instance
        for instance in component.insts
        if "squid_termination" in instance.cell.cell_name()
    )
    squid = termination.ports["squid"]
    xs = coplanar_waveguide()
    pump_slot_x = (
        component.ports["o2"].dx - xs.width / 2 - cells.get_etch_section(xs).width
    )
    termination_xmax = termination.origin[0] + termination.cell.info["squid_bbox_xmax"]
    assert pump_slot_x == pytest.approx(termination_xmax + pump_gap, abs=1e-3)
    assert component.ports["o2"].dy == pytest.approx(
        squid.dy + pump_offset - pump_length, abs=1e-3
    )
    assert component.ports["o2"].orientation == pytest.approx(270.0)


def test_cpw_jpa_long_length_pump_position() -> None:
    """The pump follows the longer resonator for a longer JPA."""
    component = cpw_jpa(length=4900.0)
    _check_port(
        component.ports["o2"],
        center=(500.001, -1380.0),
        orientation=270.0,
        width=10.0,
        layer=M1_DRAW,
        abs_tol=1e-3,
    )


def test_cross_section_reaches_every_child() -> None:
    """A custom cross-section is used by the capacitor, resonator and termination."""
    xs = partial(coplanar_waveguide, width=12.0, gap=7.0)
    component = cpw_jpa(cross_section=xs)
    for name in ("interdigital_capacitor", "resonator", "squid_termination"):
        instance = next(
            instance
            for instance in component.insts
            if name in instance.cell.cell_name()
        )
        assert instance.ports["o1"].width == pytest.approx(12.0)
    assert component.ports["o1"].width == pytest.approx(12.0)
    assert component.ports["o2"].width == pytest.approx(12.0)


def test_length_must_exceed_termination_lead() -> None:
    """A JPA shorter than its SQUID lead has no room for the resonator."""
    with pytest.raises(ValueError, match="must exceed"):
        cpw_jpa(length=5.0)
