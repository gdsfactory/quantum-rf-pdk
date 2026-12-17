"""Geometry, mask, port, and settings tests for the QPDK v10 transition cells."""

from __future__ import annotations

import importlib
import json
import math

import gdsfactory as gf
import numpy as np
import pytest

import qpdk
from qpdk import PDK, cells, tech
from qpdk._v10 import transitions

M1_DRAW = (1, 0)
M1_ETCH = (1, 1)
M2_DRAW = (2, 0)
M2_ETCH = (2, 1)
MB_DRAW = (3, 0)
MB_ETCH = (3, 1)
MB2_DRAW = (4, 0)
MB2_ETCH = (4, 1)
WG = (102, 0)
TSV = (31, 0)
TSV2 = (32, 0)
IND = (30, 0)

_ALL_LAYERS = (
    M1_DRAW,
    M1_ETCH,
    M2_DRAW,
    M2_ETCH,
    MB_DRAW,
    MB_ETCH,
    MB2_DRAW,
    MB2_ETCH,
    WG,
    TSV,
    TSV2,
    IND,
)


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


def _stadium_area(width: float, length: float, n: int = 32) -> float:
    """Return the area of the sampled stadium polygon used by the TSV cell."""
    radius = width / 2
    dx = max(length - width, 0.0) / 2
    arc_area = (n - 1) * radius**2 * math.sin(math.pi / (n - 1))
    return 4 * dx * radius + arc_area


def _stadium_bounds(
    width: float, length: float, n: int = 32
) -> tuple[float, float, float, float]:
    """Return xmin, ymin, xmax and ymax of the sampled stadium polygon."""
    radius = width / 2
    dx = max(length - width, 0.0) / 2
    t = np.linspace(-np.pi / 2, np.pi / 2, n)
    right_x = dx + radius * np.cos(t)
    right_y = radius * np.sin(t)
    left_x = -dx - radius * np.cos(t)
    left_y = -radius * np.sin(t)
    xs = np.concatenate((right_x, left_x))
    ys = np.concatenate((right_y, left_y))
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def _circle_area(radius: float, sides: int = 144) -> float:
    """Return the area of the regular polygon of a gdsfactory circle."""
    return 0.5 * sides * radius**2 * math.sin(2 * math.pi / sides)


def _check_signal_port(
    port: gf.Port,
    *,
    center: tuple[float, float],
    orientation: float,
    width: float,
    layer: tuple[int, int],
) -> None:
    """Check a signal port's placement, size, layer, and electrical domain."""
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
    layer: tuple[int, int],
) -> None:
    """Check a placement port's placement, size, layer, and unspecified domain."""
    assert port.center == pytest.approx(center)
    assert port.orientation % 360 == pytest.approx(orientation % 360)
    assert port.width == pytest.approx(width)
    assert tuple(port.layer) == layer
    assert port.domain == "unspecified"
    assert port.port_type == "placement"


def _check_cross_section(
    xs: gf.CrossSection,
    *,
    width: float,
    gap: float,
    draw_layer: tuple[int, int],
    etch_layer: tuple[int, int],
) -> None:
    """Check a CPW profile's width, domain, and mask bands."""
    assert xs.width == pytest.approx(width)
    assert xs.layer == draw_layer
    assert xs.radius_min == pytest.approx((width + 2 * gap) / 2)
    assert xs.domain == "electrical"

    expected = [
        (draw_layer, -width / 2, width / 2),
        (etch_layer, width / 2, width / 2 + gap),
        (etch_layer, -width / 2 - gap, -width / 2),
        (WG, -width / 2, width / 2),
    ]
    bands = xs.bands()
    assert len(bands) == len(expected)
    for band, (layer, low, high) in zip(bands, expected, strict=True):
        assert tuple(band[0]) == layer
        assert band[1] == pytest.approx(low)
        assert band[2] == pytest.approx(high)


def _assert_empty_layers(
    geometry: gf.Component, drawn_layers: set[tuple[int, int]]
) -> None:
    """Assert every tracked layer outside drawn_layers has no geometry."""
    for layer in _ALL_LAYERS:
        if layer not in drawn_layers:
            assert geometry.area(layer) == pytest.approx(0.0), layer


def test_public_module_surface() -> None:
    """Check the transition cells and profiles are registered publicly."""
    assert importlib.import_module("qpdk._v10.transitions") is transitions
    assert qpdk.cells is cells is tech
    assert transitions.cpw is transitions.coplanar_waveguide
    assert transitions.cpw_backside is transitions.coplanar_waveguide_backside
    assert transitions.cpw_top is transitions.coplanar_waveguide_top
    assert transitions.cpw_top_backside is transitions.coplanar_waveguide_top_backside

    for name in (
        "taper_cross_section",
        "tsv_transition",
        "tsv_transition_double_sided",
        "bump_transition",
    ):
        factory = getattr(transitions, name)
        assert callable(factory)
        assert getattr(cells, name) is factory
        assert getattr(tech, name) is factory
        assert PDK.cells[name] is factory

    for name in (
        "coplanar_waveguide",
        "coplanar_waveguide_backside",
        "coplanar_waveguide_top",
        "coplanar_waveguide_top_backside",
        "cpw",
        "cpw_backside",
        "cpw_top",
        "cpw_top_backside",
    ):
        profile = getattr(transitions, name)
        assert callable(profile)
        assert getattr(cells, name) is profile
        assert getattr(tech, name) is profile

    profile_leaves = {name.rsplit(".", 1)[-1] for name in PDK.cross_sections}
    assert {
        "coplanar_waveguide",
        "coplanar_waveguide_backside",
        "coplanar_waveguide_top",
        "coplanar_waveguide_top_backside",
    } <= profile_leaves
    assert cells.CHIP_LAYERS is transitions.CHIP_LAYERS
    assert cells.ChipLayers is transitions.ChipLayers
    assert cells.Chip is transitions.Chip


def test_factory_tags() -> None:
    """Check the transition cells keep the v9 factory tags."""
    assert set(transitions.tsv_transition.tags) == {
        "interconnects",
        "3d-integration",
        "waveguides",
    }
    assert set(transitions.tsv_transition_double_sided.tags) == {
        "interconnects",
        "3d-integration",
        "waveguides",
    }
    assert set(transitions.bump_transition.tags) == {
        "interconnects",
        "flip-chip",
        "3d-integration",
        "waveguides",
    }


def test_chip_layers() -> None:
    """Check both chips map to their own metal, etch, via, and CPW names."""
    assert set(transitions.CHIP_LAYERS) == {"bottom", "top"}
    bottom = transitions.CHIP_LAYERS["bottom"]
    assert (
        bottom.front_draw,
        bottom.front_etch,
        bottom.back_draw,
        bottom.back_etch,
        bottom.tsv,
    ) == (M1_DRAW, M1_ETCH, MB_DRAW, MB_ETCH, TSV)
    assert bottom.front_cross_section == "cpw"
    assert bottom.back_cross_section == "cpw_backside"
    top = transitions.CHIP_LAYERS["top"]
    assert (
        top.front_draw,
        top.front_etch,
        top.back_draw,
        top.back_etch,
        top.tsv,
    ) == (M2_DRAW, M2_ETCH, MB2_DRAW, MB2_ETCH, TSV2)
    assert top.front_cross_section == "cpw_top"
    assert top.back_cross_section == "cpw_top_backside"


@pytest.mark.parametrize(
    ("name", "draw_layer", "etch_layer"),
    [
        ("cpw", M1_DRAW, M1_ETCH),
        ("coplanar_waveguide", M1_DRAW, M1_ETCH),
        ("cpw_backside", MB_DRAW, MB_ETCH),
        ("coplanar_waveguide_backside", MB_DRAW, MB_ETCH),
        ("cpw_top", M2_DRAW, M2_ETCH),
        ("coplanar_waveguide_top", M2_DRAW, M2_ETCH),
        ("cpw_top_backside", MB2_DRAW, MB2_ETCH),
        ("coplanar_waveguide_top_backside", MB2_DRAW, MB2_ETCH),
    ],
)
def test_named_cpw_profiles(
    name: str,
    draw_layer: tuple[int, int],
    etch_layer: tuple[int, int],
) -> None:
    """Check every named CPW profile keeps the default dimensions and masks."""
    profile = getattr(transitions, name)()
    _check_cross_section(
        profile,
        width=10.0,
        gap=6.0,
        draw_layer=draw_layer,
        etch_layer=etch_layer,
    )


def test_taper_cross_section_defaults() -> None:
    """Check the default taper cell geometry, ports, and settings."""
    component = transitions.taper_cross_section()
    geometry = _flattened(component)
    assert geometry.area(M1_DRAW) == pytest.approx(100.0)
    assert geometry.area(M1_ETCH) == pytest.approx(120.0)
    assert geometry.area(WG) == pytest.approx(100.0)
    assert _bounds(geometry, M1_DRAW) == pytest.approx((0.0, -5.0, 10.0, 5.0))
    assert _bounds(geometry, M1_ETCH) == pytest.approx((0.0, -11.0, 10.0, 11.0))
    _assert_empty_layers(geometry, {M1_DRAW, M1_ETCH, WG})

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
        center=(10.0, 0.0),
        orientation=0.0,
        width=10.0,
        layer=M1_DRAW,
    )

    assert set(component.settings) == {
        "cross_section1",
        "cross_section2",
        "length",
        "npoints",
        "linear",
        "width_type",
        "exclude_layers",
    }
    assert component.settings["cross_section1"] == "cpw"
    assert component.settings["cross_section2"] == "cpw"
    assert component.settings["length"] == pytest.approx(10.0)
    assert component.settings["npoints"] == 100
    assert component.settings["linear"] is False
    assert component.settings["width_type"] == "sine"
    assert component.settings["exclude_layers"] is None


def test_taper_cross_section_linear_dict_spec() -> None:
    """Check a linear taper to a named dict profile keeps exact masks."""
    component = transitions.taper_cross_section(
        cross_section1="cpw",
        cross_section2={
            "cross_section": "coplanar_waveguide",
            "settings": {"width": 20.0, "gap": 6.0},
        },
        length=40.0,
        npoints=21,
        linear=True,
    )
    geometry = _flattened(component)
    assert geometry.area(M1_DRAW) == pytest.approx(600.0)
    assert geometry.area(M1_ETCH) == pytest.approx(480.0)
    assert geometry.area(WG) == pytest.approx(600.0)
    assert _bounds(geometry, M1_DRAW) == pytest.approx((0.0, -10.0, 40.0, 10.0))
    assert _bounds(geometry, M1_ETCH) == pytest.approx((0.0, -16.0, 40.0, 16.0))
    _assert_empty_layers(geometry, {M1_DRAW, M1_ETCH, WG})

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
        center=(40.0, 0.0),
        orientation=0.0,
        width=20.0,
        layer=M1_DRAW,
    )
    settings = component.settings
    assert settings["linear"] is True
    assert settings["length"] == pytest.approx(40.0)
    assert settings["cross_section2"]["cross_section"] == "coplanar_waveguide"
    assert settings["cross_section2"]["settings"]["width"] == pytest.approx(20.0)


def test_taper_cross_section_rejects_mismatched_core_layers() -> None:
    """Check tapers reject cross-sections whose core layers differ."""
    with pytest.raises(ValueError, match="same core layer"):
        transitions.taper_cross_section(cross_section2="cpw_top")
    with pytest.raises(ValueError, match="same core layer"):
        transitions.taper_cross_section(
            cross_section1="cpw_top_backside",
            cross_section2="cpw_top",
        )
    with pytest.raises(ValueError, match="same core layer"):
        transitions.taper_cross_section(
            cross_section1="cpw_backside",
            cross_section2="cpw",
        )


def test_taper_cross_section_chip_profiles() -> None:
    """Check tapers on the top and backside chip profiles keep their masks."""
    top = transitions.taper_cross_section(
        cross_section1="cpw_top",
        cross_section2="cpw_top",
        length=20.0,
    )
    top_geometry = _flattened(top)
    assert top_geometry.area(M2_DRAW) == pytest.approx(200.0)
    assert top_geometry.area(M2_ETCH) == pytest.approx(240.0)
    assert top_geometry.area(WG) == pytest.approx(200.0)
    assert _bounds(top_geometry, M2_DRAW) == pytest.approx((0.0, -5.0, 20.0, 5.0))
    assert _bounds(top_geometry, M2_ETCH) == pytest.approx((0.0, -11.0, 20.0, 11.0))
    _assert_empty_layers(top_geometry, {M2_DRAW, M2_ETCH, WG})
    _check_signal_port(
        top.ports["o1"],
        center=(0.0, 0.0),
        orientation=180.0,
        width=10.0,
        layer=M2_DRAW,
    )

    backside = transitions.taper_cross_section(
        cross_section1="cpw_backside",
        cross_section2={
            "cross_section": "coplanar_waveguide",
            "settings": {
                "width": 20.0,
                "gap": 10.0,
                "waveguide_layer": "MB_DRAW",
                "etch_layer": "MB_ETCH",
            },
        },
        length=10.0,
        linear=True,
    )
    back_geometry = _flattened(backside)
    assert back_geometry.area(MB_DRAW) == pytest.approx(150.0)
    assert back_geometry.area(MB_ETCH) == pytest.approx(160.0)
    assert back_geometry.area(WG) == pytest.approx(150.0)
    assert _bounds(back_geometry, MB_DRAW) == pytest.approx((0.0, -10.0, 10.0, 10.0))
    assert _bounds(back_geometry, MB_ETCH) == pytest.approx((0.0, -20.0, 10.0, 20.0))
    _assert_empty_layers(back_geometry, {MB_DRAW, MB_ETCH, WG})
    _check_signal_port(
        backside.ports["o2"],
        center=(10.0, 0.0),
        orientation=0.0,
        width=20.0,
        layer=MB_DRAW,
    )


def _check_tsv_transition_masks(
    geometry: gf.Component,
    *,
    chip: str,
    double_sided: bool,
) -> None:
    """Check the default TSV transition masks and layer bounds for one chip."""
    layers = {
        "bottom": (M1_DRAW, M1_ETCH, MB_DRAW, MB_ETCH, TSV),
        "top": (M2_DRAW, M2_ETCH, MB2_DRAW, MB2_ETCH, TSV2),
    }[chip]
    front_draw, front_etch, back_draw, back_etch, tsv_layer = layers
    pad_stadium = _stadium_area(14.0, 24.0)
    draw_area = 3700.0 + 8 * pad_stadium
    tsv_area = 10 * _stadium_area(10.0, 20.0)
    _, pad_ymin, pad_xmax, pad_ymax = _stadium_bounds(14.0, 24.0)
    via_xmin, via_ymin, via_xmax, via_ymax = _stadium_bounds(10.0, 20.0)
    ground_via_x = 45.0
    ground_via_y = 59.0
    pad_half_x = ground_via_x + pad_xmax
    pad_half_y = max(abs(pad_ymin), pad_ymax) + ground_via_y
    via_half_x = ground_via_x + max(abs(via_xmin), via_xmax)
    via_half_y = ground_via_y + max(abs(via_ymin), via_ymax)

    assert geometry.area(front_draw) == pytest.approx(draw_area, rel=1e-3)
    assert _bounds(geometry, front_draw) == pytest.approx(
        (-115.0, -pad_half_y, pad_half_x, pad_half_y), abs=1e-3
    )
    assert geometry.area(front_etch) == pytest.approx(6552.0, rel=1e-4)
    assert _bounds(geometry, front_etch) == pytest.approx(
        (-115.0, -44.0, 39.0, 44.0), abs=1e-3
    )
    assert geometry.area(tsv_layer) == pytest.approx(tsv_area, rel=1e-3)
    assert _bounds(geometry, tsv_layer) == pytest.approx(
        (-via_half_x, -via_half_y, via_half_x, via_half_y), abs=1e-3
    )
    assert len(geometry.polygons(tsv_layer)) == 10

    if double_sided:
        assert geometry.area(back_draw) == pytest.approx(draw_area, rel=1e-3)
        assert _bounds(geometry, back_draw) == pytest.approx(
            (-pad_half_x, -pad_half_y, 115.0, pad_half_y), abs=1e-3
        )
        assert geometry.area(back_etch) == pytest.approx(6552.0, rel=1e-4)
        assert _bounds(geometry, back_etch) == pytest.approx(
            (-39.0, -44.0, 115.0, 44.0), abs=1e-3
        )
        assert geometry.area(WG) == pytest.approx(6200.0, rel=1e-4)
        assert _bounds(geometry, WG) == pytest.approx(
            (-115.0, -20.0, 115.0, 20.0), abs=1e-3
        )
    else:
        back_draw_area = 1200.0 + 8 * pad_stadium
        assert geometry.area(back_draw) == pytest.approx(back_draw_area, rel=1e-3)
        assert _bounds(geometry, back_draw) == pytest.approx(
            (-pad_half_x, -pad_half_y, pad_half_x, pad_half_y), abs=1e-3
        )
        assert geometry.area(back_etch) == pytest.approx(5664.0, rel=1e-4)
        assert _bounds(geometry, back_etch) == pytest.approx(
            (-39.0, -44.0, 39.0, 44.0), abs=1e-3
        )
        assert geometry.area(WG) == pytest.approx(3700.0, rel=1e-4)
        assert _bounds(geometry, WG) == pytest.approx(
            (-115.0, -20.0, 15.0, 20.0), abs=1e-3
        )

    _assert_empty_layers(
        geometry,
        {front_draw, front_etch, back_draw, back_etch, tsv_layer, WG},
    )


@pytest.mark.parametrize(
    ("chip", "front_draw", "back_draw"),
    [("bottom", M1_DRAW, MB_DRAW), ("top", M2_DRAW, MB2_DRAW)],
)
def test_tsv_transition_defaults(
    chip: str,
    front_draw: tuple[int, int],
    back_draw: tuple[int, int],
) -> None:
    """Check the default single-sided TSV transition on both chips."""
    component = transitions.tsv_transition(chip=chip)

    # Also construct with the named chip profile to exercise string lookup.
    layers = transitions.CHIP_LAYERS[chip]
    named = transitions.tsv_transition(
        chip=chip,
        cross_section=layers.front_cross_section,
    )
    assert _flattened(named).area(front_draw) == pytest.approx(
        _flattened(component).area(front_draw)
    )
    assert named.settings["cross_section"] == layers.front_cross_section

    geometry = _flattened(component)
    _check_tsv_transition_masks(geometry, chip=chip, double_sided=False)

    assert set(component.ports.names()) == {"o1", "backside"}
    _check_signal_port(
        component.ports["o1"],
        center=(-115.0, 0.0),
        orientation=180.0,
        width=10.0,
        layer=front_draw,
    )
    _check_placement_port(
        component.ports["backside"],
        center=(0.0, 0.0),
        orientation=0.0,
        width=40.0,
        layer=back_draw,
    )
    assert set(component.settings) == {
        "cross_section",
        "taper_length",
        "pad_width",
        "pad_gap",
        "pad_length",
        "via_width",
        "via_length",
        "via_pad_margin",
        "n_signal_vias",
        "signal_via_pitch",
        "n_ground_vias_per_side",
        "ground_via_pitch",
        "ground_via_distance",
        "chip",
    }
    assert component.settings["cross_section"] is None
    assert component.settings["taper_length"] == pytest.approx(100.0)
    assert component.settings["pad_width"] == pytest.approx(40.0)
    assert component.settings["pad_gap"] == pytest.approx(24.0)
    assert component.settings["pad_length"] == pytest.approx(30.0)
    assert component.settings["n_signal_vias"] == 2
    assert component.settings["n_ground_vias_per_side"] == 4
    assert component.settings["chip"] == chip


@pytest.mark.parametrize(
    ("chip", "front_draw", "back_draw"),
    [("bottom", M1_DRAW, MB_DRAW), ("top", M2_DRAW, MB2_DRAW)],
)
def test_tsv_transition_double_sided_defaults(
    chip: str,
    front_draw: tuple[int, int],
    back_draw: tuple[int, int],
) -> None:
    """Check the default double-sided TSV transition on both chips."""
    component = transitions.tsv_transition_double_sided(chip=chip)
    geometry = _flattened(component)
    _check_tsv_transition_masks(geometry, chip=chip, double_sided=True)

    assert set(component.ports.names()) == {"o1", "o2"}
    _check_signal_port(
        component.ports["o1"],
        center=(-115.0, 0.0),
        orientation=180.0,
        width=10.0,
        layer=front_draw,
    )
    _check_signal_port(
        component.ports["o2"],
        center=(115.0, 0.0),
        orientation=0.0,
        width=10.0,
        layer=back_draw,
    )
    assert set(component.settings) == {
        "cross_section",
        "cross_section_backside",
        "taper_length",
        "taper_length_backside",
        "pad_width",
        "pad_gap",
        "pad_length",
        "via_width",
        "via_length",
        "via_pad_margin",
        "n_signal_vias",
        "signal_via_pitch",
        "n_ground_vias_per_side",
        "ground_via_pitch",
        "ground_via_distance",
        "chip",
    }
    assert component.settings["cross_section"] is None
    assert component.settings["cross_section_backside"] is None
    assert component.settings["taper_length"] == pytest.approx(100.0)
    assert component.settings["taper_length_backside"] == pytest.approx(100.0)
    assert component.settings["chip"] == chip


def test_tsv_transition_custom_dimensions() -> None:
    """Check custom TSV transition dimensions, via placement, and cross-section."""
    component = transitions.tsv_transition(
        cross_section={
            "cross_section": "cpw",
            "settings": {"width": 12.0, "gap": 7.0},
        },
        taper_length=20.0,
        pad_width=30.0,
        pad_gap=18.0,
        pad_length=20.0,
        via_width=8.0,
        via_length=16.0,
        via_pad_margin=1.0,
        n_signal_vias=1,
        n_ground_vias_per_side=2,
        ground_via_pitch=25.0,
        ground_via_distance=10.0,
    )
    _check_signal_port(
        component.ports["o1"],
        center=(-30.0, 0.0),
        orientation=180.0,
        width=12.0,
        layer=M1_DRAW,
    )
    _check_placement_port(
        component.ports["backside"],
        center=(0.0, 0.0),
        orientation=0.0,
        width=30.0,
        layer=MB_DRAW,
    )
    geometry = _flattened(component)
    assert len(geometry.polygons(TSV)) == 5
    via_xmin, via_ymin, via_xmax, via_ymax = _stadium_bounds(8.0, 16.0)
    via_half_x = 12.5 + max(abs(via_xmin), via_xmax)
    via_half_y = 43.0 + max(abs(via_ymin), via_ymax)
    assert _bounds(geometry, TSV) == pytest.approx(
        (-via_half_x, -via_half_y, via_half_x, via_half_y), abs=1e-3
    )
    settings = component.settings
    assert settings["cross_section"]["cross_section"] == "cpw"
    assert settings["taper_length"] == pytest.approx(20.0)
    assert settings["n_signal_vias"] == 1
    assert settings["n_ground_vias_per_side"] == 2


def test_tsv_transition_validation_errors() -> None:
    """Check the TSV transition validation messages."""
    with pytest.raises(ValueError, match=r"signal TSV\(s\)"):
        transitions.tsv_transition(n_signal_vias=3)
    with pytest.raises(ValueError, match=r"signal TSV\(s\)"):
        transitions.tsv_transition(via_length=30.0)
    with pytest.raises(ValueError, match=r"ground_via_distance=6\.0"):
        transitions.tsv_transition(ground_via_distance=6.0)
    with pytest.raises(ValueError, match=r"TSV length \(5\.0\)"):
        transitions.tsv_transition(via_length=5.0)


def test_transition_count_validation() -> None:
    """Check transition counts are validated as integers in range."""
    with pytest.raises(ValueError, match="n_signal_vias must be a positive"):
        transitions.tsv_transition(n_signal_vias=0)
    with pytest.raises(ValueError, match="n_signal_vias must be a positive"):
        transitions.tsv_transition(n_signal_vias=-1)
    with pytest.raises(ValueError, match="n_signal_vias must be a positive"):
        transitions.tsv_transition_double_sided(n_signal_vias=0)
    with pytest.raises(TypeError, match="n_signal_vias must be an integer"):
        transitions.tsv_transition(n_signal_vias=1.5)
    with pytest.raises(TypeError, match="n_signal_vias must be an integer"):
        transitions.tsv_transition_double_sided(n_signal_vias=1.5)
    with pytest.raises(ValueError, match="n_ground_vias_per_side"):
        transitions.tsv_transition(n_ground_vias_per_side=-1)
    with pytest.raises(TypeError, match="n_ground_vias_per_side must be an integer"):
        transitions.tsv_transition(n_ground_vias_per_side=1.5)
    with pytest.raises(ValueError, match="n_ground_bumps_per_side"):
        transitions.bump_transition(n_ground_bumps_per_side=-1)
    with pytest.raises(TypeError, match="n_ground_bumps_per_side must be an integer"):
        transitions.bump_transition(n_ground_bumps_per_side=1.5)
    with pytest.raises(TypeError, match="npoints must be an integer"):
        transitions.taper_cross_section(npoints=2.5)
    with pytest.raises(ValueError, match="npoints must be at least 2"):
        transitions.taper_cross_section(npoints=1)


def test_transition_via_pitch_validation() -> None:
    """Check multiple vias require positive signal and ground pitches."""
    with pytest.raises(ValueError, match="signal_via_pitch must be positive"):
        transitions.tsv_transition(n_signal_vias=2, signal_via_pitch=0.0)
    with pytest.raises(ValueError, match="signal_via_pitch must be positive"):
        transitions.tsv_transition(n_signal_vias=2, signal_via_pitch=-10.0)
    with pytest.raises(ValueError, match="signal_via_pitch must be positive"):
        transitions.tsv_transition_double_sided(
            n_signal_vias=2,
            signal_via_pitch=-10.0,
        )
    with pytest.raises(ValueError, match="ground_via_pitch must be positive"):
        transitions.tsv_transition(n_ground_vias_per_side=2, ground_via_pitch=0.0)
    with pytest.raises(ValueError, match="ground_via_pitch must be positive"):
        transitions.tsv_transition(n_ground_vias_per_side=2, ground_via_pitch=-30.0)
    with pytest.raises(ValueError, match="ground_via_pitch must be positive"):
        transitions.tsv_transition_double_sided(
            n_ground_vias_per_side=2,
            ground_via_pitch=-30.0,
        )

    single = transitions.tsv_transition(
        n_signal_vias=1,
        signal_via_pitch=0.0,
        n_ground_vias_per_side=1,
        ground_via_pitch=0.0,
    )
    assert set(single.ports.names()) == {"o1", "backside"}


def test_transition_profile_face_validation() -> None:
    """Check profiles match the intended chip face in every transition."""
    with pytest.raises(ValueError, match="cross_section must"):
        transitions.tsv_transition(chip="top", cross_section="cpw")
    with pytest.raises(ValueError, match="cross_section must"):
        transitions.tsv_transition(chip="bottom", cross_section="cpw_top")
    with pytest.raises(ValueError, match="cross_section must"):
        transitions.tsv_transition(
            chip="bottom",
            cross_section=transitions.coplanar_waveguide(
                waveguide_layer=M2_DRAW,
                etch_layer=M2_ETCH,
            ),
        )
    with pytest.raises(ValueError, match="cross_section must"):
        transitions.tsv_transition_double_sided(chip="top", cross_section="cpw")
    with pytest.raises(ValueError, match="cross_section_backside must"):
        transitions.tsv_transition_double_sided(
            chip="top",
            cross_section_backside="cpw",
        )
    with pytest.raises(ValueError, match="cross_section_backside must"):
        transitions.tsv_transition_double_sided(
            chip="bottom",
            cross_section_backside="cpw_top_backside",
        )
    with pytest.raises(ValueError, match="cross_section_top must"):
        transitions.bump_transition(cross_section_top="cpw")
    with pytest.raises(ValueError, match="cross_section must"):
        transitions.bump_transition(cross_section="cpw_top")

    double = transitions.tsv_transition_double_sided(
        chip="top",
        cross_section="cpw_top",
        cross_section_backside="cpw_top_backside",
    )
    _check_signal_port(
        double.ports["o1"],
        center=(-115.0, 0.0),
        orientation=180.0,
        width=10.0,
        layer=M2_DRAW,
    )
    _check_signal_port(
        double.ports["o2"],
        center=(115.0, 0.0),
        orientation=0.0,
        width=10.0,
        layer=MB2_DRAW,
    )

    bump = transitions.bump_transition(
        cross_section=transitions.coplanar_waveguide(width=8.0, gap=5.0),
        cross_section_top=transitions.coplanar_waveguide(
            width=8.0,
            gap=5.0,
            waveguide_layer=M2_DRAW,
            etch_layer=M2_ETCH,
        ),
    )
    _check_signal_port(
        bump.ports["o1"],
        center=(-25.0, 0.0),
        orientation=180.0,
        width=8.0,
        layer=M1_DRAW,
    )
    _check_signal_port(
        bump.ports["o2"],
        center=(25.0, 0.0),
        orientation=0.0,
        width=8.0,
        layer=M2_DRAW,
    )


def _check_bump_transition_masks(geometry: gf.Component) -> None:
    """Check the default bump transition masks, areas, and bounds."""
    assert geometry.area(M1_DRAW) == pytest.approx(1100.0, rel=1e-4)
    assert geometry.area(M1_ETCH) == pytest.approx(732.0, rel=1e-4)
    assert geometry.area(M2_DRAW) == pytest.approx(1100.0, rel=1e-4)
    assert geometry.area(M2_ETCH) == pytest.approx(732.0, rel=1e-4)
    assert geometry.area(WG) == pytest.approx(1300.0, rel=1e-4)
    assert geometry.area(IND) == pytest.approx(_circle_area(7.5), rel=1e-3)
    assert _bounds(geometry, M1_DRAW) == pytest.approx(
        (-25.0, -15.0, 15.0, 15.0), abs=1e-3
    )
    assert _bounds(geometry, M1_ETCH) == pytest.approx(
        (-25.0, -21.0, 21.0, 21.0), abs=1e-3
    )
    assert _bounds(geometry, M2_DRAW) == pytest.approx(
        (-15.0, -15.0, 25.0, 15.0), abs=1e-3
    )
    assert _bounds(geometry, M2_ETCH) == pytest.approx(
        (-21.0, -21.0, 25.0, 21.0), abs=1e-3
    )
    assert _bounds(geometry, WG) == pytest.approx((-25.0, -15.0, 25.0, 15.0), abs=1e-3)
    assert _bounds(geometry, IND) == pytest.approx((-7.5, -7.5, 7.5, 7.5), abs=1e-3)
    _assert_empty_layers(geometry, {M1_DRAW, M1_ETCH, M2_DRAW, M2_ETCH, WG, IND})


def test_bump_transition_defaults() -> None:
    """Check the default bump transition geometry, ports, and settings."""
    component = transitions.bump_transition()
    geometry = _flattened(component)
    _check_bump_transition_masks(geometry)
    assert len(geometry.polygons(IND)) == 1

    assert set(component.ports.names()) == {"o1", "o2"}
    _check_signal_port(
        component.ports["o1"],
        center=(-25.0, 0.0),
        orientation=180.0,
        width=10.0,
        layer=M1_DRAW,
    )
    _check_signal_port(
        component.ports["o2"],
        center=(25.0, 0.0),
        orientation=0.0,
        width=10.0,
        layer=M2_DRAW,
    )
    assert set(component.settings) == {
        "cross_section",
        "cross_section_top",
        "taper_length",
        "taper_length_top",
        "pad_width",
        "pad_gap",
        "pad_length",
        "bump_diameter",
        "n_ground_bumps_per_side",
        "ground_bump_pitch",
        "ground_bump_distance",
    }
    assert component.settings["cross_section"] == "cpw"
    assert component.settings["cross_section_top"] == "cpw_top"
    assert component.settings["taper_length"] == pytest.approx(10.0)
    assert component.settings["taper_length_top"] == pytest.approx(10.0)
    assert component.settings["bump_diameter"] == pytest.approx(15.0)
    assert component.settings["n_ground_bumps_per_side"] == 0


def test_bump_transition_ground_bumps() -> None:
    """Check optional ground bumps surround the pads at the expected pitch."""
    component = transitions.bump_transition(
        n_ground_bumps_per_side=2,
        ground_bump_pitch=20.0,
        ground_bump_distance=10.0,
    )
    geometry = _flattened(component)
    assert len(geometry.polygons(IND)) == 5
    assert geometry.area(IND) == pytest.approx(5 * _circle_area(7.5), rel=1e-3)
    assert _bounds(geometry, IND) == pytest.approx((-17.5, -38.5, 17.5, 38.5), abs=1e-3)


def test_bump_transition_validation_errors() -> None:
    """Check the bump transition validation messages."""
    with pytest.raises(ValueError, match="does not fit"):
        transitions.bump_transition(bump_diameter=35.0)
    with pytest.raises(ValueError, match=r"ground_bump_distance=7\.0"):
        transitions.bump_transition(
            n_ground_bumps_per_side=2,
            ground_bump_distance=7.0,
        )


def _taper_instances(component: gf.Component) -> tuple[dict, list[dict]]:
    """Return the raw netlist and its taper_cross_section instance dicts."""
    netlist = component.get_netlist(on_dangling_port="ignore")
    tapers = [
        instance
        for instance in netlist["instances"].values()
        if instance["component"].rsplit(".", 1)[-1] == "taper_cross_section"
    ]
    return netlist, tapers


def _pad_spec_settings(taper: dict) -> dict:
    """Return the pad cross-section settings recorded on a taper instance."""
    spec = taper["settings"]["cross_section2"]
    assert spec["cross_section"] == "coplanar_waveguide"
    return spec["settings"]


def test_transition_netlists_preserve_named_profiles() -> None:
    """Check transition netlists record named CPW profiles and layer masks."""
    single = transitions.tsv_transition()
    single_netlist, single_tapers = _taper_instances(single)
    assert len(single_tapers) == 1
    assert single_tapers[0]["settings"]["cross_section1"] == "cpw"
    assert single_tapers[0]["settings"]["linear"] is True
    assert single_tapers[0]["settings"]["length"] == pytest.approx(100.0)
    pad = _pad_spec_settings(single_tapers[0])
    assert pad["width"] == pytest.approx(40.0)
    assert pad["gap"] == pytest.approx(24.0)
    assert pad["waveguide_layer"] == "M1_DRAW"
    assert pad["etch_layer"] == "M1_ETCH"
    tsv_instances = [
        instance
        for instance in single_netlist["instances"].values()
        if instance["component"].rsplit(".", 1)[-1] == "tsv"
    ]
    assert len(tsv_instances) == 10
    assert {instance["settings"]["chip"] for instance in tsv_instances} == {"bottom"}

    double = transitions.tsv_transition_double_sided(chip="top")
    double_netlist, double_tapers = _taper_instances(double)
    assert len(double_tapers) == 2
    taper_by_section = {
        taper["settings"]["cross_section1"]: taper for taper in double_tapers
    }
    assert set(taper_by_section) == {"cpw_top", "cpw_top_backside"}
    top_pad = _pad_spec_settings(taper_by_section["cpw_top"])
    assert top_pad["waveguide_layer"] == "M2_DRAW"
    assert top_pad["etch_layer"] == "M2_ETCH"
    back_pad = _pad_spec_settings(taper_by_section["cpw_top_backside"])
    assert back_pad["waveguide_layer"] == "MB2_DRAW"
    assert back_pad["etch_layer"] == "MB2_ETCH"
    tsv_instances = [
        instance
        for instance in double_netlist["instances"].values()
        if instance["component"].rsplit(".", 1)[-1] == "tsv"
    ]
    assert len(tsv_instances) == 10
    assert {instance["settings"]["chip"] for instance in tsv_instances} == {"top"}

    bump = transitions.bump_transition()
    bump_netlist, bump_tapers = _taper_instances(bump)
    assert len(bump_tapers) == 2
    bump_by_section = {
        taper["settings"]["cross_section1"]: taper for taper in bump_tapers
    }
    assert set(bump_by_section) == {"cpw", "cpw_top"}
    bottom_pad = _pad_spec_settings(bump_by_section["cpw"])
    assert bottom_pad["waveguide_layer"] == "M1_DRAW"
    assert bottom_pad["etch_layer"] == "M1_ETCH"
    bump_top_pad = _pad_spec_settings(bump_by_section["cpw_top"])
    assert bump_top_pad["waveguide_layer"] == "M2_DRAW"
    assert bump_top_pad["etch_layer"] == "M2_ETCH"
    bumps = [
        instance
        for instance in bump_netlist["instances"].values()
        if instance["component"].rsplit(".", 1)[-1] == "indium_bump"
    ]
    assert len(bumps) == 1
    assert bumps[0]["settings"]["diameter"] == pytest.approx(15.0)

    round_tripped = json.loads(json.dumps(double_netlist, default=str))
    round_trip_tapers = [
        instance
        for instance in round_tripped["instances"].values()
        if instance["component"].rsplit(".", 1)[-1] == "taper_cross_section"
    ]
    assert len(round_trip_tapers) == 2
    assert {taper["settings"]["cross_section1"] for taper in round_trip_tapers} == {
        "cpw_top",
        "cpw_top_backside",
    }
