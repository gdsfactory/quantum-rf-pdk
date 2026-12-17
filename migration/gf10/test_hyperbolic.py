"""Geometry, port, hierarchy, and validation tests for the v10 hyperbolic cells."""

from __future__ import annotations

import inspect
import math

import gdsfactory as gf
import klayout.db as kdb
import numpy as np
import pytest

import qpdk
from qpdk import LAYER, PDK, cells
from qpdk.hyperbolic import hyperbolic_tiling

M1_DRAW = (1, 0)
M1_ETCH = (1, 1)
WG = (102, 0)
NBTIN = (25, 0)

EXPECTED_PARAMETERS = {
    "hyperbolic_vertex_coupler": (
        "q",
        "rotation",
        "pin_radius",
        "pin_gap",
        "ground_gap",
        "lead_length",
        "cross_section",
    ),
    "hyperbolic_cpw_path": ("points", "radius", "shorted", "cross_section"),
    "hyperbolic_edge_resonator": (
        "length",
        "end",
        "start_angle",
        "end_angle",
        "region",
        "bend_radius",
        "margin",
        "end_straight",
        "cross_section",
    ),
    "hyperbolic_lattice": (
        "p",
        "q",
        "shells",
        "disk_radius",
        "resonator_length",
        "stub_length",
        "probe_pins",
        "pin_radius",
        "pin_gap",
        "ground_gap",
        "lead_length",
        "bend_radius",
        "margin",
        "boundary_apex",
        "feed_length",
        "cross_section",
    ),
}


def _flattened(component: gf.Component) -> gf.Component:
    """Return a flattened copy of a component for geometry checks."""
    geometry = component.copy()
    geometry.flatten()
    return geometry


def _layer_region(component: gf.Component, layer: tuple[int, int]) -> kdb.Region:
    """Return one flattened component layer as a KLayout region in dbu."""
    region = kdb.Region()
    geometry = _flattened(component)
    for polygon in geometry.polygons(tuple(layer)):
        points = [kdb.Point(round(x / 0.001), round(y / 0.001)) for x, y in polygon]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        region.insert(kdb.Polygon(points))
    return region


def _geometry_region(component: gf.Component) -> kdb.Region:
    """Return the M1 conductor and etch masks as one KLayout region."""
    region = kdb.Region()
    for layer in (M1_DRAW, M1_ETCH):
        region += _layer_region(component, layer)
    return region


def _check_signal_port(
    port: gf.Port,
    *,
    center: tuple[float, float],
    orientation: float,
    width: float,
    layer: tuple[int, int],
    abs_tol: float = 1e-3,
) -> None:
    """Check an electrical signal port's placement, width, layer, and domain."""
    assert port.center == pytest.approx(center, abs=abs_tol)
    assert port.orientation % 360 == pytest.approx(orientation % 360, abs=1e-3)
    assert port.width == pytest.approx(width)
    assert tuple(port.layer) == layer
    assert port.domain == "electrical"
    assert port.port_type == "electrical"


def test_public_exports_and_parameters() -> None:
    """Check the hyperbolic cells are public and keep the v9 parameters."""
    assert qpdk.cells is cells
    for name, parameters in EXPECTED_PARAMETERS.items():
        factory = getattr(cells, name)
        assert factory.__name__ == name
        assert factory.cell_name == f"qpdk.cells.hyperbolic.{name}"
        assert PDK.cells[name] is factory
        assert tuple(inspect.signature(factory).parameters) == parameters
    assert "couplers" in cells.hyperbolic_vertex_coupler.tags
    assert "waveguides" in cells.hyperbolic_cpw_path.tags
    assert "resonators" in cells.hyperbolic_edge_resonator.tags
    assert "lattices" in cells.hyperbolic_lattice.tags


@pytest.mark.parametrize("q", [3, 4, 5])
def test_vertex_coupler_ports(q: int) -> None:
    """Pins sit on a circle and point radially at ``rotation + 360 k / q``."""
    component = cells.hyperbolic_vertex_coupler(q=q, rotation=17.0)
    assert set(component.ports.names()) == {f"o{k + 1}" for k in range(q)}
    assert len(component.ports) == q
    for k in range(q):
        port = component.ports[f"o{k + 1}"]
        x, y = port.center
        assert math.hypot(x, y) == pytest.approx(60.0, abs=2e-3)
        expected = (17.0 + 360 * k / q) % 360
        assert port.orientation % 360 == pytest.approx(expected, abs=1e-2)
        assert port.width == pytest.approx(10.0)
        assert tuple(port.layer) == M1_DRAW
        assert port.domain == "electrical"
        assert port.port_type == "electrical"
    assert component.info["q"] == q
    assert set(component.get_polygons(by="tuple")) == {M1_DRAW, M1_ETCH}


def test_vertex_coupler_rejects_narrow_pins() -> None:
    """Leads wider than the pins are an error."""
    with pytest.raises(ValueError, match="narrower"):
        cells.hyperbolic_vertex_coupler(q=12, pin_radius=15.0)
    with pytest.raises(ValueError, match="at least 2"):
        cells.hyperbolic_vertex_coupler(q=1)
    with pytest.raises(ValueError, match="narrower"):
        # Wide enough at the rim, but the leads would meet near the centre.
        cells.hyperbolic_vertex_coupler(q=3, pin_radius=10.0)


def test_vertex_coupler_uses_cross_section_layers() -> None:
    """Metal goes on the cross-section's conductor layer, not a fixed one."""
    cross_section = cells.coplanar_waveguide(
        width=2.0,
        gap=3.0,
        waveguide_layer=NBTIN,
        etch_layer=M1_ETCH,
    )
    component = cells.hyperbolic_vertex_coupler(
        pin_radius=5.0,
        pin_gap=0.5,
        cross_section=cross_section,
    )
    layers = set(component.get_polygons(by="tuple"))
    assert NBTIN in layers
    assert M1_DRAW not in layers
    assert M1_ETCH in layers


def test_cpw_path_defaults() -> None:
    """Check the default path geometry, ports, and recorded length."""
    component = cells.hyperbolic_cpw_path()
    assert component.info["length"] == pytest.approx(100.0)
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
        center=(100.0, 0.0),
        orientation=0.0,
        width=10.0,
        layer=M1_DRAW,
    )
    geometry = _flattened(component)
    assert set(geometry.get_polygons(by="tuple")) == {M1_DRAW, M1_ETCH, WG}
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(1000.0)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(1200.0)
    assert geometry.area(LAYER.WG) == pytest.approx(1000.0)


def test_cpw_path_rounded_corner() -> None:
    """A corner is replaced by an arc and the length matches the path."""
    component = cells.hyperbolic_cpw_path(
        points=((0.0, 0.0), (100.0, 0.0), (100.0, 100.0)),
        radius=20.0,
    )
    expected = 80.0 + 80.0 + math.pi / 2 * 20.0
    assert component.info["length"] == pytest.approx(expected, abs=0.01)
    _check_signal_port(
        component.ports["o1"],
        center=(0.0, 0.0),
        orientation=180.0,
        width=10.0,
        layer=M1_DRAW,
    )
    _check_signal_port(
        component.ports["o2"],
        center=(100.0, 100.0),
        orientation=90.0,
        width=10.0,
        layer=M1_DRAW,
    )


def test_cpw_path_shorted_marks_far_port_placement() -> None:
    """The shorted far port is a placement port while the near port stays electrical."""
    component = cells.hyperbolic_cpw_path(shorted=True)
    o1 = component.ports["o1"]
    o2 = component.ports["o2"]
    assert o1.domain == "electrical"
    assert o1.port_type == "electrical"
    assert o2.domain == "unspecified"
    assert o2.port_type == "placement"
    assert o2.center == pytest.approx((100.0, 0.0))


def test_cpw_path_custom_cross_section() -> None:
    """A custom CPW cross-section sets the trace and gap masks and port widths."""
    cross_section = cells.coplanar_waveguide(width=6.0, gap=4.0)
    component = cells.hyperbolic_cpw_path(cross_section=cross_section)
    for port in component.ports:
        assert port.width == pytest.approx(6.0)
        assert tuple(port.layer) == M1_DRAW
    geometry = _flattened(component)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(600.0)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(800.0)


@pytest.mark.parametrize(
    ("length", "end", "start_angle", "end_angle"),
    [
        (4000.0, (1000.0, 0.0), 0.0, 0.0),
        (3000.0, (700.0, 300.0), 10.0, 40.0),
        (5000.0, (-400.0, 900.0), 95.0, 130.0),
        (1400.0, (1200.0, 0.0), 0.0, 0.0),
    ],
)
def test_edge_resonator_length(
    length: float,
    end: tuple[float, float],
    start_angle: float,
    end_angle: float,
) -> None:
    """The extruded centreline has the requested length and ends on its ports."""
    component = cells.hyperbolic_edge_resonator(
        length=length,
        end=end,
        start_angle=start_angle,
        end_angle=end_angle,
    )
    assert component.info["length"] == pytest.approx(length, abs=0.05)
    _check_signal_port(
        component.ports["o1"],
        center=(0.0, 0.0),
        orientation=start_angle + 180,
        width=10.0,
        layer=M1_DRAW,
        abs_tol=1e-6,
    )
    _check_signal_port(
        component.ports["o2"],
        center=end,
        orientation=end_angle,
        width=10.0,
        layer=M1_DRAW,
        abs_tol=1e-6,
    )
    layers = set(_flattened(component).get_polygons(by="tuple"))
    assert layers == {M1_DRAW, M1_ETCH, WG}


def test_edge_resonator_stays_in_region() -> None:
    """Metal and gaps stay inside the region shrunk by ``margin - half width``."""
    region = ((0.0, 0.0), (500.0, 600.0), (1000.0, 0.0), (500.0, -400.0))
    component = cells.hyperbolic_edge_resonator(
        length=6000.0, region=region, margin=25.0
    )
    allowed = kdb.Region(
        kdb.DPolygon([kdb.DPoint(float(x), float(y)) for x, y in region]).to_itype(
            0.001
        )
    ).sized(-int((25.0 - 11.0 - 0.01) / 0.001))
    # The end straights leave the region at its tips, so ignore 70 µm there.
    tips = kdb.Region()
    for x, y in ((0.0, 0.0), (1000.0, 0.0)):
        tips += kdb.Region(
            kdb.DBox(x - 70.0, y - 70.0, x + 70.0, y + 70.0).to_itype(0.001)
        )
    outside = _geometry_region(component) - allowed - tips
    assert outside.is_empty()


def test_edge_resonator_validation() -> None:
    """Invalid regions and lengths raise descriptive errors."""
    with pytest.raises(ValueError, match="leaves region"):
        cells.hyperbolic_edge_resonator(
            length=1000.0,
            end=(1000.0, 0.0),
            region=((0.0, 100.0), (1000.0, 100.0), (1000.0, 500.0), (0.0, 500.0)),
        )
    with pytest.raises(ValueError, match="convex"):
        cells.hyperbolic_edge_resonator(
            length=3000.0,
            region=((0.0, 0.0), (500.0, 300.0), (1000.0, 0.0), (500.0, 600.0)),
        )
    with pytest.raises(ValueError, match="Region holds at most"):
        cells.hyperbolic_edge_resonator(length=50_000.0)
    with pytest.raises(ValueError, match="cannot fit"):
        cells.hyperbolic_edge_resonator(length=500.0)
    with pytest.raises(ValueError, match="too close"):
        cells.hyperbolic_edge_resonator(length=200.0, end=(140.0, 0.0))
    with pytest.raises(ValueError, match="Cannot shorten"):
        cells.hyperbolic_edge_resonator(length=1250.0, end=(1200.0, 0.0))


@pytest.fixture(scope="module")
def lattice() -> gf.Component:
    """Return the default {7,3} hyperbolic lattice built once."""
    return cells.hyperbolic_lattice()


def test_lattice_instances(lattice: gf.Component) -> None:
    """One coupler per vertex, one resonator per edge, one launcher per probe."""
    tiling = hyperbolic_tiling(7, 3, 1)
    names = [inst.name for inst in lattice.insts]
    assert sum(name.startswith("c") for name in names) == tiling.num_vertices
    assert sum(name.startswith("r") for name in names) == tiling.num_edges
    assert sum(name.startswith("launcher") for name in names) == 2
    assert sorted(lattice.ports.names()) == ["o1", "o2"]
    for inst in lattice.insts:
        if inst.name.startswith("r"):
            assert inst.cell.info["length"] == pytest.approx(7460.0, abs=0.05)
    n_stubs = len(tiling.free_pins) - 2
    assert sum(name.startswith("stub") for name in names) == n_stubs
    assert sum(name.startswith("feed") for name in names) == 2


def test_lattice_stubs_and_feeds_are_connected(lattice: gf.Component) -> None:
    """Stubs and probe feeds are instances whose ports meet the free pins."""
    tiling = hyperbolic_tiling(7, 3, 1)
    insts = {inst.name: inst for inst in lattice.insts}
    free = tiling.free_pins
    feeds = {free[11]: insts["feed1"], free[0]: insts["feed2"]}
    for v, k in free:
        pin = insts[f"c{v}"].ports[f"o{k + 1}"]
        ref = feeds.get((v, k), insts.get(f"stub{v}_{k}"))
        assert ref is not None
        assert np.allclose(ref.ports["o1"].center, pin.center, atol=1e-3)
    for n in (1, 2):
        launcher = insts[f"launcher{n}"].ports["o1"]
        assert np.allclose(
            insts[f"feed{n}"].ports["o2"].center, launcher.center, atol=1e-3
        )


def test_lattice_wiring_matches_tiling(lattice: gf.Component) -> None:
    """Every resonator end meets the coupler pin the tiling assigns to it."""
    tiling = hyperbolic_tiling(7, 3, 1)
    insts = {inst.name: inst for inst in lattice.insts}
    for e, (i, j) in enumerate(tiling.edges.tolist()):
        resonator = insts[f"r{e}"]
        for end, v in (("o1", i), ("o2", j)):
            k = tiling.pins[v][1].index(e)
            pin = insts[f"c{v}"].ports[f"o{k + 1}"]
            assert np.allclose(resonator.ports[end].center, pin.center, atol=1e-3)
            assert (resonator.ports[end].orientation - pin.orientation) % 360 == (
                pytest.approx(180.0, abs=1e-3)
            )


def test_lattice_metadata_and_layers(lattice: gf.Component) -> None:
    """Check the lattice masks, probe ports, and recorded counts."""
    tiling = hyperbolic_tiling(7, 3, 1)
    assert lattice.info["num_resonators"] == tiling.num_edges
    assert lattice.info["num_couplers"] == tiling.num_vertices
    assert {M1_DRAW, M1_ETCH, WG} <= set(_flattened(lattice).get_polygons(by="tuple"))
    assert sorted(lattice.ports.names()) == ["o1", "o2"]
    for port in lattice.ports:
        assert port.domain == "electrical"
        assert port.port_type == "electrical"


def test_lattice_validation() -> None:
    """Out-of-range probe pins and too-small disks are errors."""
    with pytest.raises(ValueError, match="probe_pins"):
        cells.hyperbolic_lattice(probe_pins=(0, 0))
    with pytest.raises(ValueError, match="probe_pins"):
        cells.hyperbolic_lattice(probe_pins=(99,))
    with pytest.raises(ValueError, match="disk_radius"):
        cells.hyperbolic_lattice(disk_radius=3000.0)
