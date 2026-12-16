"""Single-chip FEM region extraction and lumped-port sheet checks for gdsfactory 10."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import gdsfactory as gf
import klayout.db as kdb
import pytest

import qpdk
from qpdk import LAYER, cells
from qpdk.simulation import (
    FEM_LAYERS,
    to_fem_regions,
    verify_lumped_port_sheet,
)

PAD_GAP = 15.0


@pytest.fixture(autouse=True)
def _temporary_store(tmp_path: Path) -> Iterator[Path]:
    """Open an isolated temporary store and restore the previous one."""
    previous = gf.store_path()
    gf.open_store(tmp_path / "store.gdsf")
    try:
        yield tmp_path
    finally:
        gf.open_store(previous)


def _layer(layer: gf.typings.LayerSpec) -> tuple[int, int]:
    """Resolve a QPDK layer specification to a GDS layer and datatype pair."""
    return LAYER.get_layer_tuple(layer)


def _box_region(x0: float, y0: float, x1: float, y1: float) -> kdb.Region:
    """Return a box given in micrometres as a KLayout region in database units."""
    return kdb.Region(kdb.DBox(x0, y0, x1, y1).to_itype(0.001))


def _layer_region(component: gf.Component, layer: tuple[int, int]) -> kdb.Region:
    """Return a flattened layer's geometry as a merged KLayout region."""
    dbu = float(component.kcl.dbu)
    region = kdb.Region()
    polygons = component.get_polygons(by="tuple", layers=[layer]).get(layer, [])
    for polygon in polygons:
        points = [
            kdb.Point(round(float(x) / dbu), round(float(y) / dbu)) for x, y in polygon
        ]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        region.insert(kdb.Polygon(points))
    return region.merged()


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    """Return counter-clockwise corners of an axis-aligned rectangle."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _cpw_layout(
    length: float = 20.0, width: float = 10.0, gap: float = 6.0
) -> gf.Component:
    """Return a straight CPW with slots cut through the simulation area."""
    component = gf.Component()
    cross_section = cells.coplanar_waveguide(width=width, gap=gap)
    straight = component << cells.straight(length=length, cross_section=cross_section)
    component.add_ports(straight.ports)
    etch = _layer(LAYER.M1_ETCH)
    for x0 in (-2.0, length):
        for y0 in (width / 2, -(width / 2 + gap)):
            component.add_polygon(
                _rect(x0, y0, x0 + 2.0, y0 + gap),
                layer=etch,
            )
    sim = _layer(LAYER.SIM_AREA)
    component.add_polygon(_rect(-1.0, -24.0, length + 1.0, 24.0), layer=sim)
    component.add_port(
        name="gap_sheet",
        center=(length / 2, (width + gap) / 2),
        width=4.0,
        orientation=90.0,
        layer=_layer(LAYER.M1_DRAW),
        port_type="electrical",
    )
    return component


def _transmon_layout(
    *,
    bridge: bool = False,
    port_orientation: float = 0.0,
) -> gf.Component:
    """Return a double-pad transmon with a bounding mask and sheet port."""
    component = gf.Component()
    transmon = component << cells.double_pad_transmon_with_bbox(pad_gap=PAD_GAP)
    component.add_ports(transmon.ports)
    draw = _layer(LAYER.M1_DRAW)
    component.add_port(
        name="gap_sheet",
        center=(0.0, 0.0),
        width=10.0,
        orientation=port_orientation,
        layer=draw,
        port_type="electrical",
    )
    if bridge:
        component.add_polygon(_rect(-50.0, 50.0, 50.0, 60.0), layer=draw)
    component.add_polygon(
        _rect(-500.0, -450.0, 500.0, 450.0), layer=_layer(LAYER.SIM_AREA)
    )
    return component


def test_public_imports_and_layer_separation() -> None:
    """Check the public simulation imports and that FEM layers avoid masks."""
    assert qpdk.simulation.to_fem_regions is to_fem_regions
    assert qpdk.simulation.verify_lumped_port_sheet is verify_lumped_port_sheet
    mask_layers = {tuple(layer) for layer in dict(LAYER.items()).values()}
    assert mask_layers
    for name, layer in FEM_LAYERS.items():
        assert layer not in mask_layers, f"{name} collides with a mask layer"


def test_to_fem_regions_extracts_cpw_positive_metal() -> None:
    """Check that CPW slots are etched out and trace and grounds remain."""
    component = _cpw_layout()
    regions = to_fem_regions(component)

    assert len(regions.insts) == 0
    assert set(regions.ports.names()) == {"o1", "o2", "gap_sheet"}
    assert tuple(regions.ports["o1"].layer) == _layer(LAYER.M1_DRAW)
    assert regions.ports["gap_sheet"].center == pytest.approx((10.0, 8.0))
    assert regions.ports["gap_sheet"].orientation == pytest.approx(90.0)
    assert regions.ports["gap_sheet"].width == pytest.approx(4.0)

    metal = _layer_region(regions, FEM_LAYERS["SUPERCONDUCTOR"])
    assert metal.area() * regions.kcl.dbu**2 == pytest.approx(792.0)
    assert metal.count() == 3
    assert metal.interacting(_box_region(9.0, 7.0, 11.0, 9.0)).is_empty()
    assert not metal.interacting(_box_region(9.0, -1.0, 11.0, 1.0)).is_empty()
    assert not metal.interacting(_box_region(9.0, 17.0, 11.0, 19.0)).is_empty()
    assert not metal.interacting(_box_region(9.0, -19.0, 11.0, -17.0)).is_empty()

    substrate = _layer_region(regions, FEM_LAYERS["SUBSTRATE"])
    vacuum = _layer_region(regions, FEM_LAYERS["VACUUM"])
    assert substrate.area() == vacuum.area()
    assert substrate.area() * regions.kcl.dbu**2 == pytest.approx(22.0 * 48.0)


def test_to_fem_regions_extracts_transmon_pads_and_ground() -> None:
    """Check that the transmon pads and surrounding ground become metal."""
    component = _transmon_layout()
    regions = to_fem_regions(component)

    assert len(regions.insts) == 0
    assert set(component.ports.names()) <= set(regions.ports.names())
    assert regions.ports["gap_sheet"].center == pytest.approx((0.0, 0.0))
    assert regions.ports["gap_sheet"].orientation == pytest.approx(0.0)
    assert regions.ports["gap_sheet"].width == pytest.approx(10.0)

    metal = _layer_region(regions, FEM_LAYERS["SUPERCONDUCTOR"])
    assert metal.area() * regions.kcl.dbu**2 == pytest.approx(368000.0)
    assert metal.interacting(_box_region(-1.0, -1.0, 1.0, 1.0)).is_empty()
    assert not metal.interacting(_box_region(-101.0, -1.0, -99.0, 1.0)).is_empty()
    assert not metal.interacting(_box_region(99.0, -1.0, 101.0, 1.0)).is_empty()
    assert not metal.interacting(_box_region(479.0, 419.0, 481.0, 421.0)).is_empty()


def test_to_fem_regions_draw_bridges_etched_gap() -> None:
    """Check that an additive M1_DRAW shape punches back through an etch."""
    component = gf.Component()
    component.add_polygon(_rect(0.0, 0.0, 100.0, 100.0), layer=_layer(LAYER.SIM_AREA))
    component.add_polygon(_rect(48.0, 0.0, 52.0, 100.0), layer=_layer(LAYER.M1_ETCH))
    component.add_polygon(_rect(45.0, 48.0, 55.0, 52.0), layer=_layer(LAYER.M1_DRAW))

    regions = to_fem_regions(component)
    metal = _layer_region(regions, FEM_LAYERS["SUPERCONDUCTOR"])
    assert metal.area() * regions.kcl.dbu**2 == pytest.approx(9616.0)
    assert not metal.interacting(_box_region(49.5, 49.5, 50.5, 50.5)).is_empty()
    assert metal.interacting(_box_region(49.5, 19.5, 50.5, 20.5)).is_empty()
    assert component.area(_layer(LAYER.M1_DRAW)) == pytest.approx(40.0)


def test_to_fem_regions_rejects_unsupported_layer() -> None:
    """Check that a fabrication layer outside M1 is rejected by name."""
    component = gf.Component()
    component.add_polygon(_rect(0.0, 0.0, 100.0, 100.0), layer=_layer(LAYER.SIM_AREA))
    component.add_polygon(_rect(10.0, 10.0, 20.0, 20.0), layer=_layer(LAYER.M2_DRAW))
    with pytest.raises(ValueError, match="M2_DRAW"):
        to_fem_regions(component)


def test_to_fem_regions_requires_sim_area() -> None:
    """Check that a layout without SIM_AREA fails instead of being empty."""
    component = gf.Component()
    component.add_polygon(_rect(0.0, 0.0, 10.0, 10.0), layer=_layer(LAYER.M1_DRAW))
    with pytest.raises(ValueError, match="SIM_AREA"):
        to_fem_regions(component)


def test_to_fem_regions_rejects_fully_etched_area() -> None:
    """Check that a fully etched simulation area fails loudly."""
    component = gf.Component()
    component.add_polygon(_rect(0.0, 0.0, 100.0, 100.0), layer=_layer(LAYER.SIM_AREA))
    component.add_polygon(_rect(0.0, 0.0, 100.0, 100.0), layer=_layer(LAYER.M1_ETCH))
    with pytest.raises(ValueError, match="fully etched away"):
        to_fem_regions(component)


def test_to_fem_regions_allows_junction_masks() -> None:
    """Check that junction masks are ignored rather than rejected."""
    component = gf.Component()
    component.add_polygon(_rect(0.0, 0.0, 100.0, 100.0), layer=_layer(LAYER.SIM_AREA))
    component.add_polygon(_rect(10.0, 10.0, 20.0, 20.0), layer=_layer(LAYER.JJ_AREA))
    component.add_polygon(_rect(10.0, 10.0, 20.0, 20.0), layer=_layer(LAYER.JJ_PATCH))
    regions = to_fem_regions(component)
    metal = _layer_region(regions, FEM_LAYERS["SUPERCONDUCTOR"])
    assert metal.area() * regions.kcl.dbu**2 == pytest.approx(10000.0)


def test_verify_lumped_port_sheet_accepts_transmon_gap() -> None:
    """Check that a sheet spanning the transmon pad gap is accepted."""
    regions = to_fem_regions(_transmon_layout())
    verify_lumped_port_sheet(regions, "gap_sheet", PAD_GAP)


def test_verify_lumped_port_sheet_rejects_overlap() -> None:
    """Check that a sheet long enough to cover the pads is rejected."""
    regions = to_fem_regions(_transmon_layout())
    with pytest.raises(ValueError, match="overlaps conductor"):
        verify_lumped_port_sheet(regions, "gap_sheet", PAD_GAP + 10.0)


def test_verify_lumped_port_sheet_rejects_misses() -> None:
    """Check that a sheet ending short of either pad is rejected."""
    regions = to_fem_regions(_transmon_layout())
    with pytest.raises(ValueError, match="does not run from one conductor"):
        verify_lumped_port_sheet(regions, "gap_sheet", PAD_GAP - 1.0)
    with pytest.raises(ValueError, match="does not run from one conductor"):
        verify_lumped_port_sheet(regions, "gap_sheet", PAD_GAP - 0.002)


def test_verify_lumped_port_sheet_rejects_same_conductor() -> None:
    """Check that a metal bridge joining both pads makes the sheet fail."""
    regions = to_fem_regions(_transmon_layout(bridge=True))
    with pytest.raises(ValueError, match="does not run from one conductor"):
        verify_lumped_port_sheet(regions, "gap_sheet", PAD_GAP)


def test_verify_lumped_port_sheet_rejects_non_cardinal_orientation() -> None:
    """Check that a port off the x or y axis is rejected."""
    regions = to_fem_regions(_transmon_layout(port_orientation=45.0))
    with pytest.raises(ValueError, match="must be axis-aligned"):
        verify_lumped_port_sheet(regions, "gap_sheet", PAD_GAP)


def test_verify_lumped_port_sheet_accepts_cpw_slot_sheet() -> None:
    """Check a sheet across a CPW slot touching trace and ground."""
    regions = to_fem_regions(_cpw_layout())
    verify_lumped_port_sheet(regions, "gap_sheet", 6.0)
    verify_lumped_port_sheet(regions, "gap_sheet", 6.0, width=4.0)


def test_verify_lumped_port_sheet_rejects_cpw_overlap_and_miss() -> None:
    """Check CPW sheets covering a conductor or missing the slot."""
    regions = to_fem_regions(_cpw_layout())
    with pytest.raises(ValueError, match="overlaps conductor"):
        verify_lumped_port_sheet(regions, "gap_sheet", 10.0)
    with pytest.raises(ValueError, match="does not run from one conductor"):
        verify_lumped_port_sheet(regions, "gap_sheet", 5.0)
