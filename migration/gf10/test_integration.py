"""Public package, GDS export and CPW geometry checks for the v10 QPDK slice.

These tests cover the Python surface GDSFactory+ discovers and the CPW masks
read back from an exported GDS. They do not run GDSFactory+ or a FEM solver;
the manual checks are listed in integration.md.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import gdsfactory as gf
import numpy as np
import pytest

import qpdk

M1_DRAW = (1, 0)
M1_ETCH = (1, 1)
WG = (102, 0)


@pytest.fixture
def gds_store(tmp_path: Path) -> Iterator[Path]:
    """Open a temporary v10 store for GDS export and restore the previous store."""
    previous = gf.store_path()
    gf.open_store(tmp_path / "store.gdsf")
    try:
        yield tmp_path
    finally:
        gf.open_store(previous)


def _polygon_bounds(
    polygon: list[tuple[float, float]],
) -> tuple[float, float, float, float]:
    """Return the xmin, ymin, xmax and ymax of one polygon."""
    points = np.asarray(polygon, dtype=float)
    return (
        float(points[:, 0].min()),
        float(points[:, 1].min()),
        float(points[:, 0].max()),
        float(points[:, 1].max()),
    )


def _polygon_area(polygon: list[tuple[float, float]]) -> float:
    """Return the area of one polygon with the shoelace formula."""
    points = np.asarray(polygon, dtype=float)
    x = points[:, 0]
    y = points[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def test_public_pdk_discovery() -> None:
    """Check the public qpdk exports and the declarations visible on the PDK."""
    assert isinstance(qpdk.PDK, gf.Pdk)
    assert qpdk.PDK.name == "qpdk"
    assert qpdk.PDK.prefix == "qpdk._v10"
    for name, layer in (("M1_DRAW", M1_DRAW), ("M1_ETCH", M1_ETCH), ("WG", WG)):
        assert qpdk.PDK.get_layer(name) == layer
        assert qpdk.LAYER.get_layer(name) == layer

    assert callable(qpdk.cells.straight)
    assert callable(qpdk.tech.cpw)
    xs = qpdk.tech.cpw()
    assert xs.width == pytest.approx(10.0)
    assert tuple(xs.layer) == M1_DRAW
    assert xs.domain == "electrical"
    etch_bands = sorted(
        (low, high) for layer, low, high in xs.bands() if tuple(layer) == M1_ETCH
    )
    np.testing.assert_allclose(etch_bands, [[-11.0, -5.0], [5.0, 11.0]])

    assert "straight" in qpdk.PDK.cells
    factory = qpdk.PDK.cells["straight"]
    assert factory is qpdk.cells.straight
    assert factory(length=12.0).ports["o1"].width == pytest.approx(10.0)

    leaves = {name.rsplit(".", 1)[-1] for name in qpdk.PDK.cross_sections}
    leaf = next(iter(leaves & {"cpw", "coplanar_waveguide"}), None)
    assert leaf is not None
    resolved = qpdk.PDK.get_cross_section(leaf)
    assert tuple(resolved.layer) == M1_DRAW
    assert resolved.domain == "electrical"


def test_gds_export_roundtrip(gds_store: Path) -> None:
    """Export the public straight cell and read its ports and areas back."""
    component = qpdk.cells.straight(length=20.0)
    gds_path = component.write_gds(gds_store / "straight.gds")
    assert Path(gds_path).is_file()

    read = gf.import_gds(gds_path)
    assert set(read.ports.names()) == {"o1", "o2"}
    for name, center, orientation in (
        ("o1", (0.0, 0.0), 180.0),
        ("o2", (20.0, 0.0), 0.0),
    ):
        port = read.ports[name]
        assert port.center == pytest.approx(center)
        assert port.orientation == pytest.approx(orientation)
        assert port.width == pytest.approx(10.0)
        assert tuple(port.layer) == M1_DRAW
        assert port.domain == "electrical"
        assert port.port_type == "electrical"
    assert read.area(M1_DRAW) == pytest.approx(200.0)
    assert read.area(M1_ETCH) == pytest.approx(240.0)


@pytest.mark.parametrize(
    ("length", "width", "gap"),
    [(20.0, 10.0, 6.0), (15.0, 4.0, 2.5)],
)
def test_cpw_geometry_from_gds_readback(
    gds_store: Path, length: float, width: float, gap: float
) -> None:
    """Compare CPW slots, trace and intended gap from GDS with the cross-section.

    A FEM CPW lumped port needs the center trace width and slot gap on a
    uniform straight section.
    """
    cross_section = qpdk.tech.cpw(width=width, gap=gap)
    component = qpdk.cells.straight(length=length, cross_section=cross_section)
    gds_path = component.write_gds(gds_store / f"cpw_{length}_{width}_{gap}.gds")
    read = gf.import_gds(gds_path)
    polygons = read.get_polygons(by="tuple")

    assert set(polygons) == {M1_DRAW, M1_ETCH, WG}
    trace = polygons[M1_DRAW]
    slots = polygons[M1_ETCH]
    marker = polygons[WG]
    assert len(trace) == 1
    assert len(slots) == 2
    assert len(marker) == 1

    trace_bounds = _polygon_bounds(trace[0])
    expected_trace = (0.0, -width / 2, length, width / 2)
    assert trace_bounds == pytest.approx(expected_trace)
    assert _polygon_area(trace[0]) == pytest.approx(width * length)
    assert _polygon_bounds(marker[0]) == pytest.approx(expected_trace)

    measured_slots = sorted(
        ((_polygon_bounds(polygon), _polygon_area(polygon)) for polygon in slots),
        key=lambda item: item[0][1],
    )
    (bottom, bottom_area), (top, top_area) = measured_slots
    assert bottom == pytest.approx((0.0, -width / 2 - gap, length, -width / 2))
    assert top == pytest.approx((0.0, width / 2, length, width / 2 + gap))
    assert bottom_area == pytest.approx(gap * length)
    assert top_area == pytest.approx(gap * length)

    declared_gaps = [
        high - low
        for layer, low, high in cross_section.bands()
        if tuple(layer) == M1_ETCH
    ]
    assert declared_gaps == pytest.approx([gap, gap])
    trace_ymin, trace_ymax = trace_bounds[1], trace_bounds[3]
    assert trace_ymin - bottom[1] == pytest.approx(gap)
    assert top[3] - trace_ymax == pytest.approx(gap)
    assert top[1] == pytest.approx(trace_ymax)
    assert bottom[3] == pytest.approx(trace_ymin)
    assert read.ports["o1"].width == pytest.approx(width)
    assert read.ports["o2"].width == pytest.approx(width)
