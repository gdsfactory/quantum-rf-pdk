"""Geometry, port, info, settings, and validation tests for the v10 SNSPD cell."""

import math

import gdsfactory as gf
import pytest

import qpdk
from qpdk import LAYER, PDK, cells

snspd = cells.snspd

NBTIN = (25, 0)
M2_DRAW = (2, 0)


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


def _check_signal_port(
    port: gf.Port,
    *,
    center: tuple[float, float],
    orientation: float,
    width: float,
    layer: tuple[int, int],
    port_type: str = "electrical",
) -> None:
    """Check a signal port's placement, width, layer, type, and domain."""
    assert port.center == pytest.approx(center)
    assert port.orientation % 360 == pytest.approx(orientation % 360)
    assert port.width == pytest.approx(width)
    assert tuple(port.layer) == layer
    assert port.domain == port_type
    assert port.port_type == port_type


def _check_connected(geometry: gf.Component, layer: tuple[int, int]) -> None:
    """Check the flattened wire on one layer is a single connected polygon."""
    merged = gf.merge(geometry, layer=layer)
    polygons = merged.get_polygons(by="tuple").get(layer, [])
    assert len(polygons) == 1


def _check_default_geometry(component: gf.Component) -> None:
    """Check the default SNSPD layer mask, bounds, ports, info, and settings."""
    geometry = _flattened(component)
    assert set(geometry.get_polygons(by="tuple")) == {NBTIN}
    assert _bounds(geometry, NBTIN) == pytest.approx((-2.5, -8.5, 7.5, 0.1))
    _check_connected(geometry, NBTIN)

    assert set(component.ports.names()) == {"e1", "e2"}
    assert len(component.ports) == 2
    _check_signal_port(
        component.ports["e1"],
        center=(-2.5, 0.0),
        orientation=180.0,
        width=0.2,
        layer=NBTIN,
    )
    _check_signal_port(
        component.ports["e2"],
        center=(7.5, -8.4),
        orientation=0.0,
        width=0.2,
        layer=NBTIN,
    )

    assert set(component.info) == {"num_squares", "area", "xsize", "ysize"}
    assert component.info["num_squares"] == pytest.approx(750.0)
    assert component.info["area"] == pytest.approx(80.0)
    assert component.info["xsize"] == pytest.approx(10.0)
    assert component.info["ysize"] == pytest.approx(8.0)

    assert set(component.settings) == {
        "wire_width",
        "wire_pitch",
        "size",
        "num_squares",
        "turn_ratio",
        "terminals_same_side",
        "layer",
        "port_type",
    }
    assert component.settings["wire_width"] == pytest.approx(0.2)
    assert component.settings["wire_pitch"] == pytest.approx(0.6)
    assert tuple(component.settings["size"]) == pytest.approx((10.0, 8.0))
    assert component.settings["num_squares"] is None
    assert component.settings["turn_ratio"] == pytest.approx(4.0)
    assert component.settings["terminals_same_side"] is False
    assert tuple(component.settings["layer"]) == NBTIN
    assert component.settings["port_type"] == "electrical"


def test_public_names() -> None:
    """Check the SNSPD factory through qpdk.cells and PDK.cells."""
    assert qpdk.cells is cells
    assert cells.snspd is snspd
    assert PDK.cells["snspd"] is snspd
    assert set(snspd.tags) == {"detectors"}


def test_snspd_defaults() -> None:
    """Check the default SNSPD geometry, ports, info, and settings."""
    _check_default_geometry(snspd())


def test_snspd_settings_rebuild() -> None:
    """Check the recorded settings recreate the default SNSPD."""
    component = snspd()
    rebuilt = snspd(**component.settings.model_dump())
    assert rebuilt.settings.model_dump() == component.settings.model_dump()
    assert rebuilt.info.copy() == component.info.copy()
    _check_default_geometry(rebuilt)


def test_snspd_optical_ports() -> None:
    """Check that optical ports are named and typed without changing geometry."""
    component = snspd(port_type="optical")
    geometry = _flattened(component)
    assert set(geometry.get_polygons(by="tuple")) == {NBTIN}
    assert _bounds(geometry, NBTIN) == pytest.approx((-2.5, -8.5, 7.5, 0.1))
    _check_connected(geometry, NBTIN)

    assert set(component.ports.names()) == {"o1", "o2"}
    assert len(component.ports) == 2
    _check_signal_port(
        component.ports["o1"],
        center=(-2.5, 0.0),
        orientation=180.0,
        width=0.2,
        layer=NBTIN,
        port_type="optical",
    )
    _check_signal_port(
        component.ports["o2"],
        center=(7.5, -8.4),
        orientation=0.0,
        width=0.2,
        layer=NBTIN,
        port_type="optical",
    )
    assert component.settings["port_type"] == "optical"


def test_snspd_num_squares() -> None:
    """Check num_squares overrides size with an approximately square SNSPD."""
    component = snspd(num_squares=1000)
    geometry = _flattened(component)
    side = math.sqrt(1000 * 0.6 * 0.2)
    assert component.info["xsize"] == pytest.approx(side)
    assert component.info["ysize"] == pytest.approx(side)
    assert component.info["area"] == pytest.approx(120.0)
    assert component.info["num_squares"] == pytest.approx(19 * side / 0.2)
    assert component.info["num_squares"] == pytest.approx(1000.0, rel=0.05)
    assert set(geometry.get_polygons(by="tuple")) == {NBTIN}
    _check_connected(geometry, NBTIN)
    assert component.settings["num_squares"] == 1000


def test_snspd_terminals_same_side() -> None:
    """Check same-side terminals put both ports on the left edge."""
    component = snspd(size=(10, 2.0), terminals_same_side=True)
    geometry = _flattened(component)
    assert component.info["num_squares"] == pytest.approx(200.0)
    assert component.info["area"] == pytest.approx(20.0)
    assert set(geometry.get_polygons(by="tuple")) == {NBTIN}
    assert _bounds(geometry, NBTIN) == pytest.approx((-2.5, -1.9, 7.5, 0.1))
    _check_connected(geometry, NBTIN)

    assert set(component.ports.names()) == {"e1", "e2"}
    assert len(component.ports) == 2
    _check_signal_port(
        component.ports["e1"],
        center=(-2.5, 0.0),
        orientation=180.0,
        width=0.2,
        layer=NBTIN,
    )
    _check_signal_port(
        component.ports["e2"],
        center=(-2.5, -1.8),
        orientation=180.0,
        width=0.2,
        layer=NBTIN,
    )
    assert component.settings["terminals_same_side"] is True


def test_snspd_minimal_meanders() -> None:
    """Check the smallest accepted size builds one connected wire region."""
    component = snspd(size=(10, 1.3), wire_pitch=0.6)
    geometry = _flattened(component)
    assert component.info["num_squares"] == pytest.approx(150.0)
    assert _bounds(geometry, NBTIN) == pytest.approx((-2.5, -1.3, 7.5, 0.1))
    _check_connected(geometry, NBTIN)
    assert set(component.ports.names()) == {"e1", "e2"}
    _check_signal_port(
        component.ports["e2"],
        center=(7.5, -1.2),
        orientation=0.0,
        width=0.2,
        layer=NBTIN,
    )


def test_snspd_custom_geometry_and_layer() -> None:
    """Check custom wire dimensions, turn ratio, size, and conductor layer."""
    component = snspd(
        wire_width=0.3,
        wire_pitch=1.0,
        size=(12, 5),
        turn_ratio=6,
        layer=LAYER.M2_DRAW,
    )
    geometry = _flattened(component)
    assert set(geometry.get_polygons(by="tuple")) == {M2_DRAW}
    assert _bounds(geometry, M2_DRAW) == pytest.approx((-3.0, -4.15, 9.0, 0.15))
    _check_connected(geometry, M2_DRAW)

    assert set(component.ports.names()) == {"e1", "e2"}
    assert len(component.ports) == 2
    _check_signal_port(
        component.ports["e1"],
        center=(-3.0, 0.0),
        orientation=180.0,
        width=0.3,
        layer=M2_DRAW,
    )
    _check_signal_port(
        component.ports["e2"],
        center=(9.0, -4.0),
        orientation=0.0,
        width=0.3,
        layer=M2_DRAW,
    )

    assert component.info["num_squares"] == pytest.approx(200.0)
    assert component.info["area"] == pytest.approx(60.0)
    assert component.info["xsize"] == pytest.approx(12.0)
    assert component.info["ysize"] == pytest.approx(5.0)
    assert component.settings["wire_width"] == pytest.approx(0.3)
    assert component.settings["wire_pitch"] == pytest.approx(1.0)
    assert tuple(component.settings["size"]) == pytest.approx((12.0, 5.0))
    assert component.settings["turn_ratio"] == pytest.approx(6.0)
    assert tuple(component.settings["layer"]) == M2_DRAW


@pytest.mark.parametrize("num_squares", [0, -5])
def test_snspd_nonpositive_num_squares_raises(num_squares: int) -> None:
    """Check num_squares <= 0 raises ValueError."""
    with pytest.raises(ValueError, match="num_squares"):
        snspd(num_squares=num_squares)


@pytest.mark.parametrize("size", [(0, 8), (10, -1)])
def test_snspd_nonpositive_size_raises(size: tuple[float, float]) -> None:
    """Check nonpositive size dimensions raise ValueError."""
    with pytest.raises(ValueError, match="size"):
        snspd(size=size)


def test_snspd_wire_pitch_le_wire_width_raises() -> None:
    """Check wire_pitch <= wire_width raises ValueError."""
    with pytest.raises(ValueError, match="wire_pitch"):
        snspd(wire_width=0.6, wire_pitch=0.2)


def test_snspd_too_small_size_raises() -> None:
    """Check a size fitting fewer than 3 meanders raises ValueError."""
    with pytest.raises(ValueError, match="num_meanders"):
        snspd(size=(10, 0.5), wire_pitch=0.6)


def test_snspd_too_small_same_side_size_raises() -> None:
    """Check same-side terminals with fewer than 3 meanders raise ValueError."""
    with pytest.raises(ValueError, match="num_meanders"):
        snspd(size=(10, 1), wire_pitch=0.6, terminals_same_side=True)


@pytest.mark.parametrize("wire_pitch", [0.2001, 0.2005])
def test_snspd_rejects_grid_collapsed_gap(wire_pitch: float) -> None:
    """Check a wire gap that vanishes on the grid raises ValueError."""
    with pytest.raises(ValueError, match="gap"):
        snspd(wire_width=0.2, wire_pitch=wire_pitch)


def test_snspd_accepts_rounded_grid_gap() -> None:
    """Check a pitch that keeps a resolved grid gap builds."""
    component = snspd(wire_width=0.2, wire_pitch=0.201, size=(10, 1.3))
    assert component.info["num_squares"] == pytest.approx(350.0)
    assert set(component.ports.names()) == {"e1", "e2"}


@pytest.mark.parametrize("size", [(0.1, 8), (2.0, 8)])
def test_snspd_rejects_size_narrower_than_hairpin(
    size: tuple[float, float],
) -> None:
    """Check a size width smaller than the realized hairpin span raises ValueError."""
    with pytest.raises(ValueError, match="hairpin"):
        snspd(size=size)
