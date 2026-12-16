"""Geometry, port, and sampling tests for the QPDK v10 vertical cells."""

import gdsfactory as gf
import numpy as np
import pytest

from qpdk import LAYER, cells

indium_bump = cells.indium_bump
indium_bump_array = cells.indium_bump_array
tsv = cells.tsv


def _flattened(component: gf.Component) -> gf.Component:
    """Return a flattened copy of a component for geometry checks."""
    geometry = component.copy()
    geometry.flatten()
    return geometry


def _expected_stadium(width: float, length: float, n: int = 32) -> np.ndarray:
    """Return the expected sampled stadium polygon points."""
    radius = width / 2
    dx = max(length - width, 0.0) / 2
    t = np.linspace(-np.pi / 2, np.pi / 2, n)
    right = np.column_stack([dx + radius * np.cos(t), radius * np.sin(t)])
    left = np.column_stack([-dx - radius * np.cos(t), -radius * np.sin(t)])
    return np.vstack([right, left])


def _assert_stadium_polygon(
    geometry: gf.Component,
    layer: tuple[int, int],
    width: float,
    length: float,
) -> None:
    """Check one stadium polygon matches the expected vertex sampling."""
    polygons = geometry.polygons(layer)
    assert len(polygons) == 1
    actual = np.asarray(polygons[0], dtype=float)
    expected = _expected_stadium(width, length)
    assert actual.shape == (expected.shape[0] + 1, 2)
    np.testing.assert_allclose(actual[-1], actual[0], atol=1e-3)
    actual = np.round(actual[:-1], 3)
    expected = np.round(expected, 3)
    actual_order = np.lexsort((actual[:, 1], actual[:, 0]))
    expected_order = np.lexsort((expected[:, 1], expected[:, 0]))
    np.testing.assert_allclose(
        actual[actual_order],
        expected[expected_order],
        atol=1e-3,
    )


def _check_indium_bump(component: gf.Component, *, diameter: float) -> None:
    """Check indium bump geometry and placement port."""
    geometry = _flattened(component)
    radius = diameter / 2
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.IND)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((-radius, -radius, radius, radius))
    expected_area = 0.5 * 144 * radius**2 * np.sin(2 * np.pi / 144)
    assert geometry.area(LAYER.IND) == pytest.approx(expected_area, rel=1e-3)

    assert set(component.ports.names()) == {"center"}
    assert len(component.ports) == 1
    port = component.ports["center"]
    assert port.center == pytest.approx((0.0, 0.0))
    assert port.orientation == pytest.approx(0.0)
    assert port.width == pytest.approx(diameter)
    assert tuple(port.layer) == (30, 0)
    assert port.domain == "unspecified"
    assert port.port_type == "placement"


def _check_indium_bump_array(
    component: gf.Component,
    *,
    columns: int,
    rows: int,
    pitch: float,
    diameter: float,
) -> None:
    """Check bump array extent, area, centering, and ports."""
    geometry = _flattened(component)
    radius = diameter / 2
    half_width = (columns - 1) * pitch / 2 + radius
    half_height = (rows - 1) * pitch / 2 + radius
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.IND)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((
        -half_width,
        -half_height,
        half_width,
        half_height,
    ))
    bump_area = 0.5 * 144 * radius**2 * np.sin(2 * np.pi / 144)
    assert geometry.area(LAYER.IND) == pytest.approx(
        columns * rows * bump_area, rel=1e-3
    )
    assert len(component.ports) == 0


def _check_tsv(
    component: gf.Component,
    *,
    width: float,
    length: float,
    pad_margin: float,
    tsv_layer: tuple[int, int],
    pad_layers: tuple[tuple[int, int], ...],
) -> None:
    """Check TSV geometry, port placement, and landing pads."""
    geometry = _flattened(component)
    _assert_stadium_polygon(geometry, tsv_layer, width, length)
    if pad_margin > 0:
        for layer in pad_layers:
            _assert_stadium_polygon(
                geometry,
                layer,
                width + 2 * pad_margin,
                length + 2 * pad_margin,
            )
    else:
        for layer in pad_layers:
            assert geometry.area(layer) == pytest.approx(0.0)

    assert set(component.ports.names()) == {"center"}
    assert len(component.ports) == 1
    port = component.ports["center"]
    assert port.center == pytest.approx((0.0, 0.0))
    assert port.orientation == pytest.approx(0.0)
    assert port.width == pytest.approx(width)
    assert tuple(port.layer) == tsv_layer
    assert port.domain == "unspecified"
    assert port.port_type == "placement"


def test_indium_bump_defaults() -> None:
    """Check the default indium bump geometry and port."""
    _check_indium_bump(indium_bump(), diameter=15.0)


@pytest.mark.parametrize("diameter", [8.5, 24.0])
def test_indium_bump_custom_diameter(diameter: float) -> None:
    """Check indium bumps with custom diameters."""
    _check_indium_bump(indium_bump(diameter=diameter), diameter=diameter)


def test_indium_bump_array_defaults() -> None:
    """Check the default centred 4x4 indium bump array."""
    _check_indium_bump_array(
        indium_bump_array(),
        columns=4,
        rows=4,
        pitch=200.0,
        diameter=15.0,
    )


def test_indium_bump_array_custom() -> None:
    """Check a custom rectangular indium bump array."""
    _check_indium_bump_array(
        indium_bump_array(columns=3, rows=2, pitch=50.0, diameter=10.0),
        columns=3,
        rows=2,
        pitch=50.0,
        diameter=10.0,
    )


def test_tsv_defaults() -> None:
    """Check the default bottom-chip TSV geometry, pads, and port."""
    _check_tsv(
        tsv(),
        width=10.0,
        length=20.0,
        pad_margin=2.0,
        tsv_layer=(31, 0),
        pad_layers=((1, 0), (3, 0)),
    )


@pytest.mark.parametrize(
    ("width", "length", "pad_margin"),
    [(8.0, 30.0, 1.5), (14.0, 25.0, 0.0)],
)
def test_tsv_custom_geometry(width: float, length: float, pad_margin: float) -> None:
    """Check custom TSV slot dimensions and pad margins."""
    _check_tsv(
        tsv(width=width, length=length, pad_margin=pad_margin),
        width=width,
        length=length,
        pad_margin=pad_margin,
        tsv_layer=(31, 0),
        pad_layers=((1, 0), (3, 0)),
    )


def test_tsv_top_chip() -> None:
    """Check a top-chip TSV uses the flip-chip top layers."""
    component = tsv(width=8.0, length=30.0, pad_margin=1.5, chip="top")
    _check_tsv(
        component,
        width=8.0,
        length=30.0,
        pad_margin=1.5,
        tsv_layer=(32, 0),
        pad_layers=((2, 0), (4, 0)),
    )
    geometry = _flattened(component)
    for layer in ((31, 0), (1, 0), (3, 0)):
        assert geometry.area(layer) == pytest.approx(0.0)


def test_tsv_validation() -> None:
    """Check TSV rejects a length shorter than its width."""
    with pytest.raises(
        ValueError,
        match=r"TSV length \(5\.0\) must be at least its width \(10\.0\)\.",
    ):
        tsv(width=10.0, length=5.0)
