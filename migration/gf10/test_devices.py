"""Geometry, port, and placement tests for the QPDK v10 device cells."""

import gdsfactory as gf
import pytest

import qpdk
from qpdk import LAYER, PDK, cells

coplanar_waveguide = cells.coplanar_waveguide
plate_capacitor_single = cells.plate_capacitor_single
straight_double_open = cells.straight_double_open
straight_shorted = cells.straight_shorted


def _flattened(component: gf.Component) -> gf.Component:
    """Return a flattened copy of a component for geometry checks."""
    geometry = component.copy()
    geometry.flatten()
    return geometry


def _check_straight_shorted(
    component: gf.Component, *, length: float, width: float, gap: float
) -> None:
    """Check straight_shorted geometry and port placement."""
    geometry = _flattened(component)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(width * length)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(2 * gap * length)
    assert geometry.area(LAYER.WG) == pytest.approx(width * length)

    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_DRAW)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((
        0.0,
        -width / 2,
        length,
        width / 2,
    ))
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_ETCH)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((
        0.0,
        -(width / 2 + gap),
        length,
        width / 2 + gap,
    ))

    assert set(component.ports.names()) == {"o1", "o2"}
    assert len(component.ports) == 2
    o1 = component.ports["o1"]
    o2 = component.ports["o2"]
    assert o1.center == pytest.approx((0.0, 0.0))
    assert o2.center == pytest.approx((length, 0.0))
    assert o1.orientation == pytest.approx(180.0)
    assert o2.orientation == pytest.approx(0.0)
    assert o1.width == pytest.approx(width)
    assert o2.width == pytest.approx(width)
    assert tuple(o1.layer) == (1, 0)
    assert tuple(o2.layer) == (1, 0)
    assert o1.domain == "electrical"
    assert o1.port_type == "electrical"
    assert o2.domain == "unspecified"
    assert o2.port_type == "placement"


def _check_straight_double_open(
    component: gf.Component, *, length: float, width: float, gap: float
) -> None:
    """Check straight_double_open geometry, gap placement, and ports."""
    geometry = _flattened(component)
    end_gap_area = gap * (width + 2 * gap)
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(width * length)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(
        2 * gap * length + 2 * end_gap_area
    )
    assert geometry.area(LAYER.WG) == pytest.approx(width * length)

    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_DRAW)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((
        0.0,
        -width / 2,
        length,
        width / 2,
    ))
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_ETCH)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((
        -gap,
        -(width / 2 + gap),
        length + gap,
        width / 2 + gap,
    ))

    assert set(component.ports.names()) == {"o1", "o2"}
    assert len(component.ports) == 2
    o1 = component.ports["o1"]
    o2 = component.ports["o2"]
    assert o1.center == pytest.approx((0.0, 0.0))
    assert o2.center == pytest.approx((length, 0.0))
    assert o1.orientation == pytest.approx(180.0)
    assert o2.orientation == pytest.approx(0.0)
    assert o1.width == pytest.approx(width)
    assert o2.width == pytest.approx(width)
    assert tuple(o1.layer) == (1, 0)
    assert tuple(o2.layer) == (1, 0)
    for port in (o1, o2):
        assert port.domain == "unspecified"
        assert port.port_type == "placement"


def _check_plate_capacitor_single(
    component: gf.Component,
    *,
    length: float,
    width: float,
    margin: float,
    cross_section_width: float,
    metal_layer: tuple[int, int],
    etch_layer: tuple[int, int],
) -> None:
    """Check plate_capacitor_single geometry, etch merge, and port placement."""
    geometry = _flattened(component)
    draw_area = width * length + margin * cross_section_width
    etch_bbox_area = (width + 2 * margin) * (length + 2 * margin)
    assert geometry.area(metal_layer) == pytest.approx(draw_area)
    assert geometry.area(etch_layer) == pytest.approx(etch_bbox_area - draw_area)
    assert geometry.area(LAYER.WG) == pytest.approx(0.0)

    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(metal_layer)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((
        -(width / 2 + margin),
        -length / 2,
        width / 2,
        length / 2,
    ))
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(etch_layer)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((
        -(width / 2 + margin),
        -(length / 2 + margin),
        width / 2 + margin,
        length / 2 + margin,
    ))

    assert set(component.ports.names()) == {"o1"}
    assert len(component.ports) == 1
    port = component.ports["o1"]
    assert port.center == pytest.approx((-(width / 2 + margin), 0.0))
    assert port.orientation == pytest.approx(180.0)
    assert port.width == pytest.approx(cross_section_width)
    assert tuple(port.layer) == (1, 0)
    assert port.domain == "electrical"
    assert port.port_type == "electrical"


def test_public_names() -> None:
    """Test the device factories through qpdk.cells and PDK.cells."""
    assert qpdk.cells is cells
    assert qpdk.PDK is PDK
    for name, factory in (
        ("plate_capacitor_single", plate_capacitor_single),
        ("straight_double_open", straight_double_open),
        ("straight_shorted", straight_shorted),
    ):
        assert getattr(cells, name) is factory
        assert PDK.cells[name] is factory


def test_device_defaults() -> None:
    """Check the default geometry and ports of all ported device cells."""
    _check_straight_shorted(straight_shorted(), length=10.0, width=10.0, gap=6.0)
    _check_straight_double_open(
        straight_double_open(), length=10.0, width=10.0, gap=6.0
    )
    _check_plate_capacitor_single(
        plate_capacitor_single(),
        length=26.0,
        width=5.0,
        margin=2.0,
        cross_section_width=10.0,
        metal_layer=(1, 0),
        etch_layer=(1, 1),
    )


@pytest.mark.parametrize(
    ("length", "width", "gap"),
    [(7.5, 12.0, 7.0), (30.0, 4.0, 2.5)],
)
def test_terminations_custom_geometry(length: float, width: float, gap: float) -> None:
    """Check straight terminations with custom lengths and CPW dimensions."""
    xs = coplanar_waveguide(width=width, gap=gap)
    _check_straight_shorted(
        straight_shorted(length=length, cross_section=xs),
        length=length,
        width=width,
        gap=gap,
    )
    _check_straight_double_open(
        straight_double_open(length=length, cross_section=xs),
        length=length,
        width=width,
        gap=gap,
    )


def test_plate_capacitor_single_custom() -> None:
    """Check a custom plate capacitor on its own metal and etch layers."""
    xs = coplanar_waveguide(width=8.0, gap=5.0)
    component = plate_capacitor_single(
        length=40.0,
        width=8.0,
        layer_metal=(2, 0),
        etch_layer=(2, 1),
        etch_bbox_margin=1.5,
        cross_section=xs,
    )
    _check_plate_capacitor_single(
        component,
        length=40.0,
        width=8.0,
        margin=1.5,
        cross_section_width=8.0,
        metal_layer=(2, 0),
        etch_layer=(2, 1),
    )


def test_plate_capacitor_single_without_etch() -> None:
    """Check that plate_capacitor_single omits etch geometry when asked."""
    geometry = _flattened(plate_capacitor_single(etch_layer=None))
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(150.0)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(0.0)
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_DRAW)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((-4.5, -13.0, 2.5, 13.0))


def test_plate_capacitor_single_validation() -> None:
    """Check that non-positive plate dimensions raise ValueError."""
    with pytest.raises(ValueError, match="width must be positive"):
        plate_capacitor_single(width=0.0)
    with pytest.raises(ValueError, match="length must be positive"):
        plate_capacitor_single(length=-1.0)
