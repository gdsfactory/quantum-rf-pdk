"""Geometry, port, connectivity, and public API tests for the QPDK v10 CPW cells."""

import ast
import functools
import importlib
import tomllib
from pathlib import Path

import gdsfactory as gf
import pytest

import qpdk
from qpdk import LAYER, PATH, PDK, cells, get_pdk, logger, tech

coplanar_waveguide = cells.coplanar_waveguide
open_2_port = cells.open_2_port
straight = cells.straight
straight_open = cells.straight_open


def _tech_layer_tuples() -> dict[str, tuple[int, int]]:
    """Return the LayerMapQPDK layer tuples declared in qpdk/tech.py."""
    tree = ast.parse((PATH.module / "tech.py").read_text(encoding="utf-8"))
    layer_map = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "LayerMapQPDK"
    )
    layers = {}
    for node in layer_map.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            assert node.value is not None
            layers[node.target.id] = ast.literal_eval(node.value)
    return layers


def test_public_api() -> None:
    """Test the public qpdk API exposed under gdsfactory 10."""
    pyproject = PATH.repo / "pyproject.toml"
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    assert qpdk.__version__ == project["version"]
    assert qpdk.PDK is PDK is get_pdk()
    assert qpdk.LAYER is LAYER is tech.LAYER
    assert qpdk.cells is cells is tech
    assert qpdk.tech is tech
    assert cells.__name__ == "qpdk._v10"
    assert tech.__name__ == "qpdk._v10"
    assert qpdk.logger is logger
    assert qpdk.PATH is PATH
    assert hasattr(logger, "info")
    assert cells.coplanar_waveguide is coplanar_waveguide
    assert cells.straight is straight
    assert cells.open_2_port is open_2_port
    assert cells.straight_open is straight_open


def test_public_module_imports() -> None:
    """Test qpdk.cells and qpdk.tech import as the v10 module."""
    assert importlib.import_module("qpdk.cells") is cells
    assert importlib.import_module("qpdk.tech") is tech
    assert importlib.import_module("qpdk.tech").cpw is coplanar_waveguide


def test_layer_tuples_match_qpdk_tech() -> None:
    """Test every layer tuple from qpdk/tech.py is ported to the v10 layer map."""
    assert dict(LAYER.items()) == _tech_layer_tuples()


def _check_cross_section(xs: gf.CrossSection, *, width: float, gap: float) -> None:
    """Check CPW bands, width, bend radius, and electrical domain."""
    assert xs.width == pytest.approx(width)
    assert xs.layer == (1, 0)
    assert xs.radius_min == pytest.approx((width + 2 * gap) / 2)
    assert xs.domain == "electrical"

    expected = [
        ((1, 0), -width / 2, width / 2),
        ((1, 1), width / 2, width / 2 + gap),
        ((1, 1), -width / 2 - gap, -width / 2),
        ((102, 0), -width / 2, width / 2),
    ]
    bands = xs.bands()
    assert len(bands) == len(expected)
    for band, (layer, low, high) in zip(bands, expected, strict=True):
        assert band[0] == layer
        assert band[1] == pytest.approx(low)
        assert band[2] == pytest.approx(high)


def _check_straight(
    component: gf.Component, *, length: float, width: float, gap: float
) -> None:
    """Check straight geometry and port placement."""
    assert component.area(LAYER.M1_DRAW) == pytest.approx(width * length)
    assert component.area(LAYER.M1_ETCH) == pytest.approx(2 * gap * length)
    assert component.area(LAYER.WG) == pytest.approx(width * length)

    (xmin, ymin), (xmax, ymax) = component.dbbox_bounds(LAYER.M1_DRAW)
    assert xmin == pytest.approx(0.0)
    assert ymin == pytest.approx(-width / 2)
    assert xmax == pytest.approx(length)
    assert ymax == pytest.approx(width / 2)

    (xmin, ymin), (xmax, ymax) = component.dbbox_bounds(LAYER.M1_ETCH)
    assert xmin == pytest.approx(0.0)
    assert ymin == pytest.approx(-(width / 2 + gap))
    assert xmax == pytest.approx(length)
    assert ymax == pytest.approx(width / 2 + gap)

    assert set(component.ports.names()) == {"o1", "o2"}
    assert len(component.ports) == 2
    o1 = component.ports["o1"]
    o2 = component.ports["o2"]
    assert o1.center == pytest.approx((0.0, 0.0))
    assert o2.center == pytest.approx((length, 0.0))
    assert o1.orientation == pytest.approx(180.0)
    assert o2.orientation == pytest.approx(0.0)
    for port in (o1, o2):
        assert port.width == pytest.approx(width)
        assert port.domain == "electrical"
        assert port.port_type == "electrical"
        assert tuple(port.layer) == (1, 0)


def _check_open_2_port(component: gf.Component, *, width: float, gap: float) -> None:
    """Check open_2_port etch patch, trace stub, and ports."""
    geometry = component.copy()
    geometry.flatten()
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(width)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(gap * (width + 2 * gap))
    assert geometry.area(LAYER.WG) == pytest.approx(0.0)

    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_DRAW)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((-1.0, -width / 2, 0.0, width / 2))
    (xmin, ymin), (xmax, ymax) = geometry.dbbox_bounds(LAYER.M1_ETCH)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((
        -gap,
        -(width / 2 + gap),
        0.0,
        width / 2 + gap,
    ))

    assert set(component.ports.names()) == {"o1", "o2"}
    assert len(component.ports) == 2
    o1 = component.ports["o1"]
    o2 = component.ports["o2"]
    assert o1.center == pytest.approx((0.0, 0.0))
    assert o2.center == pytest.approx((-gap, 0.0))
    assert o1.orientation == pytest.approx(0.0)
    assert o2.orientation == pytest.approx(180.0)
    assert o1.width == pytest.approx(width)
    assert o2.width == pytest.approx(width + 2 * gap)
    assert tuple(o1.layer) == (1, 0)
    assert tuple(o2.layer) == (1, 1)
    assert o1.domain == "electrical"
    assert o1.port_type == "electrical"
    assert o2.domain == "electrical"
    assert o2.port_type == "electrical"


def _check_straight_open(
    component: gf.Component, *, length: float, width: float, gap: float
) -> None:
    """Check straight_open geometry, etch patch placement, and ports."""
    geometry = component.copy()
    geometry.flatten()
    assert geometry.area(LAYER.M1_DRAW) == pytest.approx(width * length)
    assert geometry.area(LAYER.M1_ETCH) == pytest.approx(
        2 * gap * length + gap * (width + 2 * gap)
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
        0.0,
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
    assert o1.domain == "electrical"
    assert o1.port_type == "electrical"
    assert o2.domain == "unspecified"
    assert o2.port_type == "placement"


def test_defaults() -> None:
    xs = coplanar_waveguide()
    _check_cross_section(xs, width=10.0, gap=6.0)
    _check_straight(straight(), length=10.0, width=10.0, gap=6.0)
    _check_open_2_port(open_2_port(), width=10.0, gap=6.0)
    _check_straight_open(straight_open(), length=10.0, width=10.0, gap=6.0)


@pytest.mark.parametrize(
    ("length", "width", "gap"),
    [(7.5, 12.0, 7.0), (30.0, 4.0, 2.5)],
)
def test_custom_width_gap_length(length: float, width: float, gap: float) -> None:
    xs = coplanar_waveguide(width=width, gap=gap)
    _check_cross_section(xs, width=width, gap=gap)
    _check_straight(
        straight(length=length, cross_section=xs),
        length=length,
        width=width,
        gap=gap,
    )
    _check_open_2_port(open_2_port(cross_section=xs), width=width, gap=gap)
    _check_straight_open(
        straight_open(length=length, cross_section=xs),
        length=length,
        width=width,
        gap=gap,
    )


def test_custom_via_partial() -> None:
    xs = functools.partial(coplanar_waveguide, width=8.0, gap=5.0)
    _check_straight(
        straight(length=20.0, cross_section=xs),
        length=20.0,
        width=8.0,
        gap=5.0,
    )
    _check_open_2_port(open_2_port(cross_section=xs), width=8.0, gap=5.0)
    _check_straight_open(
        straight_open(length=20.0, cross_section=xs),
        length=20.0,
        width=8.0,
        gap=5.0,
    )


def _net_pairs(netlist: dict) -> set[frozenset[str]]:
    """Return each netlist net as a set of endpoint names."""
    return {frozenset(net.values()) for net in netlist["nets"]}


def test_extracted_connected_hierarchy() -> None:
    c = gf.Component()
    host = c.add_ref(straight(length=20.0), name="host")
    termination = c.add_ref(open_2_port(), name="termination")
    termination.connect("o1", host.ports["o2"])
    c.add_port("o1", port=host.ports["o1"])
    c.add_port("o2", port=termination.ports["o2"])
    netlist = c.get_netlist()
    assert set(netlist["instances"]) == {"host", "termination"}
    assert _net_pairs(netlist) == {frozenset({"host,o2", "termination,o1"})}
    assert netlist["ports"] == {"o1": "host,o1", "o2": "termination,o2"}

    d = gf.Component()
    feed = d.add_ref(straight(length=20.0), name="feed")
    open_end = d.add_ref(straight_open(length=15.0), name="open_end")
    open_end.connect("o1", feed.ports["o2"])
    d.add_port("o1", port=feed.ports["o1"])
    netlist = d.get_netlist(on_dangling_port="ignore")
    assert set(netlist["instances"]) == {"feed", "open_end"}
    assert _net_pairs(netlist) == {frozenset({"feed,o2", "open_end,o1"})}
    assert netlist["ports"] == {"o1": "feed,o1"}


def test_extracted_child_hierarchy() -> None:
    netlist = open_2_port().get_netlist()
    assert len(netlist["instances"]) == 2
    assert {
        instance["component"].rsplit(".", 1)[-1]
        for instance in netlist["instances"].values()
    } == {"rectangle"}
    assert not netlist["nets"]

    netlist = straight_open().get_netlist()
    assert len(netlist["instances"]) == 2
    assert {
        instance["component"].rsplit(".", 1)[-1]
        for instance in netlist["instances"].values()
    } == {"straight", "rectangle"}
    assert netlist["ports"]["o1"].endswith(",o1")
    assert netlist["ports"]["o2"].endswith(",o2")


def test_gds_roundtrip_preserves_children(tmp_path: Path) -> None:
    """Write both default open cells to GDS and read back their child cells."""
    previous = gf.store_path()
    gf.open_store(tmp_path / "store.gdsf")
    try:
        cases = (
            ("open_2_port", open_2_port()),
            ("straight_open", straight_open()),
        )
        for name, component in cases:
            path = component.write_gds(tmp_path / f"{name}.gds", with_metadata=False)
            cell_names = [cell.cell_name() for cell in gf.read_gds(str(path))]
            assert len(cell_names) == 3
            assert any(c.startswith("rectangle") for c in cell_names)
            if name == "open_2_port":
                assert sum(c.startswith("rectangle") for c in cell_names) == 2
            else:
                assert any(
                    c.startswith("straight_") and not c.startswith("straight_open")
                    for c in cell_names
                )
    finally:
        gf.open_store(previous)


def test_pdk_prefix() -> None:
    assert PDK.name == "qpdk"
    assert PDK.prefix == "qpdk._v10"
    assert PDK.get_layer("M1_DRAW") == (1, 0)
    assert PDK.get_layer("M1_ETCH") == (1, 1)
    assert PDK.get_layer("WG") == (102, 0)
    assert "coplanar_waveguide" in PDK.cross_sections
    assert "straight" in PDK.cells
    assert "open_2_port" in PDK.cells
    assert "straight_open" in PDK.cells
    resolved = PDK.get_cross_section("coplanar_waveguide")
    _check_cross_section(resolved, width=10.0, gap=6.0)
    _check_straight(
        PDK.cells["straight"](length=15.0),
        length=15.0,
        width=10.0,
        gap=6.0,
    )
    _check_open_2_port(PDK.cells["open_2_port"](), width=10.0, gap=6.0)
    _check_straight_open(
        PDK.cells["straight_open"](length=15.0),
        length=15.0,
        width=10.0,
        gap=6.0,
    )
