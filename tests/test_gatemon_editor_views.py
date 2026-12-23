"""Keep sample schematic pins and physical routes consistent."""

import copy
import importlib
import json
import math
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from typing import Any

import gdsfactory as gf
import pytest
import yaml

from qpdk.samples._testchip_loader import _load_sample

SAMPLE_DIR = Path(__file__).parents[1] / "qpdk/samples"
# Sample stem -> number of distinct nets wired in the Mosaic view.
SAMPLES = {
    "gatemon_test_chip": 22,
    "tsv_flip_chip_test_chip": 22,
    "vortex_neck_test_chip": 11,
}
WIRED_SAMPLES = [*SAMPLES.items(), ("qubit_test_chip", 15)]
_CROSS_SECTIONS = {
    "cpw": "qpdk.tech.coplanar_waveguide",
    "coplanar_waveguide": "qpdk.tech.coplanar_waveguide",
    "cpw_backside": "qpdk.tech.coplanar_waveguide_backside",
    "coplanar_waveguide_backside": "qpdk.tech.coplanar_waveguide_backside",
    "cpw_top": "qpdk.tech.coplanar_waveguide_top",
    "coplanar_waveguide_top": "qpdk.tech.coplanar_waveguide_top",
    "cpw_top_backside": "qpdk.tech.coplanar_waveguide_top_backside",
    "coplanar_waveguide_top_backside": "qpdk.tech.coplanar_waveguide_top_backside",
}


def _load_gsch(stem: str) -> dict:
    """Load a sample .gsch document from the samples directory."""
    return json.loads((SAMPLE_DIR / f"{stem}.gsch").read_text())


def _declared_pins_and_wires(document: dict) -> tuple[dict, dict]:
    """Collect declared pins by net and wire edges from a schematic document."""
    pins = defaultdict(list)
    graph = defaultdict(lambda: defaultdict(set))
    for entry in document.values():
        assert isinstance(entry["name"], str)
        assert all(math.isfinite(entry[key]) for key in ("x", "y"))
        if entry["type"] in {"ckt", "port"}:
            for name, net in entry.get("nets", {}).items():
                pins[net].append((entry, name))
        elif entry["type"] == "wire":
            start = (entry["x"], entry["y"])
            finish = (entry["x"] + entry["rx"], entry["y"] + entry["ry"])
            match entry.get("variant"):
                case "hv":
                    points = (start, (finish[0], start[1]), finish)
                case "vh":
                    points = (start, (start[0], finish[1]), finish)
                case _:
                    assert start[0] == finish[0] or start[1] == finish[1]
                    points = (start, finish)
            for left, right in pairwise(points):
                graph[entry["net"]][left].add(right)
                graph[entry["net"]][right].add(left)
    return pins, graph


def _connected_pins(pins: dict, graph: dict) -> dict:
    """Return the declared nets that a wire or a second pin references."""
    return {net: ports for net, ports in pins.items() if len(ports) > 1 or net in graph}


def _qualified_cross_section(cross_section: str | None) -> str:
    """Return the fully qualified QPDK cross-section for a netlist alias."""
    if cross_section is None:
        return "qpdk.tech.coplanar_waveguide"
    return _CROSS_SECTIONS.get(cross_section, cross_section)


def _slots(count: int, size: int) -> list[int]:
    """Mirror ``spread-ports`` in Mosaic: place ``count`` ports in ``size`` slots."""
    if size <= count:
        return list(range(1, count + 1))
    half = count // 2
    middle = [(size + 1) // 2] if count % 2 else []
    return [*range(1, half + 1), *middle, *range(size - half + 1, size + 1)]


def _pin(device: dict, name: str, *, factories: Any) -> tuple[float, float]:
    """Grid position of a pin; a symbol cell spans two grid units."""
    if device["type"] == "port":
        local, mid = (0, 0), (0, 0)
    else:
        dschematic = importlib.import_module("kfactory.schematic").DSchematic
        factory = factories[device["model"].rsplit(".", 1)[-1]]
        schematic = factory.get_schematic()
        assert isinstance(schematic, dschematic)
        ports = schematic.info["ports"]
        assert isinstance(ports, list)
        sides = [port["side"] for port in ports if isinstance(port, dict)]
        n = {side: sides.count(side) for side in ("left", "right", "top", "bottom")}
        # Box size in cells, as ``port-perimeter`` sizes it.
        height = max(1, n["left"], n["right"])
        height += n["left"] % 2 != n["right"] % 2 and height % 2 == 0
        width = max(1, n["top"], n["bottom"])
        width += n["top"] % 2 != n["bottom"] % 2 and width % 2 == 0
        port = next(
            port for port in ports if isinstance(port, dict) and port["name"] == name
        )
        side = port["side"]
        assert isinstance(side, str)
        same_side = [
            p["name"] for p in ports if isinstance(p, dict) and p["side"] == side
        ]
        # GDSFactory+ reverses the left and bottom groups before placing pins.
        if side in {"left", "bottom"}:
            same_side.reverse()
        size = height if side in {"left", "right"} else width
        slot = 2 * _slots(len(same_side), size)[same_side.index(name)] - 1
        local = {
            "left": (0, slot),
            "right": (2 * width, slot),
            "top": (slot, 0),
            "bottom": (slot, 2 * height),
        }[side]
        mid = (width, height)
    a, b, c, d, e, f = device.get("transform", (1, 0, 0, 1, 0, 0))
    x, y = local[0] - mid[0], local[1] - mid[1]
    return (
        device["x"] + a * x + c * y + e + mid[0],
        device["y"] + b * x + d * y + f + mid[1],
    )


@pytest.mark.parametrize(("stem", "net_count"), WIRED_SAMPLES)
def test_gsch_wires_declare_two_pin_nets(stem: str, net_count: int) -> None:
    """Every wired net in a sample schematic joins exactly two declared pins."""
    document = _load_gsch(stem)
    pins, graph = _declared_pins_and_wires(document)
    # Single-pin nets are hidden pins or open terminations; a wired net still
    # needs both of its declared pins.
    assert set(graph) <= set(pins), "a wire refers to an undeclared net"
    connected_pins = _connected_pins(pins, graph)
    assert len(connected_pins) == net_count
    for net, ports in connected_pins.items():
        assert len(ports) == 2, net


@pytest.mark.gfp
@pytest.mark.parametrize(("stem", "net_count"), WIRED_SAMPLES)
def test_mosaic_wires_reach_all_declared_pins(stem: str, net_count: int) -> None:
    """Mosaic wires in a sample schematic connect the pins they declare."""
    from conftest import import_gfp_module  # ruff: ignore[import-outside-top-level]

    factories = getattr(gf.kcl, "factories", None)
    if factories is None:
        pytest.skip("GDSFactory+ Mosaic runtime requires an older gdsfactory release")
    import_gfp_module("gdsfactoryplus")
    import_gfp_module("kfactory.schematic")
    document = _load_gsch(stem)
    pins, graph = _declared_pins_and_wires(document)
    # Single-pin nets are hidden pins or open terminations; a wired net still
    # needs both of its declared pins.
    assert set(graph) <= set(pins), "a wire refers to an undeclared net"
    connected_pins = _connected_pins(pins, graph)
    assert len(connected_pins) == net_count
    for net, ports in connected_pins.items():
        assert len(ports) == 2, net
        start = _pin(*ports[0], factories=factories)
        finish = _pin(*ports[1], factories=factories)
        visited = set()
        pending = [start]
        while pending:
            point = pending.pop()
            if point not in visited:
                visited.add(point)
                pending.extend(graph[net][point] - visited)
        assert finish in visited, net


@pytest.mark.parametrize("stem", SAMPLES)
def test_livewire_routes_and_ports_match_layout(stem: str, tmp_path: Path) -> None:
    """Every saved schematic placement and route matches its layout source."""
    document = _load_gsch(stem)
    netlist = yaml.safe_load((SAMPLE_DIR / f"{stem}.pic.yml").read_text())
    layout_netlist = copy.deepcopy(netlist)
    for name, spec in layout_netlist["instances"].items():
        spec["component"] = document[name]["model"]
    for bundle in (layout_netlist.get("routes") or {}).values():
        settings = (bundle or {}).setdefault("settings", {})
        settings["cross_section"] = _qualified_cross_section(
            settings.get("cross_section")
        )
    netlist_path = tmp_path / f"{stem}.pic.yml"
    netlist_path.write_text(yaml.safe_dump(layout_netlist, sort_keys=False))
    layout = _load_sample(netlist_path, name=f"{stem}_editor_views")
    for name, spec in netlist["instances"].items():
        cell = gf.get_component(document[name]["model"], **spec["settings"])
        bbox = cell.dbbox()
        center_x = (bbox.left + bbox.right) / 2
        center_y = (bbox.bottom + bbox.top) / 2
        actual = document[name]
        assert actual["bbox_width"] == pytest.approx(bbox.width())
        assert actual["bbox_height"] == pytest.approx(bbox.height())
        assert actual["bbox_xmin"] == pytest.approx(bbox.left)
        assert actual["bbox_ymin"] == pytest.approx(bbox.bottom)
        for metadata in actual["ports"]:
            port = cell.ports[metadata["name"]]
            assert metadata["irl_rx"] == pytest.approx(port.x - center_x)
            assert metadata["irl_ry"] == pytest.approx(center_y - port.y)
    for name in netlist["routes"]:
        route = document[name]
        points = route["vertices"]
        for side, endpoint in (("start", points[0]), ("finish", points[-1])):
            terminal = route["terminals"][side]
            port = layout.insts[terminal["component_id"]].ports[terminal["port_name"]]
            assert endpoint == pytest.approx((port.x, -port.y))
        for start, finish in pairwise(points):
            assert abs(start[0] - finish[0]) < 0.01 or abs(start[1] - finish[1]) < 0.01
