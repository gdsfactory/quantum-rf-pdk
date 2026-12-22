"""Tests for schematic symbols and their cell contracts."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET  # ruff: ignore[suspicious-xml-etree-import]  # packaged symbols
from pathlib import Path
from typing import Any

import gdsfactory as gf
import pytest
from gdsfactory.typings import ComponentFactory

from qpdk import PDK
from qpdk.cells import (
    interdigital_capacitor,
    interdigital_capacitor_half,
    open as open_cell,
    short as short_cell,
    straight_open,
    straight_shorted,
)
from qpdk.models import models as sax_models

_SYMBOLS_DIR = Path(__file__).resolve().parents[1] / "qpdk" / "symbols"
_PORTLESS_SYMBOLS = frozenset({"indium_bump.svg", "tsv.svg", "unimon.svg"})

_EXPECTED_SIMULATION_MODELS: dict[str, tuple[str, str, frozenset[str]]] = {
    "straight": ("straight", "qpdk.models.waveguides", frozenset({"o1", "o2"})),
    "open": ("open", "qpdk.models.generic", frozenset({"o1"})),
    "short": ("short", "qpdk.models.generic", frozenset({"o1"})),
    "straight_open": (
        "straight_open",
        "qpdk.models.waveguides",
        frozenset({"o1"}),
    ),
    "straight_shorted": (
        "straight_shorted",
        "qpdk.models.waveguides",
        frozenset({"o1"}),
    ),
    "bend_s": ("bend_s", "qpdk.models.waveguides", frozenset({"o1", "o2"})),
    "launcher": (
        "launcher",
        "qpdk.models.waveguides",
        frozenset({"waveport", "o1"}),
    ),
    "lumped_element_resonator": (
        "lumped_element_resonator",
        "qpdk.models.inductor",
        frozenset({"o1", "o2"}),
    ),
    "vacuum_gap_capacitor": (
        "vacuum_gap_capacitor",
        "qpdk.models.drum",
        frozenset({"o1", "o2"}),
    ),
    "drum_lc_resonator": (
        "drum_lc_resonator",
        "qpdk.models.drum",
        frozenset({"o1", "o2"}),
    ),
    "resonator": ("resonator", "qpdk.models.resonator", frozenset({"o1", "o2"})),
    "resonator_half_wave": (
        "resonator_half_wave",
        "qpdk.models.resonator",
        frozenset({"o1", "o2"}),
    ),
    "resonator_quarter_wave": (
        "resonator_quarter_wave",
        "qpdk.models.resonator",
        frozenset({"o1", "o2"}),
    ),
    "resonator_coupled": (
        "resonator_coupled",
        "qpdk.models.resonator",
        frozenset({"coupling_o1", "coupling_o2", "resonator_o1", "resonator_o2"}),
    ),
    "quarter_wave_resonator_coupled": (
        "quarter_wave_resonator_coupled",
        "qpdk.models.resonator",
        frozenset({"coupling_o1", "coupling_o2", "resonator_o1"}),
    ),
    "double_pad_transmon": (
        "double_pad_transmon",
        "qpdk.models.qubit",
        frozenset({"left_pad", "right_pad"}),
    ),
    "double_pad_transmon_with_bbox": (
        "double_pad_transmon_with_bbox",
        "qpdk.models.qubit",
        frozenset({"left_pad", "right_pad"}),
    ),
    "flipmon": (
        "flipmon_cell",
        "qpdk.models.qubit",
        frozenset({"outer_ring_outside"}),
    ),
    "flipmon_with_bbox": (
        "flipmon_cell",
        "qpdk.models.qubit",
        frozenset({"outer_ring_outside"}),
    ),
    "xmon_transmon": (
        "xmon_transmon",
        "qpdk.models.qubit",
        frozenset({"top_arm", "right_arm", "bottom_arm", "left_arm"}),
    ),
    "fluxonium": (
        "fluxonium",
        "qpdk.models.qubit",
        frozenset({"left_pad", "right_pad"}),
    ),
    "fluxonium_with_bbox": (
        "fluxonium_with_bbox",
        "qpdk.models.qubit",
        frozenset({"left_pad", "right_pad"}),
    ),
    "josephson_junction": (
        "josephson_junction",
        "qpdk.models.junction",
        frozenset({"left_wide", "right_wide"}),
    ),
    "josephson_junction_array": (
        "josephson_junction_array",
        "qpdk.models.junction",
        frozenset({"o1", "o2"}),
    ),
    "josephson_junction_array_compact": (
        "josephson_junction_array",
        "qpdk.models.junction",
        frozenset({"o1", "o2"}),
    ),
    "unimon_coupled": (
        "unimon_coupled",
        "qpdk.models.unimon",
        frozenset({"coupling_o3"}),
    ),
    "neck_termination": (
        "neck_termination",
        "qpdk.models.vortex",
        frozenset({"o1"}),
    ),
    "cpw_bulge": ("cpw_bulge", "qpdk.models.vortex", frozenset({"o1", "o2"})),
    "resonator_quarter_wave_neck": (
        "resonator_quarter_wave_neck",
        "qpdk.models.vortex",
        frozenset({"o1"}),
    ),
    "resonator_half_wave_bulge": (
        "resonator_half_wave_bulge",
        "qpdk.models.vortex",
        frozenset({"o1", "o2"}),
    ),
}


def _pdk_cells() -> dict[str, Any]:
    """Return PDK cell factories keyed by their leaf names."""
    return {name.rsplit(".", 1)[-1]: PDK.cells[name] for name in PDK.cells}


def _declared_symbol_cells() -> dict[str, tuple[Any, str]]:
    """Return cells that declare a packaged symbol path."""
    declared = {}
    for name, cell in _pdk_cells().items():
        symbol = getattr(cell, "symbol", None)
        if symbol:
            declared[name] = (cell, str(symbol))
    return declared


def _symbol_paths() -> dict[str, Path]:
    """Return packaged SVG symbol paths keyed by filename."""
    return {path.name: path for path in sorted(_SYMBOLS_DIR.glob("*.svg"))}


def _parse_svg_ports(
    svg_text: str,
) -> tuple[float, float, list[tuple[str, tuple[float, float], tuple[float, float]]]]:
    """Parse the viewBox size and native port lines from a symbol SVG."""
    root = ET.fromstring(svg_text)  # ruff: ignore[suspicious-xml-element-tree-usage]  # packaged symbols
    view_box = root.attrib["viewBox"].replace(",", " ").split()
    width = float(view_box[2])
    height = float(view_box[3])
    ports = []
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1] != "line":
            continue
        if "port" not in element.attrib.get("class", "").split():
            continue
        name = element.attrib.get("data-name", "")
        anchor = (float(element.attrib["x1"]), float(element.attrib["y1"]))
        tip = (float(element.attrib["x2"]), float(element.attrib["y2"]))
        ports.append((name, anchor, tip))
    return width, height, ports


def _outward_side(dx: float, dy: float) -> str:
    """Return the canvas side an outward port-line vector points toward."""
    if abs(dx) >= abs(dy):
        return "right" if dx > 0 else "left"
    return "bottom" if dy > 0 else "top"


def _without_placement_ports(component: gf.Component) -> gf.Component:
    """Return a copy exposing only the non-placement ports of a component."""
    filtered = gf.Component()
    for port in component.ports:
        if port.port_type != "placement":
            filtered.add_port(port=port)
    return filtered


# Argument count per SVG path command, used to walk from one endpoint to the next.
_PATH_ARGUMENTS = {
    "m": 2,
    "l": 2,
    "h": 1,
    "v": 1,
    "c": 6,
    "s": 4,
    "q": 4,
    "t": 2,
    "a": 7,
}
_PATH_TOKEN = re.compile(r"[A-Za-z]|-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _path_endpoints(d: str) -> set[tuple[float, float]]:
    """Return the absolute endpoint of every command in one SVG path string."""
    tokens = _PATH_TOKEN.findall(d)
    points: set[tuple[float, float]] = set()
    current = (0.0, 0.0)
    subpath_start = current
    command, relative = "m", False
    index = 0
    while index < len(tokens):
        if tokens[index].isalpha():
            command, relative = tokens[index].lower(), tokens[index].islower()
            index += 1
            if command == "z":
                current = subpath_start
                points.add(current)
                continue
        count = _PATH_ARGUMENTS[command]
        args = [float(token) for token in tokens[index : index + count]]
        index += count
        x, y = current
        match command:
            case "h":
                x = x + args[0] if relative else args[0]
            case "v":
                y = y + args[0] if relative else args[0]
            case "m" | "l" | "t":
                x, y = (x + args[0], y + args[1]) if relative else (args[0], args[1])
            case "c" | "s" | "q" | "a":
                x, y = (
                    (x + args[-2], y + args[-1]) if relative else (args[-2], args[-1])
                )
        current = (x, y)
        if command == "m":
            subpath_start = current
        points.add(current)
    return points


def test_schematics_use_packaged_symbols() -> None:
    """Cells declare packaged QPDK SVG symbols and cover all packaged artwork."""
    packaged = set(_symbol_paths())
    declared = _declared_symbol_cells()
    referenced = set()
    for name, (_cell, symbol) in declared.items():
        assert symbol.startswith("symbols/"), f"{name}: unexpected symbol {symbol!r}"
        resource = symbol.removeprefix("symbols/")
        assert resource in packaged, f"{name}: missing packaged symbol {symbol!r}"
        referenced.add(resource)

    assert referenced <= packaged
    if declared:
        assert referenced == packaged


def test_symbol_artwork_leads_reach_every_port() -> None:
    """Start or end a stroke on every native port anchor in each symbol."""
    checked = 0
    for filename, path in _symbol_paths().items():
        svg = path.read_text(encoding="utf-8")
        width, height, ports = _parse_svg_ports(svg)
        endpoints: set[tuple[float, float]] = set()
        for d in re.findall(r'<path[^>]*\sd="([^"]+)"', svg):
            endpoints |= _path_endpoints(d)

        seen: set[str] = set()
        for port_name, anchor, tip in ports:
            assert port_name, f"{filename}: port line has no data-name"
            assert port_name not in seen, f"{filename}: duplicate port {port_name!r}"
            seen.add(port_name)
            assert tip != anchor, f"{filename}: degenerate port {port_name!r}"
            side = _outward_side(tip[0] - anchor[0], tip[1] - anchor[1])
            if side in {"left", "right"}:
                assert tip[1] == anchor[1], (
                    f"{filename}: port {port_name!r} not axis-aligned"
                )
            else:
                assert tip[0] == anchor[0], (
                    f"{filename}: port {port_name!r} not axis-aligned"
                )
            assert {
                "left": math.isclose(anchor[0], 0.0, abs_tol=1e-9),
                "right": anchor[0] == width,
                "top": math.isclose(anchor[1], 0.0, abs_tol=1e-9),
                "bottom": anchor[1] == height,
            }[side], f"{filename}: port {port_name!r} is not on its {side} edge"
            assert any(math.dist(anchor, endpoint) < 1e-6 for endpoint in endpoints), (
                f"{filename}: no lead at port anchor {anchor}"
            )
            checked += 1

        if filename in _PORTLESS_SYMBOLS:
            assert not ports, f"{filename}: expected no port anchors"
        else:
            assert ports, f"{filename}: no native port anchors"

    assert checked > 0


def test_quarter_wave_resonator_coupled_symbol_port_sides() -> None:
    """Put the resonator end bottom-left, below the coupling input."""
    svg = (_SYMBOLS_DIR / "quarter_wave_resonator_coupled.svg").read_text(
        encoding="utf-8"
    )
    width, height, ports = _parse_svg_ports(svg)
    assert (width, height) == (100.0, 300.0)
    anchors = {name: anchor for name, anchor, _tip in ports}
    sides = {
        name: _outward_side(tip[0] - anchor[0], tip[1] - anchor[1])
        for name, anchor, tip in ports
    }

    assert sides == {
        "coupling_o1": "left",
        "resonator_o1": "left",
        "coupling_o2": "right",
    }
    assert anchors == {
        "coupling_o1": (0.0, 50.0),
        "resonator_o1": (0.0, 250.0),
        "coupling_o2": (100.0, 150.0),
    }
    assert anchors["coupling_o1"][1] < anchors["resonator_o1"][1]


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("airbridge.svg", [("e1", "bottom"), ("e2", "top")]),
        ("gatemon.svg", [("readout", "top"), ("gate", "bottom")]),
        (
            "josephson_junction.svg",
            [("left_wide", "bottom"), ("right_wide", "left")],
        ),
        ("unimon_coupled.svg", [("coupling_o3", "right")]),
    ],
)
def test_reoriented_symbol_port_sides(
    filename: str, expected: list[tuple[str, str]]
) -> None:
    """Expose reoriented glyph ports on their native layout sides."""
    svg = (_SYMBOLS_DIR / filename).read_text(encoding="utf-8")
    _width, _height, ports = _parse_svg_ports(svg)
    actual = [
        (name, _outward_side(tip[0] - anchor[0], tip[1] - anchor[1]))
        for name, anchor, tip in ports
    ]
    assert actual == expected


def test_layout_ports_follow_declared_symbols() -> None:
    """A cell's non-placement layout ports match its declared symbol anchors."""
    declared = _declared_symbol_cells()
    if not declared:
        pytest.skip("no cells declare packaged symbols yet")
    for cell, symbol in declared.values():
        component = _without_placement_ports(cell())
        symbol_path = _SYMBOLS_DIR / symbol.removeprefix("symbols/")
        gf.validate_layout_vs_symbol_port_order(component, str(symbol_path))


def test_simulation_cells_have_sax_models() -> None:
    """Expose SAX-backed cells through catalog models with matching ports."""
    for cell_name, (
        model_name,
        module_name,
        ports,
    ) in _EXPECTED_SIMULATION_MODELS.items():
        model = sax_models[model_name]
        assert model.__module__ == module_name, cell_name
        s_params = model(f=5e9)
        model_ports = {port for pair in s_params for port in pair}
        assert model_ports == ports, cell_name


@pytest.mark.parametrize(
    ("cell_name", "model_name"),
    sorted(
        (cell_name, model_name)
        for cell_name, (model_name, _module, _ports) in (
            _EXPECTED_SIMULATION_MODELS.items()
        )
    ),
)
def test_registered_models_expose_their_layout_ports(
    cell_name: str, model_name: str
) -> None:
    """Every registered model simulates the ports its layout cell exposes."""
    cells = _pdk_cells()
    layout_ports = {
        port.name for port in cells[cell_name]().ports if port.port_type != "placement"
    }
    s_params = sax_models[model_name](f=5e9)
    model_ports = {port for pair in s_params for port in pair}

    assert model_ports == layout_ports


def test_analytical_models_without_a_layout_remain_registered() -> None:
    """Generic circuit primitives remain available without a layout declaration."""
    cell_names = set(_pdk_cells())
    analytical_models = sax_models.keys() - cell_names
    assert {"lc_resonator", "capacitor", "inductor"} <= analytical_models
    for name in analytical_models:
        assert callable(sax_models[name])


@pytest.mark.parametrize(
    "cell",
    [open_cell, short_cell, straight_open, straight_shorted],
)
def test_termination_cells_expose_one_simulation_port(
    cell: ComponentFactory,
) -> None:
    """Keep ideal and distributed terminations one-port in layout netlists."""
    component = cell()

    assert {port.name for port in component.ports if port.port_type != "placement"} == {
        "o1"
    }


def test_interdigital_capacitor_keeps_its_model_boundary() -> None:
    """The default two-plate layout matches the analytical model's ports.

    The single-sided variant is its own factory, ``interdigital_capacitor_half``,
    so the two-port model keeps one unambiguous port contract and stays
    registered for the sample chips that use it.
    """
    full = interdigital_capacitor()
    half = interdigital_capacitor_half()

    assert {port.name for port in full.ports} == {"o1", "o2"}
    assert {port.name for port in half.ports} == {"o1"}
    assert "interdigital_capacitor" in sax_models
    assert "interdigital_capacitor_half" not in sax_models
