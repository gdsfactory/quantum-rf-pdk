"""Description: Test netlists for all cells in the PDK."""

from __future__ import annotations

import copy
import io
import math
import pathlib
import sys
from collections.abc import Mapping
from operator import itemgetter
from typing import Any, cast

# TODO(Python 3.13): collapse to `from typing import TypeIs`.
if sys.version_info >= (3, 13):
    from typing import TypeIs
else:
    from typing_extensions import TypeIs

import gdsfactory as gf
import jsondiff
import numpy as np
import pytest
from gdsfactory.difftest import difftest
from gdsfactory.technology import LayerViews
from gdsfactory.typings import ComponentFactory
from pytest_regressions.data_regression import DataRegressionFixture

import qpdk
from qpdk import PDK, TECH
from qpdk.config import PATH
from qpdk.helper import denest_layerviews_to_layer_tuples
from qpdk.tech import LAYER

cell_fqns = {
    name.rsplit(".", 1)[-1]: name
    for name in PDK.cells
    if not name.startswith("qpdk.samples.")
}
cells = {leaf: PDK.cells[fqn] for leaf, fqn in cell_fqns.items()}
skip_test_netlist = {
    "all_cells",  # Skip netlist test for all_cells (collection of all components)
}
# Skip default gdsfactory cells
skip_test = {
    "all_cells",
    # Ideal schematic loads intentionally have no process geometry.
    "open",
    "short",
    "pack_doe",
    "pack_doe_grid",
    "add_pads_top",
    "add_pads_bot",
    "die_with_pads",
    # Registered for schematic-editor lookup; sample behavior is tested separately.
    "flipmon_test_chip",
    "gatemon_test_chip",
    "tsv_flip_chip_test_chip",
    "vortex_neck_test_chip",
    "qubit_test_chip",
    "resonator_test_chip_python",
    "resonator_test_chip_yaml",
}
cell_names = cells.keys() - skip_test
cell_names = [name for name in cell_names if not name.startswith("_")]
cell_names.sort()  # Fix running in parallel with pytest-xdist
dirpath = pathlib.Path(__file__).absolute().with_suffix(".gds").parent / "gds_ref"
dirpath.mkdir(exist_ok=True, parents=True)


def get_minimal_netlist(comp: gf.Component):
    """Get minimal netlist from a component."""
    net = comp.get_netlist()

    def _get_instance(inst):
        """Return an instance's component name and settings."""
        return {
            "component": inst["component"],
            "settings": inst.get("settings", {}),
        }

    return {"instances": {i: _get_instance(c) for i, c in net["instances"].items()}}


def instances_without_info(net):
    """Get instances without info."""
    return {
        k: {
            "component": v.get("component", ""),
            "settings": v.get("settings", {}),
        }
        for k, v in net.get("instances", {}).items()
    }


def normalize_numeric_types(data: Any) -> Any:
    """Normalize numeric types in nested data structures.

    Converts floats that are whole numbers to ints to ensure consistent
    serialization across different platforms (e.g., macOS vs Linux).

    Args:
        data: The input data structure (dict, list, or primitive type).

    Returns:
        The data structure with numeric types normalized.
    """
    if isinstance(data, Mapping):
        return {k: normalize_numeric_types(v) for k, v in data.items()}
    if isinstance(data, (list, tuple, np.ndarray)):
        # We always return a list for sequences to ensure consistency
        # and because it's the standard way to represent sequences in JSON/YAML.
        items = data.tolist() if isinstance(data, np.ndarray) else data
        return [normalize_numeric_types(item) for item in items]

    if is_integral_float(data):
        return int(data)
    if isinstance(data, np.integer):
        return int(data)
    return data


def is_integral_float(val: Any) -> TypeIs[float | np.floating]:
    """Check if a value is a float that represents a whole number."""
    return isinstance(val, (float, np.floating)) and float(val).is_integer()


def _sorted_netlist(netlist: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of a netlist with unordered net pairs normalized."""
    canonical = copy.deepcopy(dict(netlist))
    nets = canonical.get("nets")
    if isinstance(nets, list):
        canonical["nets"] = sorted(
            (
                {
                    "p1": min(str(net["p1"]), str(net["p2"])),
                    "p2": max(str(net["p1"]), str(net["p2"])),
                }
                for net in nets
            ),
            key=itemgetter("p1", "p2"),
        )
    return canonical


@pytest.mark.parametrize("name", cell_names)
def test_cell_in_pdk(name):
    """Test that cell is in the PDK."""
    c1 = gf.Component()
    component_spec = cell_fqns[name]
    component = gf.get_component(component_spec)
    if isinstance(component, gf.Component):
        c1.add_ref(gf.get_component(component_spec))
    elif isinstance(component, gf.ComponentAllAngle):
        c1.add_ref_off_grid(component)
    net1 = get_minimal_netlist(c1)

    # The tests/test_pdk data directory shadows the module name in technology
    # discovery, so select the QPDK technology explicitly.
    with gf.build(tech=TECH):
        c2 = gf.read.from_yaml(net1)
    net2 = get_minimal_netlist(c2)

    instances1 = instances_without_info(net1)
    instances2 = instances_without_info(net2)
    assert instances1 == instances2


# These cells have known 1-dbu sliver XOR differences from gdsfactory kernel
# boolean rounding. Keep the GDS check strict for every other cell.
SLIVER_TOLERANT_CELLS = frozenset({
    "flipmon_with_bbox",
    "flipmon_with_resonator",
    "flipmon_with_resonator_and_probeline",
    "fluxonium",
    "fluxonium_with_bbox",
    "unimon_coupled",
})


@pytest.mark.parametrize("component_name", cell_names)
def test_gds(component_name: str) -> None:
    """Avoid regressions in GDS geometry shapes and layers."""
    component = cells[component_name]()
    difftest(
        component,
        test_name=component_name,
        dirpath=dirpath,
        ignore_sliver_differences=component_name in SLIVER_TOLERANT_CELLS,
    )


@pytest.mark.parametrize("corner_style", ["sharp", "chamfer", "round", "optimal"])
def test_gds_meander_corner_styles(corner_style: str) -> None:
    """Avoid regressions in the meander_inductor geometry of each corner style."""
    component = cells["meander_inductor"](corner_style=corner_style)
    difftest(
        component,
        test_name=f"meander_inductor_corner_{corner_style}",
        dirpath=dirpath,
    )


@pytest.mark.parametrize("component_name", cell_names)
def test_settings(component_name: str, data_regression: DataRegressionFixture) -> None:
    """Avoid regressions when exporting settings."""
    component = cells[component_name]()
    settings = normalize_numeric_types(component.to_dict(with_ports=True))
    data_regression.check(settings)


@pytest.mark.parametrize("component_type", cell_names)
def test_netlists(
    component_type: str,
    data_regression: DataRegressionFixture,
) -> None:
    """Write netlists for hierarchical circuits.

    Checks that both netlists are the same jsondiff does a hierarchical diff.

    Component -> netlist -> Component -> netlist

    """
    if component_type in skip_test_netlist:
        pytest.skip(f"Skipping {component_type} netlist test")
    c = cells[component_type]()
    netlist = c.get_netlist()
    n: dict[str, Any] = normalize_numeric_types(netlist)
    data_regression.check(n)

    n.pop("connections", None)
    n.pop("warnings", None)
    buffer = io.StringIO()
    c.write_netlist(buffer)
    yaml_str = buffer.getvalue()

    with gf.build(tech=TECH):
        c2 = gf.read.from_yaml(yaml_str)
    netlist2 = c2.get_netlist()
    n2: dict[str, Any] = normalize_numeric_types(netlist2)
    n2.pop("connections", None)
    d = jsondiff.diff(_sorted_netlist(n), _sorted_netlist(n2))
    d.pop("warnings", None)
    d.pop("ports", None)
    assert len(d) == 0, d


def test_yaml_matches_layers():
    """Test that the YAML LayerView matches defined layers."""
    LAYER_VIEWS = LayerViews(PATH.lyp_yaml)
    LAYERS_ACCORDING_TO_YAML = {
        name: (layer, datatype)
        for name, (layer, datatype) in denest_layerviews_to_layer_tuples(
            LAYER_VIEWS
        ).items()
    }
    layers = cast(Mapping[str, tuple[int, int]], LAYER)
    LAYERS_DEFINED = {
        name: (layer, datatype) for name, (layer, datatype) in layers.items()
    }
    assert LAYERS_ACCORDING_TO_YAML == LAYERS_DEFINED


standalone_sample_functions = qpdk.get_sample_functions()


@pytest.mark.parametrize(
    "sample",
    standalone_sample_functions.values(),
    ids=standalone_sample_functions,
)
def test_sample_generates(sample: ComponentFactory):
    """Test that standalone sample cells generate without errors."""
    result = gf.get_component(sample)
    assert result
    print(f"Successfully ran {sample!r}")


_skip_port_tests = {
    "gatemon_coupler",  # Island reference plane spans a dielectric gap; tested separately.
    "flipmon",
    "flipmon_with_bbox",
}
port_test_cell_names = [name for name in cell_names if name not in _skip_port_tests]


def _point_to_segment_distance(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    """Return the shortest distance from a point to a line segment."""
    x, y = point
    x1, y1 = start
    x2, y2 = end
    dx = x2 - x1
    dy = y2 - y1
    length_sq = dx * dx + dy * dy
    if length_sq == 0:
        return math.hypot(x - x1, y - y1)
    t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / length_sq))
    return math.hypot(x - (x1 + t * dx), y - (y1 + t * dy))


@pytest.mark.parametrize("component_name", port_test_cell_names)
def test_optical_port_positions(component_name: str) -> None:
    """Ensure that ports are positioned on their geometry edges.

    Raises:
        AssertionError: If port position or width does not match geometry.
    """
    component = cells[component_name]()
    tolerance = 0.001
    for port in component.ports:
        if port.port_type == "placement":
            continue
        if port.layer is None:
            raise AssertionError(f"Port {port.name} has no layer.")
        port_layer = tuple(port.layer)
        port_width = port.width
        port_position = port.center
        port_angle = port.orientation
        polygons = component.get_polygons(
            merge=True, by="tuple", layers=[port_layer]
        ).get(port_layer, [])
        edge_lengths = []
        for polygon in polygons:
            points = [(float(x), float(y)) for x, y in polygon]
            if len(points) > 1 and points[0] == points[-1]:
                points.pop()
            for index, start in enumerate(points):
                end = points[(index + 1) % len(points)]
                if _point_to_segment_distance(port_position, start, end) <= tolerance:
                    edge_lengths.append(
                        math.hypot(end[0] - start[0], end[1] - start[1])
                    )
        if not edge_lengths:
            raise AssertionError(
                f"No edge found for port {port.name} at position {port_position} with width {port_width} and angle {port_angle}."
            )
        if not any(
            np.isclose(length, port_width, atol=1e-3) for length in edge_lengths
        ):
            raise AssertionError(
                f"Port {port.name} has width {port_width}, but the edge length is {edge_lengths[0]}."
            )


MANHATTAN_ORIENTATIONS = (0.0, 90.0, 180.0, 270.0)

skip_test_manhattan_ports: set[str] = {
    # q-fold symmetric: pins point along the hyperbolic tiling's geodesics.
    "hyperbolic_vertex_coupler",
}
manhattan_test_cell_names = [
    name for name in cell_names if name not in skip_test_manhattan_ports
]


@pytest.mark.parametrize("component_name", manhattan_test_cell_names)
def test_port_orientations_manhattan(component_name: str) -> None:
    """Ensure that all ports have a manhattan orientation (0, 90, 180 or 270 deg)."""
    component = cells[component_name]()
    if gf.ComponentAllAngle is not gf.Component and isinstance(
        component, gf.ComponentAllAngle
    ):
        pytest.skip(f"{component_name} is an all-angle component")
    for port in component.ports:
        orientation = port.orientation % 360
        if not np.any(np.isclose(orientation, MANHATTAN_ORIENTATIONS, atol=1e-3)):
            raise AssertionError(
                f"Port {port.name} of {component_name} has non-manhattan "
                f"orientation {port.orientation} degrees."
            )


if __name__ == "__main__":
    component_type = "straight_open"
    c = cells[component_type]()
    n = c.get_netlist()
    n.pop("connections", None)
    print(n)
    c2 = gf.read.from_yaml(n)
    n2 = c2.get_netlist()
    n2.pop("connections", None)
    d = jsondiff.diff(_sorted_netlist(n), _sorted_netlist(n2))
    d.pop("ports", None)
    assert len(d) == 0, d
