"""Description: Test netlists for all cells in the PDK."""

from __future__ import annotations

import copy
import importlib
import importlib.util
import inspect
import io
import json
import math
import pathlib
import pkgutil
import re
import sys
from collections.abc import Mapping
from functools import lru_cache, partial
from operator import itemgetter
from types import ModuleType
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
import yaml
from gdsfactory.difftest import difftest
from gdsfactory.technology import LayerViews
from gdsfactory.typings import ComponentFactory
from pytest_regressions.data_regression import DataRegressionFixture

import qpdk
import qpdk.samples
from qpdk import PDK
from qpdk.config import PATH
from qpdk.helper import denest_layerviews_to_layer_tuples
from qpdk.tech import LAYER

_GF_MAJOR = int(gf.__version__.split(".", 1)[0])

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
    "transform_component",
    # Registered for schematic-editor lookup; sample behavior is tested separately.
    "flipmon_test_chip",
    "gatemon_test_chip",
    "tsv_flip_chip_test_chip",
    "vortex_neck_test_chip",
    "qubit_test_chip",
    "resonator_test_chip_python",
    "resonator_test_chip_yaml",
    "qpdk.samples.resonator_test_chip.resonator_test_chip_python",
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


_CROSS_SECTION_ALIASES = {
    "cpw": "coplanar_waveguide",
    "cpw_backside": "coplanar_waveguide_backside",
    "cpw_top": "coplanar_waveguide_top",
    "cpw_top_backside": "coplanar_waveguide_top_backside",
}

_ANONYMOUS_CROSS_SECTION = "anonymous_cross_section"

# Circular bends have a reflection symmetry swapping their two ports; the
# router can place the same arc with either port at the instance origin.
_CANONICAL_PORT_COMPONENTS = {"bend_circular"}
# Legacy optical rectangles used o1/o2 names where native electrical ones use e1/e2.
_LEGACY_RECTANGLE_COMPONENT = "rectangle"
_PORT_GEOMETRY_COMPONENTS = _CANONICAL_PORT_COMPONENTS | {_LEGACY_RECTANGLE_COMPONENT}


@lru_cache(maxsize=1)
def _layer_names_by_tuple() -> dict[tuple[int, int], str]:
    """Return a mapping from QPDK layer tuples to layer names."""
    pairs = cast(Mapping[str, tuple[int, int]], LAYER).items()
    return {(layer, datatype): name for name, (layer, datatype) in pairs}


def _is_anonymous_cross_section_name(name: str) -> bool:
    """Return whether a cross-section name stands for an unnamed profile."""
    leaf = name.rsplit(".", 1)[-1]
    return leaf in {"cross_section", _ANONYMOUS_CROSS_SECTION} or bool(
        re.fullmatch(r"xs_[0-9a-fA-F]{8}", leaf)
    )


def _canonical_cross_section_name(name: str) -> str:
    """Return the canonical factory name for a cross-section alias."""
    leaf = name.rsplit(".", 1)[-1]
    if leaf in _CROSS_SECTION_ALIASES:
        return _CROSS_SECTION_ALIASES[leaf]
    if _is_anonymous_cross_section_name(leaf):
        return _ANONYMOUS_CROSS_SECTION
    return leaf


def _canonical_reference_string(value: str) -> str:
    """Reduce a legacy serialized reference string to a factory leaf name."""
    if len(value) > 2 and value[0] in "FQ" and value[1].islower():
        candidate = value[1:]
        for leaf in sorted(cells, key=len, reverse=True):
            if candidate.startswith(leaf) and (
                len(candidate) == len(leaf) or candidate[len(leaf)] == "_"
            ):
                return _canonical_cross_section_name(leaf)
        if "_M" in candidate:
            return _canonical_cross_section_name(candidate.split("_M", 1)[0])
    return _canonical_cross_section_name(value)


def _is_layer_key(key: str | None) -> bool:
    """Return whether a mapping key names a layer or a collection of layers."""
    return bool(key) and ("layer" in key)


def _normalize_v10_value(value: Any, key: str | None = None) -> Any:
    """Normalize v10 values, references, layers, and numbers to the v9 schema."""
    if isinstance(value, Mapping):
        if "definition" in value and "kind" in value:
            definition = str(value["definition"])
            leaf = definition.rsplit(".", 1)[-1]
            if value.get("kind") == "cross_section":
                return _canonical_cross_section_name(leaf)
            return leaf
        normalized_mapping = {}
        for inner_key, item in value.items():
            normalized_key = str(inner_key)
            normalized_item = _normalize_v10_value(item, normalized_key)
            if normalized_key == "port_type" and normalized_item == "signal":
                continue
            normalized_mapping[normalized_key] = normalized_item
        settings = normalized_mapping.get("settings")
        if isinstance(settings, dict) and isinstance(
            normalized_mapping.get("cross_section"), str
        ):
            settings.setdefault("radius", None)
        return normalized_mapping
    if isinstance(value, (list, tuple, np.ndarray)):
        items = value.tolist() if isinstance(value, np.ndarray) else value
        if (
            _is_layer_key(key)
            and len(items) == 2
            and all(isinstance(item, (int, np.integer)) for item in items)
        ):
            name = _layer_names_by_tuple().get((int(items[0]), int(items[1])))
            if name is not None:
                return name
        return [
            _normalize_v10_value(item, key if _is_layer_key(key) else None)
            for item in items
        ]
    if isinstance(value, str):
        if key == "cross_section_name" and (
            not value or _is_anonymous_cross_section_name(value)
        ):
            return _ANONYMOUS_CROSS_SECTION
        normalized = _canonical_reference_string(value)
        if key == "port_type" and normalized in {
            "optical",
            "electrical",
            "unspecified",
        }:
            return "signal"
        return normalized
    if key == "port_type" and (
        value is None or value in {"optical", "electrical", "unspecified", "signal"}
    ):
        return "signal"
    if isinstance(value, bool):
        return value
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if key in {"start_angle", "end_angle"}:
            nearest = round(number / 90.0) * 90.0
            if abs(number - nearest) <= 0.5:
                number = nearest
        if key == "orientation":
            number %= 360.0
        return normalize_numeric_types(round(number, 3))
    if isinstance(value, (int, np.integer)):
        number = int(value)
        if key == "orientation":
            return number % 360
        return number
    return value


def _normalize_v10_settings_data(data: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize component or reference settings to the v9 regression schema."""
    normalized = _normalize_v10_value(data)
    normalized.pop("name", None)
    info = normalized.get("info")
    if isinstance(info, dict):
        for key in list(info):
            if str(key).startswith("route_info"):
                info.pop(key)
    return normalized


def _v10_settings_for_regression(component: gf.Component) -> dict[str, Any]:
    """Return v10 component settings in the v9 regression schema."""
    data = copy.deepcopy(component.to_dict(with_ports=True))
    ports = data.get("ports") or {}
    component_ports = {port.name: port for port in component.ports}
    for port_name, port_entry in ports.items():
        if isinstance(port_entry, dict) and "port_type" not in port_entry:
            port = component_ports.get(port_name)
            if port is not None:
                port_entry["port_type"] = port.port_type
    return _normalize_v10_settings_data(data)


def _regression_reference_path(data_regression: DataRegressionFixture) -> pathlib.Path:
    """Return the committed regression YAML path for the current test."""
    basename = re.sub(r"[\W]", "_", data_regression.request.node.name)
    return data_regression.original_datadir / f"{basename}.yml"


def _load_regression_reference(
    data_regression: DataRegressionFixture,
) -> dict[str, Any]:
    """Load the committed YAML regression reference for the current test."""
    reference_path = _regression_reference_path(data_regression)
    return yaml.safe_load(reference_path.read_text(encoding="utf-8"))


def _assert_expected_contained(actual: Any, expected: Any, path: str = "root") -> None:
    """Assert expected values are contained in actual with equal leaves."""
    if isinstance(expected, Mapping):
        assert isinstance(actual, Mapping), (
            f"{path}: expected mapping, got {type(actual).__name__}"
        )
        for key, value in expected.items():
            assert key in actual, f"{path}: missing key {key!r}"
            _assert_expected_contained(actual[key], value, f"{path}.{key}")
        return
    if isinstance(expected, list):
        assert isinstance(actual, list), (
            f"{path}: expected list, got {type(actual).__name__}"
        )
        assert len(actual) == len(expected), (
            f"{path}: length {len(actual)} != {len(expected)}"
            f"\nactual={actual!r}\nexpected={expected!r}"
        )
        for index, (actual_item, expected_item) in enumerate(
            zip(actual, expected, strict=True)
        ):
            _assert_expected_contained(actual_item, expected_item, f"{path}[{index}]")
        return
    assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def _common_mapping(expected: Any, actual: Any) -> Any:
    """Keep expected mapping keys that the actual mapping also provides."""
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        return {key: value for key, value in expected.items() if key in actual}
    return expected


def _assert_settings_regression(
    data_regression: DataRegressionFixture, settings: dict[str, Any]
) -> None:
    """Compare normalized v10 settings with the v9 settings reference."""
    reference = _load_regression_reference(data_regression)
    expected = _normalize_v10_settings_data(reference)
    actual = _normalize_v10_settings_data(settings)
    expected["info"] = _common_mapping(expected.get("info"), actual.get("info"))
    _assert_expected_contained(actual, expected)


def _sorted_net_pairs(nets: Any) -> list[dict[str, str]]:
    """Return net pairs sorted and canonicalized as unordered connections."""
    pairs = []
    for net in nets or []:
        p1 = str(net.get("p1", ""))
        p2 = str(net.get("p2", ""))
        pairs.append({"p1": min(p1, p2), "p2": max(p1, p2)})
    return sorted(pairs, key=itemgetter("p1", "p2"))


def _normalize_v10_netlist_data(data: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a v9 or v10 netlist to the common comparison schema."""
    instances = {}
    for name, entry in (data.get("instances") or {}).items():
        info = _normalize_v10_value(dict(entry.get("info") or {}))
        info = {
            str(key): value
            for key, value in info.items()
            if not str(key).startswith("route_info")
        }
        normalized_entry = {
            "component": str(entry.get("component", "")).rsplit(".", 1)[-1],
            "info": info,
            "settings": _normalize_v10_value(entry.get("settings") or {}),
        }
        if "array" in entry:
            normalized_entry["array"] = _normalize_v10_value(entry["array"])
        instances[name] = normalized_entry
    placements = {
        str(name): _normalize_v10_value(placement)
        for name, placement in (data.get("placements") or {}).items()
    }
    ports = {
        str(port_name): str(value)
        for port_name, value in (data.get("ports") or {}).items()
    }
    return {
        "instances": instances,
        "nets": _sorted_net_pairs(data.get("nets")),
        "placements": placements,
        "ports": ports,
    }


def _lookup_local_ports(
    local_ports: Mapping[str, list[tuple[dict[str, Any], dict[str, tuple[Any, ...]]]]]
    | None,
    component: str,
    settings: Mapping[str, Any],
) -> dict[str, tuple[Any, ...]] | None:
    """Return local port geometry for an instance when it matches a known cell."""
    if not local_ports:
        return None
    for candidate_settings, ports in local_ports.get(component) or []:
        if all(
            key in candidate_settings and candidate_settings[key] == value
            for key, value in settings.items()
        ):
            return ports
    return None


def _transform_local_ports(
    local_ports: Mapping[str, tuple[Any, ...]],
    placement: Mapping[str, Any],
) -> dict[str, tuple[Any, ...]]:
    """Return global port descriptors for local ports under one placement."""
    x = float(placement.get("x", 0.0) or 0.0)
    y = float(placement.get("y", 0.0) or 0.0)
    rotation = float(placement.get("rotation", 0.0) or 0.0)
    mirror = bool(placement.get("mirror", False))
    radians = math.radians(rotation)
    cos_angle = math.cos(radians)
    sin_angle = math.sin(radians)
    result = {}
    for port_name, (local_x, local_y, orientation, width, layer) in local_ports.items():
        px, py = float(local_x), float(local_y)
        angle = float(orientation)
        if mirror:
            py = -py
            angle = -angle
        global_x = x + px * cos_angle - py * sin_angle
        global_y = y + px * sin_angle + py * cos_angle
        result[port_name] = (
            normalize_numeric_types(round(global_x, 3)),
            normalize_numeric_types(round(global_y, 3)),
            normalize_numeric_types(round((angle + rotation) % 360.0, 3)),
            normalize_numeric_types(round(float(width), 3)),
            layer,
        )
    return result


def _clockwise_port_sort_key(descriptor: tuple[Any, ...]) -> tuple[int, float, float]:
    """Return the legacy clockwise rename order key for a local port descriptor."""
    x = float(descriptor[0])
    y = float(descriptor[1])
    angle = float(descriptor[2]) % 360.0
    if angle <= 45.0 or angle >= 315.0:
        return (2, -y, x)
    if angle <= 135.0:
        return (1, x, y)
    if angle <= 225.0:
        return (0, y, x)
    return (3, -x, y)


def _legacy_rectangle_port_map(
    settings: Mapping[str, Any],
    local_geometry: Mapping[str, tuple[Any, ...]] | None,
) -> dict[str, str]:
    """Map legacy optical rectangle port names to native electrical names."""
    if not local_geometry:
        return {}
    orientations = settings.get("port_orientations")
    if not isinstance(orientations, (list, tuple)) or not orientations:
        return {}
    expected_orientations = {round(float(angle)) % 360 for angle in orientations}
    geometry_orientations = {
        round(float(descriptor[2])) % 360 for descriptor in local_geometry.values()
    }
    if geometry_orientations != expected_orientations:
        return {}
    ordered = sorted(
        local_geometry.items(),
        key=lambda item: _clockwise_port_sort_key(item[1]),
    )
    port_map: dict[str, str] = {}
    for index, (native_name, _descriptor) in enumerate(ordered, start=1):
        if native_name != f"e{index}":
            return {}
        port_map[f"o{index}"] = native_name
    return port_map


def _next_canonical_instance_name(component: str, used_names: set[str]) -> str:
    """Return an unused canonical instance name for a component leaf."""
    if component not in used_names:
        return component
    basename = re.sub(r"[0-9]*$", "", component)
    if basename != component:
        basename = f"{component}_"
    index = 2
    while f"{basename}{index}" in used_names:
        index += 1
    return f"{basename}{index}"


def _remap_netlist_endpoint(
    value: Any,
    rename: Mapping[str, str],
    port_maps: Mapping[str, Mapping[str, str]],
) -> str:
    """Remap one netlist endpoint to canonical instance and port names."""
    text = str(value)
    instance_name, separator, port_name = text.rpartition(",")
    if not separator:
        return text
    renamed = rename.get(instance_name, instance_name)
    mapped_port = port_maps.get(instance_name, {}).get(port_name, port_name)
    return f"{renamed},{mapped_port}"


def _canonicalize_netlist_geometry(
    netlist: Mapping[str, Any],
    local_ports: Mapping[str, list[tuple[dict[str, Any], dict[str, tuple[Any, ...]]]]]
    | None,
) -> tuple[dict[str, Any], dict[str, tuple[Any, ...]]]:
    """Canonicalize instance names, symmetric bend ports, and placement keys."""
    instances = netlist.get("instances") or {}
    placements = netlist.get("placements") or {}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for old_name, entry in instances.items():
        component = str(entry.get("component", "")).rsplit(".", 1)[-1]
        settings = entry.get("settings") or {}
        placement = placements.get(old_name) or {}
        port_map: dict[str, str] = {}
        port_descriptors: tuple[Any, ...] | None = None
        if component in _CANONICAL_PORT_COMPONENTS:
            local = _lookup_local_ports(local_ports, component, settings)
            if local:
                global_ports = _transform_local_ports(local, placement)
                ordered_ports = sorted(
                    global_ports.items(),
                    key=itemgetter(1, 0),
                )
                port_map = {
                    port_name: f"p{index}"
                    for index, (port_name, _descriptor) in enumerate(ordered_ports)
                }
                port_descriptors = tuple(
                    descriptor for _port_name, descriptor in ordered_ports
                )
        elif component == _LEGACY_RECTANGLE_COMPONENT:
            local = _lookup_local_ports(local_ports, component, settings)
            port_map.update(_legacy_rectangle_port_map(settings, local))
        if port_descriptors is not None:
            placement_signature: tuple[Any, ...] = ("ports", port_descriptors)
        else:
            x_value = normalize_numeric_types(
                round(float(placement.get("x", 0.0) or 0.0), 3)
            )
            y_value = normalize_numeric_types(
                round(float(placement.get("y", 0.0) or 0.0), 3)
            )
            placement_signature = ("origin", x_value, y_value)
        grouped.setdefault(component, []).append({
            "old_name": str(old_name),
            "entry": entry,
            "placement": placement,
            "settings_key": json.dumps(settings, sort_keys=True, default=str),
            "placement_signature": placement_signature,
            "port_map": port_map,
        })

    rename: dict[str, str] = {}
    port_maps: dict[str, dict[str, str]] = {}
    canonical_instances: dict[str, Any] = {}
    canonical_placements: dict[str, Any] = {}
    placement_signatures: dict[str, tuple[Any, ...]] = {}
    used_names: set[str] = set()
    for component in sorted(grouped):
        records = sorted(
            grouped[component],
            key=itemgetter("placement_signature", "settings_key", "old_name"),
        )
        for record in records:
            new_name = _next_canonical_instance_name(component, used_names)
            used_names.add(new_name)
            old_name = record["old_name"]
            rename[old_name] = new_name
            port_maps[old_name] = record["port_map"]
            canonical_instances[new_name] = record["entry"]
            canonical_placements[new_name] = record["placement"]
            placement_signatures[new_name] = record["placement_signature"]

    canonical_nets = [
        {
            "p1": _remap_netlist_endpoint(net.get("p1", ""), rename, port_maps),
            "p2": _remap_netlist_endpoint(net.get("p2", ""), rename, port_maps),
        }
        for net in netlist.get("nets") or []
    ]
    canonical_ports = {
        name: _remap_netlist_endpoint(value, rename, port_maps)
        for name, value in (netlist.get("ports") or {}).items()
    }
    return {
        "instances": canonical_instances,
        "nets": canonical_nets,
        "placements": canonical_placements,
        "ports": canonical_ports,
    }, placement_signatures


def _v10_local_port_geometry(placed: Any) -> dict[str, tuple[Any, ...]]:
    """Return local port geometry for a placed v10 instance."""
    ports_geometry: dict[str, tuple[Any, ...]] = {}
    for port in placed.cell.ports:
        center = port.center
        layer = getattr(port, "layer", None)
        if layer is None:
            layer_key = ""
        else:
            try:
                layer_key = f"{int(layer[0])},{int(layer[1])}"
            except (TypeError, IndexError):
                layer_key = str(layer)
        ports_geometry[str(port.name)] = (
            round(float(center[0]), 3),
            round(float(center[1]), 3),
            round(float(port.orientation) % 360.0, 3),
            round(float(port.width), 3),
            layer_key,
        )
    return ports_geometry


def _v10_netlist_normalized(
    component: gf.Component,
    *,
    layout_placements: bool,
    local_ports: dict[str, list[tuple[dict[str, Any], dict[str, tuple[Any, ...]]]]]
    | None = None,
) -> dict[str, Any]:
    """Return a v10 netlist with v9-compatible names and schema."""
    from gdsfactory.get_netlist import SmartNamer, function_namer  # ruff: ignore[import-outside-top-level]

    namer = SmartNamer(function_namer)
    placed_instances: dict[str, Any] = {}

    def instance_namer(inst: Any) -> str:
        """Name an instance with the v9 smart namer and record it."""
        name = namer(inst)
        if hasattr(inst, "cell"):
            placed_instances[name] = inst
        return name

    raw = component.get_netlist(
        instance_namer=instance_namer,
        component_namer=function_namer,
        serialization_max_digits=3,
    )
    instances = {}
    for name, entry in (raw.get("instances") or {}).items():
        placed = placed_instances.get(name)
        component_leaf = str(entry.get("component", "")).rsplit(".", 1)[-1]
        normalized_settings = _normalize_v10_value(entry.get("settings") or {})
        info = {}
        if placed is not None:
            info = _normalize_v10_value(dict(getattr(placed.cell, "info", {}) or {}))
            info = {
                str(key): value
                for key, value in info.items()
                if not str(key).startswith("route_info")
            }
            if (
                local_ports is not None
                and component_leaf in _PORT_GEOMETRY_COMPONENTS
                and hasattr(placed, "cell")
            ):
                local_ports.setdefault(component_leaf, []).append((
                    normalized_settings,
                    _v10_local_port_geometry(placed),
                ))
        normalized_entry = {
            "component": component_leaf,
            "info": info,
            "settings": normalized_settings,
        }
        if "array" in entry:
            normalized_entry["array"] = _normalize_v10_value(entry["array"])
        instances[name] = normalized_entry
    if layout_placements:
        placements = {}
        for name, placed in placed_instances.items():
            rotation = round(float(placed.angle) % 360, 3)
            placements[name] = {
                "mirror": bool(placed.mirrored),
                "rotation": normalize_numeric_types(rotation),
                "x": normalize_numeric_types(round(float(placed.origin[0]), 3)),
                "y": normalize_numeric_types(round(float(placed.origin[1]), 3)),
            }
    else:
        placements = _normalize_v10_value(dict(raw.get("placements") or {}))
    return {
        "instances": instances,
        "nets": _sorted_net_pairs(raw.get("nets")),
        "placements": placements,
        "ports": {
            str(port_name): str(value)
            for port_name, value in (raw.get("ports") or {}).items()
        },
    }


def _assert_netlist_regression(
    data_regression: DataRegressionFixture,
    netlist: dict[str, Any],
    local_ports: Mapping[str, list[tuple[dict[str, Any], dict[str, tuple[Any, ...]]]]]
    | None = None,
) -> None:
    """Compare a normalized v10 netlist with the v9 netlist reference."""
    reference = _normalize_v10_netlist_data(_load_regression_reference(data_regression))
    actual = _normalize_v10_netlist_data(netlist)
    reference, reference_placements = _canonicalize_netlist_geometry(
        reference, local_ports
    )
    actual, actual_placements = _canonicalize_netlist_geometry(actual, local_ports)
    for name, expected_instance in reference["instances"].items():
        assert name in actual["instances"], f"Netlist missing instance {name!r}"
        expected_entry = dict(expected_instance)
        expected_entry["info"] = _common_mapping(
            expected_entry.get("info"),
            actual["instances"][name].get("info"),
        )
        _assert_expected_contained(
            actual["instances"][name], expected_entry, f"instances.{name}"
        )
    expected_nets = {frozenset(net.values()) for net in reference["nets"]}
    actual_nets = {frozenset(net.values()) for net in actual["nets"]}
    missing_nets = expected_nets - actual_nets
    assert not missing_nets, f"Netlist missing nets: {missing_nets!r}"
    for name, expected_placement in reference_placements.items():
        assert name in actual_placements, f"Netlist missing placement {name!r}"
        actual_placement = actual_placements[name]
        assert actual_placement == expected_placement, (
            f"Placement {name!r}: {actual_placement!r} != {expected_placement!r}"
        )
    for name, expected_port in reference["ports"].items():
        assert actual["ports"].get(name) == expected_port, (
            f"Port {name!r}: {actual['ports'].get(name)!r} != {expected_port!r}"
        )


@lru_cache(maxsize=1)
def _load_gds_parity_module() -> ModuleType:
    """Load the migration GDS parity helpers from their test module."""
    path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "migration"
        / "gf10"
        / "test_gds_parity.py"
    )
    spec = importlib.util.spec_from_file_location("_qpdk_gds_parity", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load GDS parity module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assert_component_matches_reference(
    component: gf.Component,
    name: str,
    reference: pathlib.Path,
    tmp_path: pathlib.Path,
    parity: ModuleType,
) -> None:
    """Export a v10 component and compare its geometry with a v9 reference."""
    exported = component.write_gds(tmp_path / f"{name}.gds", with_metadata=False)
    new_dbu, new_layers = parity._layer_regions(exported)
    assert reference.is_file(), f"missing v9 reference {reference}"
    ref_dbu, ref_layers = parity._layer_regions(reference)
    assert new_dbu == ref_dbu, f"{name}: dbu {new_dbu} != {ref_dbu}"
    for layer in sorted(ref_layers.keys() | new_layers.keys()):
        ref_region = ref_layers.get(layer, parity.kdb.Region())
        new_region = new_layers.get(layer, parity.kdb.Region())
        diff = ref_region ^ new_region
        assert diff.is_empty(), f"{name} layer {layer}: diff area {diff.area()} dbu^2"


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

    c2 = gf.read.from_yaml(net1)
    net2 = get_minimal_netlist(c2)

    instances1 = instances_without_info(net1)
    instances2 = instances_without_info(net2)
    assert instances1 == instances2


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


@pytest.mark.parametrize("component_name", cell_names)
def test_gds(component_name: str, temporary_store: pathlib.Path) -> None:
    """Avoid regressions in GDS geometry shapes and layers."""
    if _GF_MAJOR >= 10:
        parity = _load_gds_parity_module()
        parity.test_gds_parity(cell_fqns[component_name], temporary_store)
        return
    component = cells[component_name]()
    difftest(component, test_name=component_name, dirpath=dirpath)


@pytest.mark.parametrize("corner_style", ["sharp", "chamfer", "round", "optimal"])
def test_gds_meander_corner_styles(
    corner_style: str, temporary_store: pathlib.Path
) -> None:
    """Avoid regressions in the meander_inductor geometry of each corner style."""
    test_name = f"meander_inductor_corner_{corner_style}"
    if _GF_MAJOR >= 10:
        parity = _load_gds_parity_module()
        component = gf.get_cell(cell_fqns["meander_inductor"])(
            corner_style=corner_style
        )
        _assert_component_matches_reference(
            component,
            test_name,
            dirpath / f"{test_name}.gds",
            temporary_store,
            parity,
        )
        return
    component = cells["meander_inductor"](corner_style=corner_style)
    difftest(component, test_name=test_name, dirpath=dirpath)


@pytest.mark.parametrize("component_name", cell_names)
def test_settings(component_name: str, data_regression: DataRegressionFixture) -> None:
    """Avoid regressions when exporting settings."""
    component = cells[component_name]()
    if _GF_MAJOR >= 10:
        settings = _v10_settings_for_regression(component)
        _assert_settings_regression(data_regression, settings)
        return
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
    if _GF_MAJOR >= 10:
        local_ports: dict[
            str, list[tuple[dict[str, Any], dict[str, tuple[Any, ...]]]]
        ] = {}
        netlist = _v10_netlist_normalized(
            c, layout_placements=True, local_ports=local_ports
        )
        _assert_netlist_regression(data_regression, netlist, local_ports)
        buffer = io.StringIO()
        c.write_netlist(buffer)
        yaml_str = buffer.getvalue()
        c2 = gf.read.from_yaml(yaml_str)
        n = _v10_netlist_normalized(c, layout_placements=False)
        n2 = _v10_netlist_normalized(c2, layout_placements=False)
        d = jsondiff.diff(_sorted_netlist(n), _sorted_netlist(n2))
        d.pop("warnings", None)
        d.pop("ports", None)
        assert len(d) == 0, d
        return
    netlist = c.get_netlist()
    n: dict[str, Any] = normalize_numeric_types(netlist)
    data_regression.check(n)

    n.pop("connections", None)
    n.pop("warnings", None)
    yaml_str = c.write_netlist(n)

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


def _sample_functions() -> dict[str, Any]:
    """Return public sample component factories discovered under qpdk.samples."""
    getter = getattr(qpdk, "get_sample_functions", None)
    if callable(getter):
        return getter()
    functions: dict[str, Any] = {}
    for _importer, modname, _ispkg in pkgutil.walk_packages(
        qpdk.samples.__path__, qpdk.samples.__name__ + "."
    ):
        try:
            module = importlib.import_module(modname)
        except ImportError:
            continue
        for name, obj in inspect.getmembers(module):
            if name.startswith("_"):
                continue
            func = obj.func if isinstance(obj, partial) else obj
            if (inspect.isfunction(obj) or isinstance(obj, partial)) and getattr(
                func, "__module__", None
            ) == modname:
                functions[f"{modname}.{name}"] = obj
    return functions


standalone_sample_functions = _sample_functions()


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
