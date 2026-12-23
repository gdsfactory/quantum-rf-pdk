"""Check that every sample schematic builds the layout its netlist declares.

Each checked-in ``.gsch``/``.pic.yml`` pair describes one chip through both
editors. The ``.pic.yml`` layout is canonical, so materializing the schematic
with the installed GDSFactory+ SDK must reproduce its external ports and its
geometry on every fabrication layer. Only non-fabrication layers may differ,
and then only by zero-area marker artifacts such as labels.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import gdsfactory as gf
import pytest
from conftest import GFP_REQUIRED_ENV, import_gfp_module
from gdsfactory.typings import LayerSpec

from qpdk import PDK
from qpdk.tech import LAYER, NON_METADATA_LAYERS

_SAMPLE_DIR = Path(__file__).parents[2] / "qpdk/samples"
_SAMPLE_STEMS = tuple(
    path.stem
    for path in sorted(_SAMPLE_DIR.glob("*.gsch"))
    if path.with_name(f"{path.stem}.pic.yml").is_file()
)
_POSITION_TOLERANCE_UM = 1e-6
_FABRICATION_LAYERS = {tuple(layer) for layer in NON_METADATA_LAYERS}
_WORK_LAYER = (0, 0)


def _require_gfp_sdk(*, allow_module_level: bool = False) -> None:
    """Skip or fail when no compatible GDSFactory+ SDK is available."""
    if importlib.util.find_spec("gdsfactoryplus") is not None:
        return
    reason = (
        "GDSFactory+ has no release compatible with the installed gdsfactory; "
        "install a compatible SDK build to run these integration tests"
    )
    if os.environ.get(GFP_REQUIRED_ENV) == "1":
        pytest.fail(reason)
    pytest.skip(reason, allow_module_level=allow_module_level)


_require_gfp_sdk(allow_module_level=True)
converter = import_gfp_module("gdsfactoryplus.nyancir_to_dschematic")
materializer = import_gfp_module("gdsfactoryplus.dschematic_to_gds")


def _layer_region(component: gf.Component, layer: LayerSpec) -> gf.Component:
    """Return flattened geometry on one layer as a work-layer component."""
    layer_tuple = gf.get_layer_tuple(layer)
    region = gf.Component()
    polygons = component.get_polygons(merge=True, by="tuple", layers=[layer_tuple]).get(
        layer_tuple, []
    )
    for polygon in polygons:
        region.add_polygon(polygon, layer=_WORK_LAYER)
    return region


def _region_is_empty(region: gf.Component) -> bool:
    """Return whether a work-layer region holds no geometry."""
    return not region.get_polygons(merge=True, layer=_WORK_LAYER)


def _xor_region(left: gf.Component, right: gf.Component) -> gf.Component:
    """Return the geometry where two work-layer regions differ."""
    return gf.boolean(
        left,
        right,
        operation="xor",
        layer=_WORK_LAYER,
        layer1=_WORK_LAYER,
        layer2=_WORK_LAYER,
    )


def _layer_tuples(cell: gf.Component) -> set[tuple[int, int]]:
    """Return the layer tuples that carry geometry on a component."""
    return {(int(layer[0]), int(layer[1])) for layer in cell.get_polygons(by="tuple")}


def _port_layer(port: gf.Port) -> tuple[int, int]:
    """Return a port's layer as a (layer, datatype) pair."""
    layer = port.layer
    if layer is None:
        raise AssertionError(f"Port {port.name} has no layer")
    return int(layer[0]), int(layer[1])


@pytest.mark.gfp
def test_sample_pairs_are_discovered() -> None:
    """The parity check must not pass vacuously on an empty sample directory."""
    assert _SAMPLE_STEMS


@pytest.mark.gfp
@pytest.mark.parametrize("stem", _SAMPLE_STEMS)
def test_sample_layout_matches_pic_yml(stem: str) -> None:
    """Materialize a schematic and require an exact match with its layout."""
    PDK.activate()
    schematic = _SAMPLE_DIR / f"{stem}.gsch"
    converted = converter.nyancir_to_dschematic(str(schematic), "qpdk.PDK")
    cell, warnings = materializer.materialize_dschematic(
        converted.top,
        kcl=converted.kcl,
        schem_name=f"{stem}_parity",
        factories=converted.factories,
    )
    assert warnings == [], stem

    fallback = gf.read.from_yaml(
        _SAMPLE_DIR / f"{stem}.pic.yml", name=f"{stem}_fallback_parity"
    )
    assert cell.dbbox() == fallback.dbbox(), stem
    assert {port.name for port in cell.ports} == {
        port.name for port in fallback.ports
    }, stem
    for port in fallback.ports:
        actual = cell.ports[port.name]
        assert actual.center == pytest.approx(
            port.center, abs=_POSITION_TOLERANCE_UM, rel=0
        )
        assert actual.width == port.width, (stem, port.name)
        assert actual.orientation == port.orientation, (stem, port.name)
        assert actual.port_type == port.port_type, (stem, port.name)
        assert _port_layer(actual) == _port_layer(port), (stem, port.name)

    for key, route in json.loads(schematic.read_text()).items():
        if route["type"] != "polyline":
            continue
        assert "vertices" in route, (
            f"{stem}: route {key} has no native vertices, and Livewire ignores "
            "the legacy waypoints format"
        )
        vertices = route["vertices"]
        assert len(vertices) >= 2, (
            f"{stem}: route {key} needs its two endpoint vertices, got {vertices}"
        )
        for side, index in (("start", 0), ("finish", -1)):
            terminal = route["terminals"][side]
            instance = fallback.insts[terminal["component_id"]]
            port = instance.ports[terminal["port_name"]]
            assert vertices[index] == pytest.approx(
                (port.x, -port.y), abs=fallback.kcl.dbu, rel=0
            ), (stem, key, side)

    for layer in sorted(_layer_tuples(cell) | _layer_tuples(fallback)):
        difference = _xor_region(
            _layer_region(cell, layer), _layer_region(fallback, layer)
        )
        # Label-only layers report non-empty polygons with zero area.
        if _region_is_empty(difference):
            continue
        area = difference.area(_WORK_LAYER)
        message = (
            f"{stem}: layer {layer} differs from {stem}.pic.yml (XOR area {area} um²)"
        )
        assert layer not in _FABRICATION_LAYERS, message
        assert area == 0, message

    error = _layer_region(cell, LAYER.ERROR_PATH)
    assert _region_is_empty(error), f"{stem}: GF+ left error markers behind"
