"""Build the gatemon schematic through GF+ and compare its hybrid layers."""

import importlib.util
import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Protocol, cast

import gdsfactory as gf
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import GFP_REQUIRED_ENV, import_gfp_module
from gdsfactory.typings import LayerSpec
from models.gatemon_test_chip import _circuit

from qpdk import PDK
from qpdk.models.constants import c_0
from qpdk.samples._testchip_loader import _load_sample
from qpdk.tech import LAYER

SCHEMATIC = Path(__file__).resolve().parents[2] / "qpdk/samples/gatemon_test_chip.gsch"
LAYOUT = SCHEMATIC.with_name(f"{SCHEMATIC.stem}.pic.yml")
_WORK_LAYER = (0, 0)


class _LegacyLayoutCell(Protocol):
    """Cell in the gdsfactory 9 layout cache."""

    name: str

    def cell_index(self) -> int:
        """Return the cell's layout index."""


class _LegacyLayout(Protocol):
    """Layout cache API exposed by gdsfactory 9."""

    def each_cell(self) -> Iterable[_LegacyLayoutCell]:
        """Iterate over every cell in the layout cache."""

    def cell(self, key: int | str) -> _LegacyLayoutCell | None:
        """Return the cell at ``key``, by index or name."""

    def unique_cell_name(self, name: str) -> str:
        """Return a unique cell name derived from ``name``."""


class _LegacyKCLayout(Protocol):
    """gdsfactory 9 KCLayout attributes used to restore GFP cell names."""

    layout: _LegacyLayout


def _require_gfp_sdk(*, allow_module_level: bool = False) -> None:
    """Skip or fail when no GDSFactory+ SDK can install with gdsfactory 10."""
    if importlib.util.find_spec("gdsfactoryplus") is not None:
        return
    reason = (
        "GDSFactory+ has no release compatible with gdsfactory 10; "
        "install a compatible SDK build to run these integration tests"
    )
    if os.environ.get(GFP_REQUIRED_ENV) == "1":
        pytest.fail(reason)
    pytest.skip(reason, allow_module_level=allow_module_level)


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


_require_gfp_sdk(allow_module_level=True)
converter = import_gfp_module("gdsfactoryplus.nyancir_to_dschematic")
materializer = import_gfp_module("gdsfactoryplus.dschematic_to_gds")
sax_sim = import_gfp_module("gdsfactoryplus.sim.sax")
xs_default = import_gfp_module("gdsfactoryplus.xs_default")


@pytest.fixture(autouse=True)
def _restore_layout_cache() -> Iterator[None]:
    """GFP renames existing top cells during layout extraction on gdsfactory 9."""
    if not hasattr(gf.kcl, "each_cell_top_down"):
        yield
        return
    layout = cast(_LegacyKCLayout, gf.kcl).layout
    before = {cell.cell_index(): cell.name for cell in layout.each_cell()}
    yield
    for index, name in before.items():
        cell = layout.cell(index)
        if cell is None or cell.name == name:
            continue
        replacement = layout.cell(name)
        if replacement is not None:
            replacement.name = layout.unique_cell_name(f"{name}_gfp_test")
        cell.name = name


@pytest.mark.gfp
def test_gfp_default_cross_section_is_json_serializable() -> None:
    """The layer RPC must return a named cross-section instead of a callable."""
    value = xs_default.infer_default_cross_section(PDK, "qpdk.PDK")
    assert value == "coplanar_waveguide"
    assert json.loads(json.dumps({"inferred_default_cross_section": value})) == {
        "inferred_default_cross_section": "coplanar_waveguide"
    }


@pytest.mark.gfp
def test_gatemon_schematic_builds_with_fallback_geometry() -> None:
    """Routes build and both mirrored hybrid devices agree with the YAML layout."""
    PDK.activate()
    converted = converter.nyancir_to_dschematic(str(SCHEMATIC), "qpdk.PDK")
    cell, warnings = materializer.materialize_dschematic(
        converted.top,
        kcl=converted.kcl,
        schem_name="gatemon_schematic_parity",
        factories=converted.factories,
    )
    assert warnings == []
    assert {port.name for port in cell.ports} == {
        "o1",
        "o2",
        "o3",
        "o4",
        "gate_a",
        "gate_b",
    }
    fallback = _load_sample(LAYOUT, name="gatemon_test_chip")
    for port in fallback.ports:
        assert cell.ports[port.name].center == pytest.approx(port.center)
    for layer in (
        LAYER.M1_DRAW,
        LAYER.M1_ETCH,
        LAYER.CNT_CONTACT,
        LAYER.HBN,
        LAYER.CNT,
        LAYER.TOP_GATE,
        LAYER.JJ_PATCH,
    ):
        actual = _layer_region(cell, layer)
        expected = _layer_region(fallback, layer)
        assert not _region_is_empty(actual), layer
        assert _region_is_empty(_xor_region(actual, expected)), layer
    assert _region_is_empty(_layer_region(cell, LAYER.ERROR_PATH))


@pytest.mark.gfp
@pytest.mark.parametrize("source", ["mosaic", "layout"])
def test_gatemon_schematic_simulates_capacitive_readout(
    source: str, tmp_path: Path
) -> None:
    """Both editor simulation paths must include the island coupling branch."""
    if source == "mosaic":
        document = json.loads(SCHEMATIC.read_text())
        path = tmp_path / SCHEMATIC.name
        path.write_text(json.dumps(document))
        ids = {entry["model"] for entry in document.values() if "model" in entry}
        (tmp_path / "models.nyanlib").write_text(
            json.dumps({
                "models:" + name: {
                    "name": name.rsplit(".", 1)[-1],
                    "type": "ckt",
                    "tags": ["qpdk"],
                }
                for name in ids
            })
        )
        info = sax_sim.inspect_mosaic_sax_models(str(path), "qpdk.PDK", str(tmp_path))
        simulate = sax_sim.simulate_mosaic_sax
        kwargs = {"project_root": str(tmp_path)}
    else:
        path = SCHEMATIC
        info = sax_sim.inspect_layout_sax_models(str(path), "qpdk.PDK")
        simulate = sax_sim.simulate_layout_sax
        kwargs = {}
    assert info["missing_models"] == []
    assert {"gatemon", "gatemon_coupler"} <= set(info["required_models"])
    result = simulate(
        str(path),
        "qpdk.PDK",
        wl_min=299792458e6 / 5.09e9,
        wl_max=299792458e6 / 5.02e9,
        wl_num=101,
        sweep_axis="f",
        **kwargs,
    )
    circuit, _ = _circuit("schematic" if source == "mosaic" else "layout")
    frequencies = c_0 * 1e6 / jnp.asarray(result["wavelengths"])
    standalone = circuit(f=frequencies)
    assert set(result["sdict"]) == {f"{a},{b}" for a, b in standalone}
    for (a, b), expected in standalone.items():
        entry = result["sdict"][f"{a},{b}"]
        actual = jnp.asarray(entry["real"]) + 1j * jnp.asarray(entry["imag"])
        np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-8)
    for gate, rf in [("gate_a", "o1"), ("gate_b", "o3")]:
        entry = result["sdict"][f"{gate},{rf}"]
        values = jnp.asarray(entry["real"]) + 1j * jnp.asarray(entry["imag"])
        assert bool(jnp.all(jnp.isfinite(values)))
        assert float(jnp.max(jnp.abs(values))) > 1e-5
