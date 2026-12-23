"""gdsfactoryplus v2 SAX integration tests for the real test-chip schematic.

Both simulation paths must compose the chip from component models. The chip
itself intentionally has no SAX model: unmodeled assemblies expand until a
modeled component boundary, such as ``quarter_wave_resonator_coupled``.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np
import pytest
import sax
import yaml
from conftest import GFP_REQUIRED_ENV, import_gfp_module
from hypothesis import given, settings, strategies as st

from qpdk import PDK
from qpdk.models import models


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
sax_sim = import_gfp_module("gdsfactoryplus.sim.sax")
factory_metadata = import_gfp_module("gdsfactoryplus.factory_metadata")

if TYPE_CHECKING:
    from collections.abc import Callable

_SAMPLE_DIR = Path(__file__).parents[2] / "qpdk/samples"
_GSCH_PATH = _SAMPLE_DIR / "resonator_test_chip_yaml.gsch"
_PIC_YAML_PATH = _SAMPLE_DIR / "resonator_test_chip_yaml.pic.yml"
_SPEED_OF_LIGHT_UM_PER_S = 299_792_458_000_000.0
_F_MIN_HZ = 4e9
_F_MAX_HZ = 10e9

_COUPLING_MODEL_BOUNDARIES = {
    "quarter_wave_resonator_coupled",
}


def _registered_cell_model_names() -> list[str]:
    """Return leaf names shared by the PDK cells and the SAX model catalog."""
    cell_names = {name.rsplit(".", 1)[-1] for name in PDK.cells}
    return sorted(cell_names & models.keys())


# Known one-port cells that cannot run a sweep on older GDSFactory+ SDKs.
_ONE_PORT_CELLS = frozenset({
    "flipmon",
    "flipmon_with_bbox",
    "neck_termination",
    "open",
    "resonator_quarter_wave_neck",
    "short",
    "squid_termination",
    "straight_open",
    "straight_shorted",
    "unimon_coupled",
})


@pytest.mark.gfp
@pytest.mark.parametrize(
    "component",
    ["open", "short", "straight_open", "straight_shorted"],
)
def test_one_port_termination_models_resolve(component: str) -> None:
    """Resolve each termination as a one-port model through GFP metadata."""
    model = factory_metadata.resolve_factory_model(component, "sax")

    assert model is not None
    assert set(model(f=jnp.asarray([5e9]))) == {("o1", "o1")}


@cache
def _reference_chip_circuit() -> Callable[..., sax.SDict]:
    """Build the flat declarative chip circuit from registered leaf models."""
    document = yaml.safe_load(_PIC_YAML_PATH.read_text())
    netlist = {key: document[key] for key in ("instances", "connections", "ports")}
    circuit, _ = sax.circuit(
        netlist,
        models=models,
        ignore_impossible_connections=False,
    )
    return circuit


def _assert_model_boundaries(info: dict[str, Any]) -> None:
    """Require coupled resonators to remain leaves during chip expansion."""
    required = set(info["required_models"])

    assert info["missing_models"] == []
    assert required >= _COUPLING_MODEL_BOUNDARIES


def _assert_sweep_matches_reference(result: dict[str, Any]) -> None:
    """Compare a gdsfactoryplus sweep with the flat leaf-model circuit."""
    wavelengths = jnp.asarray(result["wavelengths"], dtype=float)
    assert len(wavelengths) == 3
    assert wavelengths[0] == pytest.approx(299_792.458 / 4)
    assert wavelengths[-1] == pytest.approx(299_792.458 / 10)

    sdict = result["sdict"]
    ports = {name for key in sdict for name in key.split(",")}
    assert ports == {"o1", "o2", "o3", "o4"}

    frequencies = _SPEED_OF_LIGHT_UM_PER_S / wavelengths
    expected = _reference_chip_circuit()(f=frequencies)
    zero = jnp.zeros(len(wavelengths), dtype=complex)
    simulated_keys = {tuple(key.split(",")) for key in sdict}

    for key in set(expected) | simulated_keys:
        entry = sdict.get(f"{key[0]},{key[1]}")
        expected_value = expected.get(key, zero)
        if entry is None:
            assert jnp.abs(jnp.asarray(expected_value)).max() < 1e-5, (
                f"S[{key}] is missing but is not negligible in the reference"
            )
            continue

        actual = jnp.asarray(entry["real"]) + 1j * jnp.asarray(entry["imag"])
        np.testing.assert_allclose(
            actual,
            expected_value,
            rtol=1e-6,
            atol=1e-6,
            err_msg=f"S-parameters disagree for {key}",
        )


def _write_sample_mosaic_project(root: Path) -> Path:
    """Copy the sample with the minimal model library its topology needs."""
    document = json.loads(_GSCH_PATH.read_text())
    schematic_path = root / _GSCH_PATH.name
    schematic_path.write_text(json.dumps(document, indent=2))
    model_ids = sorted({
        device["model"]
        for device in document.values()
        if isinstance(device, dict) and device.get("model")
    })
    (root / "models.nyanlib").write_text(
        json.dumps(
            {
                f"models:{model_id}": {
                    "name": model_id.rsplit(".", maxsplit=1)[-1],
                    "type": "ckt",
                    "tags": ["qpdk"],
                }
                for model_id in model_ids
            },
            indent=2,
        )
    )
    return schematic_path


@pytest.mark.gfp
@settings(max_examples=10, deadline=None)
@given(
    frequency=st.floats(min_value=1e9, max_value=12e9),
    length=st.floats(min_value=1.0, max_value=50_000.0),
)
def test_straight_descriptor_preserves_nondefault_settings(
    frequency: float,
    length: float,
) -> None:
    """Resolve the primitive model through v2 metadata without losing settings."""
    model = factory_metadata.resolve_factory_model("straight", "sax")

    assert model is not None
    settings = {
        "f": jnp.array([frequency]),
        "length": length,
        "cross_section": "coplanar_waveguide",
    }
    actual = model(**settings)
    expected = models["straight"](**settings)

    assert actual.keys() == expected.keys()
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key])


@pytest.mark.gfp
@pytest.mark.parametrize("source", ["mosaic", "layout"])
def test_resonator_test_chip_sax_simulation(source: str, tmp_path: Path) -> None:
    """Match both simulation sources to the same component-level circuit."""
    if source == "mosaic":
        schematic_path = _write_sample_mosaic_project(tmp_path)
        info = sax_sim.inspect_mosaic_sax_models(
            str(schematic_path),
            "qpdk.PDK",
            str(tmp_path),
        )
        result = sax_sim.simulate_mosaic_sax(
            str(schematic_path),
            "qpdk.PDK",
            wl_min=_SPEED_OF_LIGHT_UM_PER_S / _F_MAX_HZ,
            wl_max=_SPEED_OF_LIGHT_UM_PER_S / _F_MIN_HZ,
            wl_num=3,
            project_root=str(tmp_path),
            sweep_axis="f",
        )
    else:
        info = sax_sim.inspect_layout_sax_models(str(_GSCH_PATH), "qpdk.PDK")
        result = sax_sim.simulate_layout_sax(
            str(_GSCH_PATH),
            "qpdk.PDK",
            wl_min=_SPEED_OF_LIGHT_UM_PER_S / _F_MAX_HZ,
            wl_max=_SPEED_OF_LIGHT_UM_PER_S / _F_MIN_HZ,
            wl_num=3,
            sweep_axis="f",
        )

    _assert_model_boundaries(info)
    _assert_sweep_matches_reference(result)


@pytest.mark.gfp
def test_metadata_resolved_models_model_their_layout_ports() -> None:
    """Models resolved through v2 metadata must match their layout cell ports.

    ``resolve_factory_model`` returns ``None`` for cells gdsfactoryplus has no
    SAX binding for, so only the names it does resolve are compared. Those are
    the names whose schematic declares a model.
    """
    resolved: set[str] = set()

    for name in _registered_cell_model_names():
        model = factory_metadata.resolve_factory_model(name, "sax")
        if model is None:
            continue
        resolved.add(name)

        layout_ports = {
            port.name
            for port in PDK.cells[name]().ports
            if port.port_type != "placement"
        }
        s_params = model(f=jnp.asarray([5e9]))
        model_ports = {port for pair in s_params for port in pair}

        assert model_ports == layout_ports, (
            f"{name}: model ports {sorted(model_ports)} do not match layout "
            f"ports {sorted(layout_ports)}"
        )

    assert {
        "double_pad_transmon_with_bbox",
        "fluxonium",
        "fluxonium_with_bbox",
        "josephson_junction",
        "unimon_coupled",
    } <= resolved


@pytest.mark.gfp
@pytest.mark.parametrize(
    "cell",
    [
        "hyperbolic_vertex_coupler",
        "hyperbolic_edge_resonator",
        "hyperbolic_cpw_path",
        "hyperbolic_lattice",
    ],
)
def test_hyperbolic_component_sax_simulation(cell: str) -> None:
    """Simulate each hyperbolic cell the way gdsfactoryplus does from its card.

    The lattice is a leaf model, so gdsfactoryplus must call its nodal-analysis
    model rather than expand the layout, and the sweep must match calling the
    model directly with the cell's build settings.
    """
    result = sax_sim.simulate_component_sax(
        f"qpdk.cells.hyperbolic.{cell}",
        "qpdk.PDK",
        wl_min=_SPEED_OF_LIGHT_UM_PER_S / _F_MAX_HZ,
        wl_max=_SPEED_OF_LIGHT_UM_PER_S / _F_MIN_HZ,
        wl_num=3,
        sweep_axis="f",
    )
    frequencies = _SPEED_OF_LIGHT_UM_PER_S / jnp.asarray(result["wavelengths"])
    model = models[cell]
    accepted = inspect.signature(model).parameters
    settings = {
        k: v for k, v in dict(PDK.cells[cell]().settings).items() if k in accepted
    }
    expected = model(f=frequencies, **settings)

    sdict = result["sdict"]
    assert {tuple(key.split(",")) for key in sdict} == set(expected)
    for key, value in expected.items():
        entry = sdict[f"{key[0]},{key[1]}"]
        actual = jnp.asarray(entry["real"]) + 1j * jnp.asarray(entry["imag"])
        np.testing.assert_allclose(actual, value, rtol=1e-6, atol=1e-9)


@pytest.mark.gfp
@pytest.mark.parametrize("cell_name", _registered_cell_model_names())
def test_registered_layout_models_compile_from_layout(
    cell_name: str, tmp_path: Path
) -> None:
    """Evaluate each registered layout model using GFP's extracted netlist.

    Released GDSFactory+ SDKs sweep only circuits with at least two external
    ports, so the registered one-port terminations cannot complete the
    UI sweep there. For those the test still requires the extracted netlist to
    resolve the cell's own model and the model to return a finite reflection.
    Every other cell, and every cell under an SDK that accepts one port, must
    match the full port-pair sweep.
    """
    PDK.activate()
    cell = PDK.cells[cell_name]()
    ports = {
        port.name: port.port_type
        for port in cell.ports
        if port.port_type != "placement"
    }
    assert ports, f"{cell_name} registers a model with no circuit ports"

    document: dict[str, Any] = {
        "cell": {
            "type": "ckt",
            "name": "cell",
            "model": f"qpdk.cells.{cell_name}",
            "x": 0,
            "y": 0,
            "props": {},
        }
    }
    for name, port_type in ports.items():
        document[f"port_{name}"] = {
            "type": "port",
            "name": name,
            "x": 0,
            "y": 0,
            "port_type": port_type,
            "attached_port": {"component_id": "cell", "port_name": name},
        }

    # The wrapper's name must differ from the model name during extraction.
    schematic = tmp_path / f"wrap_{cell_name}.gsch"
    schematic.write_text(json.dumps(document))

    try:
        result = sax_sim.simulate_layout_sax(
            str(schematic),
            "qpdk.PDK",
            wl_min=_SPEED_OF_LIGHT_UM_PER_S / _F_MAX_HZ,
            wl_max=_SPEED_OF_LIGHT_UM_PER_S / _F_MIN_HZ,
            wl_num=3,
            sweep_axis="f",
        )
    except sax_sim.EmptyCircuitError:
        if (
            len(ports) != 1
            or cell_name not in _ONE_PORT_CELLS
            or getattr(sax_sim, "_MIN_PORTS", 1) < 2
        ):
            raise
        info = sax_sim.inspect_layout_sax_models(str(schematic), "qpdk.PDK")
        assert cell_name in info["resolved_models"], info
        assert not info["missing_models"], info

        model = models[cell_name]
        accepted = inspect.signature(model).parameters
        settings = {
            key: value for key, value in dict(cell.settings).items() if key in accepted
        }
        reflection = model(f=jnp.asarray([5e9]), **settings)
        assert set(reflection) == {(port, port) for port in ports}
        for values in reflection.values():
            assert jnp.isfinite(values).all(), cell_name
        pytest.skip(
            f"{cell_name} exposes one port; this GDSFactory+ SDK needs two "
            "external ports to run an S-parameter sweep"
        )

    assert len(result["wavelengths"]) == 3
    traces = result["sdict"]
    assert set(traces) == {f"{left},{right}" for left in ports for right in ports}
    for pair, entry in traces.items():
        values = jnp.asarray([entry["real"], entry["imag"]])
        assert values.shape == (2, 3), pair
        assert jnp.isfinite(values).all(), pair
