"""Register SAX models in the catalog without constructing layout geometry."""

from __future__ import annotations

import subprocess
import sys

import qpdk
import qpdk.models as models_module
from qpdk import tech

MODELS = models_module.models


def test_declared_models_are_registered_in_the_catalog() -> None:
    """Public SAX models map to the model functions exposed by the package."""
    assert MODELS
    assert set(MODELS) <= set(models_module.__all__)
    for name in ("lc_resonator", "straight", "interdigital_capacitor"):
        assert name in MODELS
        assert MODELS[name] is getattr(models_module, name)


def test_non_sax_helpers_stay_out_of_the_catalog() -> None:
    """Model helpers without a SAX S-parameter return stay out of the catalog."""
    for name in ("JofetParameters", "meander_inductor_fullwave_model"):
        assert hasattr(models_module, name)
        assert name not in MODELS


def test_models_with_a_layout_cell_remain_registered() -> None:
    """A layout cell and its analytical model share the catalog entry name."""
    for name in ("straight", "interdigital_capacitor"):
        assert name in qpdk.PDK.cells
        assert name in MODELS


def test_pdk_exposes_connectivity() -> None:
    """The native PDK carries the QPDK layer connectivity rules."""
    connectivity = {tuple(rule) for rule in qpdk.PDK.connectivity}
    assert connectivity == {tuple(rule) for rule in tech.LAYER_CONNECTIVITY}
    assert ("M1_DRAW", "TSV", "M2_DRAW") in connectivity


def test_pdk_exposes_routing_strategies() -> None:
    """The native PDK exposes QPDK routing strategies by name."""
    strategies = qpdk.PDK.get_routing_strategies()
    assert set(strategies) == set(tech.routing_strategies)
    for name in ("route_bundle_cpw", "route_bundle_sbend_cpw", "route_single_cpw"):
        assert strategies[name] is tech.routing_strategies[name]


def test_fresh_import_registers_native_and_sample_cells() -> None:
    """A fresh import exposes native cells and test chips on the PDK."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """import tempfile
from pathlib import Path

import gdsfactory as gf

with tempfile.TemporaryDirectory() as tmp:
    gf.open_store(str(Path(tmp) / "store.gdsf"))
    import qpdk

    sample_names = (
        "qubit_test_chip",
        "flipmon_test_chip",
        "gatemon_test_chip",
        "tsv_flip_chip_test_chip",
        "vortex_neck_test_chip",
        "resonator_test_chip_yaml",
        "resonator_test_chip_python",
    )
    for name in ("straight", "interdigital_capacitor", "double_pad_transmon"):
        assert name in qpdk.PDK.cells, name
    for name in sample_names:
        assert name in qpdk.PDK.cells, name
        assert getattr(qpdk.cells, name) is qpdk.PDK.cells[name], name
""",
        ],
        check=True,
        shell=False,
        capture_output=True,
        text=True,
    )


def test_import_does_not_construct_layout_geometry() -> None:
    """PDK discovery must work before activation and leave the layout empty."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """import tempfile
from pathlib import Path
from unittest.mock import patch

import gdsfactory as gf
import gdsfactory.component
from gdsfactory import _session


class _NoLayout:
    '''Fail if a module constructs layout geometry during import.'''

    def __init__(self, *args, **kwargs):
        '''Raise when layout geometry is constructed.'''
        raise AssertionError("layout built")


with tempfile.TemporaryDirectory() as tmp:
    gf.open_store(str(Path(tmp) / "store.gdsf"))
    with (
        patch.object(gf, "Component", _NoLayout),
        patch.object(gdsfactory.component, "Component", _NoLayout),
    ):
        import qpdk
        import qpdk.models

    assert qpdk.models.models
    cells = [name for name, kind in gf.definitions() if kind == "cell"]
    assert cells
    assert all(_session._store().realization_count(name) == 0 for name in cells)
""",
        ],
        check=True,
        shell=False,
        capture_output=True,
        text=True,
    )
