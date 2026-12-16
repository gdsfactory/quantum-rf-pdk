"""Register SAX models in the catalog without constructing layout geometry."""

from __future__ import annotations

import subprocess
import sys

import qpdk
import qpdk.models as models_module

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


def test_import_does_not_construct_layout_geometry() -> None:
    """PDK discovery must work before activation and leave the layout empty."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """from unittest.mock import patch

import gdsfactory as gf
from gdsfactory import _session

with patch.object(gf.Component, "__init__", side_effect=AssertionError("layout built")):
    import qpdk
    import qpdk.models

assert qpdk.models.models
assert all(
    _session._store().realization_count(name) == 0
    for name, kind in gf.definitions()
    if kind == "cell"
)
""",
        ],
        check=True,
        shell=False,
        capture_output=True,
        text=True,
    )
