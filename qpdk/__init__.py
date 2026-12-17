"""Quantum pdk."""

import contextlib
import sys
from importlib.metadata import PackageNotFoundError, version as _distribution_version
from typing import TYPE_CHECKING

import gdsfactory as _gf

__version__ = "0.4.4"

__all__ = [
    "LAYER",
    "LAYER_STACK",
    "LAYER_STACK_3D",
    "LAYER_VIEWS",
    "PATH",
    "SAX_MODEL_ALIASES",
    "cells",
    "config",
    "get_sample_functions",
    "helper",
    "logger",
    "tech",
]

if not TYPE_CHECKING and int(_gf.__version__.split(".", 1)[0]) == 10:
    with contextlib.suppress(PackageNotFoundError):
        __version__ = _distribution_version("qpdk")
    from qpdk import _v10, helper
    from qpdk._v10 import (
        LAYER as LAYER,
        LAYER_STACK as LAYER_STACK,
        LAYER_STACK_3D as LAYER_STACK_3D,
        PATH as PATH,
        PDK as PDK,
        get_pdk as get_pdk,
        logger as logger,
    )

    cells = _v10
    tech = _v10
    sys.modules["qpdk.cells"] = _v10
    sys.modules["qpdk.tech"] = _v10
    __all__ = [
        "LAYER",
        "LAYER_STACK",
        "LAYER_STACK_3D",
        "PATH",
        "PDK",
        "__version__",
        "cells",
        "get_pdk",
        "helper",
        "logger",
        "tech",
    ]
else:
    from qpdk._v9 import (
        LAYER as LAYER,
        LAYER_CONNECTIVITY as LAYER_CONNECTIVITY,
        LAYER_STACK as LAYER_STACK,
        LAYER_STACK_3D as LAYER_STACK_3D,
        LAYER_VIEWS as LAYER_VIEWS,
        PATH as PATH,
        PDK as PDK,
        SAX_MODEL_ALIASES as SAX_MODEL_ALIASES,
        Pdk as Pdk,
        QPdk as QPdk,
        SingletonMeta as SingletonMeta,
        _get_cell_schematic as _get_cell_schematic,
        _register_sax_models as _register_sax_models,
        _schematic as _schematic,
        _schematic_model_bindings as _schematic_model_bindings,
        cells as cells,
        config as config,
        get_pdk as get_pdk,
        get_sample_functions as get_sample_functions,
        gf as gf,
        helper as helper,
        logger as logger,
        routing_strategies as routing_strategies,
        tech as tech,
    )
