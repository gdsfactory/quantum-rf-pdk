"""Quantum pdk."""

# ruff: file-ignore[module-import-not-at-top-of-file]

import contextlib
import importlib
import inspect
import pkgutil
from functools import lru_cache, partial
from importlib.metadata import PackageNotFoundError, version as _distribution_version

import gdsfactory as gf
from gdsfactory.typings import ComponentFactory

# gdsfactory 10 keeps cells in a project store; open it before importing QPDK
# modules so cells defined in scripts and notebooks share the QPDK library store.
gf.open_store(gf.store_path())

__version__ = "0.4.4"
with contextlib.suppress(PackageNotFoundError):
    __version__ = _distribution_version("qpdk")

import qpdk.samples
from qpdk import config, helper, tech
from qpdk.config import PATH
from qpdk.logger import logger
from qpdk.tech import (
    LAYER,
    LAYER_CONNECTIVITY,
    LAYER_STACK,
    LAYER_STACK_3D,
    LAYER_VIEWS,
    TECH,
    QPdkTechnology,
    material_properties,
)

PDK = TECH

# Imported after PDK so sample modules can resolve qpdk.PDK while declaring cells.
from qpdk import cells


def get_pdk() -> QPdkTechnology:
    """Return the QPDK technology value."""
    return TECH


@lru_cache(maxsize=1)
def get_sample_functions() -> dict[str, ComponentFactory]:
    """Lazily discover and return all sample component functions.

    Walks ``qpdk.samples`` sub-modules and collects every public function
    and :class:`~functools.partial` whose defining module matches the
    discovered module. Results are cached so the cost is paid at most once.

    Returns:
        A mapping from qualified names to component factory callables.
    """
    functions: dict[str, ComponentFactory] = {}
    for _importer, modname, _ispkg in pkgutil.walk_packages(
        qpdk.samples.__path__, qpdk.samples.__name__ + "."
    ):
        module = importlib.import_module(modname)
        for name, obj in inspect.getmembers(module):
            if (
                (inspect.isfunction(obj) or isinstance(obj, partial))
                and not name.startswith("_")
                # Compare .func if exists (for partials), otherwise obj itself
                and getattr(obj, "func", obj).__module__ == modname
            ):
                functions[f"{modname}.{name}"] = obj
    return functions


__all__ = [
    "LAYER",
    "LAYER_CONNECTIVITY",
    "LAYER_STACK",
    "LAYER_STACK_3D",
    "LAYER_VIEWS",
    "PATH",
    "PDK",
    "TECH",
    "__version__",
    "cells",
    "config",
    "get_pdk",
    "get_sample_functions",
    "helper",
    "logger",
    "material_properties",
    "tech",
]
