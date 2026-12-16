"""Quantum pdk."""

import contextlib
import importlib
import inspect
import pkgutil
from functools import lru_cache, partial
from importlib.metadata import PackageNotFoundError, version as _distribution_version
from types import ModuleType

from gdsfactory.pdk import Pdk
from gdsfactory.typings import ComponentFactory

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
    material_properties,
    routing_strategies,
)

PDK = Pdk(
    name="qpdk",
    prefix="qpdk",
    layers=LAYER,
    layer_stack=LAYER_STACK_3D,
    layer_views=LAYER_VIEWS,
    connectivity=LAYER_CONNECTIVITY,
    routing_strategies=routing_strategies,
)

# Imported after PDK so sample modules can resolve qpdk.PDK while declaring cells.
from qpdk import cells  # ruff: ignore[module-import-not-at-top-of-file]


def get_pdk() -> Pdk:
    """Return the QPDK gdsfactory 10 PDK value."""
    return PDK


def _import_sample_module(modname: str) -> ModuleType | None:
    """Import a sample module, skipping it when the kfactory API is unavailable.

    Args:
        modname: Qualified name of the sample module.

    Returns:
        The imported module, or ``None`` if it needs the unported kfactory API.

    Raises:
        ModuleNotFoundError: If the sample imports another missing module.
    """
    try:
        return importlib.import_module(modname)
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if missing == "kfactory" or missing.startswith("kfactory."):
            logger.warning(
                "Skipping sample module %s: optional dependency %r is unavailable",
                modname,
                missing,
            )
            return None
        raise


@lru_cache(maxsize=1)
def get_sample_functions() -> dict[str, ComponentFactory]:
    """Lazily discover and return all migrated sample component functions.

    Walks ``qpdk.samples`` sub-modules and collects every public function
    and :class:`~functools.partial` whose defining module matches the
    discovered module. Modules requiring the unported kfactory API are skipped.
    Results are cached so the cost is paid at most once.

    Returns:
        A mapping from qualified names to component factory callables.
    """
    functions: dict[str, ComponentFactory] = {}
    for _importer, modname, _ispkg in pkgutil.walk_packages(
        qpdk.samples.__path__, qpdk.samples.__name__ + "."
    ):
        module = _import_sample_module(modname)
        if module is None:
            continue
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
