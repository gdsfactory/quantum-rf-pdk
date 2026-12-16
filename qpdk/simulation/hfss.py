"""Compatibility boundary between QPDK layer stacks and gplugins.ansys.

gdsfactory 10's native ``LayerStack.layers`` exposes ``items()`` but does not
implement mapping iteration, while gplugins.ansys iterates and sorts
``layer_stack.layers``. The helper here wraps a stack with a plain named
mapping of the same levels for callers passing QPDK stacks to gplugins.ansys.

This module imports only the standard library, so importing QPDK and
:mod:`qpdk.simulation` stays independent of the optional ``hfss`` extra.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["as_gplugins_layer_stack"]


class _NamedLayerStack:
    """Layer stack view exposing a plain named mapping for ``layers``.

    Other attributes delegate to the wrapped stack, and the level objects are
    shared unchanged.
    """

    _layer_stack: Any
    layers: dict[str, Any]

    def __init__(self, layer_stack: Any, layers: dict[str, Any]) -> None:
        """Store the wrapped stack and its named layer mapping."""
        self._layer_stack = layer_stack
        self.layers = layers

    def __getattr__(self, name: str) -> Any:
        """Delegate attribute lookup to the wrapped layer stack."""
        return getattr(self._layer_stack, name)


def as_gplugins_layer_stack(layer_stack: Any) -> Any:
    """Return a layer stack with an iterable named ``layers`` mapping.

    gplugins.ansys reads ``layer_stack.layers`` with ``items()``, item lookup,
    membership tests, and iteration over level names. A stack whose ``layers``
    is already a mapping is returned unchanged; otherwise this returns a view
    over the same level objects with a plain dict as ``layers``.

    Args:
        layer_stack: QPDK or gdsfactory layer stack to pass to gplugins.ansys.

    Returns:
        The original stack if its ``layers`` attribute is already a mapping,
        or a :class:`_NamedLayerStack` view with the same levels and other
        attributes.
    """
    layers = layer_stack.layers
    if isinstance(layers, Mapping):
        return layer_stack
    return _NamedLayerStack(layer_stack, dict(layers.items()))
