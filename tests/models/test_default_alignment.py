"""Regression tests that SAX model defaults match the layout cell defaults.

When a schematic omits a property, the simulated circuit must use the same
default the layout does. See issue #822.

Cases are derived from the full analytical catalog, not the PDK registry, so
de-registering a model cannot silently drop its guard.
"""

import inspect
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from qpdk import PDK
from qpdk.cells.capacitor import plate_capacitor_single
from qpdk.models import models as sax_models
from qpdk.models.readout_assembly import (
    _NOMINAL_MEANDER_START,
    _coupon_for,
    _factory_name,
)
from qpdk.tech import _resolve_cross_section

# The readout models keep ``None`` sentinels for settings whose concrete
# default follows the selected qubit coupon.
_READOUT_MODELS = {
    "transmon_with_resonator_and_probeline",
    "double_pad_transmon_with_resonator_and_probeline",
    "flipmon_with_resonator_and_probeline",
}

_READOUT_SENTINELS = frozenset({
    "resonator_meander_start",
    "coupler",
    "coupler_offset",
    "coupler_port",
    "qubit_rotation",
})

_READOUT_MODEL_ALIASES = {
    "double_pad_transmon_with_resonator_and_probeline": (
        "transmon_with_resonator_and_probeline"
    ),
}


def _model_registry() -> Mapping[str, Callable[..., Any]] | None:
    """Return the PDK model registry when this gdsfactory version exposes one."""
    registry = getattr(PDK, "models", None)
    return registry if isinstance(registry, Mapping) else None


def _model_names() -> set[str]:
    """Return the public model names, including readout cell aliases."""
    registry = _model_registry()
    if registry is not None:
        return set(registry)
    return set(sax_models) | set(_READOUT_MODEL_ALIASES)


def _model_for(component: str) -> Callable[..., Any]:
    """Return the registered model, or the analytical catalog entry for it.

    De-registered models keep their default-alignment guard through the
    analytical catalog.
    """
    registry = _model_registry()
    if registry is not None:
        return registry[component] if component in registry else sax_models[component]
    if component in sax_models:
        return sax_models[component]
    return sax_models[_READOUT_MODEL_ALIASES[component]]


def _cell_keys() -> dict[str, str]:
    """Map layout cell leaf names to their qualified PDK keys."""
    return {key.rsplit(".", 1)[-1]: key for key in PDK.cells}


def _cell_factory(component: str) -> Callable[..., Any]:
    """Return the layout cell factory for a leaf component name."""
    return PDK.cells[_cell_keys()[component]]


def _shared_defaults() -> list[tuple[str, str]]:
    """Return every component and parameter shared by a layout cell and its model."""
    pairs = []
    components = _cell_keys().keys() & _model_names()
    for component in sorted(components):
        layout_parameters = inspect.signature(_cell_factory(component)).parameters
        model_parameters = inspect.signature(_model_for(component)).parameters
        shared = (layout_parameters.keys() & model_parameters.keys()) - {"f"}
        pairs.extend((component, parameter) for parameter in sorted(shared))
    return pairs


SHARED_DEFAULTS = _shared_defaults()


def _default[F: Callable[..., Any]](factory: F, parameter: str) -> Any:
    """Return the default value of *parameter* in *factory*'s signature."""
    return inspect.signature(factory).parameters[parameter].default


def _component_reference(
    factory: Callable[..., object], params: dict[str, object]
) -> dict[str, object]:
    """Return a gdsfactory 10 serialized reference for a component spec."""
    definition = (
        f"{getattr(factory, '__module__', '')}.{getattr(factory, '__qualname__', '')}"
    )
    return {"kind": "cell", "definition": definition, "params": params}


def _serialized_setting(value: Any) -> Any:
    """Normalize a component setting to gdsfactory 10 serialized form."""
    if isinstance(value, partial):
        func = value.func
        keywords = dict(value.keywords or {})
        while isinstance(func, partial):
            nested = dict(func.keywords or {})
            nested.update(keywords)
            keywords = nested
            func = func.func
        return _component_reference(func, keywords)
    if callable(value) and not isinstance(value, type):
        return _component_reference(value, {})
    return value


def _comparable_default(parameter: str, value: Any) -> Any:
    """Normalize a default for semantic comparison across gdsfactory versions."""
    match parameter, value:
        case str(name), default if (
            name.startswith("cross_section") and default is not None
        ):
            return _resolve_cross_section(default)
        case "coupler", default:
            return _serialized_setting(default)
        case "qubit", default:
            return _factory_name(default)
        case _:
            return value


def _readout_semantic_default(component: str, parameter: str) -> Any:
    """Resolve a readout sentinel through the coupon's modeled values."""
    coupon = _coupon_for(_default(_model_for(component), "qubit"))
    return {
        "resonator_meander_start": _NOMINAL_MEANDER_START,
        "coupler": _component_reference(
            plate_capacitor_single,
            {"width": coupon.plate_width, "length": coupon.plate_length},
        ),
        "coupler_offset": coupon.plate_offset,
        "coupler_port": coupon.coupler_port,
        "qubit_rotation": coupon.rotation,
    }[parameter]


def _model_default(component: str, parameter: str) -> Any:
    """Return the model default, resolving readout sentinels semantically."""
    value = _default(_model_for(component), parameter)
    if (
        value is None
        and parameter in _READOUT_SENTINELS
        and component in _READOUT_MODELS
    ):
        value = _readout_semantic_default(component, parameter)
    return _comparable_default(parameter, value)


def _shared_default_id(shared_default: tuple[str, str]) -> str:
    """Return the pytest id for one component parameter pair."""
    return f"{shared_default[0]}.{shared_default[1]}"


@pytest.mark.parametrize(
    "shared_default",
    SHARED_DEFAULTS,
    ids=_shared_default_id,
)
def test_layout_model_default_alignment(shared_default: tuple[str, str]) -> None:
    """A shared setting must default to the layout value in the SAX model."""
    component, parameter = shared_default
    layout_default = _comparable_default(
        parameter, _default(_cell_factory(component), parameter)
    )
    model_default = _model_default(component, parameter)
    assert model_default == layout_default, (
        f"{component}.{parameter}: model default {model_default!r} does not match "
        f"layout default {layout_default!r}"
    )


@pytest.mark.parametrize("component", sorted(_READOUT_MODELS))
def test_readout_omitted_sentinel_matches_explicit_layout_value(
    component: str,
) -> None:
    """Omitting a readout sentinel behaves like passing the layout default."""
    model = _model_for(component)
    layout_parameters = inspect.signature(_cell_factory(component)).parameters
    explicit = {
        parameter: _serialized_setting(layout_parameters[parameter].default)
        for parameter in _READOUT_SENTINELS
        if parameter in layout_parameters
    }
    frequency = jnp.asarray((5e9,))
    omitted = model(f=frequency)
    given = model(f=frequency, **explicit)
    assert set(omitted) == set(given)
    for key in omitted:
        np.testing.assert_array_equal(omitted[key], given[key])
