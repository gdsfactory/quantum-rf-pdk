"""Helper functions for the qpdk package."""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl

from gdsfactory import Component, ComponentAllAngle, get_component
from gdsfactory.get_netlist import SmartNamer, function_namer
from gdsfactory.technology import LayerViews
from gdsfactory.technology.layer_map import LayerValue
from gdsfactory.typings import ComponentAllAngleSpec, ComponentSpec, Layer


# TODO(Python 3.13): @warnings.deprecated (PEP 702) - replaces this, and type checkers
# flag call sites statically.
def deprecated(msg: str | Callable | None = None) -> Any:
    """Decorator to mark functions as deprecated.

    Can be used as @deprecated or @deprecated("custom message").

    Returns:
        A decorator function or the decorated function itself.
    """

    def decorator(func: Callable) -> Callable:
        """Wrap ``func`` to emit a deprecation warning."""

        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            """Emit the deprecation warning and call ``func``."""
            m = (
                msg
                if isinstance(msg, str)
                else f"{func.__name__} is deprecated and will be removed in a future version."
            )
            warnings.warn(m, category=DeprecationWarning, stacklevel=2)
            return func(*args, **kwargs)

        return wrapper

    if callable(msg):
        f = msg
        msg = None
        return decorator(f)
    return decorator


def denest_layerviews_to_layer_tuples(
    layer_views: LayerViews,
) -> dict[str, tuple[int, int]]:
    """De-nest LayerViews into a flat dictionary of layer names to layer tuples.

    Args:
        layer_views: LayerViews object containing the layer views.

    Returns:
        Dictionary mapping layer names to their corresponding (layer, datatype) tuples.
    """

    def denest_layer_dict_recursive(items: dict) -> dict:
        """Recursively denest layer views to any depth.

        Args:
            items: Dictionary of layer view items to process

        Returns:
            Dictionary mapping layer names to layer objects
        """
        layers = {}

        for key, value in items.items():
            if value.group_members:
                # Recursively process nested group members and merge results
                nested_layers = denest_layer_dict_recursive(value.group_members)
                layers.update(nested_layers)
            # Base case: add the layer to our dictionary
            elif hasattr(value, "layer"):
                layers[key] = value.layer

        return layers

    # Start the recursive denesting process and return the result
    return denest_layer_dict_recursive(layer_views.layer_views)


def show_components(
    *args: ComponentSpec | ComponentAllAngleSpec,
    spacing: int = 200,
) -> Sequence[Component]:
    """Show sequence of components in a single layout in a line.

    The components are spaced based on the maximum width and height of the components.

    Args:
        *args: Component specifications to show.
        spacing: Extra spacing between components.

    Returns:
        Components after :func:`gdsfactory.get_component`.
    """
    # TODO(Python 3.15): `lazy from qpdk import PDK` (PEP 810) at module scope breaks the cycle.
    from qpdk import PDK  # ruff: ignore[import-outside-top-level]

    PDK.activate()

    # get_component is typed for ComponentSpec only but also builds all-angle specs.
    components = [
        get_component(cast(ComponentSpec, component_spec)) for component_spec in args
    ]
    any_all_angle = any(
        isinstance(component, ComponentAllAngle) for component in components
    )

    c = ComponentAllAngle() if any_all_angle else Component()

    max_component_width = max(component.xsize for component in components)
    max_component_height = max(component.ysize for component in components)
    if max_component_width > max_component_height:
        shift = (0, max_component_height + spacing)
    else:
        shift = (max_component_width + spacing, 0)

    for i, component in enumerate(components):
        (c << component).move((
            shift[0] * i,
            shift[1] * i,
        ))
        label_offset = (
            shift[0] * i + (component.xsize / 2),
            shift[1] * i + (component.ysize / 2),
        )
        label_text = component.name if hasattr(component, "name") else f"component_{i}"
        c.add_label(
            text=label_text,
            position=label_offset,
            layer=PDK.get_layer("TEXT"),
        )
    c.show()

    return components


def layerenum_to_tuple(layerenum: LayerValue | Layer) -> Layer:
    """Convert a LayerEnum object to a tuple containing layer and datatype values.

    Args:
        layerenum: The LayerEnum object to convert.

    Returns:
        The (layer, datatype) tuple.
    """
    if isinstance(layerenum, tuple):
        return layerenum
    return layerenum.layer, layerenum.datatype


_GREEK_MAP: dict[str, str] = {
    r"\varepsilon": "ε",
    r"\varphi": "φ",
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\delta": "δ",
    r"\epsilon": "ε",
    r"\zeta": "ζ",
    r"\eta": "η",
    r"\theta": "θ",
    r"\iota": "ι",
    r"\kappa": "κ",
    r"\lambda": "λ",
    r"\mu": "μ",
    r"\nu": "ν",
    r"\xi": "ξ",
    r"\pi": "π",
    r"\rho": "ρ",
    r"\sigma": "σ",
    r"\tau": "τ",
    r"\upsilon": "υ",
    r"\phi": "φ",
    r"\chi": "χ",
    r"\psi": "ψ",
    r"\omega": "ω",
    r"\Gamma": "Γ",
    r"\Delta": "Δ",
    r"\Theta": "Θ",
    r"\Lambda": "Λ",
    r"\Xi": "Ξ",
    r"\Pi": "Π",
    r"\Sigma": "Σ",
    r"\Phi": "Φ",
    r"\Psi": "Ψ",
    r"\Omega": "Ω",
}


def _latex_math_to_html(expr: str) -> str:
    r"""Convert a single LaTeX math expression (without ``$`` delimiters) to HTML.

    Handles ``\mathrm``/``\text`` commands, Greek letters, and sub-/superscripts.

    Returns:
        HTML string representation of the LaTeX expression.
    """
    # Strip \mathrm{...} and \text{...} wrappers, keeping their content
    expr = re.sub(r"\\(?:mathrm|text|textrm)\{([^}]+)\}", r"\1", expr)

    # Replace Greek letter commands with Unicode (longest names first)
    for latex, char in sorted(_GREEK_MAP.items(), key=lambda x: -len(x[0])):
        expr = expr.replace(latex, char)

    # Subscripts: _{...} then _X
    expr = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", expr)
    expr = re.sub(r"_(\w)", r"<sub>\1</sub>", expr)

    # Superscripts: ^{...} then ^X
    expr = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", expr)
    return re.sub(r"\^(\w)", r"<sup>\1</sup>", expr)


def _latex_to_html(text: str) -> str:
    r"""Convert ``$...$`` delimited LaTeX math in *text* to HTML.

    Non-math text is returned unchanged.

    Returns:
        String with LaTeX math replaced by HTML.
    """
    return re.sub(r"\$([^$]+)\$", lambda m: _latex_math_to_html(m.group(1)), text)


def display_dataframe(df: pd.DataFrame | pl.DataFrame) -> None:
    """Display a DataFrame with both HTML and LaTeX representations.

    Wraps a polars or pandas :class:`~pandas.DataFrame` in an object that
    provides both ``_repr_html_`` (styled, index-hidden) and
    ``_repr_latex_`` representations so that Jupyter Book renders a proper
    table in both HTML and PDF outputs.

    Cell values may contain ``$...$`` delimited LaTeX math.  The HTML
    representation converts these to Unicode/HTML (subscripts, Greek
    letters, etc.) while the LaTeX representation passes them through as
    native math.

    Args:
        df: A polars or pandas DataFrame to display.
    """
    # TODO(Python 3.15): `lazy import` (PEP 810) - hoist to module scope, drop the
    # suppressions, keep these off the `import qpdk` path.
    import pandas as pd  # ruff: ignore[import-outside-top-level]
    from IPython.display import display  # ruff: ignore[import-outside-top-level]

    # Convert polars DataFrame to pandas if needed
    pdf = df if isinstance(df, pd.DataFrame) else df.to_pandas()

    class _DualFormatTable:
        """Table object providing both HTML and LaTeX representations."""

        @staticmethod
        def _repr_html_() -> str:  # ruff: ignore[bad-dunder-method-name]
            """Return an HTML table with LaTeX math converted to Unicode."""
            html_df = pdf.copy()
            for col in html_df.columns:
                if pd.api.types.is_string_dtype(html_df[col]):
                    html_df[col] = html_df[col].map(
                        lambda x: _latex_to_html(x) if isinstance(x, str) else x
                    )
            return html_df.style.hide(axis="index").to_html()

        @staticmethod
        def _repr_latex_() -> str:  # ruff: ignore[bad-dunder-method-name]
            """Return the table rendered as LaTeX."""
            return pdf.to_latex(index=False, escape=False)

    display(_DualFormatTable())


def _instance_name(instance: Any) -> str | None:
    """Return an instance's recorded name from an object or netlist dict."""
    if isinstance(instance, dict):
        name = instance.get("name") or instance.get("instance")
    else:
        name = getattr(instance, "name", None)
    return name if isinstance(name, str) else None


class _IdentifierNamer:
    """Keep valid instance names and rename invalid ones with SmartNamer."""

    def __init__(self, cell: Component | ComponentAllAngle) -> None:
        """Reserve valid labels before an invalid one can claim their spelling."""
        self._fallback = SmartNamer(function_namer)
        self._names = {
            name: name
            for inst in cell.insts
            if (name := _instance_name(inst)) is not None and name.isidentifier()
        }
        self._renames: dict[str, str] = {}
        self._used = set(self._names)

    def __call__(self, instance: Any) -> str:
        """Return a valid Python identifier for an instance name."""
        original = _instance_name(instance)
        if original is not None and original in self._names:
            return self._names[original]
        if isinstance(original, str) and original.isidentifier():
            name = original
        else:
            name = self._fallback(instance)
        if name in self._used:
            base = name
            index = 2
            while f"{base}{index}" in self._used:
                index += 1
            name = f"{base}{index}"
        if original is not None:
            self._names[original] = name
        if isinstance(original, str) and original != name:
            self._renames[original] = name
        self._used.add(name)
        return name


def _placement_port_names(component: Component | ComponentAllAngle) -> set[str]:
    """Return the names of the component's placement ports."""
    return {port.name for port in component.ports if port.port_type == "placement"}


def _placement_endpoints(
    component: Component | ComponentAllAngle,
    instance_namer: Any | None = None,
) -> tuple[set[str], set[str]]:
    """Return placement port names and direct instance placement endpoints."""
    ports = _placement_port_names(component)
    endpoints: set[str] = set()
    for instance in component.insts:
        name = instance_namer(instance) if instance_namer is not None else instance.name
        child = instance.cell
        endpoints.update(
            f"{name},{port.name}"
            for port in child.ports
            if port.port_type == "placement"
        )
    return ports, endpoints


def _drop_placement(
    netlist: dict[str, Any],
    ports: set[str],
    endpoints: set[str],
) -> dict[str, Any]:
    """Return a netlist without placement ports, nets, or connections."""
    instances = netlist.get("instances") or {}

    def is_placement(endpoint: Any) -> bool:
        if not isinstance(endpoint, str):
            return False
        if endpoint in endpoints:
            return True
        instance, sep, port = endpoint.rpartition(",")
        if not sep or instance in instances:
            return False
        base, bracket, index = instance.rpartition("<")
        return bool(bracket and index.endswith(">") and f"{base},{port}" in endpoints)

    netlist_ports = netlist.get("ports") or {}
    filtered = {
        **netlist,
        "ports": {
            name: endpoint
            for name, endpoint in netlist_ports.items()
            if name not in ports
        },
    }
    if "nets" in netlist:
        filtered["nets"] = tuple(
            net
            for net in netlist["nets"]
            if not is_placement(net.get("p1")) and not is_placement(net.get("p2"))
        )
    if "connections" in netlist:
        filtered["connections"] = {
            p1: p2
            for p1, p2 in netlist["connections"].items()
            if not is_placement(p1) and not is_placement(p2)
        }
    return filtered


def _rename_endpoint(endpoint: Any, renames: dict[str, str]) -> Any:
    """Rewrite an endpoint's instance base using the recorded rename map."""
    if not isinstance(endpoint, str):
        return endpoint
    instance, sep, port = endpoint.rpartition(",")
    if not sep:
        return endpoint
    if instance in renames:
        return f"{renames[instance]},{port}"
    base, bracket, element = instance.rpartition("<")
    if bracket and element.endswith(">") and base in renames:
        return f"{renames[base]}<{element},{port}"
    return endpoint


def _rename_netlist_endpoints(netlist: dict[str, Any], renames: dict[str, str]) -> None:
    """Repair endpoints that still refer to the original instance name."""
    # A sanitized name can also be the original name of another instance.
    instances = netlist.get("instances") or {}
    renames = {
        old: new
        for old, new in renames.items()
        if old not in instances and new in instances
    }
    if not renames:
        return
    if "ports" in netlist:
        netlist["ports"] = {
            name: _rename_endpoint(endpoint, renames)
            for name, endpoint in (netlist.get("ports") or {}).items()
        }
    if "nets" in netlist:
        netlist["nets"] = tuple(
            {
                **net,
                "p1": _rename_endpoint(net.get("p1"), renames),
                "p2": _rename_endpoint(net.get("p2"), renames),
            }
            for net in netlist["nets"]
        )
    if "connections" in netlist:
        netlist["connections"] = {
            _rename_endpoint(p1, renames): _rename_endpoint(p2, renames)
            for p1, p2 in (netlist.get("connections") or {}).items()
        }


def _resolve_model_names(models: Mapping[str, Any] | None) -> set[str]:
    """Return SAX model names, importing the optional QPDK models lazily."""
    if models is not None:
        return set(models)
    try:
        # qpdk.models needs the optional JAX/SAX models dependencies.
        from qpdk.models import models as qpdk_models  # ruff: ignore[import-outside-top-level]
    except ImportError:
        return set()
    return set(qpdk_models)


def _cell_model_name(
    cell: Component | ComponentAllAngle, model_names: set[str]
) -> str | None:
    """Return the registered compact model name for a cell, if any."""
    for name in (function_namer(cell), cell.name, cell.cell_name()):
        if isinstance(name, str) and name in model_names:
            return name
    return None


def _non_model_key(base: str, used: set[str], model_names: set[str]) -> str:
    """Return a unique recursive netlist key that cannot shadow a SAX model."""
    candidate = base
    index = 2
    while candidate in used or candidate in model_names:
        candidate = f"{base}{index}"
        index += 1
    return candidate


def _recursive_netlist_recorder(
    root: Component | ComponentAllAngle,
    namer: Callable[[Any], str] | None,
    component_namer: Callable[[Any], str],
    models: Mapping[str, Any] | None,
) -> tuple[Callable[[Any], str], dict[str, tuple[Any, str | None]], list[str]]:
    """Build a recursive netlist namer that records cells and key clashes."""
    model_names = _resolve_model_names(models)
    caller_namer = namer is not None
    used: set[str] = set()
    records: dict[str, tuple[Any, str | None]] = {}
    duplicates: list[str] = []

    def name_cell(cell: Any) -> str:
        """Assign and record a non-shadowing key for a recursive netlist cell."""
        if cell is root:
            key = _non_model_key("top_level", used, model_names)
        else:
            base = namer(cell) if namer is not None else component_namer(cell)
            if caller_namer and base in used:
                duplicates.append(base)
            key = base if caller_namer else _non_model_key(base, used, model_names)
            if key in used:
                key = _non_model_key(key, used, model_names)
        used.add(key)
        model_name = None if cell is root else _cell_model_name(cell, model_names)
        records[key] = (cell, model_name)
        return key

    return name_cell, records, duplicates


def _retarget_recursive_netlists(
    netlists: dict[str, dict[str, Any]],
    records: dict[str, tuple[Any, str | None]],
    instance_namer: Any,
    models: Mapping[str, Any] | None,
) -> None:
    """Point recursive instances at child netlist keys or compact models."""
    model_names = _resolve_model_names(models)
    key_by_name = {
        (cell.name or cell.cell_name()): key for key, (cell, _) in records.items()
    }
    for key, netlist in netlists.items():
        record = records.get(key)
        if record is None:
            continue
        cell, _ = record
        instances = netlist.get("instances") or {}
        for instance in cell.insts:
            child = instance.cell
            model_name = _cell_model_name(child, model_names)
            if model_name is not None:
                target = model_name
            else:
                child_key = key_by_name.get(child.name or child.cell_name())
                if child_key is None:
                    continue
                target = child_key
            instance_name = instance_namer(instance)
            if instance_name in instances:
                instances[instance_name]["component"] = target


# TODO(upstream): remove the netlist post-processing helpers once gdsfactory can
# omit placement ports and sanitize instance names during get_netlist.
def get_circuit_netlist(
    component: Component | ComponentAllAngle,
    *,
    models: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Return a component netlist without placement ports, ready for ``sax.circuit``.

    Placement ports only mark where a neighbour goes, so SAX models do not
    have them. gdsfactory records them as interface ports and connections;
    this drops them from ports, nets, and connections while preserving
    instances, settings, placements, and real electrical connectivity. Invalid
    instance names, such as derived names with negative coordinates, are
    replaced with valid identifiers; existing valid names are kept. Recursive
    netlists key the root under a non-model name and route model-backed cells
    to their compact models.

    Args:
        component: Component to extract the netlist from.
        models: Optional SAX model mapping used to detect compact models.
        **kwargs: Passed to ``Component.get_netlist``.

    Returns:
        The netlist without placement ports or placement endpoint pairs.

    Raises:
        ValueError: If a custom netlist namer returns duplicate keys.
    """
    if kwargs.get("component_namer") is None:
        kwargs["component_namer"] = function_namer
    namers: dict[str, _IdentifierNamer] = {}

    def local_namer(cell: Component | ComponentAllAngle) -> _IdentifierNamer:
        key = cell.name or cell.cell_name()
        if key not in namers:
            namers[key] = _IdentifierNamer(cell)
        return namers[key]

    def name_instance(instance: Any) -> str:
        return local_namer(getattr(instance, "parent_cell", component))(instance)

    instance_namer = kwargs.get("instance_namer")
    if instance_namer is None:
        instance_namer = name_instance
        kwargs["instance_namer"] = instance_namer
    if kwargs.get("recursive"):
        component_namer = kwargs.get("component_namer") or function_namer
        recorder, records, duplicates = _recursive_netlist_recorder(
            component, kwargs.get("netlist_namer"), component_namer, models
        )
        kwargs["netlist_namer"] = recorder
        netlists: dict[str, dict[str, Any]] = component.get_netlist(**kwargs)
        if duplicates:
            keys = ", ".join(repr(key) for key in sorted(set(duplicates)))
            raise ValueError(
                f"netlist_namer returned duplicate key(s) for distinct cells: {keys}"
            )
        _retarget_recursive_netlists(netlists, records, instance_namer, models)
        result: dict[str, dict[str, Any]] = {}
        for name, netlist in netlists.items():
            record = records.get(name)
            if record is None:
                continue
            cell, model_name = record
            if model_name is not None:
                continue
            if instance_namer is name_instance:
                _rename_netlist_endpoints(netlist, local_namer(cell)._renames)
            result[name] = _drop_placement(
                netlist, *_placement_endpoints(cell, instance_namer)
            )
        return result
    netlist: dict[str, Any] = component.get_netlist(**kwargs)
    if instance_namer is name_instance:
        _rename_netlist_endpoints(netlist, local_namer(component)._renames)
    return _drop_placement(netlist, *_placement_endpoints(component, instance_namer))
