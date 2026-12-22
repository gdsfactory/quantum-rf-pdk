"""Write model documentation."""

import contextlib
import re
import shutil
import warnings
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

import gdsfactory as gf
from jinja2 import Environment, FileSystemLoader, select_autoescape

import qpdk.models
from qpdk import PDK
from qpdk.config import PATH

filepath_models = PATH.docs / "models.rst"
# Staged inside the docs tree: Typst refuses image paths outside its root.
symbol_dir = PATH.docs / "_generated" / "symbols"
symbol_package = "qpdk.symbols"
# The artwork switches to light ink through prefers-color-scheme, which an
# <img> resolves from the OS rather than the docs theme toggle.
symbol_dark_query = re.compile(r"@media \(prefers-color-scheme:dark\)\{(.*)\}</style>")
template_dir = PATH.docs / "templates"

# Models that should NOT be plotted
skip_plots = {
    "JofetParameters",
    "gamma_0_load",
    "launcher",
    "resonator_frequency",
    "MediaCallable",
    "cross_section_to_media",
    "cpw_cpw_coupling_capacitance",
    "cpw_media_skrf",
}

# Models that should NOT be documented at all (re-exported from other packages)
skip_autodoc = {
    "admittance",
    "capacitor",
    "electrical_open",
    "electrical_short",
    "gamma_0_load",
    "impedance",
    "inductor",
    "tee",
}


@dataclass
class Category:
    """A section of the models page, grouping functions by defining module."""

    key: str
    title: str
    description: str
    modules: tuple[str, ...]
    functions: list[str] = field(default_factory=list)


# SAX models (functions that return S-parameter dictionaries), grouped by module
sax_categories = [
    Category(
        "qubits",
        "Qubits",
        "Transmon, fluxonium, flipmon, unimon and gatemon circuits, bare or coupled to a resonator.",
        ("qpdk.models.qubit", "qpdk.models.unimon", "qpdk.models.gatemon"),
    ),
    Category(
        "resonators",
        "Resonators",
        "Quarter- and half-wave transmission-line resonators and their coupled variants.",
        ("qpdk.models.resonator", "qpdk.models.vortex"),
    ),
    Category(
        "couplers",
        "Couplers",
        "Straight and ring couplers between CPW lines.",
        ("qpdk.models.couplers",),
    ),
    Category(
        "lumped",
        "Capacitors and inductors",
        "Interdigital and plate capacitors, meander inductors and lumped-element and nanowire resonators, including the ESR LC resonator.",
        (
            "qpdk.models.capacitor",
            "qpdk.models.inductor",
            "qpdk.models.esr",
            "qpdk.models.nanowire",
        ),
    ),
    Category(
        "junctions",
        "Josephson junctions",
        "Single junctions and SQUIDs.",
        ("qpdk.models.junction",),
    ),
    Category(
        "waveguides",
        "Waveguides and interconnects",
        "Straights, bends, tapers, launchers, airbridges, bumps, TSVs, rectangles and generic N-port blocks.",
        ("qpdk.models.waveguides",),
    ),
    Category(
        "generic",
        "Generic circuit elements",
        "Opens, shorts, series and shunt elements and ideal LC resonators.",
        ("qpdk.models.generic",),
    ),
]

# Helpers (analytical formulas, parameter conversions, Hamiltonians), grouped by module
helper_categories = [
    Category(
        "transmission-lines",
        "Transmission-line parameters",
        "Effective permittivity, characteristic impedance and propagation of CPW and microstrip lines.",
        ("qpdk.models.cpw", "sax.models.rf"),
    ),
    Category(
        "qubit-parameters",
        "Qubit parameters",
        "Conversions between circuit energies, capacitances and inductances, "
        "and unimon and gatemon spectra.",
        ("qpdk.models.qubit", "qpdk.models.unimon", "qpdk.models.gatemon"),
    ),
    Category(
        "perturbation",
        "Perturbation theory",
        "Transmon frequency and anharmonicity, dispersive shifts, Purcell decay, linewidths and dephasing.",
        ("qpdk.models.perturbation",),
    ),
    Category(
        "component-helpers",
        "Component helpers",
        "Closed-form estimates for resonators, couplers and inductors.",
        (
            "qpdk.models.resonator",
            "qpdk.models.couplers",
            "qpdk.models.inductor",
            "qpdk.models.esr",
            "qpdk.models.nanowire",
        ),
    ),
    Category(
        "jofet",
        "Graphene JoFET",
        "Gate-tunable normal resistance and critical current of a graphene Josephson "
        "field-effect transistor, its gate capacitance, the Stewart-McCumber "
        "parameter and the RSJ mean voltage.",
        ("qpdk.models.jofet",),
    ),
]

# Public SAX model catalog exposed by ``qpdk.models``.
catalog = {str(name): obj for name, obj in qpdk.models.models.items()}

# Collect all public functions/classes in qpdk.models
models = {
    name: getattr(qpdk.models, name)
    for name in qpdk.models.__all__
    if name not in skip_autodoc and callable(getattr(qpdk.models, name, None))
}
sax_model_names = set(catalog) & set(models)


def _open_store() -> None:
    """Open the gdsfactory 10 project store so cell declarations are visible."""
    gf.open_store(gf.store_path())


def _native_model_declarations() -> list[object]:
    """Return gdsfactory 10 native ``@gf.model`` declarations."""
    return list(gf.models())


def _pdk_cell_factories() -> dict[str, object]:
    """Return cell factories from the QPDK PDK registry keyed by qualified name."""
    factories: dict[str, object] = {}
    for name in sorted(PDK.cells):
        with contextlib.suppress(Exception):
            factories[str(name)] = PDK.cells[name]
    return factories


def _find_cell_factory(
    cell_ref: object, factories: Mapping[str, object]
) -> object | None:
    """Resolve a qualified cell name or unique leaf name to its factory."""
    if not isinstance(cell_ref, str) or not cell_ref:
        return None
    if cell_ref in factories:
        return factories[cell_ref]
    leaf = cell_ref.rsplit(".", 1)[-1]
    matches = [
        factory
        for name, factory in factories.items()
        if name.rsplit(".", 1)[-1] == leaf
    ]
    return matches[0] if len(matches) == 1 else None


def _symbol_filename(symbol: object) -> str | None:
    """Resolve symbol metadata to a packaged ``qpdk.symbols`` SVG filename."""
    if not isinstance(symbol, str) or not symbol.strip():
        return None
    name = symbol.strip().replace("\\", "/")
    if ":" in name:
        package, _, resource = name.partition(":")
        if package.replace("/", ".") != symbol_package:
            return None
        name = resource
    for prefix in (f"{symbol_package}/", "qpdk/symbols/", "symbols/"):
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    filename = Path(name).name
    if not filename.endswith(".svg"):
        filename = f"{filename}.svg"
    if (files(symbol_package) / filename).is_file():
        return filename
    return None


def _cell_symbols(factories: Mapping[str, object]) -> dict[str, set[str]]:
    """Map exact cell leaf names to packaged SVG symbols declared by factories."""
    by_name: defaultdict[str, set[str]] = defaultdict(set)
    for qualified_name, factory in factories.items():
        filename = _symbol_filename(getattr(factory, "symbol", None))
        if filename is not None:
            by_name[qualified_name.rsplit(".", 1)[-1]].add(filename)
    return dict(by_name)


def _qualified_model_name(func: object) -> str | None:
    """Return the qualified name a model function declares, when available."""
    model_name = getattr(func, "model_name", None)
    if isinstance(model_name, str) and model_name:
        return model_name
    module = getattr(func, "__module__", None)
    qualname = getattr(func, "__qualname__", None)
    if isinstance(module, str) and isinstance(qualname, str):
        return f"{module}.{qualname}"
    return None


def _model_declaration_names(declaration: object) -> set[str]:
    """Return SAX model names a native declaration identifies exactly."""
    names: set[str] = set()
    func = getattr(declaration, "func", None)
    if func is not None:
        names.update(name for name, model in catalog.items() if model is func)
    declared_name = getattr(declaration, "name", None)
    if isinstance(declared_name, str) and declared_name:
        if declared_name in sax_model_names:
            names.add(declared_name)
        names.update(
            name
            for name in sax_model_names
            if _qualified_model_name(catalog[name]) == declared_name
        )
    return names & sax_model_names


def _stage_symbol(filename: str) -> None:
    """Copy a symbol into ``symbol_dir`` as a light and a ``_dark`` variant.

    The docs theme extension pairs ``<stem>.svg`` with ``<stem>_dark.svg`` and
    shows whichever matches the page theme, so each copy gets one fixed ink.

    Raises:
        ValueError: If the artwork has no ``prefers-color-scheme`` block.
    """
    svg = (files(symbol_package) / filename).read_text(encoding="utf-8")
    match = symbol_dark_query.search(svg)
    if match is None:
        raise ValueError(f"{filename}: no prefers-color-scheme:dark block to split")
    light = svg.replace(match.group(0), "</style>")
    dark = light.replace("</style>", f"{match.group(1)}</style>")
    stem = filename.removesuffix(".svg")
    (symbol_dir / filename).write_text(light, encoding="utf-8")
    (symbol_dir / f"{stem}_dark.svg").write_text(dark, encoding="utf-8")


def _record_symbol(
    symbols: defaultdict[str, set[str]],
    staged: set[str],
    model_names: set[str],
    filename: str | None,
) -> None:
    """Stage a symbol file and attach it to the given model names."""
    if filename is None or not model_names:
        return
    if filename not in staged:
        _stage_symbol(filename)
        staged.add(filename)
    path = f"_generated/symbols/{filename}"
    for name in model_names:
        symbols[name].add(path)


def _model_symbols() -> dict[str, list[str]]:
    """Map each SAX model to the schematic symbols GDSFactory+ draws for it.

    Native attributes carry the association: a ``symbol`` or ``model_symbol``
    attribute on the model function, a ``@gf.model`` declaration's ``symbol``
    or its listed ``cells``, and a cell whose declared leaf name equals the
    model name. Only packaged QPDK artwork is staged into ``symbol_dir``.

    Returns:
        Model name to sorted symbol paths, relative to the docs source directory.
    """
    _open_store()
    shutil.rmtree(symbol_dir, ignore_errors=True)
    symbol_dir.mkdir(parents=True)
    symbols: defaultdict[str, set[str]] = defaultdict(set)
    staged: set[str] = set()
    factories = _pdk_cell_factories()
    cell_symbols = _cell_symbols(factories)
    for name in sorted(sax_model_names):
        model = catalog[name]
        for attr in ("symbol", "model_symbol"):
            filename = _symbol_filename(getattr(model, attr, None))
            _record_symbol(symbols, staged, {name}, filename)
        for filename in sorted(cell_symbols.get(name, ())):
            _record_symbol(symbols, staged, {name}, filename)
    for declaration in _native_model_declarations():
        names = _model_declaration_names(declaration)
        if not names:
            continue
        filename = _symbol_filename(getattr(declaration, "symbol", None))
        if filename is not None:
            _record_symbol(symbols, staged, names, filename)
            continue
        for cell_ref in getattr(declaration, "cells", ()) or ():
            factory = _find_cell_factory(cell_ref, factories)
            if factory is None:
                continue
            cell_symbol = _symbol_filename(getattr(factory, "symbol", None))
            _record_symbol(symbols, staged, names, cell_symbol)
    return {name: sorted(paths) for name, paths in symbols.items()}


def _assign(categories: list[Category], names: list[str], group: str) -> list[Category]:
    """Sort ``names`` into ``categories`` by module; unmatched ones go to "Other"."""
    by_module: dict[str, Category] = {
        module: category for category in categories for module in category.modules
    }
    other = Category(f"{group}-other", "Other", "", ())
    for name in sorted(names):
        module = getattr(models[name], "__module__", "")
        by_module.get(module, other).functions.append(name)
    if other.functions:
        warnings.warn(
            f"{other.functions} are not in any {group} category; "
            "add their module to a Category in .github/write_models.py",
            stacklevel=2,
        )
    return [c for c in [*categories, other] if c.functions]


sax_sections = _assign(
    sax_categories, [n for n in models if n in sax_model_names], "sax"
)
helper_sections = _assign(
    helper_categories, [n for n in models if n not in sax_model_names], "helpers"
)

# Setup Jinja2
env = Environment(loader=FileSystemLoader(template_dir), autoescape=select_autoescape())
template = env.get_template("models_static.rst.j2")

rendered = template.render(
    sections=[
        {
            "key": "sax",
            "title": "SAX models",
            "intro": "Frequency-domain models returning S-parameter dictionaries "
            "(:class:`sax.SDict`). Pass them to :func:`sax.circuit` to simulate "
            "netlists, or call them directly with a frequency array ``f``.",
            "categories": sax_sections,
        },
        {
            "key": "helpers",
            "title": "Helper functions",
            "intro": "Analytical formulas, parameter conversions and Hamiltonians "
            "used to build and design with the SAX models above.",
            "categories": helper_sections,
        },
    ],
    skip_plots=skip_plots,
    sax_models=sax_model_names,
    model_symbols=_model_symbols(),
)

with filepath_models.open("w", encoding="utf-8") as f:
    f.write(rendered)
