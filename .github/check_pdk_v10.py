#!/usr/bin/env python3
"""Validate QPDK structure and declarations for gdsfactory 10."""

from __future__ import annotations

import ast
import contextlib
import functools
import inspect
import json
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
_ARGS_SECTION = re.compile(r"^\s*Args:\s*$", re.MULTILINE)
_CELL_DECORATORS = {"cell", "vcell", "schematic_cell"}
_XSECTION_DECORATORS = {"xsection"}


def _package_name(root: Path) -> str:
    """Return the importable package directory name under ``root``.

    Args:
        root: Repository root to inspect.

    Returns:
        The package name used for imports and PDK prefix checks.
    """
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
            name = data.get("project", {}).get("name")
            if isinstance(name, str):
                normalized = name.replace("-", "_")
                if (root / normalized / "__init__.py").is_file():
                    return normalized
        except (OSError, tomllib.TOMLDecodeError):
            pass
    if (root / "qpdk" / "__init__.py").is_file():
        return "qpdk"
    skipped = {"tests", "docs", "notebooks", "migration"}
    for path in sorted(root.iterdir()):
        if (
            path.is_dir()
            and not path.name.startswith(".")
            and path.name not in skipped
            and (path / "__init__.py").is_file()
        ):
            return path.name
    return "qpdk"


def _aliases(tree: ast.Module) -> dict[str, str]:
    """Build a map from local import names to qualified module paths.

    Args:
        tree: Parsed module AST.

    Returns:
        Mapping of local identifiers to import paths.
    """
    aliases: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom):
            prefix = "." * node.level + (node.module or "")
            for alias in node.names:
                if alias.name != "*":
                    aliases[alias.asname or alias.name] = (
                        f"{prefix}.{alias.name}".strip(".")
                    )
    return aliases


def _is_gdsfactory_name(name: str, aliases: dict[str, str]) -> bool:
    """Return whether a name resolves to a gdsfactory module or attribute.

    Args:
        name: Local identifier to resolve.
        aliases: Import alias map.

    Returns:
        True when the identifier comes from gdsfactory.
    """
    resolved = aliases.get(name, name)
    return (
        name in {"gf", "gdsfactory"}
        or resolved == "gdsfactory"
        or resolved.startswith("gdsfactory.")
    )


def _decorator_kind(decorator: ast.expr, aliases: dict[str, str]) -> str | None:
    """Identify a gdsfactory cell or cross-section decorator.

    Args:
        decorator: Decorator AST node.
        aliases: Import alias map.

    Returns:
        ``"cell"``, ``"xsection"`` or ``None``.
    """
    node = decorator.func if isinstance(decorator, ast.Call) else decorator
    if isinstance(node, ast.Attribute):
        if not isinstance(node.value, ast.Name):
            return None
        if not _is_gdsfactory_name(node.value.id, aliases):
            return None
        if node.attr in _CELL_DECORATORS:
            return "cell"
        if node.attr in _XSECTION_DECORATORS:
            return "xsection"
        return None
    if isinstance(node, ast.Name):
        resolved = aliases.get(node.id, node.id)
        leaf = resolved.rsplit(".", 1)[-1]
        if node.id in _CELL_DECORATORS or (
            resolved.startswith("gdsfactory") and leaf in _CELL_DECORATORS
        ):
            return "cell"
        if node.id in _XSECTION_DECORATORS or (
            resolved.startswith("gdsfactory") and leaf in _XSECTION_DECORATORS
        ):
            return "xsection"
    return None


def _decorator_name(decorator: ast.expr) -> str | None:
    """Return a literal factory name override from a decorator call.

    Args:
        decorator: Decorator AST node.

    Returns:
        The literal ``basename``/``name`` value, if any.
    """
    if not isinstance(decorator, ast.Call):
        return None
    for keyword in decorator.keywords:
        if (
            keyword.arg in {"basename", "name"}
            and isinstance(keyword.value, ast.Constant)
            and isinstance(keyword.value.value, str)
        ):
            return keyword.value.value
    return None


def _returns_component(annotation: ast.expr | None, aliases: dict[str, str]) -> bool:
    """Return whether an annotation names a gdsfactory Component.

    Args:
        annotation: Return or parameter annotation node.
        aliases: Import alias map.

    Returns:
        True when the annotation refers to a Component type.
    """
    if annotation is None:
        return False
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        return "Component" in annotation.value
    if isinstance(annotation, ast.Attribute):
        if "Component" not in annotation.attr or not isinstance(
            annotation.value, ast.Name
        ):
            return False
        return _is_gdsfactory_name(annotation.value.id, aliases)
    if isinstance(annotation, ast.Name):
        if "Component" not in annotation.id:
            return False
        return annotation.id in {"Component", "ComponentAllAngle"} or (
            "gdsfactory" in aliases.get(annotation.id, annotation.id)
        )
    return False


def _is_component_input(argument: ast.arg, aliases: dict[str, str]) -> bool:
    """Return whether a parameter is an input component for a helper.

    Args:
        argument: First function argument.
        aliases: Import alias map.

    Returns:
        True for component transformation helpers.
    """
    return argument.arg in {"component", "comp"} or _returns_component(
        argument.annotation, aliases
    )


def _function_params(node: ast.FunctionDef) -> tuple[list[str], list[str], list[str]]:
    """Return parameter names, required names and variadic names.

    Args:
        node: Function definition AST node.

    Returns:
        Tuple of names, required names and variadic parameters.
    """
    positional = [*node.args.posonlyargs, *node.args.args]
    flags = [False] * (len(positional) - len(node.args.defaults)) + [True] * len(
        node.args.defaults
    )
    names: list[str] = []
    required: list[str] = []
    for argument, has_default in zip(positional, flags, strict=True):
        if argument.arg in {"self", "cls"}:
            continue
        names.append(argument.arg)
        if not has_default:
            required.append(argument.arg)
    for argument, default in zip(
        node.args.kwonlyargs, node.args.kw_defaults, strict=True
    ):
        if argument.arg in {"self", "cls"}:
            continue
        names.append(argument.arg)
        if default is None:
            required.append(argument.arg)
    variadic: list[str] = []
    if node.args.vararg:
        variadic.append(f"*{node.args.vararg.arg}")
    if node.args.kwarg:
        variadic.append(f"**{node.args.kwarg.arg}")
    return names, required, variadic


def _parse(path: Path, display: str) -> tuple[ast.Module | None, str | None]:
    """Parse a Python file and return a formatted syntax error if needed.

    Args:
        path: File to parse.
        display: Relative path used in messages.

    Returns:
        Parsed module or an error string.
    """
    try:
        return ast.parse(path.read_text(encoding="utf-8"), filename=display), None
    except (OSError, SyntaxError) as exc:
        line = getattr(exc, "lineno", None)
        location = f"{display}:{line}" if line else display
        return None, f"{location}: could not parse Python file: {exc}"


def _defined_names(tree: ast.Module) -> set[str]:
    """Collect names defined or imported at module scope.

    Args:
        tree: Parsed module AST.

    Returns:
        Module-level names.
    """
    found: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            found.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            found.add(node.target.id)
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            found.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name != "*":
                    found.add(alias.asname or alias.name)
    return found


def _imported_modules(root: Path, init_path: Path) -> set[str]:
    """Return dotted module names imported by a package ``__init__.py``.

    Args:
        root: Repository root.
        init_path: Package initializer to inspect.

    Returns:
        Dotted module names referenced by imports.
    """
    tree, _ = _parse(init_path, init_path.relative_to(root).as_posix())
    if tree is None:
        return set()
    package_parts = list(init_path.relative_to(root).parent.parts)
    modules: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                base = (node.module or "").split(".") if node.module else []
            else:
                base = (
                    package_parts[: -(node.level - 1)]
                    if node.level > 1
                    else package_parts.copy()
                )
                if node.module:
                    base = [*base, *node.module.split(".")]
            module = ".".join(part for part in base if part)
            if module:
                modules.add(module)
            for alias in node.names:
                if alias.name != "*":
                    modules.add(f"{module}.{alias.name}" if module else alias.name)
    return modules


def _scan_tree(
    tree: ast.Module,
    display: str,
    module: str,
    aliases: dict[str, str],
    *,
    check_bare_components: bool,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Collect public factory definitions and structural errors in a module.

    Args:
        tree: Parsed module AST.
        display: Relative path used in messages.
        module: Dotted module name.
        aliases: Import alias map.
        check_bare_components: Whether to require @gf.cell on component helpers.

    Returns:
        Tuple of factory facts and error messages.
    """
    factories: list[dict[str, Any]] = []
    errors: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
            continue
        kinds = [
            kind
            for kind in (_decorator_kind(dec, aliases) for dec in node.decorator_list)
            if kind is not None
        ]
        kind = kinds[0] if kinds else None
        if kind is not None:
            override = None
            for decorator in node.decorator_list:
                if _decorator_kind(decorator, aliases) == kind:
                    override = _decorator_name(decorator)
            facts: dict[str, Any] = {
                "kind": kind,
                "path": display,
                "line": node.lineno,
                "module": module,
                "name": node.name,
                "qualified": f"{module}.{override or node.name}",
            }
            factories.append(facts)
            docstring = ast.get_docstring(node)
            names, required, variadic = _function_params(node)
            prefix = "@gf.cell" if kind == "cell" else "@gf.xsection"
            if docstring is None:
                errors.append(
                    f"{display}:{node.lineno} {prefix} function '{node.name}' missing docstring"
                )
            elif names and not _ARGS_SECTION.search(docstring):
                errors.append(
                    f"{display}:{node.lineno} {prefix} function '{node.name}' "
                    "docstring missing 'Args:' section"
                )
            errors.extend(
                f"{display}:{node.lineno} {prefix} function '{node.name}' "
                f"parameter '{parameter}' has no default"
                for parameter in required
            )
            if variadic:
                errors.append(
                    f"{display}:{node.lineno} {prefix} function '{node.name}' "
                    f"has variadic parameter(s) {', '.join(variadic)}"
                )
        elif check_bare_components and _returns_component(node.returns, aliases):
            positional = [*node.args.posonlyargs, *node.args.args]
            first = positional[0] if positional else None
            if first is not None and _is_component_input(first, aliases):
                continue
            errors.append(
                f"{display}:{node.lineno} function '{node.name}' returns Component "
                "but missing @gf.cell decorator"
            )
    return factories, errors


def _source_facts(
    root: Path, package: str
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    """Scan package sources for declarations and structural problems.

    Args:
        root: Repository root.
        package: Package directory name.

    Returns:
        Tuple of errors, expected cell factories and expected cross-sections.
    """
    errors: list[str] = []
    cells: list[dict[str, Any]] = []
    xsections: list[dict[str, Any]] = []
    pkg_dir = root / package

    tech_path = pkg_dir / "tech.py"
    if not tech_path.is_file():
        errors.append(f"{package}/tech.py: tech.py not found")
    else:
        display = tech_path.relative_to(root).as_posix()
        tree, error = _parse(tech_path, display)
        if error is not None:
            errors.append(error)
        elif tree is not None:
            defined = _defined_names(tree)
            errors.extend(
                f"{display}: required definition '{required}' not found"
                for required in ("LAYER", "LAYER_STACK", "LAYER_VIEWS")
                if required not in defined
            )
            aliases = _aliases(tree)
            found, found_errors = _scan_tree(
                tree,
                display,
                f"{package}.tech",
                aliases,
                check_bare_components=False,
            )
            errors.extend(found_errors)
            xsections = [item for item in found if item["kind"] == "xsection"]
            if "cross_sections" not in defined and not xsections:
                errors.append(
                    f"{display}: required cross-section declarations not found"
                )

    cells_dir = pkg_dir / "cells"
    cells_py = pkg_dir / "cells.py"
    module_files: set[Path] = set()
    if cells_dir.is_dir():
        init_path = cells_dir / "__init__.py"
        if not init_path.is_file():
            errors.append(
                f"{package}/cells/__init__.py: cells package initializer not found"
            )
        for path in sorted(cells_dir.rglob("*.py")):
            if path.name == "__init__.py":
                continue
            display = path.relative_to(root).as_posix()
            tree, error = _parse(path, display)
            if error is not None:
                errors.append(error)
                continue
            if tree is None:
                continue
            module = ".".join(path.relative_to(root).with_suffix("").parts)
            found, found_errors = _scan_tree(
                tree,
                display,
                module,
                _aliases(tree),
                check_bare_components=True,
            )
            errors.extend(found_errors)
            cell_facts = [item for item in found if item["kind"] == "cell"]
            if cell_facts:
                cells.extend(cell_facts)
            if cell_facts or not path.stem.startswith("_"):
                module_files.add(path)
        for path in sorted(module_files):
            target_dir = path.parent
            init_path = target_dir / "__init__.py"
            if init_path.is_file():
                imported = _imported_modules(root, init_path)
                module = ".".join(path.relative_to(root).with_suffix("").parts)
                if module not in imported:
                    errors.append(
                        f"{init_path.relative_to(root)}: cell module '{path.stem}' is "
                        f"not re-exported (missing import from .{path.stem})"
                    )
            while target_dir != cells_dir:
                child_package = target_dir
                parent_dir = target_dir.parent
                parent_init = parent_dir / "__init__.py"
                if parent_init.is_file():
                    imported = _imported_modules(root, parent_init)
                    dotted = ".".join(child_package.relative_to(root).parts)
                    if dotted not in imported:
                        errors.append(
                            f"{parent_init.relative_to(root)}: cell package "
                            f"'{child_package.name}' is not re-exported "
                            f"(missing import from .{child_package.name})"
                        )
                target_dir = parent_dir
    elif cells_py.is_file():
        display = cells_py.relative_to(root).as_posix()
        tree, error = _parse(cells_py, display)
        if error is not None:
            errors.append(error)
        elif tree is not None:
            found, found_errors = _scan_tree(
                tree,
                display,
                f"{package}.cells",
                _aliases(tree),
                check_bare_components=True,
            )
            errors.extend(found_errors)
            cells.extend(item for item in found if item["kind"] == "cell")
    else:
        errors.append(f"{package}: no cells module found (expected cells/ or cells.py)")

    return errors, cells, xsections


def _check_pdk_calls(root: Path, package: str, errors: list[str]) -> None:
    """Check that package files declare a configured Pdk() constructor.

    Args:
        root: Repository root.
        package: Package directory name.
        errors: Error list to append findings to.
    """
    pkg_dir = root / package
    candidates: list[Path] = []
    for name in ("__init__.py",):
        candidate = pkg_dir / name
        if candidate.is_file():
            candidates.append(candidate)
    candidates.extend(
        sorted(path for path in pkg_dir.glob("*.py") if path.name != "__init__.py")
    )
    pdk_dir = pkg_dir / "pdk"
    if pdk_dir.is_dir():
        candidates.extend(sorted(pdk_dir.rglob("*.py")))
    saw_pdk = False
    for path in candidates:
        display = path.relative_to(root).as_posix()
        tree, _ = _parse(path, display)
        if tree is None:
            continue
        aliases = _aliases(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_pdk = False
            if isinstance(func, ast.Name):
                resolved = aliases.get(func.id, func.id)
                is_pdk = func.id == "Pdk" or resolved.endswith(".Pdk")
            elif isinstance(func, ast.Attribute):
                is_pdk = func.attr == "Pdk"
            if not is_pdk:
                continue
            saw_pdk = True
            keywords = {
                keyword.arg for keyword in node.keywords if keyword.arg is not None
            }
            missing = sorted({"name", "prefix", "layers"} - keywords)
            if missing:
                errors.append(
                    f"{display}:{node.lineno} Pdk() missing required kwargs: {missing}"
                )
    if not saw_pdk:
        errors.append("No Pdk() constructor call found in any package file")


def _pair(value: Any) -> tuple[int, int]:
    """Return a concrete ``(layer, datatype)`` tuple from a layer value.

    Args:
        value: Layer specification value.

    Returns:
        Integer layer and datatype pair.

    Raises:
        ValueError: If the value is not a two-integer layer spec.
    """
    if isinstance(value, dict) and "layer" in value:
        value = value["layer"]
    if hasattr(value, "layer") and hasattr(value, "datatype"):
        return int(value.layer), int(value.datatype)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])
    raise ValueError(f"invalid layer specification: {value!r}")


def _layer_items(layer_map: Any) -> dict[str, tuple[int, int]]:
    """Return a flat mapping from a Runtime LayerMap object.

    Args:
        layer_map: gdsfactory LayerMap value.

    Returns:
        Mapping of layer names to ``(layer, datatype)`` pairs.

    Raises:
        ValueError: If the value does not expose a layer mapping.
    """
    if layer_map is None:
        raise ValueError("layer map is missing")
    items = getattr(layer_map, "items", None)
    if callable(items):
        pairs = items()
    else:
        pairs = []
        for entry in layer_map:
            pairs.append((str(entry), (entry.layer, entry.datatype)))
    if not isinstance(pairs, (list, tuple)):
        pairs = list(pairs)
    return {str(name): _pair(value) for name, value in pairs}


def _yaml_layers(path: Path) -> dict[str, tuple[int, int]]:
    """Read layers.yaml as a flat layer-name to tuple mapping.

    Args:
        path: Path to layers.yaml.

    Returns:
        Mapping of layer names to ``(layer, datatype)`` pairs.

    Raises:
        TypeError: If the YAML structure cannot supply layer mappings.
    """
    import yaml  # ruff: ignore[import-outside-top-level]

    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise TypeError("top level is not a mapping")
    view_root = document.get("LayerViews", document)
    if not isinstance(view_root, dict):
        raise TypeError("LayerViews is not a mapping")
    layers: dict[str, tuple[int, int]] = {}

    def visit(node: dict[str, Any]) -> None:
        """Collect nested layer entries from a LayerViews mapping.

        Args:
            node: Nested mapping to inspect.
        """
        for name, spec in node.items():
            if isinstance(spec, dict):
                if "layer" in spec and spec["layer"] is not None:
                    layers[str(name)] = _pair(spec["layer"])
                members = spec.get("group_members")
                if isinstance(members, dict):
                    visit(members)
                elif "layer" not in spec:
                    visit(spec)
            elif isinstance(spec, (list, tuple)) and len(spec) == 2:
                layers[str(name)] = _pair(spec)

    visit(view_root)
    return layers


def _compare_layer_maps(
    display: str,
    yaml_layers: dict[str, tuple[int, int]],
    layer_map: dict[str, tuple[int, int]],
    errors: list[str],
) -> None:
    """Report exact differences between layers.yaml and LayerMap.

    Args:
        display: Relative path used in messages.
        yaml_layers: Parsed layers.yaml mapping.
        layer_map: Runtime LayerMap mapping.
        errors: Error list to append findings to.
    """
    if yaml_layers == layer_map:
        return
    only_yaml = sorted(set(yaml_layers) - set(layer_map))
    only_code = sorted(set(layer_map) - set(yaml_layers))
    changed = [
        f"{name}: layers.yaml={yaml_layers[name]}, LayerMap={layer_map[name]}"
        for name in sorted(set(yaml_layers) & set(layer_map))
        if yaml_layers[name] != layer_map[name]
    ]
    if only_yaml:
        errors.append(
            f"{display}: layers in layers.yaml missing from LayerMap: {', '.join(only_yaml)}"
        )
    if only_code:
        errors.append(
            f"{display}: layers in LayerMap missing from layers.yaml: {', '.join(only_code)}"
        )
    if changed:
        errors.append(
            f"{display}: layer mappings differ from LayerMap: {'; '.join(changed)}"
        )


def _factory_checks(factory: Any, label: str, errors: list[str]) -> None:
    """Validate one public factory's docs and configuration defaults.

    Args:
        factory: Factory callable exposed by the PDK.
        label: Human-readable factory label.
        errors: Error list to append findings to.
    """
    if not callable(factory):
        errors.append(f"{label}: not callable")
        return
    base = factory.func if isinstance(factory, functools.partial) else factory
    docstring = inspect.getdoc(base) or ""
    if not docstring.strip():
        errors.append(f"{label}: missing docstring")
    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError) as exc:
        errors.append(f"{label}: cannot inspect signature ({exc})")
        return
    params = [
        parameter
        for name, parameter in signature.parameters.items()
        if name not in {"self", "cls"}
    ]
    concrete = [
        parameter
        for parameter in params
        if parameter.kind
        not in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
    ]
    if concrete and not _ARGS_SECTION.search(docstring):
        errors.append(f"{label}: docstring missing 'Args:' section")
    required = [
        parameter.name
        for parameter in concrete
        if parameter.default is inspect.Parameter.empty
    ]
    if required:
        errors.append(f"{label}: parameters missing defaults: {', '.join(required)}")
    variadic = [
        ("*" if parameter.kind is inspect.Parameter.VAR_POSITIONAL else "**")
        + parameter.name
        for parameter in params
        if parameter.kind
        in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
    ]
    if variadic:
        errors.append(
            f"{label}: variadic parameters are not allowed: {', '.join(variadic)}"
        )


def _check_registry(
    kind: str,
    view_name: str,
    expected: list[dict[str, Any]],
    module: Any,
    module_label: str,
    definitions: set[tuple[str, str]],
    pdk: Any,
    errors: list[str],
) -> None:
    """Check expected declarations and PDK registry coverage.

    Args:
        kind: Store declaration kind, ``cell`` or ``xsection``.
        view_name: PDK attribute name holding the registry view.
        expected: Expected public factory facts.
        module: Package module that should export the factories.
        module_label: Dotted name of that module.
        definitions: Clean store definitions as ``(name, kind)`` pairs.
        pdk: Configured PDK object.
        errors: Error list to append findings to.
    """
    view = getattr(pdk, view_name, None)
    names: set[str] = set()
    if view is not None:
        try:
            names = set(view)
        except Exception as exc:  # pragma: no cover - defensive around extension type
            errors.append(f"PDK.{view_name} cannot be iterated: {exc}")
    checked: set[str] = set()
    for info in expected:
        qualified = info["qualified"]
        name = info["name"]
        location = f"{info['path']}:{info['line']}"
        checked.add(qualified)
        if (qualified, kind) not in definitions:
            errors.append(
                f"{location}: {kind} factory '{qualified}' is not declared on a clean store"
            )
        if qualified not in names:
            errors.append(
                f"PDK.{view_name} missing declared {kind} factory '{qualified}'"
            )
            continue
        try:
            factory = view[qualified]
        except Exception as exc:
            errors.append(f"PDK.{view_name}['{qualified}'] cannot be resolved: {exc}")
            continue
        source = getattr(module, name, None) if module is not None else None
        if source is None:
            errors.append(f"{module_label} does not export '{name}'")
        elif source is not factory:
            errors.append(
                f"PDK.{view_name}['{qualified}'] is not {module_label}.{name}"
            )
        _factory_checks(factory, f"{qualified} ({location})", errors)
    for qualified in sorted(names - checked):
        if not qualified.startswith(f"{getattr(pdk, 'prefix', '')}."):
            continue
        missing = object()
        factory = missing
        with contextlib.suppress(Exception):
            factory = view[qualified]
        if factory is missing:
            continue
        _factory_checks(factory, qualified, errors)


def _runtime_checks(gf: Any, qpdk: Any, request: dict[str, Any]) -> list[str]:
    """Validate clean-store declarations, layers and PDK configuration.

    Args:
        gf: Imported gdsfactory module.
        qpdk: Imported QPDK package.
        request: Runtime check request data.

    Returns:
        List of runtime error messages.
    """
    import importlib  # ruff: ignore[import-outside-top-level]

    errors: list[str] = []
    root = Path(request["root"]).resolve()
    package = request["package"]
    expected_cells = request.get("cells", [])
    expected_xsections = request.get("xsections", [])

    with contextlib.suppress(Exception):
        module_path = Path(qpdk.__file__).resolve()
        if not module_path.is_relative_to(root):
            errors.append(f"imported {package} from {module_path}, outside {root}")

    tech_module = None
    cells_module = None
    try:
        tech_module = importlib.import_module(f"{package}.tech")
    except Exception as exc:
        errors.append(f"cannot import {package}.tech: {type(exc).__name__}: {exc}")
    try:
        cells_module = importlib.import_module(f"{package}.cells")
    except Exception as exc:
        errors.append(f"cannot import {package}.cells: {type(exc).__name__}: {exc}")

    layer_map: dict[str, tuple[int, int]] = {}
    layer_map_ok = False
    if tech_module is not None:
        errors.extend(
            f"{package}/tech.py: runtime declaration '{name}' is missing"
            for name in ("LAYER", "LAYER_STACK", "LAYER_VIEWS")
            if getattr(tech_module, name, None) is None
        )
        try:
            layer_map = _layer_items(getattr(tech_module, "LAYER", None))
            layer_map_ok = True
        except Exception as exc:
            errors.append(f"{package}/tech.py: invalid LAYER LayerMap: {exc}")

    yaml_path = root / package / "layers.yaml"
    yaml_display = f"{package}/layers.yaml"
    if not yaml_path.is_file():
        errors.append(f"{yaml_display}: file not found")
    elif layer_map_ok:
        try:
            yaml_map = _yaml_layers(yaml_path)
        except Exception as exc:
            errors.append(f"{yaml_display}: {type(exc).__name__}: {exc}")
        else:
            _compare_layer_maps(yaml_display, yaml_map, layer_map, errors)

    pdk = getattr(qpdk, "PDK", None)
    if pdk is None:
        errors.append("No Pdk() constructor call found in package (no PDK object)")
        return errors
    if not isinstance(pdk, gf.Pdk):
        errors.append("PDK is not a gdsfactory.Pdk instance")
    if getattr(pdk, "name", None) != package:
        errors.append(f"PDK.name={getattr(pdk, 'name', None)!r}, expected {package!r}")
    if getattr(pdk, "prefix", None) != package:
        errors.append(
            f"PDK.prefix={getattr(pdk, 'prefix', None)!r}, expected {package!r}"
        )

    try:
        pdk_layers = _layer_items(getattr(pdk, "layers", None))
    except Exception as exc:
        errors.append(f"PDK.layers does not expose a LayerMap: {exc}")
    else:
        if layer_map_ok and pdk_layers != layer_map:
            errors.append("PDK.layers does not match tech.LAYER")

    layer_stack = getattr(pdk, "layer_stack", None)
    if layer_stack is not None and tech_module is not None:
        with contextlib.suppress(Exception):
            stack_type = gf.technology.LayerStack
            declared_stacks = {
                name: value
                for name, value in vars(tech_module).items()
                if isinstance(value, stack_type)
            }
            if declared_stacks and not any(
                layer_stack is stack for stack in declared_stacks.values()
            ):
                errors.append("PDK.layer_stack is not a LayerStack declared in tech.py")

    for attr in ("cells", "cross_sections"):
        view = getattr(pdk, attr, None)
        if not hasattr(view, "prefix"):
            errors.append(
                f"PDK.{attr} must be a store declaration view, not a static mapping"
            )
        elif getattr(view, "prefix", None) != getattr(pdk, "prefix", None):
            errors.append(
                f"PDK.{attr} is bound to prefix {getattr(view, 'prefix', None)!r}, "
                f"expected {getattr(pdk, 'prefix', None)!r}"
            )

    definitions: set[tuple[str, str]] = set()
    try:
        definitions = {tuple(item) for item in gf.definitions()}
    except Exception as exc:
        errors.append(f"cannot read store definitions: {type(exc).__name__}: {exc}")

    _check_registry(
        "cell",
        "cells",
        expected_cells,
        cells_module,
        f"{package}.cells",
        definitions,
        pdk,
        errors,
    )
    _check_registry(
        "xsection",
        "cross_sections",
        expected_xsections,
        tech_module,
        f"{package}.tech",
        definitions,
        pdk,
        errors,
    )
    return errors


def _cleanup_probe(gf: Any, store_dir: str | None) -> None:
    """Flush and remove the temporary gdsfactory store used by the probe."""
    if gf is not None:
        with contextlib.suppress(Exception):
            gf._flush()
    if store_dir is not None:
        shutil.rmtree(store_dir, ignore_errors=True)


def _load_probe_package(gf: Any, store_dir: str, request: dict[str, Any]) -> Any:
    """Open the temporary store and import the package under test."""
    gf.open_store(str(Path(store_dir) / "store.gdsf"))
    root = Path(request["root"]).resolve()
    sys.path.insert(0, str(root))
    import importlib  # ruff: ignore[import-outside-top-level]

    return importlib.import_module(request["package"])


def _open_probe(request_path: Path) -> tuple[Any, str, dict[str, Any], Any]:
    """Open a fresh temporary store and import the package named in the request.

    Args:
        request_path: JSON request file with root, package and expected factories.

    Returns:
        Tuple of gdsfactory module, temporary store directory, request data, and
        imported package module.

    Raises:
        RuntimeError: If gdsfactory lacks the v10 store API.
    """
    request = json.loads(request_path.read_text(encoding="utf-8"))
    import gdsfactory as gf  # ruff: ignore[import-outside-top-level]

    if not hasattr(gf, "open_store"):
        raise RuntimeError("gdsfactory 10 store API is required (missing open_store)")
    store_dir = tempfile.mkdtemp(prefix="qpdk-v10-check-")
    try:
        qpdk = _load_probe_package(gf, store_dir, request)
    except Exception:
        _cleanup_probe(gf, store_dir)
        raise
    return gf, store_dir, request, qpdk


def _probe(request_path: Path, result_path: Path) -> int:
    """Run runtime checks against a fresh temporary store.

    Args:
        request_path: JSON request file with root, package and expected factories.
        result_path: JSON file to write runtime errors to.

    Returns:
        0 when the checks pass, 1 otherwise.
    """
    errors: list[str] = []
    gf = None
    store_dir: str | None = None
    try:
        gf, store_dir, request, qpdk = _open_probe(request_path)
        errors.extend(_runtime_checks(gf, qpdk, request))
    except Exception as exc:
        errors.append(f"runtime check failed: {type(exc).__name__}: {exc}")
    finally:
        _cleanup_probe(gf, store_dir)
        result_path.write_text(json.dumps(errors), encoding="utf-8")
    return 1 if errors else 0


def _run_probe(
    root: Path,
    package: str,
    cells: list[dict[str, Any]],
    xsections: list[dict[str, Any]],
) -> list[str]:
    """Run the clean-store probe in a separate Python process.

    Args:
        root: Repository root.
        package: Package directory name.
        cells: Expected cell factories.
        xsections: Expected cross-section factories.

    Returns:
        Runtime error messages.
    """
    request = {
        "root": str(root.resolve()),
        "package": package,
        "cells": cells,
        "xsections": xsections,
    }
    with tempfile.TemporaryDirectory(prefix="qpdk-v10-check-") as tmp:
        request_path = Path(tmp) / "request.json"
        result_path = Path(tmp) / "result.json"
        request_path.write_text(json.dumps(request), encoding="utf-8")
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--probe",
            str(request_path),
            str(result_path),
        ]
        try:
            process = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
                command,
                capture_output=True,
                check=False,
                cwd=str(root),
                shell=False,
                text=True,
            )
        except OSError as exc:
            return [f"runtime check failed: {exc}"]
        if result_path.is_file():
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except Exception as exc:
                return [f"runtime check result unreadable: {exc}"]
            if isinstance(result, list):
                return [str(item) for item in result]
        stderr_lines = process.stderr.strip().splitlines()
        stdout_lines = process.stdout.strip().splitlines()
        detail = (
            stderr_lines[-1]
            if stderr_lines
            else stdout_lines[-1]
            if stdout_lines
            else f"exit code {process.returncode}"
        )
        return [f"runtime check failed: {detail}"]


def main(root: Path | None = None) -> int:
    """Run all QPDK gdsfactory 10 structure checks.

    Args:
        root: Optional repository root; defaults to the checkout containing this script.

    Returns:
        0 when all checks pass, 1 otherwise.
    """
    target_root = Path(root).resolve() if root is not None else ROOT.resolve()
    package = _package_name(target_root)
    errors, cells, xsections = _source_facts(target_root, package)
    _check_pdk_calls(target_root, package, errors)
    errors.extend(_run_probe(target_root, package, cells, xsections))
    for error in errors:
        sys.stderr.write(f"{error}\n")
    return 1 if errors else 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--probe":
        if len(sys.argv) != 4:
            sys.stderr.write("usage: check_pdk_v10.py --probe REQUEST RESULT\n")
            raise SystemExit(2)
        raise SystemExit(_probe(Path(sys.argv[2]), Path(sys.argv[3])))
    cli_root = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    raise SystemExit(main(cli_root))
