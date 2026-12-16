#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["pyyaml==6.0.3"]
# ///
"""Check that each sample schematic matches its pic.yml fallback."""

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from difflib import unified_diff
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).parents[1]
SAMPLE_DIR = ROOT / "qpdk/samples"


@dataclass(slots=True)
class Circuit:
    """Logical circuit shared by the schematic and layout sources."""

    instances: dict[str, dict[str, Any]]
    connections: set[frozenset[str]]
    ports: dict[str, str]


def _gfp_bin() -> Path:
    """Find the converter bundled in the GDSFactory+ VS Code extension."""
    executable = "gfp.exe" if os.name == "nt" else "gfp"
    candidates = (
        os.environ.get("GFP_BIN"),
        shutil.which("gfp"),
        ROOT / "build/gfp-vsix/bin" / executable,
    )
    for candidate in candidates:
        if candidate and (path := Path(candidate)).is_file():
            return path
    raise FileNotFoundError("gfp binary not found; run `just fetch-gfp` or set GFP_BIN")


def _terminal_spec(terminal: Any) -> str:
    """Return a port terminal as its canonical ``instance,port`` reference."""
    if isinstance(terminal, str):
        return terminal
    if isinstance(terminal, Mapping):
        return f"{terminal['instance']},{terminal['port']}"
    raise ValueError(f"unsupported terminal reference: {terminal!r}")


def _instance_parts(instance: Any) -> tuple[str, dict[str, Any]]:
    """Return an instance's leaf component name and merged settings."""
    specifications: list[Mapping[str, Any]] = []
    raw = instance
    while isinstance(raw, Mapping):
        specifications.append(raw)
        raw = raw.get("component")
    if raw is None:
        raise ValueError(f"instance has no component: {instance!r}")
    settings: dict[str, Any] = {}
    for specification in reversed(specifications):
        if isinstance(nested := specification.get("settings"), Mapping):
            settings.update(nested)
    return str(raw).rsplit(".", 1)[-1], settings


def _array_settings(array: Any) -> dict[str, Any] | None:
    """Return a non-scalar v10 array block, or None when absent or scalar."""
    if array is None:
        return None
    if not isinstance(array, Mapping):
        raise TypeError(f"array must be a mapping: {array!r}")
    normalized = {
        "columns": int(array.get("columns", 1)),
        "rows": int(array.get("rows", 1)),
        "column_pitch": float(array.get("column_pitch", 0.0)),
        "row_pitch": float(array.get("row_pitch", 0.0)),
    }
    if (
        normalized["columns"] == 1
        and normalized["rows"] == 1
        and not normalized["column_pitch"]
        and not normalized["row_pitch"]
    ):
        return None
    return normalized


def _circuit(document: dict[str, Any]) -> Circuit:
    """Reduce a schematic document to its shared circuit data."""
    instances = {}
    for name, instance in (document.get("instances") or {}).items():
        component, settings = _instance_parts(instance)
        # Mosaic groups have no layout instance in pic.yml.
        if component == "group":
            continue
        entry: dict[str, Any] = {"component": component, "settings": settings}
        if isinstance(instance, Mapping):
            if array := _array_settings(instance.get("array")):
                entry["array"] = array
            if instance.get("virtual"):
                entry["virtual"] = True
        instances[name] = entry

    connections = {
        frozenset((_terminal_spec(left), _terminal_spec(right)))
        for left, right in (document.get("connections") or {}).items()
    }
    for route in (document.get("routes") or {}).values():
        connections.update(
            frozenset((_terminal_spec(left), _terminal_spec(right)))
            for left, right in (route.get("links") or {}).items()
        )
    for net in document.get("nets") or []:
        if isinstance(net, Mapping) and net.get("p1") and net.get("p2"):
            connections.add(
                frozenset((_terminal_spec(net["p1"]), _terminal_spec(net["p2"])))
            )

    ports = {
        str(name): _terminal_spec(terminal)
        for name, terminal in (document.get("ports") or {}).items()
    }
    return Circuit(instances=instances, connections=connections, ports=ports)


def _converted_circuit(gfp_bin: Path, gsch_path: Path) -> Circuit:
    """Convert a gsch source to its logical pic.yml circuit."""
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [gfp_bin, "scm", "convert", gsch_path, "--to", "picyml"],
        check=True,
        capture_output=True,
        shell=False,
        text=True,
    )
    return _circuit(yaml.safe_load(result.stdout))


def _format(circuit: Circuit) -> list[str]:
    """Format a circuit for a stable diff."""
    document = asdict(circuit)
    document["connections"] = sorted(
        sorted(connection) for connection in circuit.connections
    )
    return json.dumps(document, indent=2, sort_keys=True).splitlines(keepends=True)


def main() -> int:
    """Compare every checked-in schematic source pair."""
    gfp_bin = _gfp_bin()
    gsch_paths = {path.stem: path for path in SAMPLE_DIR.glob("*.gsch")}
    yaml_paths = {
        path.name.removesuffix(".pic.yml"): path
        for path in SAMPLE_DIR.glob("*.pic.yml")
    }
    if missing := sorted(gsch_paths.keys() ^ yaml_paths.keys()):
        sys.stderr.write(f"missing .gsch/.pic.yml pair for: {', '.join(missing)}\n")
        return 1

    failed = False
    for stem, gsch_path in sorted(gsch_paths.items()):
        converted = _converted_circuit(gfp_bin, gsch_path)
        checked_in = _circuit(yaml.safe_load(yaml_paths[stem].read_text()))
        if converted != checked_in:
            failed = True
            sys.stderr.writelines(
                unified_diff(
                    _format(converted),
                    _format(checked_in),
                    fromfile=f"{stem}.gsch (converted)",
                    tofile=f"{stem}.pic.yml",
                )
            )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
