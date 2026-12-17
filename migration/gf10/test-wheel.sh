#!/usr/bin/env bash
# Build and install the gdsfactory 10 preview wheel from a minimal staging tree.
set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)"
OUTPUT_DIR="${1:-}"
if [ -n "$OUTPUT_DIR" ]; then
  mkdir -p "$OUTPUT_DIR"
  OUTPUT_DIR="$(CDPATH= cd -- "$OUTPUT_DIR" && pwd)"
fi

STAGING="$(mktemp -d)"
trap 'rm -rf "$STAGING"' EXIT

mkdir -p "$STAGING/qpdk" "$STAGING/dist" "$STAGING/work"
cp "$SCRIPT_DIR/pyproject.toml" "$STAGING/pyproject.toml"
cp "$REPO_ROOT/LICENSE" "$STAGING/LICENSE"
cp "$REPO_ROOT/qpdk/__init__.py" \
  "$REPO_ROOT/qpdk/config.py" \
  "$REPO_ROOT/qpdk/logger.py" \
  "$REPO_ROOT/qpdk/singleton.py" \
  "$REPO_ROOT/qpdk/layers.yaml" \
  "$STAGING/qpdk/"
cp -R "$REPO_ROOT/qpdk/_v10" "$STAGING/qpdk/_v10"
cp "$REPO_ROOT/qpdk/helper.py" \
  "$REPO_ROOT/qpdk/hyperbolic.py" \
  "$STAGING/qpdk/"
mkdir -p "$STAGING/qpdk/simulation"
cp "$REPO_ROOT/qpdk/simulation/__init__.py" \
  "$REPO_ROOT/qpdk/simulation/layout.py" \
  "$STAGING/qpdk/simulation/"
cp -R "$REPO_ROOT/qpdk/models" "$STAGING/qpdk/models"
rm -rf "$STAGING/qpdk/models/datasets/recipes"
find "$STAGING/qpdk" -type d \
  \( -name '__pycache__' -o -name '.pytest_cache' -o -name '.cache' \) \
  -exec rm -rf {} +

(cd "$STAGING" && uv build --wheel --out-dir "$STAGING/dist")
WHEEL="$(find "$STAGING/dist" -maxdepth 1 -name 'qpdk-*.whl' -print -quit)"
if [ -z "$WHEEL" ]; then
  echo "no wheel produced" >&2
  exit 1
fi

REQUIREMENTS="$STAGING/requirements.txt"
(cd "$SCRIPT_DIR" && uv export --locked --no-dev --no-emit-project --no-hashes -o "$REQUIREMENTS")

MODELS_REQUIREMENTS="$STAGING/models-requirements.txt"
(cd "$SCRIPT_DIR" && uv export --locked --extra models --no-dev --no-emit-project --no-hashes -o "$MODELS_REQUIREMENTS")

VENV="$STAGING/venv"
uv venv "$VENV" --python 3.13 --quiet
uv pip install --python "$VENV/bin/python" --quiet -r "$REQUIREMENTS" "$WHEEL"
uv pip check --python "$VENV/bin/python"

cd "$STAGING/work"
"$VENV/bin/python" -I - <<'PY'
import sys
from importlib.metadata import version
from pathlib import Path

import gdsfactory as gf

import qpdk
from qpdk.simulation.layout import prepare_metal_layout

assert qpdk.__version__ == version("qpdk") == "0.4.4.dev10"
assert Path(qpdk.__file__).is_relative_to(Path(sys.prefix))
assert "straight" in qpdk.PDK.cells
assert "plate_capacitor_single" in qpdk.PDK.cells

work = Path.cwd()
gf.open_store(work / "store.gdsf")
straight = qpdk.PDK.cells["straight"](length=12.0)
capacitor = qpdk.PDK.cells["plate_capacitor_single"]()
# Explicit store is open before writing so child references are included.
straight_gds = straight.write_gds(work / "straight.gds")
capacitor_gds = capacitor.write_gds(work / "capacitor.gds")
assert Path(straight_gds).is_file()
assert Path(capacitor_gds).is_file()

read = gf.import_gds(straight_gds)
assert set(read.ports.names()) == {"o1", "o2"}
assert read.ports["o1"].width == 10.0

source = qpdk.PDK.cells["straight"](length=200.0)
prepared = prepare_metal_layout(source, margin_draw=50.0, name="cpw_metal")
assert prepared.name == "cpw_metal"
assert set(prepared.ports.names()) == {"o1", "o2"}
for port_name in source.ports.names():
    source_port = source.ports[port_name]
    prepared_port = prepared.ports[port_name]
    assert prepared_port.center == source_port.center
    assert prepared_port.width == source_port.width
    assert prepared_port.orientation == source_port.orientation
layers = {
    layer: polygons
    for layer, polygons in prepared.get_polygons(by="tuple").items()
    if polygons
}
assert set(layers) == {(1, 0)}
assert abs(prepared.area((1, 0)) - 34200.0) < 1e-6
((x0, y0), (x1, y1)) = prepared.bbox
assert abs(x0 + 50.0) < 1e-6
assert abs(y0 + 61.0) < 1e-6
assert abs(x1 - 250.0) < 1e-6
assert abs(y1 - 61.0) < 1e-6
PY

VENV_MODELS="$STAGING/venv-models"
uv venv "$VENV_MODELS" --python 3.13 --quiet
uv pip install --python "$VENV_MODELS/bin/python" --quiet \
  -r "$MODELS_REQUIREMENTS" "${WHEEL}[models]"
uv pip check --python "$VENV_MODELS/bin/python"

"$VENV_MODELS/bin/python" -I - <<'PY'
import sys
from pathlib import Path

import gdsfactory as gf
import jax.numpy as jnp
import polars
import sax

import qpdk
from qpdk._v10.circuit import get_circuit_netlist
from qpdk.models import models

assert Path(qpdk.__file__).is_relative_to(Path(sys.prefix))
assert polars.__version__
for name in (
    "coupler_straight",
    "open_2_port",
    "resonator_meander",
    "short",
    "straight",
    "resonator_coupled",
):
    assert callable(models[name])

gf.open_store(Path.cwd() / "models-store.gdsf")
netlist = {
    "instances": {
        "line": {"component": "straight", "settings": {"length": 10.0}}
    },
    "ports": {"o1": "line,o1", "o2": "line,o2"},
}
circuit, _ = sax.circuit(
    netlist, models=models, ignore_impossible_connections=False
)
result = circuit(f=jnp.array([5e9]))
assert set(sax.get_ports(result)) == {"o1", "o2"}
assert bool(jnp.isfinite(result["o2", "o1"]).all())

layout = qpdk.cells.quarter_wave_resonator_coupled()
extracted = get_circuit_netlist(layout)
expected_ports = {"coupling_o1", "coupling_o2", "resonator_o1"}
assert set(layout.ports.names()) == expected_ports
layout_circuit, _ = sax.circuit(
    extracted, models=models, ignore_impossible_connections=False
)
layout_result = layout_circuit(f=jnp.linspace(4e9, 10e9, 21))
assert set(sax.get_ports(layout_result)) == expected_ports
assert bool(
    jnp.isfinite(jnp.stack(list(layout_result.values()))).all()
)
PY

if [ -n "$OUTPUT_DIR" ]; then
  cp "$WHEEL" "$OUTPUT_DIR/"
fi
