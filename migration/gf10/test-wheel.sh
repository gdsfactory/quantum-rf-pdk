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
  "$REPO_ROOT/qpdk/simulation/fem.py" \
  "$REPO_ROOT/qpdk/simulation/palace_run.py" \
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

FEM_REQUIREMENTS="$STAGING/fem-requirements.txt"
(cd "$SCRIPT_DIR" && uv export --locked --extra fem --no-dev --no-emit-project --no-hashes -o "$FEM_REQUIREMENTS")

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
from qpdk.simulation import FEM_LAYERS, to_fem_regions
from qpdk.simulation.layout import prepare_metal_layout

assert qpdk.__version__ == version("qpdk") == "0.4.4.dev10"
assert Path(qpdk.__file__).is_relative_to(Path(sys.prefix))
assert "straight" in qpdk.PDK.cells
assert "plate_capacitor_single" in qpdk.PDK.cells
assert callable(qpdk.helper.get_circuit_netlist)

work = Path.cwd()
gf.open_store(work / "store.gdsf")
straight = qpdk.PDK.cells["straight"](length=12.0)
capacitor = qpdk.PDK.cells["plate_capacitor_single"]()
open_straight = qpdk.cells.straight_open(length=15.0)
assert open_straight.ports["o2"].port_type == "placement"
open_netlist = qpdk.helper.get_circuit_netlist(open_straight)
assert set(open_netlist["ports"]) == {"o1"}
assert all(name.isidentifier() for name in open_netlist["instances"])
# Explicit store is open before writing so child references are included.
straight_gds = straight.write_gds(work / "straight.gds")
capacitor_gds = capacitor.write_gds(work / "capacitor.gds")
assert Path(straight_gds).is_file()
assert Path(capacitor_gds).is_file()

read = gf.import_gds(straight_gds)
assert set(read.ports.names()) == {"o1", "o2"}
assert read.ports["o1"].width == 10.0

extraction_input = gf.Component(name="fem_smoke")
extraction_ref = extraction_input << straight
extraction_input.add_ports(extraction_ref.ports)
extraction_input.add_polygon(
    [(-1.0, -15.0), (13.0, -15.0), (13.0, 15.0), (-1.0, 15.0)],
    layer=qpdk.LAYER.get_layer_tuple(qpdk.LAYER.SIM_AREA),
)
extracted = to_fem_regions(extraction_input)
assert set(extracted.get_polygons(by="tuple")) == set(FEM_LAYERS.values())
assert set(extracted.ports.names()) == {"o1", "o2"}
assert abs(extracted.area(FEM_LAYERS["SUPERCONDUCTOR"]) - 276.0) < 1e-6
assert abs(extracted.area(FEM_LAYERS["SUBSTRATE"]) - 420.0) < 1e-6
assert abs(
    extracted.area(FEM_LAYERS["VACUUM"])
    - extracted.area(FEM_LAYERS["SUBSTRATE"])
) < 1e-6
assert len(extracted.insts) == 0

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

VENV_FEM="$STAGING/venv-fem"
uv venv "$VENV_FEM" --python 3.13 --quiet
uv pip install --python "$VENV_FEM/bin/python" --quiet \
  -r "$FEM_REQUIREMENTS" "${WHEEL}[fem]"
uv pip check --python "$VENV_FEM/bin/python"

"$VENV_FEM/bin/python" -I - <<'PY'
from pathlib import Path

import gdsfactory as gf

import qpdk
from qpdk.simulation import FEM_LAYERS, to_fem_regions, verify_lumped_port_sheet

gf.open_store(Path.cwd() / "fem-store.gdsf")
length = 100.0
width = 10.0
gap = 6.0
cross_section = qpdk.cells.coplanar_waveguide(width=width, gap=gap)
layout = gf.Component(name="cpw_fem_smoke")
straight_ref = layout << qpdk.cells.straight(
    length=length, cross_section=cross_section
)
layout.add_ports(straight_ref.ports)
etch_layer = qpdk.LAYER.get_layer_tuple(qpdk.LAYER.M1_ETCH)
for x0 in (-2.0, length):
    for y0 in (width / 2, -(width / 2 + gap)):
        layout.add_polygon(
            [(x0, y0), (x0 + 2.0, y0), (x0 + 2.0, y0 + gap), (x0, y0 + gap)],
            layer=etch_layer,
        )
sim_layer = qpdk.LAYER.get_layer_tuple(qpdk.LAYER.SIM_AREA)
layout.add_polygon(
    [(-1.0, -24.0), (length + 1.0, -24.0), (length + 1.0, 24.0), (-1.0, 24.0)],
    layer=sim_layer,
)
layout.add_port(
    name="gap_sheet",
    center=(length / 2, (width + gap) / 2),
    width=4.0,
    orientation=90.0,
    layer=qpdk.LAYER.get_layer_tuple(qpdk.LAYER.M1_DRAW),
    port_type="electrical",
)
extracted = to_fem_regions(layout)
assert abs(extracted.area(FEM_LAYERS["SUPERCONDUCTOR"]) - 3672.0) < 1e-6
verify_lumped_port_sheet(extracted, "gap_sheet", gap)
try:
    verify_lumped_port_sheet(extracted, "gap_sheet", gap + 4.0)
except ValueError as error:
    assert "overlaps conductor" in str(error)
else:
    raise AssertionError("overlapping CPW slot sheet was accepted")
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
from qpdk.helper import get_circuit_netlist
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
