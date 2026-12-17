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
find "$STAGING/qpdk" -name '__pycache__' -type d -exec rm -rf {} +

(cd "$STAGING" && uv build --wheel --out-dir "$STAGING/dist")
WHEEL="$(find "$STAGING/dist" -maxdepth 1 -name 'qpdk-*.whl' -print -quit)"
if [ -z "$WHEEL" ]; then
  echo "no wheel produced" >&2
  exit 1
fi

REQUIREMENTS="$STAGING/requirements.txt"
(cd "$SCRIPT_DIR" && uv export --locked --no-dev --no-emit-project --no-hashes -o "$REQUIREMENTS")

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
PY

if [ -n "$OUTPUT_DIR" ]; then
  cp "$WHEEL" "$OUTPUT_DIR/"
fi
