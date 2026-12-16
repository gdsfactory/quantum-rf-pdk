# QPDK gdsfactory 10 migration slice

The repository root stays on gdsfactory 9. The gdsfactory 10 slice lives in `qpdk/_v10/` and is imported through the
public `qpdk` package.

Run the tests from this directory:

```sh
cd migration/gf10
uv run --locked pytest
```

Open a store explicitly before exporting a cell so referenced child cells are included:

```python
import gdsfactory as gf
from qpdk import cells

gf.open_store(gf.store_path())
cells.straight_open().write_gds("straight_open.gds")
```

At this pinned version the automatic store can miss child references. Open the store before constructing and writing the
cell.

## Preview wheel

`test-wheel.sh` builds the `qpdk` 0.4.4.dev10 preview wheel for gdsfactory 10. It stages only the manifest, `LICENSE`,
and the v10 package files (`__init__.py`, `_v10/`, `config.py`, `logger.py`, `singleton.py`, `layers.yaml`) in a
temporary directory, builds with `uv build --wheel`, installs the locked dependencies and the wheel into a fresh venv,
runs `uv pip check`, and checks imports, registered cells, and explicit-store GDS export with `python -I` outside the
repository.

```sh
cd migration/gf10
bash test-wheel.sh                     # temporary wheel, removed on exit
bash test-wheel.sh /path/to/wheel-out  # keep the wheel after checks pass
```

To build, keep, and install the wheel by hand:

```sh
cd migration/gf10
bash test-wheel.sh /path/to/wheel-out
uv export --locked --no-dev --no-emit-project --no-hashes -o /path/to/requirements.txt
uv venv /path/to/venv --python 3.13
uv pip install --python /path/to/venv/bin/python -r /path/to/requirements.txt /path/to/wheel-out/qpdk-0.4.4.dev10-py3-none-any.whl
```

The preview contains only the ported v10 slice: waveguide, termination, and plate capacitor cells plus basic layers and
cross-sections. It does not include the v9 cells, models, samples, or documentation. Root extras that need
`gdsfactory<10`, including `gsim` and `gdsfactoryplus`, are unavailable until those packages support gdsfactory 10. The
repository root stays on gdsfactory 9.
