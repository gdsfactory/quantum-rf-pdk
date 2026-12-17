# QPDK gdsfactory 10 tests

The root `qpdk` package targets gdsfactory 10 directly. Cells live in `qpdk/cells/`, the layer map, stacks and
cross-sections in `qpdk/tech.py`, and simulation helpers in `qpdk/simulation/`. This directory holds the gdsfactory 10
migration tests.

Run the suite from this directory with the root lockfile and extras:

```sh
cd migration/gf10
uv run --project ../.. --locked --python 3.13 --extra models --extra fem pytest -q
```

The tests cover the public `qpdk` API, PDK cell and cross-section discovery, exported cell geometry and GDS parity with
`tests/gds_ref/`, circuit netlists and SAX, and FEM region extraction with lumped-port sheet checks. `integration.md`
lists the upcoming manual and external integration gates.

Open a store explicitly before exporting a cell so referenced child cells are included:

```python
import gdsfactory as gf
from qpdk import cells

gf.open_store(gf.store_path())
cells.straight_open().write_gds("straight_open.gds")
```

At this pinned version the automatic store can miss child references. Open the store before constructing and writing the
cell.

Optional dependencies that still require gdsfactory 9, including `gdsfactoryplus` and `gsim`, remain unavailable until
they support gdsfactory 10.
