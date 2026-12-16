# QPDK gdsfactory 10 migration slice

The repository root stays on gdsfactory 9. This directory holds the standalone gdsfactory 10 slice.

Run the tests from this directory:

```sh
cd migration/gf10
uv run --locked pytest
```

Open a store explicitly before exporting a cell so referenced child cells are included:

```python
import gdsfactory as gf
from qpdk_v10 import straight_open

gf.open_store(gf.store_path())
straight_open().write_gds("straight_open.gds")
```

At this pinned version the automatic store can miss child references. Open the store before constructing and writing the
cell.
