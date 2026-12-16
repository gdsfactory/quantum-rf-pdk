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
