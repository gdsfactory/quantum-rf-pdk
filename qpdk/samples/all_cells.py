# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = [
#   "qpdk @ git+https://github.com/gdsfactory/quantum-rf-pdk.git",
# ]
# ///

"""Component that instantiates and displays all available cells in the PDK.

This module provides a component that creates an efficient layout containing all cells
available in qpdk.PDK.cells. This is useful for:
- Quick visualization of all available components
- Running cell-level DRC checks on all cells simultaneously
- Documentation and reference purposes
"""

from __future__ import annotations

import inspect
import warnings

import gdsfactory as gf
from gdsfactory.component import Component, Instance
from gdsfactory.pack import TextFunction
from gdsfactory.typings import Anchor


@gf.cell
def all_cells(
    spacing: float = 200.0,
    aspect_ratio: tuple[float, float] = (1.0, 1.0),
    max_size: tuple[float | None, float | None] = (None, None),
    sort_by_area: bool = True,
    density: float = 1.1,
    precision: float = 0.01,
    text: TextFunction | None = None,
    text_prefix: str = "",
    text_mirror: bool = False,
    text_rotation: int = 0,
    text_offsets: tuple[tuple[float, float], ...] = ((0.0, 0.0),),
    text_anchors: tuple[Anchor, ...] = ("cc",),
    name_prefix: str | None = None,
    rotation: int = 0,
    h_mirror: bool = False,
    v_mirror: bool = False,
    add_ports_prefix: bool = True,
    add_ports_suffix: bool = False,
    csvpath: str | None = None,
) -> Component:
    """Create a component containing all cells from qpdk.PDK.cells.

    Instantiates and arranges all available cells efficiently. Cells that
    fail to instantiate are skipped with a warning message.

    Args:
        spacing: Spacing between cells in micrometers (default: 200.0).
        aspect_ratio: Target width-to-height ratio of each packed bin.
        max_size: Maximum bin size in micrometers. Defaults to ``(None, None)``
            so packing is unconstrained in both dimensions.
        sort_by_area: Whether to pack larger cells first.
        density: Packing growth step; must be at least 1.01.
        precision: Grid precision in micrometers for packing.
        text: Optional text factory called with each label string.
        text_prefix: Prefix for generated text labels.
        text_mirror: Whether to mirror text labels.
        text_rotation: Text label rotation in degrees.
        text_offsets: Offsets of text labels from their anchors in micrometers.
        text_anchors: Anchor positions on each cell for text labels.
        name_prefix: Optional prefix for generated cell names.
        rotation: Rotation in degrees applied to packed cells.
        h_mirror: Whether to mirror packed cells horizontally.
        v_mirror: Whether to mirror packed cells vertically.
        add_ports_prefix: Whether to prefix packed-cell port names with the cell index.
        add_ports_suffix: Whether to suffix packed-cell port names with the cell index.
        csvpath: Optional CSV path to save or reuse the packing layout.

    Returns:
        Component containing all successfully instantiated cells.

    Example:
        >>> import qpdk
        >>> c = qpdk.cells.all_cells()
        >>> c.show()  # Display all cells in KLayout
    """
    from qpdk import PDK  # ruff: ignore[import-outside-top-level]

    def _is_qpdk_cell(cell_func: object) -> bool:
        """Return whether a cell factory is defined under qpdk.cells."""
        wrapped = getattr(cell_func, "func", cell_func)
        module_name = getattr(wrapped, "__module__", "")
        return module_name.startswith("qpdk.cells")

    # Get only QPDK cell names, excluding all_cells itself to avoid recursion.
    # PDK.cells can include imported factories from external modules.
    cell_names = sorted(
        name
        for name, cell_func in PDK.cells.items()
        if name.rsplit(".", 1)[-1] != "all_cells" and _is_qpdk_cell(cell_func)
    )

    cells = []

    for name in cell_names:
        cell_func = PDK.cells[name]
        sig = inspect.signature(cell_func)
        required_params = [
            p
            for p in sig.parameters.values()
            if p.default == inspect.Parameter.empty
            and p.kind
            not in {inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL}
        ]

        if required_params:
            warnings.warn(
                f"Skipping cell '{name}': requires arguments {[p.name for p in required_params]}",
                UserWarning,
                stacklevel=2,
            )
            continue

        try:
            cell = cell_func()
            if cell is None:
                continue

            if isinstance(cell, Instance):
                wrapped = Component(name=f"{name.rsplit('.', 1)[-1]}_wrap")
                columns, rows, column_pitch, row_pitch = cell.array
                wrapped.add_ref(
                    cell.cell,
                    x=cell.origin[0],
                    y=cell.origin[1],
                    angle=cell.angle,
                    reflection=cell.mirrored,
                    columns=columns,
                    rows=rows,
                    column_pitch=column_pitch,
                    row_pitch=row_pitch,
                )
                cell = wrapped
            elif not isinstance(cell, Component):
                warnings.warn(
                    f"Skipping cell '{name}': unsupported return type {type(cell).__name__}",
                    UserWarning,
                    stacklevel=2,
                )
                continue

            cells.append(cell)

        except Exception as e:
            warnings.warn(
                f"Failed to instantiate cell '{name}': {e}",
                UserWarning,
                stacklevel=2,
            )

    if not cells:
        return Component("empty_all_cells")

    bins = gf.pack(
        cells,
        spacing=spacing,
        aspect_ratio=aspect_ratio,
        max_size=max_size,
        sort_by_area=sort_by_area,
        density=density,
        precision=precision,
        text=text,
        text_prefix=text_prefix,
        text_mirror=text_mirror,
        text_rotation=text_rotation,
        text_offsets=text_offsets,
        text_anchors=text_anchors,
        name_prefix=name_prefix,
        rotation=rotation,
        h_mirror=h_mirror,
        v_mirror=v_mirror,
        add_ports_prefix=add_ports_prefix,
        add_ports_suffix=add_ports_suffix,
        csvpath=csvpath,
    )

    if not bins:
        return Component("empty_packed_all_cells")

    if len(bins) > 1:
        warnings.warn(
            f"Packed cells resulted in {len(bins)} bins. Returning only the first one.",
            UserWarning,
            stacklevel=2,
        )

    return bins[0]


__all__ = ["all_cells"]

if __name__ == "__main__":
    from qpdk import PDK

    PDK.activate()
    c = all_cells()
    c.show()
