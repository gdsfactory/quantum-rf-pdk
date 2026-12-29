"""Plan shards without loading a solver."""

from collections.abc import Mapping, Sequence
from itertools import islice, product
from math import prod


def _validate_grid(grid: Mapping[str, Sequence[float]]) -> None:
    """Reject empty grids and empty axes before planning."""
    if not grid or any(not len(values) for values in grid.values()):
        raise ValueError("Every grid axis must contain at least one value")


def chunk_points(
    grid: Mapping[str, Sequence[float]], *, chunk: int, chunks: int
) -> list[tuple[float, ...]]:
    """Select every ``chunks``-th point of a grid, starting at ``chunk``.

    Chunks step through the flattened Cartesian product instead of splitting
    one axis, so uneven grids give some chunks one point more than others.

    Returns:
        The points assigned to this chunk in grid order.
    """
    count_points(grid, chunk=chunk, chunks=chunks)
    return list(islice(product(*grid.values()), chunk, None, chunks))


def count_points(
    grid: Mapping[str, Sequence[float]],
    variants: Mapping[str, Sequence[str]] | None = None,
    *,
    chunk: int | None = None,
    chunks: int = 1,
) -> int:
    """Count the geometries a sweep selects from a grid and its variants.

    Validates the same planning rules as execution, including rejecting a
    chunked run with variants.

    Returns:
        The number of grid points and variant combinations, or the points in
        one chunk.

    Raises:
        ValueError: If the grid or a variant axis is empty, or the chunk plan
            is invalid or combined with variants.
    """
    if chunk is not None:
        if variants:
            raise ValueError("Chunked runs need a recipe without variants")
        _validate_grid(grid)
        total = prod(map(len, grid.values()))
        if not 0 <= chunk < chunks <= total:
            raise ValueError(f"Require 0 <= chunk < chunks <= {total}")
        return len(range(chunk, total, chunks))
    _validate_grid(grid)
    selections = variants or {}
    if any(not len(values) for values in selections.values()):
        raise ValueError("Every variant must contain at least one value")
    return prod(len(values) for values in grid.values()) * prod(
        len(values) for values in selections.values()
    )
