"""Grade the fixed CPW pair's tetrahedra on either side of the metal edges."""

from itertools import combinations
from pathlib import Path

type Element = tuple[int, ...]
type Point = tuple[float, ...]


def _layer(
    nodes: dict[int, Point],
    elements: list[Element],
    length: int,
    side: str,
) -> list[Element]:
    """Split each ray from a longitudinal edge at one third of its length."""
    edges = (-11, -5, 5, 11, 19, 25, 35, 41)
    seam = {
        tag
        for tag, (_, y, z) in nodes.items()
        if abs(z - 300) < 1e-8 and any(abs(y - v) < 1e-8 for v in edges)
    }
    # Keep a buffer beyond the 5 um launch sheets.
    interior = {tag for tag in seam if 6 < nodes[tag][0] < length - 6}

    def include(tag: int) -> bool:
        height = nodes[tag][2] - 300
        return abs(height) < 1e-8 or side in {
            "both",
            "air" if height > 0 else "silicon",
        }

    rays = {
        (a, b)
        for cell in elements
        if cell[0] == 4
        for a in cell[4:]
        if a in interior
        for b in cell[4:]
        if b not in seam and include(b)
    }
    if not rays:
        raise ValueError("No edges found for interface refinement")
    splits = {}
    for a, b in sorted(rays):
        tag = len(nodes) + 1
        nodes[tag] = tuple(
            u + (v - u) / 3 for u, v in zip(nodes[a], nodes[b], strict=True)
        )
        splits[min(a, b), max(a, b)] = tag

    result = []
    for cell in elements:
        vertices = cell[4:]
        children = [vertices]
        # All incident tetrahedra and surface triangles must split in the same order.
        cuts = [
            (splits[a, b], a, b)
            for a, b in combinations(sorted(vertices), 2)
            if (a, b) in splits
        ]
        for tag, a, b in sorted(cuts):
            parts = []
            for child in children:
                if a in child and b in child:
                    parts.extend(
                        tuple(tag if node == end else node for node in child)
                        for end in (a, b)
                    )
                else:
                    parts.append(child)
            children = parts
        result.extend(cell[:4] + child for child in children)
    return result


def refine(path: Path, length: int, layers: int, side: str) -> None:
    """Refine the ASCII MSH 2.2 file just exported by the launch-pair recipe."""
    header, data = path.read_text(encoding="ascii").split("$Nodes\n")
    points, cells = data.split("$EndNodes\n$Elements\n")
    nodes = {
        int(tag): tuple(map(float, xyz))
        for tag, *xyz in (line.split() for line in points.splitlines()[1:])
    }
    elements = [tuple(map(int, line.split()[1:])) for line in cells.splitlines()[1:-1]]
    if set(nodes) != set(range(1, len(nodes) + 1)) or any(
        cell[1] != 2 or (cell[0], len(cell)) not in {(2, 7), (4, 8)}
        for cell in elements
    ):
        raise ValueError(
            "Expected consecutive nodes and linear triangles and tetrahedra"
        )
    for _ in range(layers):
        elements = _layer(nodes, elements, length, side)
    with path.open("w", encoding="ascii") as stream:
        stream.write(header)
        print("$Nodes", len(nodes), sep="\n", file=stream)
        for tag, point in nodes.items():
            print(tag, *point, file=stream)
        print("$EndNodes", "$Elements", len(elements), sep="\n", file=stream)
        for tag, cell in enumerate(elements, 1):
            print(tag, *cell, file=stream)
        print("$EndElements", file=stream)
