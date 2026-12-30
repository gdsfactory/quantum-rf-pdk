# /// script
# requires-python = "~=3.12.0"
# dependencies = [
#   "qpdk[models] @ git+https://github.com/gdsfactory/quantum-rf-pdk.git@0a15ce4b34e0981627c223d998e3c62f7ea6ab4f",
#   "typer>=0.24,<1",
#   "gsim @ git+https://github.com/gdsfactory/gsim.git@9707d6dac53dc84a57e21e88d1b779778081be23",
# ]
# ///
"""Driven CPW pair on a Cartesian mesh graded into silicon and air."""

import hashlib
import json
from itertools import product
from operator import itemgetter
from pathlib import Path
from typing import TYPE_CHECKING

import coupler_driven
from _driven import Recipe, run_cli

if TYPE_CHECKING:
    from gsim.palace import DrivenSim

_EDGES = (-11, -5, 5, 11, 19, 25, 35, 41)
_SLOTS = tuple(zip(_EDGES[::2], _EDGES[1::2], strict=True))
_NAMES = [
    "SUBSTRATE",
    "VACUUM",
    "SUPERCONDUCTOR_pec",
    *[f"P{i}_E{j}" for i in range(1, 5) for j in range(2)],
    "SUBSTRATE__None",
    "SUBSTRATE__VACUUM",
    "VACUUM__None",
    "GROUND_STRAP",
]


def _plane(x: float, y: float, length: int) -> int:
    """Map the metal plane to PEC, exposed slots and the eight port sheets."""
    for index, (lo, hi) in enumerate(_SLOTS):
        if lo < y < hi:
            if x < 5:
                return 4 + 4 * (index // 2) + index % 2
            # The two slot elements exchange order at the opposite launch.
            if x > length - 5:
                return 7 + 4 * (index // 2) - index % 2
            return 13
    return 3


def _mesh(path: Path, length: int, layers: int = 4) -> None:
    """Write a conforming brick mesh with two 6 um straps 12 um from the ends."""
    ends = [0, 2.5, 5, 7, 9, 12, 15, 20, 30, 50]
    x = sorted({*ends, *(length - v for v in ends), *range(50, length - 49, 25)})
    offsets = [0, *[1.2 / 3**i for i in range(layers)]]
    y = sorted(
        {edge + sign * h for edge in _EDGES for h in offsets for sign in (-1, 1)}
        | {-111, -55, -28, -15, 0, 15, 30, 45, 58, 85, 141}
    )
    z = sorted({
        300 + sign * h
        for h in [*offsets, 3, 7, 16, 36, 82, 160, 300]
        for sign in (-1, 1)
    })
    nx, ny, nz = len(x), len(y), len(z)
    stride = nx * ny
    elements = []

    def face(tag: int, corner: int, axis: int) -> None:
        a, b = ((nx, stride), (stride, 1), (1, nx))[axis]
        elements.append((
            3,
            2,
            tag,
            tag,
            corner,
            corner + a,
            corner + a + b,
            corner + b,
        ))

    for i, j, k in product(range(nx - 1), range(ny - 1), range(nz - 1)):
        q = 1 + i + nx * j + stride * k
        medium = 1 if z[k] < 300 else 2
        bottom = (q, q + 1, q + 1 + nx, q + nx)
        elements.append((5, 2, medium, medium, *bottom, *(v + stride for v in bottom)))
        wall = 12 if medium == 1 else 14
        for axis, (idx, size, step) in enumerate((
            (i, nx, 1),
            (j, ny, nx),
            (k, nz, stride),
        )):
            if idx == 0:
                face(wall, q, axis)
            if idx == size - 2:
                face(wall, q + step, axis)
        u = (x[i] + x[i + 1]) / 2
        v = (y[j] + y[j + 1]) / 2
        if z[k] == 300:
            face(_plane(u, v, length), q, 2)
        if 9 < min(u, length - u) < 15:
            if z[k] == 303 and -15 < v < 45:
                face(15, q, 2)
            if y[j] in {-15, 15, 45} and 300 <= z[k] < 303:
                face(15, q, 1)
    with path.open("w", encoding="ascii", newline="\n") as stream:
        print(
            "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames",
            len(_NAMES),
            sep="\n",
            file=stream,
        )
        for tag in [*range(3, 16), 1, 2]:
            print(3 if tag < 3 else 2, tag, f'"{_NAMES[tag - 1]}"', file=stream)
        print("$EndPhysicalNames", "$Nodes", nx * ny * nz, sep="\n", file=stream)
        for index, (c, b, a) in enumerate(product(z, y, x), 1):
            print(index, float(a), float(b), float(c), file=stream)
        print("$EndNodes", "$Elements", len(elements), sep="\n", file=stream)
        for index, element in enumerate(elements, 1):
            print(index, *element, file=stream)
        print("$EndElements", file=stream)


def prepare(point: dict[str, float | str], output: Path, processes: int) -> "DrivenSim":
    """Reuse the unbridged port definitions and terminate both straps as PEC."""
    length = float(point["length"])
    if length not in {200, 400} or float(point["gap"]) not in RECIPE.grid["gap"]:
        raise ValueError("The launch mesh requires length 200 or 400 and gap 20 um")
    sim = coupler_driven.prepare(point, output, processes)
    path = output / "config.json"
    cfg = json.loads(path.read_bytes())
    mesh = output / "palace.msh"
    with mesh.open(encoding="ascii") as stream:
        for line in stream:
            if line.strip() == "$PhysicalNames":
                break
        groups = {
            int(k): name.strip('"')
            for _, k, name in (next(stream).split() for _ in range(int(next(stream))))
        }
    if groups != dict(enumerate(_NAMES[:-1], 1)):
        raise ValueError("Unexpected gsim physical groups for the launch pair")
    cfg["Domains"]["Materials"].sort(key=itemgetter("Attributes"))
    _mesh(mesh, int(length))
    cfg["Boundaries"]["PEC"]["Attributes"].append(15)
    cfg["Solver"]["Linear"]["EstimatorTol"] = 1e-6
    path.write_text(json.dumps(cfg, indent=2), encoding="ascii")
    return sim


RECIPE = Recipe(
    name="coupler_launch_palace",
    script=Path(__file__),
    grid=coupler_driven.RECIPE.grid,
    frequencies=coupler_driven.RECIPE.frequencies,
    terminals=coupler_driven.PORTS,
    prepare=prepare,
    description="Four-port CPW pair with one ground bridge near each launch",
    reference_ground="coplanar_ground",
    provenance={
        **{
            k: v
            for k, v in coupler_driven.RECIPE.provenance.items()
            if k not in {"near_mesh_um", "far_mesh_um"}
        },
        "coupler_recipe_sha256": hashlib.sha256(
            Path(coupler_driven.__file__).read_bytes()
        ).hexdigest(),
        "ground": "Two PEC straps 12 um from the ends, 6 um wide and 3 um high, contacting all three grounds.",
        "mesh_generator": "Cartesian hexahedra, four transverse spacings from 1.2 um down to 1.2/27 um on both sides of each conductor edge and dielectric interface.",
    },
)

if __name__ == "__main__":
    run_cli(RECIPE)
