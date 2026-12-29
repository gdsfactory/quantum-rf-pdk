# /// script
# requires-python = "~=3.12.0"
# dependencies = [
#   "qpdk[models] @ git+https://github.com/gdsfactory/quantum-rf-pdk.git@0a15ce4b34e0981627c223d998e3c62f7ea6ab4f",
#   "typer>=0.24,<1",
#   "gsim @ git+https://github.com/gdsfactory/gsim.git@9707d6dac53dc84a57e21e88d1b779778081be23",
# ]
# ///
"""Driven four-port pilot for a uniform coupled section with a central ground strip."""

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

import cpw_driven
from _driven import Recipe, run_cli

from qpdk import cells

if TYPE_CHECKING:
    from gsim.palace import DrivenSim

PORTS = ("o1", "o2", "o3", "o4")


def prepare(point: dict[str, float | str], output: Path, processes: int) -> "DrivenSim":
    """Keep the two inner port sheets separated by a finite ground strip."""
    gap = float(point["gap"])
    if gap <= 12:
        raise ValueError("The two 6 um slots need a ground strip between them")
    device = cells.coupler_straight(length=float(point["length"]), gap=gap)
    return cpw_driven.prepare_line(device, PORTS, output, processes)


RECIPE = Recipe(
    name="coupler_driven_palace",
    script=Path(__file__),
    grid={"length": [200.0, 400.0], "gap": [20.0]},
    frequencies=cpw_driven.FREQUENCIES,
    terminals=PORTS,
    prepare=prepare,
    description="Coupled CPWs with a finite central strip and no ground bridges",
    reference_ground="coplanar_ground",
    provenance={
        **cpw_driven.SETTINGS,
        "reference_planes": "5 um CPW sheets at the ends, lower left, upper left, upper right, lower right",
        "ground": "Separate outer grounds and central strip without bridges",
        "cpw_recipe_sha256": hashlib.sha256(
            Path(cpw_driven.__file__).read_bytes()
        ).hexdigest(),
    },
)

if __name__ == "__main__":
    run_cli(RECIPE)
