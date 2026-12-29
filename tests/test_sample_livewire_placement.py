"""Check that Livewire placements in the sample schematics still meet at their ports.

Livewire places each instance by its saved bbox centre (``irl_x``/``irl_y``) and draws
the ports of the current cell around that centre. When a cell's bbox changes but the
``.gsch`` keeps the old centre, connected ports drift apart in Livewire even though the
``.pic.yml`` still builds the right GDS.
"""

import importlib
import json
import math
from pathlib import Path

import pytest
import yaml

from qpdk import PDK

SAMPLE_DIR = Path(__file__).parents[1] / "qpdk/samples"
SAMPLE_STEMS = tuple(
    path.stem
    for path in sorted(SAMPLE_DIR.glob("*.gsch"))
    if path.with_name(f"{path.stem}.pic.yml").is_file()
)
_TOLERANCE_UM = 1e-3


def _livewire_port_positions(device: dict) -> dict[str, tuple[float, float]]:
    """Return world port positions as Livewire draws them for the current cell."""
    module, function = device["model"].rsplit(".", 1)
    cell = getattr(importlib.import_module(module), function)(**device.get("props", {}))
    center = cell.dbbox().center()
    orientation = device.get("irl_orientation") or 0
    positions = {}
    for port in cell.ports:
        # Livewire's world frame is y-down; flip mirrors y, then rotation applies.
        x, y = port.x - center.x, center.y - port.y
        if device.get("irl_flip"):
            y = -y
        x, y = {0: (x, y), 90: (-y, x), 180: (-x, -y), 270: (y, -x)}[orientation]
        positions[port.name] = (device["irl_x"] + x, device["irl_y"] + y)
    return positions


@pytest.mark.parametrize("stem", SAMPLE_STEMS)
def test_livewire_placements_meet_at_connections(stem: str) -> None:
    """Every ``.pic.yml`` connection lands on coincident ports in Livewire."""
    PDK.activate()
    schematic = json.loads((SAMPLE_DIR / f"{stem}.gsch").read_text(encoding="utf-8"))
    connections = yaml.safe_load(
        (SAMPLE_DIR / f"{stem}.pic.yml").read_text(encoding="utf-8")
    ).get("connections", {})
    positions = {}
    for ends in connections.items():
        for end in ends:
            instance = end.split(",")[0]
            if instance not in positions:
                positions[instance] = _livewire_port_positions(schematic[instance])

    for first, second in connections.items():
        (a, a_port), (b, b_port) = first.split(","), second.split(",")
        gap = math.dist(positions[a][a_port], positions[b][b_port])
        assert gap < _TOLERANCE_UM, f"{stem}: {first} -> {second} is {gap:.3f} µm apart"
