"""Facing pads retain two isolated electrodes and the specified ground frame."""

import importlib
import runpy
from itertools import product
from pathlib import Path

import gdsfactory as gf
import numpy as np
import pytest

from qpdk import PDK
from qpdk.cells import plate_capacitor, plate_capacitor_single
from qpdk.models import models
from qpdk.tech import LAYER


@pytest.mark.parametrize("index", [0, 1, 2])
def test_coupling_pad_electrodes(index: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """The simulated geometry has two isolated pads and a ground frame."""
    scripts = Path(__file__).resolve().parents[2] / "qpdk/models/datasets/recipes"
    monkeypatch.syspath_prepend(str(scripts))
    recipe = runpy.run_path(str(scripts / "coupling_pad.py"))["RECIPE"]
    point = {name: values[index] for name, values in recipe.grid.items()}
    geometry = recipe.geometry(point, recipe.settings, 1)
    polygons = geometry.component.get_polygons(merge=True, by="tuple")
    assert len(polygons.get(LAYER.M1_DRAW, [])) == 3
    assert tuple(geometry.terminal_ports) == ("o1", "o2")


@pytest.mark.parametrize(
    ("length", "width", "gap", "offset"),
    tuple(
        product(
            (40.0, 80.0, 120.0), (5.0, 10.0, 20.0), (4.0, 7.0, 10.0), (-12.0, 0.0, 12.0)
        )
    ),
)
def test_cell_preserves_simulated_geometry(
    length: float,
    width: float,
    gap: float,
    offset: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The paired cell reproduces the recipe's electrodes, frame and ports."""
    scripts = Path(__file__).resolve().parents[2] / "qpdk/models/datasets/recipes"
    monkeypatch.syspath_prepend(str(scripts))
    ground_frame = importlib.import_module("_experiment").ground_frame

    point = dict(length=length, width=width, gap=gap, offset=offset)
    cell = plate_capacitor(**point)
    original = gf.Component()
    pad = plate_capacitor_single(length=length, width=width)
    first = original.add_ref(pad)
    second = original.add_ref(pad)
    second.rotate(180)
    second.dmove((width + gap, offset))
    bounds = ground_frame(original, clearance=10.0, width=45.0, domain_pad=200.0)
    difference = gf.boolean(
        cell,
        original,
        operation="xor",
        layer=LAYER.M1_DRAW,
        layer1=LAYER.M1_DRAW,
        layer2=LAYER.M1_DRAW,
    )
    assert not difference.polygons(tuple(LAYER.M1_DRAW))
    overlap = gf.boolean(
        cell,
        cell,
        operation="and",
        layer=LAYER.M1_DRAW,
        layer1=LAYER.M1_DRAW,
        layer2=LAYER.M1_ETCH,
    )
    assert not overlap.polygons(tuple(LAYER.M1_DRAW))
    for name, port in (("o1", first.ports["o1"]), ("o2", second.ports["o1"])):
        np.testing.assert_array_equal(cell.ports[name].center, port.center)
        assert cell.ports[name].orientation == port.orientation
        assert cell.ports[name].width == port.width
    recipe = runpy.run_path(str(scripts / "coupling_pad.py"))["RECIPE"]
    assert recipe.geometry(point, recipe.settings, 1).bounds == bounds


def test_paired_cell_uses_dataset_model() -> None:
    """The paired cell and its analytical model share names and modules."""
    assert PDK.cells["plate_capacitor"] is plate_capacitor
    assert models["plate_capacitor"].__module__ == "qpdk.models.capacitor"
