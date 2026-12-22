"""Both floating pads survive the boxed-device and ground construction."""

import importlib
import runpy
from pathlib import Path

import pytest

from qpdk.tech import LAYER


@pytest.mark.parametrize("index", [0, 1, 2])
def test_double_pad_islands(index: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both pads stay separate islands inside one continuous ground ring."""
    scripts = Path(__file__).resolve().parents[2] / "qpdk/models/datasets/recipes"
    monkeypatch.syspath_prepend(str(scripts))
    recipe = runpy.run_path(str(scripts / "double_pad_transmon.py"))["RECIPE"]
    experiment = importlib.import_module("_experiment")
    point = {name: values[index] for name, values in recipe.grid.items()}
    geometry = recipe.geometry(point, recipe.settings, 1)
    region = experiment.component_region(geometry.component, LAYER.M1_DRAW)
    assert region.merged().count() == 3
    assert tuple(geometry.terminal_ports) == ("left_pad", "right_pad")
    assert (
        geometry.component.ports["left_pad"].dx
        < geometry.component.ports["right_pad"].dx
    )
