"""Checks for the license-free sample layout fallbacks."""

from collections.abc import Callable
from functools import partial
from pathlib import Path

import gdsfactory as gf
import pytest

import qpdk
from qpdk import PDK
from qpdk.samples._testchip_loader import _load_sample

SAMPLE_DIR = Path(__file__).parents[1] / "qpdk/samples"
SAMPLE_STEMS = tuple(path.stem for path in sorted(SAMPLE_DIR.glob("*.gsch")))


def _sample_factory(stem: str) -> Callable[[], gf.Component]:
    """Resolve a sample stem through the cell registry or the QPDK loader."""
    qpdk.get_sample_functions()
    try:
        return gf.get_cell(stem)
    except ValueError:
        return partial(_load_sample, SAMPLE_DIR / f"{stem}.pic.yml", name=stem)


@pytest.mark.parametrize("stem", SAMPLE_STEMS)
def test_sample_resolves_from_pdk(stem: str) -> None:
    """Resolve every checked-in schematic sample by its short name."""
    PDK.activate()
    assert _sample_factory(stem)().name == stem
