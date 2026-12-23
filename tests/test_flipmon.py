"""Geometry checks for the flipmon's configurable indium bump."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path

import gdsfactory as gf
import pytest

from qpdk.cells import flipmon, flipmon_with_bbox
from qpdk.simulation import to_flip_chip_regions
from qpdk.tech import LAYER


def _layer(layer: gf.typings.LayerSpec) -> tuple[int, int]:
    """Resolve a QPDK layer specification to its GDS layer and datatype tuple."""
    return gf.get_layer_tuple(layer)


@pytest.mark.parametrize("factory", [flipmon, flipmon_with_bbox])
@pytest.mark.parametrize("diameter", [10.0, 30.0])
def test_flipmon_bump_diameter(
    factory: Callable[..., gf.Component], diameter: float
) -> None:
    """Check the central indium bump is drawn at the requested diameter."""
    component = factory(bump_diameter=diameter)
    box = component.dbbox(_layer(LAYER.IND))
    assert box.width() == pytest.approx(diameter)
    assert box.height() == pytest.approx(diameter)
    assert component.ports["center"].width == pytest.approx(diameter)


def _assert_flip_chip_dimensions_at_dbu(dbu: float, tmp_path: Path) -> None:
    """Build a flip-chip layout on a declared grid and check physical region sizes."""
    script = textwrap.dedent(
        f"""
        import math
        import tempfile
        from pathlib import Path

        import gdsfactory as gf

        with tempfile.TemporaryDirectory() as store_dir:
            gf.open_store(str(Path(store_dir) / "store.gdsf"))
            from qpdk import TECH
            from qpdk.simulation import FLIP_CHIP_FEM_LAYERS, to_flip_chip_regions
            from qpdk.tech import LAYER

            with gf.build(tech=TECH.copy(dbu={dbu!r})):
                assert gf.kcl.dbu == {dbu!r}
                component = gf.Component()
                for layer in (LAYER.SIM_AREA, LAYER.M1_DRAW, LAYER.M2_DRAW):
                    component.add_rectangle(gf.get_layer_tuple(layer), 0, 0, 100, 100)
                component.add_rectangle(gf.get_layer_tuple(LAYER.IND), 40, 40, 60, 60)
                regions = to_flip_chip_regions(component)
                assert math.isclose(regions.dbbox().width(), 100.0)
                assert math.isclose(regions.dbbox().height(), 100.0)
                bump = regions.dbbox(FLIP_CHIP_FEM_LAYERS["BUMP"])
                assert math.isclose(bump.width(), 20.0)
        """
    )
    env = os.environ.copy()
    root = str(Path(__file__).resolve().parents[1])
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        os.pathsep.join((root, existing_pythonpath)) if existing_pythonpath else root
    )
    # Runs reviewed constant Python code with sys.executable, not untrusted input.
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        shell=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("dbu", [0.0005, 0.01])
def test_flip_chip_conversion_preserves_physical_dimensions(
    dbu: float, tmp_path: Path
) -> None:
    """Check flip-chip conversion keeps physical sizes at non-default grid units."""
    _assert_flip_chip_dimensions_at_dbu(dbu, tmp_path)


def test_flip_chip_fem_rejects_airbridges() -> None:
    """Check airbridge masks are rejected by the flip-chip FEM conversion."""
    component = gf.Component()
    component.add_rectangle(_layer(LAYER.AB_DRAW), 0, 0, 100, 100)
    with pytest.raises(ValueError, match="AB_DRAW"):
        to_flip_chip_regions(component)


@pytest.mark.parametrize("level", ["M1", "M2"])
def test_flip_chip_fem_rejects_fully_etched_metal(level: str) -> None:
    """Check a fully etched metal level is rejected by the flip-chip conversion."""
    component = gf.Component()
    etch = LAYER.M1_ETCH if level == "M1" else LAYER.M2_ETCH
    other_draw = LAYER.M2_DRAW if level == "M1" else LAYER.M1_DRAW
    for layer in (LAYER.SIM_AREA, etch, other_draw):
        component.add_rectangle(_layer(layer), 0, 0, 100, 100)
    component.add_rectangle(_layer(LAYER.IND), 40, 40, 60, 60)
    with pytest.raises(ValueError, match=f"{level} is fully etched away"):
        to_flip_chip_regions(component)
