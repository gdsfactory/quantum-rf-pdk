"""Physical-unit checks for layouts with non-default database units."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import gdsfactory as gf
import pytest

from qpdk.simulation import to_fem_regions
from qpdk.tech import LAYER


def _layer(layer: gf.typings.LayerSpec) -> tuple[int, int]:
    """Resolve a QPDK layer specification to a GDS layer and datatype tuple."""
    return gf.get_layer_tuple(layer)


def _assert_fem_dimensions_at_dbu(dbu: float, tmp_path: Path) -> None:
    """Convert a single-chip layout on a declared grid and check physical sizes."""
    script = textwrap.dedent(
        f"""
        import math
        import tempfile
        from pathlib import Path

        import gdsfactory as gf

        with tempfile.TemporaryDirectory() as store_dir:
            gf.open_store(str(Path(store_dir) / "store.gdsf"))
            from qpdk import TECH
            from qpdk.simulation import to_fem_regions
            from qpdk.tech import LAYER

            with gf.build(tech=TECH.copy(dbu={dbu!r})):
                assert gf.kcl.dbu == {dbu!r}
                component = gf.Component()
                component.add_rectangle(
                    LAYER.get_layer_tuple(LAYER.SIM_AREA), 0, 0, 100, 100
                )
                component.add_port(
                    name="probe",
                    center=(50, 50),
                    width=10,
                    orientation=0,
                    layer=LAYER.get_layer_tuple(LAYER.M1_DRAW),
                    port_type="electrical",
                )
                regions = to_fem_regions(component)
                assert math.isclose(regions.dbbox().width(), 100.0)
                assert math.isclose(regions.dbbox().height(), 100.0)
                probe = regions.ports["probe"]
                assert math.isclose(probe.center[0], 50.0)
                assert math.isclose(probe.center[1], 50.0)
                assert math.isclose(probe.width, 10.0)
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
def test_fem_conversion_preserves_physical_dimensions(
    dbu: float, tmp_path: Path
) -> None:
    """Check conversion keeps physical region and port sizes at non-default database units."""
    _assert_fem_dimensions_at_dbu(dbu, tmp_path)


@pytest.mark.parametrize(
    ("layer", "name"),
    [
        (LAYER.M2_DRAW, "M2_DRAW"),
        (LAYER.M2_ETCH, "M2_ETCH"),
        (LAYER.AB_DRAW, "AB_DRAW"),
        (LAYER.AB_VIA, "AB_VIA"),
    ],
)
def test_single_chip_fem_rejects_unsupported_metal(
    layer: gf.typings.LayerSpec, name: str
) -> None:
    """Check unsupported fabrication masks are rejected by layer name."""
    component = gf.Component()
    for mask in (LAYER.SIM_AREA, layer):
        component.add_rectangle(_layer(mask), 0, 0, 100, 100)
    with pytest.raises(ValueError, match=name):
        to_fem_regions(component)


def test_single_chip_fem_allows_junction_masks_for_lumped_ports() -> None:
    """Check junction masks do not block single-chip FEM conversion."""
    component = gf.Component()
    for mask in (LAYER.SIM_AREA, LAYER.JJ_AREA, LAYER.JJ_PATCH):
        component.add_rectangle(_layer(mask), 0, 0, 100, 100)
    assert to_fem_regions(component).dbbox().width() == pytest.approx(100)
