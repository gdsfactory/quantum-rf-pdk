"""Vortex neck test chip sample, materialized from its ``.pic.yml`` netlist."""

from pathlib import Path

import gdsfactory as gf

from qpdk.samples._testchip_loader import _load_sample

YAML_SAMPLE = Path(__file__).parent / "vortex_neck_test_chip.pic.yml"


@gf.cell(tags=["samples", "resonators"])
def vortex_neck_test_chip() -> gf.Component:
    """Layout of the vortex neck test chip, read from its ``.pic.yml`` netlist.

    The matching ``.gsch`` remains the source for licensed schematic flows.

    Returns:
        The materialized sample component.
    """
    return _load_sample(YAML_SAMPLE, name="vortex_neck_test_chip")
