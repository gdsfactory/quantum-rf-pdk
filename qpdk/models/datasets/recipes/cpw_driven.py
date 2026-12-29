# /// script
# requires-python = "~=3.12.0"
# dependencies = [
#   "qpdk[models] @ git+https://github.com/gdsfactory/quantum-rf-pdk.git@0a15ce4b34e0981627c223d998e3c62f7ea6ab4f",
#   "typer>=0.24,<1",
#   "gsim @ git+https://github.com/gdsfactory/gsim.git@9707d6dac53dc84a57e21e88d1b779778081be23",
# ]
# ///
"""Driven CPW reference coupon with two independently excited ports."""

from pathlib import Path
from typing import TYPE_CHECKING

import gdsfactory as gf
from _driven import Recipe, run_cli

from qpdk import cells
from qpdk.simulation import single_chip_stack, to_fem_regions
from qpdk.tech import LAYER

if TYPE_CHECKING:
    from gsim.palace import DrivenSim

FREQUENCIES = [4e9, 6e9, 8e9]
PORTS = ("o1", "o2")
SETTINGS = {
    "reference_impedance_ohm": 50.0,
    "reference_planes": "5 um lumped CPW sheets flush with the line ends, no de-embedding",
    "stack": "PEC between 300 um of silicon and 300 um of vacuum",
    "ground_margin_um": 100.0,
    "outer_boundary": "pmc",
    "order": 2,
    "near_mesh_um": 2.0,
    "far_mesh_um": 80.0,
}


def coupon(device: gf.Component) -> gf.Component:
    """Terminate the chip at the signal ends to keep the CPW slots open."""
    chip = gf.Component(kcl=device.kcl)
    chip.add_ref(device)
    chip.add_ports(device.ports)
    x0, y0, x1, y1 = device.dxmin, device.dymin - 100, device.dxmax, device.dymax + 100
    chip.add_polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], layer=LAYER.SIM_AREA)
    return to_fem_regions(chip)


def prepare_line(
    device: gf.Component, ports: tuple[str, ...], output: Path, processes: int
) -> "DrivenSim":
    """Mesh the default 10 um strip and 6 um slots on the QPDK stack."""
    from gsim.palace import DrivenSim  # ruff: ignore[import-outside-top-level]

    if "outer_boundary" not in DrivenSim.model_fields:
        raise RuntimeError("Run with uv run --script to load gsim with PMC support")
    sim = DrivenSim(outer_boundary="pmc")  # pyrefly: ignore[unexpected-keyword]
    sim.set_geometry(coupon(device))
    sim.set_stack(single_chip_stack(300, 300))
    sim.set_output_dir(output)
    for name in ports:
        sim.add_cpw_port(
            name,
            layer="SUPERCONDUCTOR",
            s_width=10,
            gap_width=6,
            length=5,
            excited=True,
        )
    sim.set_solver(order=2, solver_type="MUMPS", tolerance=1e-8, initial_guess=False)
    sim.set_driven(
        fmin=FREQUENCIES[0],
        fmax=FREQUENCIES[-1],
        num_points=len(FREQUENCIES),
        adaptive_tol=0,
        save_step=0,
    )
    sim.mesh(
        refined_mesh_size=2,
        max_mesh_size=80,
        threads=processes,
        surface_threads=1,
        planar_conductors=True,
        verbose=False,
    )
    sim.write_config()
    return sim


def prepare(point: dict[str, float | str], output: Path, processes: int) -> "DrivenSim":
    """Build the two-port reference."""
    return prepare_line(
        cells.straight(length=float(point["length"])), PORTS, output, processes
    )


RECIPE = Recipe(
    name="cpw_driven_palace",
    script=Path(__file__),
    grid={"length": [200.0, 400.0]},
    frequencies=FREQUENCIES,
    terminals=PORTS,
    prepare=prepare,
    description="Driven straight CPW reference coupon",
    reference_ground="coplanar_ground",
    provenance=SETTINGS,
)

if __name__ == "__main__":
    run_cli(RECIPE)
