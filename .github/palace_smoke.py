# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "gmsh",
#   "gsim @ git+https://github.com/nikosavola/gsim.git@946c3973b6311f0a4a3cf3bd601336ad7a186dfb",
#   "qpdk[models]",
# ]
# ///
"""Palace CI smoke test: generate a tiny eigenmode simulation and check its results.

The `palace.yml` workflow uses this to keep the qpdk-to-Palace pipeline (layout,
etch-to-conductor conversion, gsim stack and ports, meshing) exercised in CI.
The settings are deliberately small: a shortened resonator, a thin vacuum and
substrate, a coarse mesh, first-order elements and two modes, so a runner
finishes in minutes.

Usage:
    uv run python .github/palace_smoke.py generate [--out DIR]
    uv run python .github/palace_smoke.py check [--sim DIR]
"""

from __future__ import annotations

import argparse
import csv
from functools import partial
from pathlib import Path
from typing import Any

import gdsfactory as gf
from gdsfactory._gdsf import kernel

from qpdk.cells import (
    double_pad_transmon_with_bbox,
    plate_capacitor_single,
    straight,
    transmon_with_resonator_and_probeline,
)
from qpdk.models.resonator import resonator_frequency
from qpdk.simulation import FEM_LAYERS, to_fem_regions
from qpdk.tech import LAYER, coplanar_waveguide

MEANDER_LENGTH = 2000.0  # µm
RESONATOR_MEANDERS = 3
SUBSTRATE_THICKNESS = 200.0  # µm
VACUUM_THICKNESS = 200.0  # µm
NUM_MODES = 2
PAD_GAP = 15.0
JUNCTION_PORT_WIDTH = 2.0
JUNCTION_PORT_LENGTH = PAD_GAP


def _layer(layer: gf.typings.LayerSpec) -> tuple[int, int]:
    """Resolve a QPDK layer specification to a GDS layer and datatype pair."""
    return LAYER.get_layer_tuple(layer)


def _box_region(x0: int, y0: int, x1: int, y1: int) -> kernel.Region:
    """Return a box region from database-unit bounds."""
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    return kernel.Region([kernel.Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])])


def _layer_region(component: gf.Component, layer: tuple[int, int]) -> kernel.Region:
    """Return a flattened component layer as a merged kernel region."""
    dbu = float(component.kcl.dbu)
    region = kernel.Region()
    polygons = component.get_polygons(merge=False, by="tuple", layers=[layer]).get(
        layer, []
    )
    for polygon in polygons:
        points = [(round(float(x) / dbu), round(float(y) / dbu)) for x, y in polygon]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        region.insert(kernel.Polygon(points))
    return region.merged()


def _rotate_port(component: gf.Component, port_name: str, angle: float) -> None:
    """Rotate one port on a component by ``angle`` degrees, keeping the others."""
    ports = {port.name: port for port in component.ports}
    component.clear_ports()
    for name, port in ports.items():
        if name == port_name:
            component.add_port(
                name=name,
                port=port,
                orientation=(port.orientation + angle) % 360.0,
            )
        else:
            component.add_port(name=name, port=port)


def _device(resonator_length: float) -> gf.Component:
    """Build the notebook device with the same open and short end conditions.

    Args:
        resonator_length: Resonator length in µm.

    Returns:
        The assembled device.
    """
    device = transmon_with_resonator_and_probeline(
        qubit=partial(
            double_pad_transmon_with_bbox,
            pad_size=(55.0, 110.0),
            pad_gap=PAD_GAP,
            bbox_extension=20.0,
        ),
        coupler=partial(
            plate_capacitor_single,
            width=10.0,
            length=120.0,
            etch_bbox_margin=2.0,
        ),
        coupler_offset=(-26.0, 0.0),
        resonator_length=resonator_length,
        resonator_meanders=RESONATOR_MEANDERS,
        resonator_meander_start=(-1100.0, -1200.0),
        resonator_open_end=False,
        qubit_rotation=90,
    )
    qubit, coupler = list(device.insts)[:2]
    assert coupler.bbox.top - 2.0 < qubit.bbox.bottom < coupler.bbox.top
    assert qubit.ports["left_pad"].y - (coupler.bbox.top - 2.0) >= 20.0
    meander = next(
        inst
        for inst in device.insts
        if inst.cell.info.get("resonator_type") == "quarter_wave"
    )
    assert meander.bbox.right < coupler.ports["o1"].x - 30.0
    return device


def _total_length() -> float:
    """Choose the length that leaves the requested amount of meander."""
    probe_length = 5000.0
    probe = _device(probe_length)
    meander = next(
        inst
        for inst in probe.insts
        if inst.cell.info.get("resonator_type") == "quarter_wave"
    )
    return MEANDER_LENGTH + probe_length - meander.cell.info["length"]


@gf.cell
def sim_component() -> gf.Component:
    """Small transmon-resonator layout with the notebook's end conditions."""
    c = gf.Component()
    ref = c << _device(_total_length())
    junction = ref.ports["junction"]
    c.add_port(
        "junction",
        center=junction.center,
        width=JUNCTION_PORT_WIDTH,
        orientation=junction.orientation,
        layer=junction.layer,
        port_type=junction.port_type,
    )
    for port in ref.ports:
        if port.name != "junction":
            c.add_port(name=port.name, port=port)
    etch_cross_section = coplanar_waveguide(waveguide_layer=_layer(LAYER.M1_ETCH))
    for name in ("coupling_o1", "coupling_o2"):
        ext = c << straight(length=10.0, cross_section=etch_cross_section)
        ext.connect("o1", ref.ports[name], allow_layer_mismatch=True)
    (xmin, ymin), (xmax, ymax) = c.dbbox_bounds(None)
    c.add_rectangle(
        _layer(LAYER.SIM_AREA),
        xmin - 100.0,
        ymin - 100.0,
        xmax + 100.0,
        ymax + 100.0,
    )
    return c


def build_sim() -> tuple[Any, float]:
    """Return (configured eigenmode simulation, analytical estimate in Hz)."""
    from gsim.palace import EigenmodeSim

    from qpdk.simulation import single_chip_stack

    layout = sim_component()
    etched = to_fem_regions(layout)
    metal = _layer_region(etched, FEM_LAYERS["SUPERCONDUCTOR"])
    assert len(metal) == 4, "expected grounded readout, feed, and two qubit pads"
    (xmin, _), (_, ymax) = layout.dbbox_bounds(None)
    dbu = etched.kcl.dbu
    ground = (
        round((xmin + 5.0) / dbu),
        round((ymax - 5.0) / dbu),
    )
    readout = tuple(round(v / dbu) for v in layout.ports["o1"].center)
    assert any(
        polygon.contains(ground) and polygon.contains(readout)
        for polygon in metal.each()
    )
    _rotate_port(etched, "junction", 90.0)
    junction_sheet = _box_region(
        round((-JUNCTION_PORT_WIDTH / 2) / dbu),
        round((-JUNCTION_PORT_LENGTH / 2) / dbu),
        round((JUNCTION_PORT_WIDTH / 2) / dbu),
        round((JUNCTION_PORT_LENGTH / 2) / dbu),
    )
    assert (junction_sheet & metal).is_empty(), "junction sheet overlaps pad metal"
    assert len(metal.interacting(junction_sheet.sized(1))) == 2, (
        "junction sheet must touch both pad edges"
    )

    analytical_freq = resonator_frequency(
        length=_total_length(), cross_section="cpw", is_quarter_wave=True
    )

    sim = EigenmodeSim()
    sim.set_geometry(etched)
    sim.set_stack(
        single_chip_stack(
            substrate_thickness=SUBSTRATE_THICKNESS, vacuum_thickness=VACUUM_THICKNESS
        )
    )
    sim.set_numerical(order=1, solver_type="MUMPS")
    sim.add_port(
        "junction",
        layer="SUPERCONDUCTOR",
        length=JUNCTION_PORT_LENGTH,
        inductance=10e-9,
        resistance=0.0,
    )
    sim.add_cpw_port(
        "coupling_o1", layer="SUPERCONDUCTOR", s_width=10.0, gap_width=6.0, length=5.0
    )
    sim.add_cpw_port(
        "coupling_o2", layer="SUPERCONDUCTOR", s_width=10.0, gap_width=6.0, length=5.0
    )
    sim.set_eigenmode(target=2e9, num_modes=NUM_MODES)
    return sim, analytical_freq


def cmd_generate(out_dir: Path) -> None:
    """Mesh and write the Palace configuration for the small model."""
    sim, analytical_freq = build_sim()
    sim.set_output_dir(out_dir)
    sim.mesh(preset="coarse")
    sim.write_config()
    print(f"analytical estimate: {analytical_freq / 1e9:.4f} GHz")
    print(f"simulation written to {out_dir}")


def cmd_check(sim_dir: Path) -> None:
    """Sanity-check the eigenmode CSV of a finished Palace run."""
    eig_csv = sim_dir / "output" / "palace" / "eig.csv"
    with eig_csv.open() as f:
        rows = [
            {k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(f)
        ]
    assert len(rows) >= NUM_MODES, (
        f"expected at least {NUM_MODES} modes, got {len(rows)}"
    )
    freqs = [float(row["Re{f} (GHz)"]) for row in rows]
    qs = [float(row["Q"]) for row in rows]
    assert all(0.1 < f < 100.0 for f in freqs), f"unphysical frequencies: {freqs}"
    assert all(q > 1.0 for q in qs), f"unphysical quality factors: {qs}"
    # The full routed line sets the quarter-wave estimate.
    analytical_ghz = (
        resonator_frequency(
            length=_total_length(), cross_section="cpw", is_quarter_wave=True
        )
        / 1e9
    )
    best = min(freqs, key=lambda f: abs(f - analytical_ghz))
    assert abs(best - analytical_ghz) / analytical_ghz < 0.25, (
        f"no mode within 25% of the analytical estimate {analytical_ghz:.4f} GHz,"
        f" closest is {best:.4f} GHz in {freqs}"
    )
    print(f"eigenmodes (GHz): {freqs}, Q: {qs}")
    print(f"mode closest to the analytical {analytical_ghz:.4f} GHz: {best:.4f} GHz")


def main() -> None:
    """Parse the command line and dispatch."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--out", type=Path, default=Path("build/palace_ci_sim"))
    chk = sub.add_parser("check")
    chk.add_argument("--sim", type=Path, default=Path("build/palace_ci_sim"))
    args = parser.parse_args()
    if args.command == "generate":
        cmd_generate(args.out)
    else:
        cmd_check(args.sim)


if __name__ == "__main__":
    main()
