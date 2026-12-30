# /// script
# requires-python = "~=3.12.0"
# dependencies = [
#   "gmsh==4.15.2",
#   "qpdk[models] @ git+https://github.com/gdsfactory/quantum-rf-pdk.git@0a15ce4b34e0981627c223d998e3c62f7ea6ab4f",
#   "typer>=0.24,<1",
#   "gsim @ git+https://github.com/gdsfactory/gsim.git@9707d6dac53dc84a57e21e88d1b779778081be23",
# ]
# ///

"""Prepare the driven CPW pilot with separate edge and launch mesh sizes."""

import argparse
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import _coupler_interface
import coupler_driven
import cpw_driven
import gmsh

from qpdk import PDK


def _grade(curves: set[int], size: float, length: int) -> int:
    """Grow elements with distance from a densely sampled set of curves."""
    f = gmsh.model.mesh.field
    dist = f.add("Distance")
    f.setNumbers(dist, "CurvesList", sorted(curves))
    # Fixed sampling misses submicron targets on the long slot edges.
    f.setNumber(dist, "Sampling", math.ceil(3 * length / size))
    field = f.add("Threshold")
    for k, v in dict(
        InField=dist, SizeMin=size, SizeMax=80, DistMin=0.18 * size, DistMax=75
    ).items():
        f.setNumber(field, k, v)
    return field


def _curves(faces: list[int]) -> set[int]:
    """Collect perimeter curves, including shared edges."""
    edges = gmsh.model.getBoundary(
        [(2, t) for t in faces], combined=False, oriented=False
    )
    return {int(t) for dim, t in edges if dim == 1}


def _layouts(length: int) -> dict[str, list[int]]:
    """Return strap centers in microns from the left end."""
    mid = length // 2
    q = length // 4
    return {
        "open": [],
        "center": [mid],
        "near": [12, length - 12],
        "inset": [32, length - 32],
        "quarter": [q, length - q],
        "cluster": [12, 32, length - 32, length - 12],
        "spread": [12, q, length - q, length - 12],
        "triple": [12, mid, length - 12],
    }


def _mesh(
    length: int,
    edge: float,
    launch: float,
    output: Path,
    template: Path,
    coupled: bool,
    spacing: bool,
    launch_pair: bool,
) -> None:
    """Build the fixed pilot stack with local refinement on slots and port sheets."""
    g = gmsh.model
    o = g.occ
    g.add("cpw")
    tracks = [0, 30] if coupled else [0]
    ytop = 141 if coupled else 111
    wall = 4 + 4 * len(tracks)
    blocks = [(3, o.addBox(0, -111, z, length, ytop + 111, 300)) for z in [0, 300]]
    planes = []
    slots = [(c + a, c + b) for c in tracks for a, b in [(-11, -5), (5, 11)]]
    for lo, hi in slots:
        planes.extend(
            (2, o.addRectangle(x, lo, 300, w, hi - lo))
            for x, w in [(0, 5), (5, length - 10), (length - 5, 5)]
        )
    layouts = (
        _layouts(length)
        if spacing or launch_pair
        else {"bridged": [length // 2], "unbridged": []}
    )
    stations = (
        sorted({x for positions in layouts.values() for x in positions})
        if coupled
        else []
    )
    for center in stations:
        x = center - 3
        planes.append((2, o.addRectangle(x, -15, 303, 6, 60)))
        for y in [-15, 15, 45]:
            plane = o.addRectangle(x, y, 300, 6, 3)
            o.rotate([(2, plane)], x, y, 300, 1, 0, 0, math.pi / 2)
            planes.append((2, plane))
    o.fragment(blocks, planes)
    o.synchronize()
    ids: dict[int, list[int]] = {i: [] for i in range(1, wall + 3)}
    for _, v in g.getEntities(3):
        ids[1 if o.getCenterOfMass(3, v)[2] < 300 else 2].append(v)
    faces: dict[int, list[int]] = {x: [] for x in stations}
    for _, t in g.getEntities(2):
        x0, y0, z0, x1, y1, z1 = [round(n, 5) for n in g.getBoundingBox(2, t)]
        if z0 == z1 == 300:
            if (y0, y1) in slots:
                idx = slots.index((y0, y1))
                # The two slot elements exchange order at the opposite launch.
                if x1 == 5:
                    key = 4 + 4 * (idx // 2) + idx % 2
                elif x0 == length - 5:
                    key = 7 + 4 * (idx // 2) - idx % 2
                else:
                    key = wall + 1
            else:
                key = 3
        elif z0 >= 300 and z1 < 600 and x0 > 0 and x1 < length:
            faces[round((x0 + x1) / 2)].append(t)
            continue
        else:
            key = wall if z1 <= 300 else wall + 2
        ids[key].append(t)
    names = (
        ["", "SUBSTRATE", "VACUUM", "SUPERCONDUCTOR_pec"]
        + [f"P{i + 1}_E{j}" for i in range(len(tracks) * 2) for j in range(2)]
        + ["SUBSTRATE__None", "SUBSTRATE__VACUUM", "VACUUM__None"]
    )
    with (template / "palace.msh").open() as stream:
        for line in stream:
            if line.strip() == "$PhysicalNames":
                break
        expected = {
            int(k): name.strip('"')
            for _, k, name in (next(stream).split() for _ in range(int(next(stream))))
        }
    if expected != dict(enumerate(names[1:], 1)):
        raise ValueError("Unexpected gsim physical groups for the CPW pilot")
    for k, tags in ids.items():
        g.addPhysicalGroup(3 if k < 3 else 2, tags, k, names[k])
    bridge = [t for group in faces.values() for t in group]
    if coupled:
        if any(len(group) != 5 for group in faces.values()):
            raise ValueError("Expected two spans and three ground contacts")
        g.addPhysicalGroup(2, bridge, wall + 3, "GROUND_STRAP")
    f = g.mesh.field
    ports = [t for k in range(4, wall) for t in ids[k]]
    fields = [
        _grade(_curves(ids[wall + 1] + ports + bridge), edge, length),
        _grade(_curves(ports), launch, length),
    ]
    for t in ports:
        a, b, _, c, d, _ = g.getBoundingBox(2, t)
        box = f.add("Box")
        fields.append(box)
        for k, v in dict(
            XMin=a,
            XMax=c,
            YMin=b,
            YMax=d,
            ZMin=299.8,
            ZMax=300.2,
            VIn=launch,
            VOut=80,
            Thickness=75,
        ).items():
            f.setNumber(box, k, v)
    bg = f.add("Min")
    f.setNumbers(bg, "FieldsList", fields)
    f.setAsBackgroundMesh(bg)
    for option, v in dict(
        MeshSizeFromPoints=0,
        MeshSizeExtendFromBoundary=0,
        MeshSizeFromCurvature=0,
        MshFileVersion=2.2,
        MaxNumThreads2D=1,
        MaxNumThreads3D=1,
    ).items():
        gmsh.option.setNumber("Mesh." + option, v)
    gmsh.option.setNumber("General.NumThreads", 2)
    g.mesh.generate(3)
    if coupled:
        output.mkdir(parents=True, exist_ok=False)
        # Inactive straps stay as interior faces of the same volume mesh.
        g.removePhysicalGroups([(2, wall + 3)])
        g.removePhysicalName("GROUND_STRAP")
        # Keep all seven stations in the mesh to replay the spacing study.
        if launch_pair:
            layouts = {key: layouts[key] for key in ("near", "open")}
        for name, positions in layouts.items():
            if not positions:
                _write(template, output / name)
                continue
            tags = [t for x in positions for t in faces[x]]
            g.addPhysicalGroup(2, tags, wall + 3, "GROUND_STRAP")
            _write(template, output / name, wall + 3)
            g.removePhysicalGroups([(2, wall + 3)])
            g.removePhysicalName("GROUND_STRAP")
    else:
        _write(template, output)


def _write(template: Path, output: Path, strap: int | None = None) -> None:
    """Write the mesh and matching Palace port definitions to a new directory."""
    output.mkdir(parents=True, exist_ok=False)
    gmsh.write(str(output / "palace.msh"))
    shutil.copy(template / "port_information.json", output)
    cfg = json.loads((template / "config.json").read_text())
    if strap is not None:
        cfg["Boundaries"]["PEC"]["Attributes"].append(strap)
    (output / "config.json").write_text(json.dumps(cfg, indent=2))


def _study(template: Path, *, steps: int | None, order: int | None = None) -> None:
    """Prepare a full adaptive solve or a fixed-mesh o1 column at 8 GHz."""
    path = template / "config.json"
    cfg = json.loads(path.read_text())
    cfg["Solver"]["Driven"]["Samples"] = [
        {"Type": "Point", "Freq": [8.0], "SaveStep": 0}
    ]
    if steps:
        cfg["Model"]["Refinement"].update(
            MaxIts=steps,
            UpdateFraction=0.18,
            MaxSize=1_500_000 if steps <= 3 else 1_700_000,
            SaveAdaptIterations=True,
            Tol=0.01,
        )
        cfg["Solver"]["Linear"]["EstimatorTol"] = 1e-6
    else:
        for port in cfg["Boundaries"]["LumpedPort"]:
            port["Excitation"] = int(port["Index"] == 1)
        if order:
            cfg["Solver"]["Order"] = order
            cfg["Solver"]["Linear"]["EstimatorTol"] = 1e-6
        else:
            cfg["Solver"]["Linear"]["Tol"] = 1e-10
    path.write_text(json.dumps(cfg, indent=2))


def main() -> None:
    """Write standalone Palace inputs for one fixed pilot geometry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--length", type=int, choices=[200, 400], default=200)
    parser.add_argument("--edge", type=float, default=1.0)
    parser.add_argument("--launch", type=float, default=0.7)
    adaptive = parser.add_mutually_exclusive_group()
    adaptive.add_argument(
        "--amr",
        dest="amr_steps",
        action="store_const",
        const=3,
        help="Request up to three mesh refinements at 8 GHz",
    )
    adaptive.add_argument(
        "--amr-steps",
        type=int,
        choices=range(1, 7),
        help="Set the maximum number of adaptive refinements at 8 GHz",
    )
    parser.add_argument("--coupled", action="store_true")
    layouts = parser.add_mutually_exclusive_group()
    layouts.add_argument(
        "--launch-pair",
        action="store_true",
        help="Drive all four ports with and without straps 12 um from each end",
    )
    layouts.add_argument(
        "--spacing-study",
        action="store_true",
        help="Prepare eight matched layouts at 8 GHz with only o1 driven",
    )
    layouts.add_argument(
        "--interface-layers",
        type=int,
        choices=(0, 1, 2),
        help="Drive o1 at 8 GHz with graded metal edges on the launch pair. Zero keeps the original mesh.",
    )
    parser.add_argument(
        "--interface-side",
        choices=("surface", "silicon", "air", "both"),
        help="Always grade the surface. Choose which adjacent volumes to grade too. Defaults to both.",
    )
    parser.add_argument(
        "--order",
        type=int,
        choices=(2, 3),
        help="Element order for the interface study. Defaults to 2.",
    )
    args = parser.parse_args()
    interface = args.interface_layers is not None
    if interface and (not args.coupled or args.amr_steps):
        parser.error("--interface-layers requires --coupled and a fixed mesh")
    if args.interface_side and not args.interface_layers:
        parser.error("--interface-side requires at least one interface layer")
    if args.order and not interface:
        parser.error("--order requires --interface-layers")
    if args.launch_pair and not args.coupled:
        parser.error("--launch-pair requires --coupled")
    if args.spacing_study and (not args.coupled or args.amr_steps):
        parser.error("--spacing-study requires --coupled and a fixed mesh")
    if not 0.25 <= args.launch <= args.edge <= 2:
        parser.error("Use 0.25 <= launch <= edge <= 2 in um")
    PDK.activate()
    with TemporaryDirectory() as temp:
        template = Path(temp)
        if args.coupled:
            coupler_driven.prepare({"length": args.length, "gap": 20}, template, 2)
        else:
            cpw_driven.prepare({"length": args.length}, template, 2)
        if args.amr_steps or args.spacing_study or interface:
            _study(
                template,
                steps=args.amr_steps,
                order=(args.order or 2) if interface else None,
            )
        elif args.launch_pair:
            path = template / "config.json"
            cfg = json.loads(path.read_text())
            cfg["Solver"]["Linear"] = dict(
                Type="AMS", KSPType="GMRES", Tol=1e-10, MaxIts=400, InitialGuess=False
            )
            path.write_text(json.dumps(cfg, indent=2))
        gmsh.initialize()
        try:
            _mesh(
                args.length,
                args.edge,
                args.launch,
                args.output,
                template,
                args.coupled,
                args.spacing_study,
                args.launch_pair or interface,
            )
        finally:
            gmsh.finalize()
        if args.interface_layers:
            for name in ("near", "open"):
                _coupler_interface.refine(
                    args.output / name / "palace.msh",
                    args.length,
                    args.interface_layers,
                    args.interface_side or "both",
                )


if __name__ == "__main__":
    main()
