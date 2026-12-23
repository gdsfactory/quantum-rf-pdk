# /// script
# requires-python = "~=3.12.0"
# dependencies = [
#   "qpdk[models] @ git+https://github.com/gdsfactory/quantum-rf-pdk.git@e0d35cc1054876cfc0c3758c54c4c258e0958543",
#   "typer>=0.24,<1",
#   "gsim[meshwell] @ git+https://github.com/nikosavola/gsim.git@946c3973b6311f0a4a3cf3bd601336ad7a186dfb",
# ]
# ///
r"""Gate, source and drain capacitances of the graphene JoFET.

A Palace electrostatic solve of :func:`~qpdk.cells.jofet` (``intrinsic``) or
:func:`~qpdk.cells.jofet_gate_access` (``access``), with the films of
:func:`~qpdk.tech.get_jofet_layer_stack`. The device is tens of micrometres
across, far below the on-chip wavelength, so it couples as a lumped
capacitance network.

Two datasets bound how the graphene sheet takes part:

``jofet_palace`` (graphene excluded)
    Terminals ``d``, ``s`` and ``g``. The graphene is left out, so the gate
    sees only the contact metal. This gives :math:`C_\text{dg}`,
    :math:`C_\text{sg}`, the contact-to-contact :math:`C_\text{ds}` and the
    gate-to-signal mutual sum, :math:`C_\text{metal} = C_\text{dg} +
    C_\text{sg}`.
``jofet_channel_palace`` (ideal channel)
    Terminals ``channel`` and ``g``. The graphene is a zero-thickness PEC sheet
    over the drawn channel, joined to both contacts. This gives the geometric
    gate capacitance :math:`C_\text{geo}` to the channel and contacts together.

The compact reduction interpolates the mutual terms using the series
combination of the quantum capacitance :math:`C_\text{q}` and the sheet share
:math:`C_\text{sheet} = C_\text{geo} - C_\text{metal}` only. The ideal sheet
ends at the contact edges, where the contacts take over; graphene under the
contacts is screened by them and is not drawn.

The reference case puts an ideal grounded PEC plate directly below the thermal
oxide. The dielectric-silicon control moves the plate below a silicon slab.
This tests sensitivity to the ground assumption; it does not model the
temperature-dependent conductivity of the wafer. The outer domain walls carry
the natural (zero normal field) condition, so the result depends weakly on the
``domain_pad`` clearance. The films are planar, as in the layer stack: a blanket
65 nm :math:`\text{Al}_2\text{O}_3` level, with the gate on top and its stem
down to 32 nm over the channel. The gate is two conductor layers on one
terminal. No other conductor, package or substrate below the plate is
included, so this is a device-level result, not a chip-level one.

Preview with ``uv run --script qpdk/models/datasets/recipes/jofet.py --dry-run``
and add ``channel`` as the first argument for the ideal-channel dataset. The
``convergence`` subcommand runs the mesh study for a layout. Use
``embed-validation`` to attach both reports to the generated datasets.
Generate disjoint grids with ``--shard``/``--shards`` and merge with repeated
``--merge-shards`` arguments only after every shard succeeds.
"""

import json
import sys
from collections.abc import Callable
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from typing import Annotated, Any

import gdsfactory as gf
import jax.numpy as jnp
import typer
from _experiment import (
    Geometry,
    Recipe,
    Settings,
    component_region,
    generate,
    run_cli,
    stack_geometry,
)
from gdsfactory._gdsf import kernel

from qpdk import PDK, logger
from qpdk._geometry import box_region
from qpdk.cells import jofet, jofet_gate_access
from qpdk.models.datasets import Dataset
from qpdk.models.datasets.generate import write
from qpdk.tech import LAYER, get_jofet_layer_stack, material_properties

GRID = {
    "channel_length": [0.35],
    "channel_width": [20.0],
}
"""Channel axes in µm; the default :func:`~qpdk.cells.jofet` point."""
VARIANTS = {"layout": ["intrinsic", "access"]}
SETTINGS = Settings(near_mesh=0.025, far_mesh=4.0, domain_pad=4.0, order=2)
TERMINALS = ("d", "s", "g")
CHANNEL_TERMINALS = ("channel", "g")
PLATE_MARGIN = 2.0
"""Back-gate plate extent beyond the device, in µm."""
PLATE_THICKNESS = 0.05
"""Back-gate plate thickness below the oxide, in µm."""
SHEET_THICKNESS = 0.002
"""Nominal ideal-channel thickness in µm; gsim meshes it as a planar sheet."""


def _levels() -> dict[str, tuple[float, float]]:
    """Return ``(zmin, zmax)`` of the JoFET stack levels, in µm."""
    stack = get_jofet_layer_stack()
    return {
        name: (level.zmin, level.zmin + level.thickness)
        for name, level in stack.layers.items()
        if name != "Substrate"
    }


def _x_center(polygon: kernel.Polygon) -> int:
    """Return twice the x centre of a polygon in database units."""
    box = polygon.bounding_box()
    return box.left + box.right


def layout(point: dict[str, float | str]) -> dict[str, kernel.Region]:
    """Build the cell and return its contact, gate, stem and channel regions.

    Returns:
        Regions ``d``, ``s``, ``gate``, ``stem`` and ``sheet``.

    Raises:
        ValueError: If a dimension is not positive, the layout is unknown or
            the contacts do not split into source and drain.
    """
    length, width = point["channel_length"], point["channel_width"]
    if min(length, width) <= 0:
        raise ValueError("Channel length and width must be positive")
    PDK.activate()
    if point["layout"] == "intrinsic":
        cell = jofet(channel_length=length, channel_width=width)
    elif point["layout"] == "access":
        cell = jofet_gate_access(channel_length=length, channel_width=width)
    else:
        raise ValueError(f"Unknown layout {point['layout']!r}")
    dbu = cell.kcl.dbu
    contacts = component_region(cell, LAYER.GRAPHENE_CONTACT)
    if contacts.count() != 2:
        raise ValueError("Expected separate source and drain contacts")
    d, s = (
        kernel.Region([polygon])
        for polygon in sorted(contacts.each(), key=lambda p: -_x_center(p))
    )
    gate = component_region(cell, LAYER.TOP_GATE)
    levels = _levels()
    # TopGateChannel: TOP_GATE outside the contacts grown by the ALD film
    t_ald = levels["GateOxide"][1] - levels["GrapheneContact"][1]
    stem = (gate - contacts.sized(round(t_ald / dbu))).merged()
    # Graphene under the contacts is screened by them and is not drawn, so
    # the contact shells stay closed where the sheet meets them
    sheet = (component_region(cell, LAYER.GRAPHENE) - contacts).merged()
    return {"d": d, "s": s, "gate": gate, "stem": stem, "sheet": sheet}


def _plate(regions: dict[str, kernel.Region], dbu: float) -> kernel.Region:
    """Return the back-gate plate covering every region plus PLATE_MARGIN."""
    box = kernel.Region()
    for region in regions.values():
        box += region
    bounds = box.bbox()
    margin = round(PLATE_MARGIN / dbu)
    return box_region(
        bounds.left - margin,
        bounds.bottom - margin,
        bounds.right + margin,
        bounds.top + margin,
    )


def _with_joined(
    mesh: Callable[[Any], None], joined: dict[str, str]
) -> Callable[[Any], None]:
    """Move the surfaces of each extra conductor layer onto its terminal.

    gsim gives one terminal one layer. A conductor drawn in two touching layers
    gets the second layer's surface groups renamed after meshing, so the
    config generator assigns them to the first layer's terminal instead of
    grounding them.

    Returns:
        The mesh callable with the renaming applied after meshing.
    """

    def wrapped(sim: Any) -> None:
        """Run the mesh and rename the extra conductor surface groups."""
        mesh(sim)
        groups = sim._last_mesh_result.groups
        shells = groups["conductor_surfaces"]
        planar = groups.get("pec_surfaces", {})
        for extra, terminal in joined.items():
            keys = [key for key in shells if key.rsplit("_", 1)[0] == extra]
            if not keys and extra not in planar:
                raise RuntimeError(f"gsim made no surface groups for {extra!r}")
            for key in keys:
                # Matched by the prefix before the last "_": "g_stemxy" -> "g"
                shells[f"{terminal}_{key.replace('_', '')}"] = shells.pop(key)
            if extra in planar:
                # A planar (zero-thickness) layer is keyed by its bare name
                shells[f"{terminal}_{extra}"] = planar.pop(extra)

    return wrapped


def geometry(
    point: dict[str, float | str],
    settings: Settings,
    processes: int,
    *,
    channel: bool = False,
    silicon_depth: float = 0.0,
) -> Geometry:
    """Stack the contacts, gate and back gate in the JoFET films.

    A positive ``silicon_depth`` inserts that many micrometres of dielectric
    silicon between the oxide and the grounded plate.

    Returns:
        The extraction geometry and its mesh callback.

    Raises:
        ValueError: If the silicon depth is invalid or the ideal sheet misses a contact.
    """
    if not 0 <= silicon_depth < float("inf"):
        raise ValueError("silicon_depth must be finite and non-negative")
    parts = layout(point)
    levels = _levels()
    contact = levels["GrapheneContact"]
    top = levels["TopGate"]
    stem = levels["TopGateChannel"]
    oxide = levels["Oxide"]
    gate_oxide = levels["GateOxide"]
    dbu = gf.kcl.dbu
    ground_z = oxide[0] - silicon_depth
    plate = (_plate(parts, dbu), ground_z - PLATE_THICKNESS, ground_z)
    if channel:
        if parts["sheet"].interacting(parts["d"]).interacting(parts["s"]).is_empty():
            raise ValueError("The graphene does not reach both contacts")
        electrodes = {
            "channel": (parts["d"] + parts["s"], *contact),
            "g": (parts["gate"], *top),
            "stem": (parts["stem"], *stem),
            # Thinner than gsim's 20 nm volume limit, so it is drawn as a
            # planar PEC surface at its bottom: the graphene plane, on the
            # contacts' bottom faces
            "sheet": (parts["sheet"], contact[0], contact[0] + SHEET_THICKNESS),
            "backgate": plate,
        }
        terminals = CHANNEL_TERMINALS
        joined = {"stem": "g", "sheet": "channel"}
    else:
        electrodes = {
            "d": (parts["d"], *contact),
            "s": (parts["s"], *contact),
            "g": (parts["gate"], *top),
            "stem": (parts["stem"], *stem),
            "backgate": plate,
        }
        terminals = TERMINALS
        joined = {"stem": "g"}
    dielectrics = [
        {"name": "oxide", "zmin": oxide[0], "zmax": oxide[1], "material": "sio2"},
        {
            "name": "gate_oxide",
            "zmin": gate_oxide[0],
            "zmax": gate_oxide[1],
            "material": "al2o3",
        },
    ]
    if silicon_depth:
        dielectrics.insert(
            0,
            {
                "name": "silicon",
                "zmin": ground_z,
                "zmax": oxide[0],
                "material": "silicon",
            },
        )
    result = stack_geometry(
        electrodes,
        terminals=terminals,
        settings=settings,
        processes=processes,
        dielectrics=dielectrics,
    )
    result.mesh_inputs["stack"]["materials"] |= {
        "sio2": {"permittivity": material_properties["SiO2"]["relative_permittivity"]},
        "al2o3": {
            "permittivity": material_properties["Al2O3"]["relative_permittivity"]
        },
    }
    result.mesh = _with_joined(result.mesh, joined)
    result.mesh_inputs |= {
        "channel": channel,
        "joined_layers": joined,
        "silicon_depth_um": silicon_depth,
    }
    return result


PROVENANCE = {
    "recipe_version": 1,
    "issue": 1230,
    "stack": "get_jofet_layer_stack(): 90 nm SiO2 on the back gate, 35 nm contacts, blanket 65 nm Al2O3 (eps_r 7), 55 nm top gate with its stem down to 32 nm over the channel",
    "back_gate": f"Ideal grounded PEC plate directly below the oxide, {PLATE_MARGIN:g} um beyond the device. Outer walls have natural (Neumann) boundary conditions",
    "gate": "TopGate and TopGateChannel are one terminal",
    "reduction": "C_dg = -C[d, g], C_sg = -C[s, g], C_ds = -C[d, s] (Maxwell). C_metal = C_dg + C_sg; C_sheet = C_geo - C_metal with C_geo = -C[channel, g] from jofet_channel_palace; C_gd = C_dg + S/2 and C_gs = C_sg + S/2 with S = (1/C_sheet + 1/C_q)^-1; the sheet-to-back-gate coupling is neglected in S",
    "excluded_environment": "No package, chip ground plane, wiring beyond the drawn access leads or substrate below the back-gate plate. C_ds is the contact geometry only and does not include the junction capacitance",
}
RECIPE = Recipe(
    name="jofet_palace",
    script=Path(__file__),
    grid=GRID,
    terminals=TERMINALS,
    geometry=geometry,
    settings=SETTINGS,
    description="JoFET drain, source and top gate over a back-gate plate, graphene excluded.",
    reference_ground="back_gate",
    variants=VARIANTS,
    provenance=PROVENANCE | {"graphene": "Excluded; gate-to-signal mutual baseline"},
)
CHANNEL_RECIPE = replace(
    RECIPE,
    name="jofet_channel_palace",
    terminals=CHANNEL_TERMINALS,
    geometry=partial(geometry, channel=True),
    description="JoFET top gate over an ideal conducting channel joined to both contacts.",
    provenance=PROVENANCE
    | {"graphene": "Planar PEC sheet over the drawn channel, joined to both contacts"},
)

CONVERGENCE = {"coarse": 0.035, "selected": SETTINGS.near_mesh, "fine": 0.0175}
"""Near-device mesh size in µm per profile of the intrinsic-layout study."""
CONVERGENCE_TOLERANCES = {
    "C_dg": 0.02,
    "C_sg": 0.02,
    "C_ds": 0.05,
    "C_geo": 0.02,
    "C_gg_excluded": 0.02,
    "C_gg_ideal": 0.02,
    "C_gref_excluded": 0.02,
    "C_gref_ideal": 0.02,
}
"""Largest relative change from ``selected`` to ``fine``; set before the study ran."""


def reduce(excluded: Any, channel: Any) -> dict[str, float]:
    """Reduce the mutual and gate-reference terms of both Maxwell matrices, in F."""
    return {
        "C_dg": -float(excluded[0][2]),
        "C_sg": -float(excluded[1][2]),
        "C_ds": -float(excluded[0][1]),
        "C_geo": -float(channel[0][1]),
        "C_gg_excluded": float(excluded[2][2]),
        "C_gg_ideal": float(channel[1][1]),
        "C_gref_excluded": float(sum(excluded[2])),
        "C_gref_ideal": float(sum(channel[1])),
    }


def convergence(
    dry_run: bool = False,
    output: Path = Path("build/datasets/jofet_convergence"),
    workdir: Path = Path("build/palace/jofet_convergence"),
    executable: Path | None = None,
    sif: Path | None = None,
    processes: Annotated[int, typer.Option(min=1)] = 4,
    container_binary: str = "palace-x86_64.bin",
    layout_variant: Annotated[str, typer.Option("--layout")] = "intrinsic",
    silicon_depth: Annotated[float, typer.Option(min=0)] = 0.0,
    domain_pad: float = SETTINGS.domain_pad,
    far_mesh: float = SETTINGS.far_mesh,
    near_mesh: Annotated[list[float] | None, typer.Option()] = None,
) -> None:
    """Solve the default channel on three meshes for both electrostatic endpoints.

    Writes ``report.json`` to ``output``.
    Repeat ``--near-mesh`` three times to set coarse, selected and fine sizes.

    Raises:
        ValueError: If the meshes are unordered or the layout or depth is invalid.
    """
    if layout_variant not in VARIANTS["layout"]:
        raise ValueError(f"Unknown layout {layout_variant!r}")
    if not 0 <= silicon_depth < float("inf"):
        raise ValueError("silicon_depth must be finite and non-negative")
    mesh_sizes = near_mesh or list(CONVERGENCE.values())
    if len(mesh_sizes) != 3 or not 0 < mesh_sizes[2] < mesh_sizes[1] < mesh_sizes[0]:
        raise ValueError("Provide three near meshes in decreasing size order")
    profiles = dict(zip(CONVERGENCE, mesh_sizes, strict=True))
    selected_settings = replace(
        SETTINGS,
        near_mesh=profiles["selected"],
        domain_pad=domain_pad,
        far_mesh=far_mesh,
    )
    point = {axis: [values[0]] for axis, values in GRID.items()}
    cases: dict[str, dict] = {}
    for recipe, case in ((RECIPE, "excluded"), (CHANNEL_RECIPE, "channel")):
        cases[case] = {"terminals": list(recipe.terminals), "profiles": {}}
        for profile, near in profiles.items():
            settings = replace(selected_settings, near_mesh=near)
            logger.info(f"{case} {profile}: settings={settings}")
            if dry_run:
                continue
            data = generate(
                replace(
                    recipe,
                    name=f"{recipe.name}_{profile}",
                    variants={"layout": [layout_variant]},
                    geometry=partial(
                        geometry, channel=case == "channel", silicon_depth=silicon_depth
                    ),
                    provenance=recipe.provenance
                    | {
                        "silicon_depth_um": silicon_depth,
                        **(
                            {
                                "back_gate": f"PEC reference plate {silicon_depth:g} um below the oxide, "
                                "separated by dielectric silicon; natural outer boundaries"
                            }
                            if silicon_depth
                            else {}
                        ),
                    },
                ),
                grid=point,
                output=output / case / profile,
                workdir=workdir / case / profile,
                executable=executable,
                sif=sif,
                processes=processes,
                container_binary=container_binary,
                settings=settings,
            )
            # One point: index the two single-value channel axes
            row = {
                name: data.grid(name, layout=layout_variant).values[0, 0]
                for name in ("maxwell_capacitance", "solver_relative_residual")
            }
            cases[case]["profiles"][profile] = {
                "settings": asdict(settings),
                "maxwell_capacitance_f": row["maxwell_capacitance"].tolist(),
                "solver_relative_residual": float(row["solver_relative_residual"]),
            }
    if dry_run:
        return
    values = {
        profile: reduce(
            cases["excluded"]["profiles"][profile]["maxwell_capacitance_f"],
            cases["channel"]["profiles"][profile]["maxwell_capacitance_f"],
        )
        for profile in profiles
    }
    changes = {
        name: abs(values["fine"][name] / values["selected"][name] - 1)
        for name in CONVERGENCE_TOLERANCES
    }
    report = {
        "layout": layout_variant,
        "scope": f"{layout_variant} layout, default channel; order, domain and far mesh fixed",
        "silicon_depth_um": silicon_depth,
        "profiles": {
            profile: {"near_mesh": near} for profile, near in profiles.items()
        },
        "selected_profile": "selected",
        "settings": asdict(selected_settings),
        "cases": cases,
        "capacitances_f": values,
        "relative_changes": changes,
        "relative_tolerances": CONVERGENCE_TOLERANCES,
        "convergence_passed": all(
            changes[name] <= limit for name, limit in CONVERGENCE_TOLERANCES.items()
        ),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, indent=2))
    for name, value in values["selected"].items():
        typer.echo(
            f"{name}: {value * 1e15:.4f} fF, fine/selected - 1 = {changes[name]:+.2%}"
        )


def embed_validation(
    intrinsic_report: Path,
    access_report: Path,
    excluded_dataset: Path,
    channel_dataset: Path,
    independent_study: Path | None = None,
) -> None:
    """Attach matching nominal mesh reports to both completed JoFET datasets.

    Pass the campaign summary as ``--independent-study`` when recording extra
    domain, ground-depth or repeat solves.

    Raises:
        ValueError: If a report fails convergence or does not match the data.
    """
    reports = {
        layout: json.loads(path.read_text())
        for layout, path in (("intrinsic", intrinsic_report), ("access", access_report))
    }
    for layout, report in reports.items():
        if (
            report["layout"] != layout
            or report["settings"] != asdict(SETTINGS)
            or report["silicon_depth_um"] != 0
            or not report["convergence_passed"]
        ):
            raise ValueError(f"{layout} report must pass at the nominal settings")

    convergence_report = reports["intrinsic"] | {
        "additional_layouts": {"access": reports["access"]["cases"]},
    }
    validation = {"convergence": convergence_report}
    if independent_study is not None:
        validation["independent_study"] = json.loads(independent_study.read_text())

    datasets = {
        "excluded": Dataset(excluded_dataset),
        "channel": Dataset(channel_dataset),
    }
    for case, data in datasets.items():
        for layout, report in reports.items():
            source = report["cases"][case]
            expected = jnp.asarray(
                source["profiles"]["selected"]["maxwell_capacitance_f"]
            )
            actual = data.grid("maxwell_capacitance", layout=layout).values[0, 0]
            if tuple(source["terminals"]) != data.metadata.terminals or not bool(
                jnp.allclose(actual, expected, rtol=1e-10, atol=0)
            ):
                raise ValueError(f"{case} {layout} report does not match the dataset")

    for location, data in zip(
        (excluded_dataset, channel_dataset), datasets.values(), strict=True
    ):
        provenance = data.metadata.provenance
        metadata = data.metadata.model_copy(
            update={"provenance": provenance | {"validation": validation}}
        )
        write(location, metadata, data.scan().collect())


if __name__ == "__main__":
    if sys.argv[1:2] == ["convergence"]:
        del sys.argv[1]
        typer.run(convergence)
    elif sys.argv[1:2] == ["embed-validation"]:
        del sys.argv[1]
        typer.run(embed_validation)
    elif sys.argv[1:2] == ["channel"]:
        del sys.argv[1]
        run_cli(CHANNEL_RECIPE)
    else:
        run_cli(RECIPE)
