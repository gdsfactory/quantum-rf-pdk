"""FEM region conversion and lumped-port sheet checks for gdsfactory 10.

Converts the PDK's subtractive etch masks into the positive conductor and
dielectric regions that volumetric solvers consume. The geometry operations
use gdsfactory 10's public polygon API; KLayout is imported lazily only where
a solver-boundary region is needed. Solver stack builders import gsim lazily.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

import gdsfactory as gf

from qpdk._v10 import LAYER

__all__ = [
    "FEM_LAYERS",
    "single_chip_stack",
    "to_fem_regions",
    "verify_lumped_port_sheet",
]

_NON_METADATA_LAYER_NAMES = (
    "M1_DRAW",
    "M1_ETCH",
    "M2_DRAW",
    "M2_ETCH",
    "MB_DRAW",
    "MB_ETCH",
    "MB2_DRAW",
    "MB2_ETCH",
    "AB_DRAW",
    "AB_VIA",
    "VG_TOP",
    "VG_SAC",
    "JJ_AREA",
    "JJ_PATCH",
    "CNT_CONTACT",
    "TOP_GATE",
    "HBN",
    "CNT",
    "GRAPHENE",
    "GRAPHENE_CONTACT",
    "IND",
    "TSV",
    "TSV2",
    "DICE",
    "ALN_TOP",
    "ALN_BOT",
    "NbTiN",
)


def _layer_tuple(layer: Any) -> tuple[int, int]:
    """Resolve a layer specification to a GDS layer and datatype pair."""
    return LAYER.get_layer_tuple(layer)


def _open_ring(points: Any) -> list[tuple[float, float]]:
    """Return polygon vertices without a repeated closing point."""
    vertices = [(float(point[0]), float(point[1])) for point in points]
    if len(vertices) > 1 and vertices[0] == vertices[-1]:
        vertices.pop()
    return vertices


def _layer_polygons(
    component: gf.Component, layer: tuple[int, int], *, merge: bool = False
) -> list[Any]:
    """Return a component's flattened polygons on one layer."""
    return component.get_polygons(merge=merge, by="tuple", layers=[layer]).get(
        layer, []
    )


def _layer_component(component: gf.Component, layer: tuple[int, int]) -> gf.Component:
    """Return a flat component holding one layer's polygons."""
    result = gf.Component()
    for polygon in _layer_polygons(component, layer):
        result.add_polygon(_open_ring(polygon), layer=layer)
    return result


def _add_polygons(
    target: gf.Component, layer: tuple[int, int], polygons: list[Any]
) -> None:
    """Add open-ring copies of polygons to one layer of a component."""
    for polygon in polygons:
        target.add_polygon(_open_ring(polygon), layer=layer)


def _subtractive_conductor(
    component: gf.Component,
    sim: gf.Component,
    sim_layer: tuple[int, int],
    etch_layer: tuple[int, int],
    draw_layer: tuple[int, int],
    conductor_layer: tuple[int, int],
) -> gf.Component:
    """Return ``SIM_AREA - (ETCH - DRAW)`` as a component on one layer."""
    etch = _layer_component(component, etch_layer)
    draw = _layer_component(component, draw_layer)
    etched = gf.boolean(
        etch,
        draw,
        operation="not",
        layer=etch_layer,
        layer1=etch_layer,
        layer2=draw_layer,
    )
    return gf.boolean(
        sim,
        etched,
        operation="not",
        layer=conductor_layer,
        layer1=sim_layer,
        layer2=etch_layer,
    )


def _reject_unsupported_layers(
    component: gf.Component, supported: Collection[tuple[int, int]]
) -> None:
    """Reject fabrication masks that would be silently lost by conversion.

    Raises:
        ValueError: If an unsupported fabrication layer carries polygons.
    """
    unsupported = {
        _layer_tuple(getattr(LAYER, name)): name
        for name in _NON_METADATA_LAYER_NAMES
        if _layer_tuple(getattr(LAYER, name)) not in supported
    }
    polygons = component.get_polygons(merge=False, by="tuple")
    present = sorted(name for layer, name in unsupported.items() if polygons.get(layer))
    if present:
        raise ValueError(f"FEM conversion does not model fabrication layers {present}")


def to_fem_regions(component: gf.Component) -> gf.Component:
    """Convert an etch-based qpdk layout into explicit FEM regions.

    The PDK draws metal subtractively: ``M1_ETCH`` marks where metal is
    removed and additive shapes on ``M1_DRAW`` punch through the etch mask
    (the conductor is ``SIM_AREA - (M1_ETCH - M1_DRAW)``), matching
    ``get_layer_stack()``'s M1 definition. The conductor, substrate and
    vacuum regions are copied onto the layer numbering of :data:`FEM_LAYERS`,
    with the zero-thickness conductor later becoming a perfect-electric-
    conductor boundary in the solver. Junction masks are omitted because
    lumped ports represent them. Other fabrication layers outside M1 are
    rejected.

    Args:
        component: Layout with a ``SIM_AREA`` layer and simulation ports.

    Returns:
        Component carrying the ``SUBSTRATE``, ``SUPERCONDUCTOR`` and
        ``VACUUM`` regions plus the input ports. The result is flat and holds
        no child references.

    Raises:
        ValueError: If unsupported fabrication layers are present, or the
            component carries no ``SIM_AREA`` shapes or the simulation area is
            fully etched away, either of which would silently produce an empty
            FEM model.
    """
    sim_layer = _layer_tuple(LAYER.SIM_AREA)
    etch_layer = _layer_tuple(LAYER.M1_ETCH)
    draw_layer = _layer_tuple(LAYER.M1_DRAW)
    conductor_layer = FEM_LAYERS["SUPERCONDUCTOR"]
    _reject_unsupported_layers(
        component,
        {
            draw_layer,
            etch_layer,
            _layer_tuple(LAYER.JJ_AREA),
            _layer_tuple(LAYER.JJ_PATCH),
        },
    )
    sim_polygons = _layer_polygons(component, sim_layer, merge=True)
    if not sim_polygons:
        msg = "no SIM_AREA layer in the component; the FEM model would be empty"
        raise ValueError(msg)

    sim = _layer_component(component, sim_layer)
    conductor = _subtractive_conductor(
        component,
        sim,
        sim_layer,
        etch_layer,
        draw_layer,
        conductor_layer,
    )
    conductor_polygons = _layer_polygons(conductor, conductor_layer, merge=True)
    if not conductor_polygons or conductor.area(conductor_layer) <= 0:
        msg = "SIM_AREA is fully etched away; the FEM conductor would be empty"
        raise ValueError(msg)

    regions = gf.Component()
    _add_polygons(regions, conductor_layer, conductor_polygons)
    for name in ("SUBSTRATE", "VACUUM"):
        _add_polygons(regions, FEM_LAYERS[name], sim_polygons)
    for port in component.ports:
        regions.add_port(name=port.name, port=port)
    return regions


def _dbu(regions: gf.Component) -> float:
    """Return the database unit of a conversion component in micrometres."""
    return float(regions.kcl.dbu)


def _conductor_region(regions: gf.Component) -> Any:
    """Return the merged positive conductor as a KLayout region."""
    import klayout.db as kdb  # ruff: ignore[import-outside-top-level]

    layer = _layer_tuple(FEM_LAYERS["SUPERCONDUCTOR"])
    dbu = _dbu(regions)
    region = kdb.Region()
    for polygon in _layer_polygons(regions, layer):
        points = [
            kdb.Point(round(float(x) / dbu), round(float(y) / dbu))
            for x, y in _open_ring(polygon)
        ]
        if len(points) >= 3:
            region.insert(kdb.Polygon(points))
    return region.merged()


def _along_x(orientation: float) -> bool:
    """Return whether gsim lays an in-plane lumped port sheet along x."""
    angle = orientation % 360
    return not (45 <= angle < 135 or 225 <= angle < 315)


def _off_axis(port: str, orientation: float) -> str | None:
    """Return why a lumped port sheet would not lie along the x or y axis."""
    if orientation % 90:
        return (
            f"port {port!r} is at {orientation:g}°, but must be axis-aligned "
            "because gsim snaps an in-plane lumped port sheet to the x or y axis"
        )
    return None


def _check_sheet(
    regions: gf.Component,
    port: str,
    center: tuple[float, float],
    orientation: float,
    width: float,
    length: float,
) -> str | None:
    """Return why a lumped port sheet given explicitly is invalid, if it is."""
    import klayout.db as kdb  # ruff: ignore[import-outside-top-level]

    if reason := _off_axis(port, orientation):
        return reason
    half_length, half_width = length / 2, width / 2
    along_x = _along_x(orientation)
    if not along_x:
        half_length, half_width = half_width, half_length
    x, y = center
    dbu = _dbu(regions)
    box = kdb.DBox(
        x - half_length, y - half_width, x + half_length, y + half_width
    ).to_itype(dbu)
    metal = _conductor_region(regions)
    # An odd-dbu gap leaves one end of the sheet one dbu onto a pad.
    core = box.enlarged(kdb.Vector(-1, 0) if along_x else kdb.Vector(0, -1))
    if not (kdb.Region(core) & metal).is_empty():
        return (
            f"lumped port {port!r} sheet ({length} µm long) overlaps conductor, "
            "so the mesh loses PEC coverage under it"
        )
    if along_x:
        ends = (
            kdb.Box(box.left, box.bottom, box.left + 1, box.top),
            kdb.Box(box.right - 1, box.bottom, box.right, box.top),
        )
    else:
        ends = (
            kdb.Box(box.left, box.bottom, box.right, box.bottom + 1),
            kdb.Box(box.left, box.top - 1, box.right, box.top),
        )
    # Touching counts as contact; metal a dbu beyond an end does not.
    first, second = (metal.interacting(kdb.Region(end)) for end in ends)
    if first.count() != 1 or second.count() != 1 or not (first & second).is_empty():
        return (
            f"lumped port {port!r} sheet ({length} µm long) does not run "
            "from one conductor to another, so it drives nothing"
        )
    return None


def verify_lumped_port_sheet(
    regions: gf.Component, port: str, length: float, width: float | None = None
) -> None:
    """Check that an in-plane lumped port sheet bridges two conductors.

    gsim draws an in-plane lumped port as a sheet centred on the port,
    ``length`` along its orientation and ``width`` across it. The sheet has to
    end on two separate conductors without covering either. A sheet that runs
    over the pads removes PEC coverage from the overlap in the mesh, and a
    sheet that misses a pad drives nothing. Palace solves both without
    complaint, and the junction mode it returns no longer tracks the junction
    inductance.

    Args:
        regions: Positive-metal layout from
            :func:`~qpdk.simulation.to_fem_regions`.
        port: Name of the port the sheet is built on.
        length: Sheet extent along the port orientation in µm, as passed to
            gsim's ``add_port``.
        width: Sheet extent across the port orientation in µm, as passed to
            gsim's ``add_port``. Defaults to the port width.

    Raises:
        ValueError: If the port is not axis-aligned, the sheet overlaps
            conductor by more than one database unit at either end, or its two
            ends do not each touch one conductor, a different one at each end.
    """
    p = regions.ports[port]
    width = p.width if width is None else width
    if reason := _check_sheet(regions, port, p.center, p.orientation, width, length):
        raise ValueError(reason)


from qpdk.simulation.fem import (  # ruff: ignore[module-import-not-at-top-of-file]
    FEM_LAYERS,
    single_chip_stack,
)
