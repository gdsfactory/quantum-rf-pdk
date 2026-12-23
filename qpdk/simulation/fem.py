"""Volumetric-FEM helpers for qpdk layouts.

Converts the PDK's subtractive etch masks into explicit conductor and
dielectric regions that full-wave 3-D solvers (Palace through gsim, Meep, ...)
expect, and provides the matching layer stacks. The layer-stack helpers need
the optional gsim package and import it lazily, so callers must have gsim
installed.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Collection
from typing import Any, Literal

import gdsfactory as gf
from gdsfactory._gdsf import kernel

from qpdk.tech import (
    LAYER,
    NON_METADATA_LAYER_NAMES,
    _resolve_layer,
    material_properties,
)

__all__ = [
    "FEM_LAYERS",
    "FLIP_CHIP_FEM_LAYERS",
    "TSV_FEM_LAYERS",
    "align_junction_port",
    "flip_chip_stack",
    "single_chip_stack",
    "to_fem_regions",
    "to_flip_chip_regions",
    "to_tsv_regions",
    "tsv_stack",
    "verify_lumped_port_sheet",
]

FEM_LAYERS = {"SUBSTRATE": (91, 0), "SUPERCONDUCTOR": (92, 0), "VACUUM": (93, 0)}


def _layer_tuple(layer: Any) -> tuple[int, int]:
    """Resolve a layer specification to a GDS layer and datatype pair."""
    return _resolve_layer(layer)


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
    _add_polygons(result, layer, _layer_polygons(component, layer))
    return result


def _walks_region(polygons: list[Any], dbu: float) -> kernel.Region:
    """Return a kernel region from gdsfactory polygon walks, preserving holes."""
    contours = []
    for polygon in polygons:
        points = [
            (round(float(x) / dbu), round(float(y) / dbu))
            for x, y in _open_ring(polygon)
        ]
        if len(points) >= 3:
            contours.append(kernel.Contour(points))
    if not contours:
        return kernel.Region()
    return kernel.Region.from_walks(contours, kernel.FillRule.NonZero).merged()


def _add_polygons(
    target: gf.Component, layer: tuple[int, int], polygons: list[Any]
) -> None:
    """Add polygon walks to one layer of a component, preserving holes."""
    dbu = _dbu(target)
    for polygon in _walks_region(polygons, dbu).each():
        target.add_polygon(
            [(x * dbu, y * dbu) for x, y in polygon.outer.points()],
            layer=layer,
            holes=[
                [(x * dbu, y * dbu) for x, y in hole.points()] for hole in polygon.holes
            ],
        )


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
        for name in NON_METADATA_LAYER_NAMES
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


def _to_dbu(value: float, dbu: float) -> int:
    """Round a micron length to database units, ties away from zero."""
    return math.floor(abs(value) / dbu + 0.5) * (1 if value >= 0 else -1)


def _box_region(x0: int, y0: int, x1: int, y1: int) -> kernel.Region:
    """Return a box region from database-unit bounds."""
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    return kernel.Region([kernel.Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])])


def _conductor_region(regions: gf.Component) -> kernel.Region:
    """Return the merged positive conductor as a gdsfactory kernel region."""
    layer = _layer_tuple(FEM_LAYERS["SUPERCONDUCTOR"])
    return _walks_region(_layer_polygons(regions, layer), _dbu(regions))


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
    if reason := _off_axis(port, orientation):
        return reason
    half_length, half_width = length / 2, width / 2
    along_x = _along_x(orientation)
    if not along_x:
        half_length, half_width = half_width, half_length
    x, y = center
    dbu = _dbu(regions)
    left = _to_dbu(x - half_length, dbu)
    bottom = _to_dbu(y - half_width, dbu)
    right = _to_dbu(x + half_length, dbu)
    top = _to_dbu(y + half_width, dbu)
    metal = _conductor_region(regions)
    # An odd-dbu gap leaves one end of the sheet one dbu onto a pad.
    core = (
        _box_region(left + 1, bottom, right - 1, top)
        if along_x
        else _box_region(left, bottom + 1, right, top - 1)
    )
    if not (core & metal).is_empty():
        return (
            f"lumped port {port!r} sheet ({length} µm long) overlaps conductor, "
            "so the mesh loses PEC coverage under it"
        )
    if along_x:
        ends = (
            _box_region(left, bottom, left + 1, top),
            _box_region(right - 1, bottom, right, top),
        )
    else:
        ends = (
            _box_region(left, bottom, right, bottom + 1),
            _box_region(left, top - 1, right, top),
        )
    # Touching counts as contact; metal a dbu beyond an end does not.
    first, second = (metal.interacting(end) for end in ends)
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


def align_junction_port(
    regions: gf.Component, port: str = "junction", width: float | None = None
) -> float:
    """Turn a junction placement marker into a lumped port across the pad gap.

    A qubit cell's ``junction`` port is a placement marker pointing along the
    junction wire, perpendicular to the pad-to-pad axis. A lumped port has to
    bridge pad to pad, so this rotates the port by 90°, measures the gap from
    the conductor along the rotated axis and moves the port to the midpoint of
    the gap on that axis. Its offset perpendicular to that axis and its width
    are kept. A gap of an odd number of database units is lengthened by one
    unit so the centre stays on the grid, and the sheet then ends one unit
    onto a pad. Pass the returned length to gsim's ``add_port``. The length is
    stored in the port's ``info["lumped_port_length"]`` with the width in
    ``info["lumped_port_width"]``, and a repeat call with the same width
    returns it unchanged. The port is only modified once the sheet passes
    :func:`verify_lumped_port_sheet`.

    This holds for the two-pad transmons, such as
    :func:`~qpdk.cells.double_pad_transmon_with_bbox`. The ``xmon_transmon``
    and ``unimon`` markers already point across their junction gap, so the
    rotated sheet fails the check and this raises.

    Args:
        regions: Positive-metal layout from :func:`~qpdk.simulation.to_fem_regions`.
            Its port is modified in place.
        port: Name of the junction placement port.
        width: Sheet width in µm, as passed to gsim's ``add_port``. Defaults
            to the port width.

    Returns:
        The sheet length along the rotated port, in µm.

    Raises:
        ValueError: If the port is not axis-aligned, does not sit in a gap
            between conductors along its rotated axis, was already aligned for
            a different width, or the resulting sheet fails
            :func:`verify_lumped_port_sheet`.
    """
    p = regions.ports[port]
    width = p.width if width is None else width
    if "lumped_port_length" in p.info:
        if width != p.info["lumped_port_width"]:
            aligned_width = float(p.info["lumped_port_width"])
            msg = (
                f"port {port!r} was aligned for a {aligned_width:g} µm "
                f"wide sheet, not {float(width):g} µm"
            )
            raise ValueError(msg)
        length = float(p.info["lumped_port_length"])
        verify_lumped_port_sheet(regions, port, length, width)
        return length
    if reason := _off_axis(port, p.orientation):
        raise ValueError(reason)
    orientation = (p.orientation + 90.0) % 360.0
    along_x = _along_x(orientation)
    dbu = _dbu(regions)
    x, y = (round(v / dbu) for v in p.center)
    half_width = round(width / dbu / 2)
    metal = _conductor_region(regions)
    bounds = metal.bbox()

    def _strip(lo: int, hi: int) -> kernel.Region:
        """Return the conductor under a sheet-wide strip from ``lo`` to ``hi``."""
        if along_x:
            return metal & _box_region(lo, y - half_width, hi, y + half_width)
        return metal & _box_region(x - half_width, lo, x + half_width, hi)

    if along_x:
        below, above = _strip(bounds.left, x), _strip(x, bounds.right)
    else:
        below, above = _strip(bounds.bottom, y), _strip(y, bounds.top)
    msg = (
        f"port {port!r} does not sit in a gap between conductors along its rotated axis"
    )
    if below.is_empty() or above.is_empty():
        raise ValueError(msg)
    start = below.bbox().right if along_x else below.bbox().top
    end = above.bbox().left if along_x else above.bbox().bottom
    if end <= start:
        raise ValueError(msg)
    gap = end - start
    gap += gap % 2
    mid = (start + gap // 2) * dbu
    center = (mid, y * dbu) if along_x else (x * dbu, mid)
    length = gap * dbu
    if reason := _check_sheet(regions, port, center, orientation, width, length):
        raise ValueError(reason)
    info = {
        **p.info,
        "lumped_port_length": length,
        "lumped_port_width": width,
    }
    updated = gf.Port(
        name=p.name,
        port=p,
        center=center,
        orientation=orientation,
        info=info,
    )
    others = [other for other in regions.ports if other.name != port]
    regions.clear_ports()
    for other in others:
        regions.add_port(name=other.name, port=other)
    regions.add_port(name=updated.name, port=updated)
    return length


def _gsim_stack_types() -> tuple[Any, Any, Any]:
    """Import gsim's layer stack classes and material database lazily."""
    stack_module = importlib.import_module("gsim.common.stack")
    materials_module = importlib.import_module("gsim.common.stack.materials")
    return (
        stack_module.Layer,
        stack_module.LayerStack,
        materials_module.MATERIALS_DB,
    )


def single_chip_stack(
    substrate_thickness: float = 500.0, vacuum_thickness: float = 500.0
) -> Any:
    r"""Return a gsim layer stack for a single qpdk silicon chip.

    The substrate uses the microwave silicon from the qpdk material
    properties (:math:`\varepsilon_r = 11.45`,
    :math:`\tan\delta = 2.7 \times 10^{-6}`), so FEM and analytical CPW
    models describe the same chip. The zero-thickness niobium conductor
    becomes a perfect electric conductor in the solver; its material entry
    only names the layer.

    Args:
        substrate_thickness: Silicon thickness in μm.
        vacuum_thickness: Air height above the chip in μm.

    Returns:
        A ``gsim.common.stack.LayerStack`` (requires gsim).
    """
    Layer, LayerStack, materials_db = _gsim_stack_types()

    silicon = material_properties["Si"]
    stack = LayerStack(pdk_name="qpdk")
    stack.layers["SUBSTRATE"] = Layer(
        name="SUBSTRATE",
        gds_layer=FEM_LAYERS["SUBSTRATE"],
        zmin=0.0,
        zmax=substrate_thickness,
        thickness=substrate_thickness,
        material="qpdk-silicon",
        layer_type="dielectric",
    )
    stack.layers["SUPERCONDUCTOR"] = Layer(
        name="SUPERCONDUCTOR",
        gds_layer=FEM_LAYERS["SUPERCONDUCTOR"],
        zmin=substrate_thickness,
        zmax=substrate_thickness,
        thickness=0,
        material="qpdk-niobium",
        layer_type="conductor",
    )
    stack.layers["VACUUM"] = Layer(
        name="VACUUM",
        gds_layer=FEM_LAYERS["VACUUM"],
        zmin=substrate_thickness,
        zmax=substrate_thickness + vacuum_thickness,
        thickness=vacuum_thickness,
        material="vacuum",
        layer_type="dielectric",
    )
    stack.materials = {
        "qpdk-silicon": {
            "permittivity": silicon["relative_permittivity"],
            "loss_tangent": silicon["loss_tangent"],
        },
        "qpdk-niobium": {"permittivity": 1.0},
        "vacuum": materials_db["vacuum"].to_dict(),
    }
    return stack


FLIP_CHIP_FEM_LAYERS = {
    "SUBSTRATE": (114, 0),
    "M1": (115, 0),
    "VACUUM": (116, 0),
    "BUMP": (117, 0),
    "M2": (118, 0),
    "SUBSTRATE_TOP": (119, 0),
}


def flip_chip_stack(
    substrate_thickness: float = 500.0,
    bump_thickness: float = 10.0,
) -> Any:
    """Return a gsim layer stack for a face-to-face qpdk flip-chip pair.

    The bottom chip carries M1 with the substrate below it; the top chip is
    flipped so its M2 faces down across the indium-bump gap, with its
    substrate above. Both metals become perfect electric conductors and the
    bumps conductive vias; the substrate uses the qpdk microwave silicon, so
    FEM and analytical models describe the same chips.

    Args:
        substrate_thickness: Silicon thickness of each chip in μm.
        bump_thickness: Gap height between the chips (bump height) in μm.

    Returns:
        A ``gsim.common.stack.LayerStack`` (requires gsim).
    """
    Layer, LayerStack, materials_db = _gsim_stack_types()

    silicon = material_properties["Si"]
    stack = LayerStack(pdk_name="qpdk")
    stack.layers["SUBSTRATE"] = Layer(
        name="SUBSTRATE",
        gds_layer=FLIP_CHIP_FEM_LAYERS["SUBSTRATE"],
        zmin=-substrate_thickness,
        zmax=0.0,
        thickness=substrate_thickness,
        material="qpdk-silicon",
        layer_type="dielectric",
    )
    stack.layers["M1"] = Layer(
        name="M1",
        gds_layer=FLIP_CHIP_FEM_LAYERS["M1"],
        zmin=0.0,
        zmax=0.0,
        thickness=0,
        material="qpdk-niobium",
        layer_type="conductor",
    )
    stack.layers["VACUUM"] = Layer(
        name="VACUUM",
        gds_layer=FLIP_CHIP_FEM_LAYERS["VACUUM"],
        zmin=0.0,
        zmax=bump_thickness,
        thickness=bump_thickness,
        material="vacuum",
        layer_type="dielectric",
    )
    stack.layers["BUMP"] = Layer(
        name="BUMP",
        gds_layer=FLIP_CHIP_FEM_LAYERS["BUMP"],
        zmin=0.0,
        zmax=bump_thickness,
        thickness=bump_thickness,
        material="qpdk-indium",
        layer_type="via",
    )
    stack.layers["M2"] = Layer(
        name="M2",
        gds_layer=FLIP_CHIP_FEM_LAYERS["M2"],
        zmin=bump_thickness,
        zmax=bump_thickness,
        thickness=0,
        material="qpdk-niobium",
        layer_type="conductor",
    )
    stack.layers["SUBSTRATE_TOP"] = Layer(
        name="SUBSTRATE_TOP",
        gds_layer=FLIP_CHIP_FEM_LAYERS["SUBSTRATE_TOP"],
        zmin=bump_thickness,
        zmax=bump_thickness + substrate_thickness,
        thickness=substrate_thickness,
        material="qpdk-silicon",
        layer_type="dielectric",
    )
    stack.materials = {
        "qpdk-silicon": {
            "permittivity": silicon["relative_permittivity"],
            "loss_tangent": silicon["loss_tangent"],
        },
        "qpdk-niobium": {"permittivity": 1.0},
        # Indium σ from literature; without a conductivity gsim degrades the
        # via to a 2-D PEC sheet at its base, which no longer bridges the
        # two conductor planes.
        "qpdk-indium": {"conductivity": 1.16e7},
        "vacuum": materials_db["vacuum"].to_dict(),
    }
    return stack


TSV_FEM_LAYERS = {
    "VACUUM_BOTTOM": (108, 0),  # air below the chip
    "MB": (109, 0),  # backside metal (zero-thickness PEC)
    "SUBSTRATE": (110, 0),  # silicon
    "TSV": (111, 0),  # through-silicon vias (conductive)
    "M1": (112, 0),  # front-side metal (zero-thickness PEC)
    "VACUUM": (113, 0),  # air above the chip
}


Chip = Literal["bottom", "top"]

_CHIP_LAYERS: dict[Chip, tuple[tuple[str, Any, Any], tuple[str, Any, Any]]] = {
    "bottom": (
        ("M1", LAYER.M1_ETCH, LAYER.M1_DRAW),
        ("MB", LAYER.MB_ETCH, LAYER.MB_DRAW),
    ),
    "top": (
        ("M2", LAYER.M2_ETCH, LAYER.M2_DRAW),
        ("MB2", LAYER.MB2_ETCH, LAYER.MB2_DRAW),
    ),
}

_CHIP_TSV_LAYERS: dict[Chip, Any] = {
    "bottom": LAYER.TSV,
    "top": LAYER.TSV2,
}


def _subtractive_conductor_polygons(
    component: gf.Component,
    sim: gf.Component,
    sim_layer: tuple[int, int],
    etch_layer: tuple[int, int],
    draw_layer: tuple[int, int],
    conductor_layer: tuple[int, int],
    name: str,
) -> list[Any]:
    """Return merged ``SIM_AREA - (ETCH - DRAW)`` polygons for one metal level.

    Raises:
        ValueError: If the level has neither etch nor draw shapes, which the
            subtractive convention would turn into a solid metal plane.
    """
    etch_polygons = _layer_polygons(component, etch_layer, merge=True)
    draw_polygons = _layer_polygons(component, draw_layer, merge=True)
    if not etch_polygons and not draw_polygons:
        msg = (
            f"metal level {name} has neither etch nor draw shapes;"
            " the subtractive convention would make it a solid plane"
        )
        raise ValueError(msg)
    conductor = _subtractive_conductor(
        component,
        sim,
        sim_layer,
        etch_layer,
        draw_layer,
        conductor_layer,
    )
    return _layer_polygons(conductor, conductor_layer, merge=True)


def to_flip_chip_regions(component: gf.Component) -> gf.Component:
    """Convert a two-metal-layer qpdk layout into explicit flip-chip regions.

    Both metal levels follow the same subtractive convention as the
    single-chip conversion (conductor is ``SIM_AREA - (ETCH - DRAW)``, per
    ``LAYER_STACK_FLIP_CHIP``), and the indium bump layer is copied to its
    own region. The regions land on the layer numbering of
    :data:`FLIP_CHIP_FEM_LAYERS`: two substrate slabs, two zero-thickness
    metal sheets, the vacuum gap, and the bumps. Junction masks are omitted
    because lumped ports represent them. Other fabrication layers are rejected.

    Args:
        component: Flip-chip layout with a ``SIM_AREA`` layer, M1/M2 metal
            and ``IND`` bump shapes, plus simulation ports.

    Returns:
        Component carrying the flip-chip regions plus the input ports. The
        result is flat and holds no child references.

    Raises:
        ValueError: If unsupported fabrication layers are present, the
            component carries no ``SIM_AREA`` shapes, a metal
            level has neither etch nor draw shapes (which the subtractive
            convention would turn into a solid metal plane shorting the
            model), is fully etched away, or there are no indium bumps to
            connect the two chips.
    """
    sim_layer = _layer_tuple(LAYER.SIM_AREA)
    m1_draw = _layer_tuple(LAYER.M1_DRAW)
    m1_etch = _layer_tuple(LAYER.M1_ETCH)
    m2_draw = _layer_tuple(LAYER.M2_DRAW)
    m2_etch = _layer_tuple(LAYER.M2_ETCH)
    ind_layer = _layer_tuple(LAYER.IND)
    _reject_unsupported_layers(
        component,
        {
            m1_draw,
            m1_etch,
            m2_draw,
            m2_etch,
            ind_layer,
            _layer_tuple(LAYER.JJ_AREA),
            _layer_tuple(LAYER.JJ_PATCH),
        },
    )
    sim_polygons = _layer_polygons(component, sim_layer, merge=True)
    if not sim_polygons:
        msg = "no SIM_AREA layer in the component; the FEM model would be empty"
        raise ValueError(msg)
    sim = _layer_component(component, sim_layer)

    m1_polygons = _subtractive_conductor_polygons(
        component,
        sim,
        sim_layer,
        m1_etch,
        m1_draw,
        FLIP_CHIP_FEM_LAYERS["M1"],
        "M1",
    )
    if not m1_polygons:
        msg = "metal level M1 is fully etched away"
        raise ValueError(msg)
    m2_polygons = _subtractive_conductor_polygons(
        component,
        sim,
        sim_layer,
        m2_etch,
        m2_draw,
        FLIP_CHIP_FEM_LAYERS["M2"],
        "M2",
    )
    if not m2_polygons:
        msg = "metal level M2 is fully etched away"
        raise ValueError(msg)

    bump = _layer_component(component, ind_layer)
    clipped_bumps = gf.boolean(
        bump,
        sim,
        operation="and",
        layer=ind_layer,
        layer1=ind_layer,
        layer2=sim_layer,
    )
    bump_polygons = _layer_polygons(clipped_bumps, ind_layer, merge=True)
    if not bump_polygons:
        msg = "no indium bumps in the component; the two chips would not connect"
        raise ValueError(msg)

    regions = gf.Component()
    for layer, polygons in [
        (FLIP_CHIP_FEM_LAYERS["SUBSTRATE"], sim_polygons),
        (FLIP_CHIP_FEM_LAYERS["M1"], m1_polygons),
        (FLIP_CHIP_FEM_LAYERS["VACUUM"], sim_polygons),
        (FLIP_CHIP_FEM_LAYERS["BUMP"], bump_polygons),
        (FLIP_CHIP_FEM_LAYERS["M2"], m2_polygons),
        (FLIP_CHIP_FEM_LAYERS["SUBSTRATE_TOP"], sim_polygons),
    ]:
        _add_polygons(regions, layer, polygons)
    for port in component.ports:
        regions.add_port(name=port.name, port=port)
    return regions


def to_tsv_regions(component: gf.Component, chip: Chip = "bottom") -> gf.Component:
    """Convert a double-sided qpdk layout into explicit TSV FEM regions.

    The front (M1) and back (MB) metal levels both follow the subtractive
    convention of the single-chip conversion (conductor is
    ``SIM_AREA - (ETCH - DRAW)``, per ``LAYER_STACK_BACKSIDE``), and the
    ``TSV`` layer is copied to its own region. Backside shapes are drawn in
    the front-side frame, so no mirroring is applied. The regions land on the
    layer numbering of :data:`TSV_FEM_LAYERS`. With ``chip="top"`` the
    flip-chip top chip is converted instead, reading M2, MB2 and TSV2 into
    the same regions.

    Args:
        component: Layout with a ``SIM_AREA`` layer, front and back metal and
            TSV shapes of ``chip``, plus simulation ports.
        chip: Chip to convert, ``"bottom"`` or ``"top"``.

    Returns:
        Component carrying the TSV regions plus the input ports. The result is
        flat and holds no child references.

    Raises:
        ValueError: If the component carries no ``SIM_AREA`` shapes, a metal
            level has neither etch nor draw shapes, or there are no TSVs
            inside the simulation area to connect the two faces.
    """
    sim_layer = _layer_tuple(LAYER.SIM_AREA)
    sim_polygons = _layer_polygons(component, sim_layer, merge=True)
    if not sim_polygons:
        msg = "no SIM_AREA layer in the component; the FEM model would be empty"
        raise ValueError(msg)
    sim = _layer_component(component, sim_layer)

    (front_name, front_etch, front_draw), (back_name, back_etch, back_draw) = (
        _CHIP_LAYERS[chip]
    )
    m1_layer = TSV_FEM_LAYERS["M1"]
    mb_layer = TSV_FEM_LAYERS["MB"]
    m1_polygons = _subtractive_conductor_polygons(
        component,
        sim,
        sim_layer,
        _layer_tuple(front_etch),
        _layer_tuple(front_draw),
        m1_layer,
        front_name,
    )
    mb_polygons = _subtractive_conductor_polygons(
        component,
        sim,
        sim_layer,
        _layer_tuple(back_etch),
        _layer_tuple(back_draw),
        mb_layer,
        back_name,
    )

    tsv_layer = _layer_tuple(_CHIP_TSV_LAYERS[chip])
    tsv = _layer_component(component, tsv_layer)
    clipped_tsvs = gf.boolean(
        tsv,
        sim,
        operation="and",
        layer=tsv_layer,
        layer1=tsv_layer,
        layer2=sim_layer,
    )
    tsv_polygons = _layer_polygons(clipped_tsvs, tsv_layer, merge=True)
    if not tsv_polygons:
        msg = "no TSVs in the simulation area; the two faces would not connect"
        raise ValueError(msg)

    regions = gf.Component()
    for layer, polygons in [
        (TSV_FEM_LAYERS["VACUUM_BOTTOM"], sim_polygons),
        (mb_layer, mb_polygons),
        (TSV_FEM_LAYERS["SUBSTRATE"], sim_polygons),
        (TSV_FEM_LAYERS["TSV"], tsv_polygons),
        (m1_layer, m1_polygons),
        (TSV_FEM_LAYERS["VACUUM"], sim_polygons),
    ]:
        _add_polygons(regions, layer, polygons)
    for port in component.ports:
        regions.add_port(name=port.name, port=port)
    return regions


def tsv_stack(
    substrate_thickness: float = 200.0,
    vacuum_thickness: float = 500.0,
    tsv_conductivity: float = 1.0e6,
) -> Any:
    """Return a gsim layer stack for a chip with metal on both faces.

    The front metal M1 sits at ``z = 0`` on top of the silicon and the
    backside metal MB at ``z = -substrate_thickness`` below it; both become
    perfect electric conductors. The TSVs are conductive vias spanning the
    full substrate. Air fills ``vacuum_thickness`` above and below the chip.

    The default substrate thickness follows the 200 µm TSV depth of
    :cite:`mallekFabricationSuperconductingThroughsilicon2021`.

    Args:
        substrate_thickness: Silicon thickness (TSV depth) in μm.
        vacuum_thickness: Air height above and below the chip in μm.
        tsv_conductivity: Normal-state conductivity of the via lining in
            S/m. The lining is superconducting at operating temperature;
            any finite value large enough to make the via a good conductor
            works here. Without a conductivity gsim degrades the via to a
            2-D PEC sheet at its base, which no longer bridges the faces.

    Returns:
        A ``gsim.common.stack.LayerStack`` (requires gsim).
    """
    Layer, LayerStack, materials_db = _gsim_stack_types()

    silicon = material_properties["Si"]
    h = substrate_thickness
    stack = LayerStack(pdk_name="qpdk")
    layers: list[
        tuple[str, float, float, str, Literal["conductor", "dielectric", "via"]]
    ] = [
        (
            "VACUUM_BOTTOM",
            -h - vacuum_thickness,
            vacuum_thickness,
            "vacuum",
            "dielectric",
        ),
        ("MB", -h, 0, "qpdk-niobium", "conductor"),
        ("SUBSTRATE", -h, h, "qpdk-silicon", "dielectric"),
        ("TSV", -h, h, "qpdk-tsv-lining", "via"),
        ("M1", 0.0, 0, "qpdk-niobium", "conductor"),
        ("VACUUM", 0.0, vacuum_thickness, "vacuum", "dielectric"),
    ]
    for name, zmin, thickness, material, layer_type in layers:
        stack.layers[name] = Layer(
            name=name,
            gds_layer=TSV_FEM_LAYERS[name],
            zmin=zmin,
            zmax=zmin + thickness,
            thickness=thickness,
            material=material,
            layer_type=layer_type,
        )
    stack.materials = {
        "qpdk-silicon": {
            "permittivity": silicon["relative_permittivity"],
            "loss_tangent": silicon["loss_tangent"],
        },
        "qpdk-niobium": {"permittivity": 1.0},
        "qpdk-tsv-lining": {"conductivity": tsv_conductivity},
        "vacuum": materials_db["vacuum"].to_dict(),
    }
    return stack
