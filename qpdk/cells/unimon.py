r"""Unimon qubit components.

The unimon qubit consists of a Josephson junction (or SQUID) embedded within
a coplanar waveguide resonator, with two grounded :math:`\lambda/4` arms
extending from the junction. The large geometric inductance of the resonator
arms, combined with the Josephson nonlinearity, creates a qubit with large
anharmonicity and insensitivity to charge and flux noise.

References:
    - :cite:`hyyppaUnimonQubit2022`
    - :cite:`tuohinoMultimodePhysicsUnimon2024`
    - :cite:`dudaParameterOptimizationUnimon2025`
"""

from __future__ import annotations

import math
from functools import partial

import gdsfactory as gf
from gdsfactory.component import Component
from gdsfactory.typings import ComponentSpec, CrossSectionSpec

from qpdk.cells._coupling import mark_coupling_regions
from qpdk.cells.capacitor import half_circle_coupler
from qpdk.cells.junction import josephson_junction, squid_junction
from qpdk.cells.resonator import resonator
from qpdk.cells.waveguides import bend_circular, straight
from qpdk.logger import logger
from qpdk.tech import LAYER, _resolve_cross_section, _resolve_layer, get_etch_section

__all__ = ["unimon", "unimon_arm", "unimon_coupled"]


def _bend_radius(bend: Component) -> float:
    """Return the radius recorded on a bend in info or its cell settings."""
    radius = bend.info.get("radius", None)
    if radius is None:
        radius = bend.settings.get("radius", None)
    if radius is None:
        raise KeyError("Bend component does not record a radius in info or settings")
    return float(radius)


def _rotated_bounds(
    component: Component, angle: float
) -> tuple[float, float, float, float]:
    """Return the snapped bounds of a component's turned bounding box."""
    (xmin, ymin), (xmax, ymax) = component.bounds()
    radians = math.radians(angle)
    cos_angle = math.cos(radians)
    sin_angle = math.sin(radians)
    xs = [
        gf.snap.snap_to_grid(x * cos_angle - y * sin_angle)
        for x in (xmin, xmax)
        for y in (ymin, ymax)
    ]
    ys = [
        gf.snap.snap_to_grid(x * sin_angle + y * cos_angle)
        for x in (xmin, xmax)
        for y in (ymin, ymax)
    ]
    return min(xs), min(ys), max(xs), max(ys)


def _validate_chip_face(
    cross_section: gf.CrossSection,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Validate the M1 front chip face and return its draw and etch layers."""
    layer = cross_section.layer
    if layer is None:
        raise ValueError("Unimon cross-section must define a conductor layer")
    draw_layer = _resolve_layer(layer)
    etch_section = get_etch_section(cross_section)
    etch_layer = _resolve_layer(etch_section.layer)
    expected_draw = _resolve_layer(LAYER.M1_DRAW)
    expected_etch = _resolve_layer(LAYER.M1_ETCH)
    if (draw_layer, etch_layer) != (expected_draw, expected_etch):
        raise ValueError(
            "Unsupported chip face for unimon SQUID assembly: expected "
            f"M1_DRAW/M1_ETCH, got {draw_layer} and {etch_layer}"
        )
    return draw_layer, etch_layer


def _validate_patch_contacts(
    component: Component,
    junction_ref: gf.Instance,
    arm_refs: tuple[gf.Instance, gf.Instance],
    patch_layer: tuple[int, int],
    arm_layer: tuple[int, int],
) -> None:
    """Raise ValueError unless every junction patch contacts a resonator arm."""
    junction = junction_ref.to_component()
    junction.flatten()
    patch_polygons = junction.polygons(patch_layer)
    if not patch_polygons:
        raise ValueError(
            "Unimon junction has no connected JJ_PATCH contacts for both resonator arms"
        )
    contact_polygons = 0
    for arm_ref in arm_refs:
        contact = gf.boolean(
            component,
            arm_ref.to_component(),
            operation="and",
            layer=arm_layer,
            layer1=patch_layer,
            layer2=arm_layer,
        )
        polygons = contact.polygons(arm_layer)
        if contact.area(arm_layer) <= 0 or not polygons:
            raise ValueError("A unimon arm has no contact with a junction patch")
        contact_polygons += len(polygons)
    if contact_polygons != len(patch_polygons):
        raise ValueError(
            "Unimon junction has disconnected patch contacts: every JJ_PATCH "
            "patch must contact a resonator arm"
        )


@gf.cell(symbol="symbols/resonator_quarter_wave.svg", tags=["qubits", "resonators"])
def unimon_arm(
    arm_length: float = 3000.0,
    arm_meanders: int = 6,
    bend_spec: ComponentSpec = bend_circular,
    cross_section: CrossSectionSpec = "cpw",
    junction_gap: float = 6.0,
) -> Component:
    """Creates a quarter-wave resonator arm for the unimon qubit.

    Args:
        arm_length: Length of the resonator arm in µm.
        arm_meanders: Number of meanders in the arm.
        bend_spec: Specification for the bend component.
        cross_section: Cross-section specification for the arm.
        junction_gap: Gap for the junction in µm.

    Returns:
        Component: The quarter-wave resonator arm component.

    Raises:
        ValueError: If the cross-section has no conductor layer.
    """
    c = gf.Component()
    cross_section_obj = _resolve_cross_section(cross_section)
    layer = cross_section_obj.layer
    if layer is None:
        raise ValueError("Unimon cross-section must define a conductor layer")
    draw_layer = _resolve_layer(layer)
    bend = gf.get_component(
        bend_spec, cross_section=cross_section_obj, angle=180, angular_step=4
    )
    # v9 records each bend length to 3 decimals.
    bend_length = round(bend.info["length"], 3)
    # With end_with_bend=True, there are arm_meanders straight sections.
    # We add an extra half straight, so total straights = arm_meanders + 0.5
    length_per_one_straight = (arm_length - arm_meanders * bend_length) / (
        arm_meanders + 0.5
    )
    base_resonator_length = (
        arm_meanders * bend_length + arm_meanders * length_per_one_straight
    )

    # Create the base quarter-wave resonator arm ending with a bend
    arm_base = resonator(
        length=base_resonator_length,
        meanders=arm_meanders,
        bend_spec=bend_spec,
        cross_section=cross_section,
        open_start=False,  # shorted at far end (port o1)
        open_end=False,  # open end connects to junction
        end_with_bend=True,
    )

    # Short straight CPW section to be attached after the bend.
    # Its length matches half of the resonator straight lengths minus half the gap.
    half_straight_length = (length_per_one_straight / 2) - (junction_gap / 2)
    half_straight = straight(
        length=half_straight_length,
        cross_section=cross_section_obj,
    )

    arm_base_ref = c.add_ref(arm_base)
    half_straight_ref = c.add_ref(half_straight)
    half_straight_ref.connect(
        "o1",
        arm_base_ref.ports["o2"],
        allow_width_mismatch=True,
        allow_layer_mismatch=True,
    )

    c.add_port("o1", port=arm_base_ref.ports["o1"])
    c.add_port("o2", port=half_straight_ref.ports["o2"])

    cross_section_etch_section = get_etch_section(cross_section_obj)
    # Add a port for readout coupling at the center of the last bend
    # We find the last bend instance in the resonator
    bend_instances = [inst for inst in arm_base.insts if "bend" in inst.cell.name]
    if bend_instances:
        last_bend = bend_instances[-1]
        radius = _bend_radius(bend)
        # Record the actual bend radius used so downstream cells (e.g. unimon)
        # can place readout couplers concentric with the meander bends.
        c.info["radius"] = radius
        # Locate the center of curvature of the last meander bend.
        # The bbox extends radius + width/2 + etch_width beyond the
        # center in every direction that the arc reaches.
        bbox = last_bend.bbox
        half_cpw = cross_section_obj.width / 2 + cross_section_etch_section.width
        if abs(bbox.left) > abs(bbox.right):
            center_x = bbox.left + radius + half_cpw
            orientation = 180  # Pointing LEFT
        else:
            center_x = bbox.right - radius - half_cpw
            orientation = 0  # Pointing RIGHT

        c.add_port(
            name="readout",
            center=(
                center_x,
                bbox.top - radius - half_cpw,
            ),
            width=cross_section_obj.width,
            orientation=orientation,
            layer=draw_layer,
            port_type="placement",
        )

    return c


@gf.cell(
    symbol="symbols/unimon.svg",
    tags=["qubits"],
)
def unimon(
    arm_length: float = 3000.0,
    arm_meanders: int = 6,
    bend_spec: ComponentSpec = bend_circular,
    cross_section: CrossSectionSpec = "cpw",
    junction_spec: ComponentSpec = partial(
        squid_junction,
        junction_spec=partial(
            josephson_junction,
            junction_overlap_displacement=1.8,
            wide_straight_length=4.0,
            narrow_straight_length=0.5,
            taper_length=4,
        ),
    ),
    junction_gap: float = 10.0,
    junction_etch_width: float = 22.0,
) -> Component:
    r"""Creates a unimon qubit from two grounded :math:`\lambda/4` CPW resonator arms connected by a SQUID junction.

    The unimon is a superconducting qubit consisting of a single Josephson
    junction (or SQUID for flux tunability) embedded in the center of
    a two grounded :math:`\lambda/4` CPW resonators, providing
    a large geometric inductance that, together with the Josephson
    nonlinearity, yields high anharmonicity and resilience to charge noise.

    .. svgbob::

        o1 (shorted to ground)
        ┌──
        │     :math:`\lambda/4`
        └─┐    resonator arm
          │    (meandered)
        ┌─┘
        │
        └X┐  junction (SQUID)
          │
        ┌─┘
        │     :math:`\lambda/4`
        └─┐   resonator arm
          │   (meandered)
        ──┘
        o2 (shorted to ground)

    See :cite:`hyyppaUnimonQubit2022,tuohinoMultimodePhysicsUnimon2024` for details.

    Args:
        arm_length: Length of each :math:`\lambda/4` resonator arm in µm.
        arm_meanders: Number of meander sections in each arm.
        bend_spec: Specification for the bend component used in meanders.
        cross_section: Cross-section specification for the resonator arms.
        junction_spec: Component specification for the junction (SQUID) component.
        junction_gap: Length of the etched gap on which the junction sits in µm.
        junction_etch_width: Width of the etched region where the junction sits in µm.

    Returns:
        Component: A gdsfactory component with the unimon qubit geometry.
    """
    c = gf.Component()

    cross_section_obj = _resolve_cross_section(cross_section)
    arm_layer, _ = _validate_chip_face(cross_section_obj)
    cross_section_etch_section = get_etch_section(cross_section_obj)
    arm = unimon_arm(
        arm_length=arm_length,
        arm_meanders=arm_meanders,
        bend_spec=bend_spec,
        cross_section=cross_section,
        junction_gap=junction_gap,
    )

    # Place the SQUID junction at the center. Keep the rotated junction as a
    # live exact reference so the hierarchy and netlist stay intact.
    junction_comp = gf.get_component(junction_spec)
    xmin, ymin, xmax, ymax = _rotated_bounds(junction_comp, -45)
    junction_width = ymax - ymin
    junction_ref = c.add_ref_off_grid(
        junction_comp,
        x=gf.snap.snap_to_grid(-(xmin + xmax) / 2),
        y=gf.snap.snap_to_grid(-(ymin + ymax) / 2),
        angle=-45.0,
    )

    gap_comp = gf.c.rectangle(
        size=(junction_gap, junction_etch_width),
        layer=cross_section_etch_section.layer,
        centered=True,
        port_type="optical",
        port_orientations=(0, 180),
    )

    gap_ref = c.add_ref(gap_comp)
    gap_ref.center = (0.0, 0.0)
    gap_ref.rotate(90)

    arm_top_ref = c.add_ref(arm)
    arm_top_ref.connect(
        "o2",
        gap_ref.ports["o2"],
        allow_width_mismatch=True,
        allow_layer_mismatch=True,
        allow_type_mismatch=True,
    )
    arm_bottom_ref = c.add_ref(arm)
    arm_bottom_ref.rotate(180)
    arm_bottom_ref.connect(
        "o2",
        gap_ref.ports["o1"],
        allow_width_mismatch=True,
        allow_layer_mismatch=True,
        allow_type_mismatch=True,
    )

    # Rotate the children to stand the qubit upright.
    for ref in (junction_ref, gap_ref, arm_top_ref, arm_bottom_ref):
        ref.rotate(-90)

    _validate_patch_contacts(
        c,
        junction_ref,
        (arm_top_ref, arm_bottom_ref),
        _resolve_layer(LAYER.JJ_PATCH),
        arm_layer,
    )

    c.add_port("o1", port=arm_top_ref.ports["o1"], port_type="placement")
    c.add_port("o2", port=arm_bottom_ref.ports["o1"], port_type="placement")

    # Promote readout ports for coupling
    c.add_port("readout_top", port=arm_top_ref.ports["readout"])
    c.add_port("readout_bottom", port=arm_bottom_ref.ports["readout"])

    # Add placement port for the junction center
    c.add_port(
        name="junction",
        center=(0.0, 0.0),
        width=junction_width,
        orientation=0,
        layer=LAYER.JJ_AREA,
        port_type="placement",
    )

    # Add metadata
    c.info["qubit_type"] = "unimon"
    c.info["arm_length"] = arm_length
    c.info["total_resonator_length"] = 2 * arm_length
    c.info["meander_radius"] = arm.info.get("radius", 100.0)

    return c


@gf.cell(
    symbol="symbols/unimon_coupled.svg",
    tags=["qubits", "couplers"],
)
def unimon_coupled(
    arm_length: float = 3000.0,
    arm_meanders: int = 6,
    bend_spec: ComponentSpec = bend_circular,
    cross_section: CrossSectionSpec = "cpw",
    junction_spec: ComponentSpec = partial(
        squid_junction,
        junction_spec=partial(
            josephson_junction,
            junction_overlap_displacement=1.8,
            wide_straight_length=4.0,
            narrow_straight_length=0.5,
            taper_length=4,
        ),
    ),
    junction_gap: float = 6.0,
    junction_etch_width: float = 22.0,
    coupling_gap: float = 30.0,
    coupling_angle: float = 180.0,
    coupling_extension_length: float = 50.0,
    cross_section_non_resonator: CrossSectionSpec = "cpw",
) -> Component:
    r"""Creates a unimon qubit with a half-circle coupling waveguide for readout.

    This component combines a :func:`unimon` qubit with a half-circle coupler
    placed at a specified gap for proximity coupling to a readout resonator.

    .. svgbob::

        o1 (shorted to ground)
        ┌──
        │
        └─┐
          │
        ┌─┘
        │ ─┐
        └X┐│
          │+-- coupling_o3
        ┌─┘│
        │ ─┘
        └─┐
          │
        ──┘
        o2 (shorted to ground)

    Args:
        arm_length: Length of each :math:`\lambda/4` resonator arm in µm.
        arm_meanders: Number of meander sections in each arm.
        bend_spec: Specification for the bend component used in meanders.
        cross_section: Cross-section specification for the resonator arms.
        junction_spec: Component specification for the junction (SQUID) component.
        junction_gap: Length of the etched gap on which the junction sits in µm.
        junction_etch_width: Width of the etched region where the junction sits in µm.
        coupling_gap: Edge-to-edge gap between M1_DRAW centre conductors of the
            unimon resonator and the coupling waveguide in µm. The coupling
            radius is automatically computed as
            ``meander_radius + coupling_gap + width_resonator/2 + width_coupler/2``
            to ensure a uniform gap across the bend.
        coupling_angle: Angle of the circular arc in degrees.
        coupling_extension_length: Length of the straight sections extending from the
            ends of the half-circle in μm.
        cross_section_non_resonator: Cross-section for the coupling waveguide.

    Returns:
        Component: A gdsfactory component with the unimon and half-circle coupler.
    """
    c = gf.Component()

    unimon_ref = c.add_ref(
        unimon(
            arm_length=arm_length,
            arm_meanders=arm_meanders,
            bend_spec=bend_spec,
            cross_section=cross_section,
            junction_spec=junction_spec,
            junction_gap=junction_gap,
            junction_etch_width=junction_etch_width,
        )
    )

    # Compute coupling_radius so that the edge-to-edge gap between the
    # M1_DRAW centre conductors equals coupling_gap for concentric arcs.
    meander_radius = unimon_ref.cell.info["meander_radius"]
    xs_resonator = _resolve_cross_section(cross_section)
    xs_coupler = _resolve_cross_section(cross_section_non_resonator)
    coupling_radius = (
        meander_radius + coupling_gap + xs_resonator.width / 2 + xs_coupler.width / 2
    )

    # Warn if the coupler would cross a meander straight: the straights beyond
    # the two adjacent to the last bend sit at odd multiples of the bend radius
    # from the bend center, so a small bend radius can bring the concentric
    # coupler into M1_DRAW overlap with them.
    half_width_sum = (xs_resonator.width + xs_coupler.width) / 2
    for k in range(1, arm_meanders - 1):
        straight_distance = (2 * k + 1) * meander_radius
        if abs(coupling_radius - straight_distance) < half_width_sum:
            logger.warning(
                "coupling_radius {} µm is within {} µm of a meander straight at "
                "{} µm from the last bend center, so the readout coupler would "
                "overlap the resonator M1_DRAW metal. Use a larger bend radius "
                "or coupling_gap.",
                coupling_radius,
                half_width_sum,
                straight_distance,
            )

    coupler = c.add_ref(
        half_circle_coupler(
            radius=coupling_radius,
            angle=coupling_angle,
            extension_length=coupling_extension_length,
            cross_section=cross_section_non_resonator,
        )
    )

    # Align coupler anchor (at arc center) with the unimon readout port
    # (at the meander bend center) for concentric alignment and uniform gap
    coupler.connect(
        "anchor",
        unimon_ref.ports["readout_top"],
        allow_width_mismatch=True,
        allow_layer_mismatch=True,
    )

    for port in unimon_ref.ports:
        if port.name == "readout_top":
            continue  # connected to coupler anchor internally
        c.add_port(f"unimon_{port.name}", port=port)

    for port in coupler.ports:
        if port.name == "anchor":
            continue  # anchor was used for alignment, not an external port
        c.add_port(f"coupling_{port.name}", port=port)

    mark_coupling_regions(c, unimon_ref, coupler, gap=coupling_gap)

    c.info.update(unimon_ref.cell.info)
    c.info["coupling_gap"] = coupling_gap
    c.info["coupling_radius"] = coupling_radius

    return c
