"""Resonator cells for gdsfactory 10."""

from __future__ import annotations

import gdsfactory as gf
from gdsfactory.component import Component
from gdsfactory.typings import ComponentSpec, CrossSectionSpec

from qpdk.cells.resonator_sections import resonator_meander
from qpdk.cells.waveguides import (
    bend_circular,
    coupler_straight,
    open_2_port,
    short,
    straight,
)
from qpdk.tech import _etch_band, _resolve_cross_section


def _cross_section_name(cross_section: gf.CrossSection) -> str:
    """Return the unqualified cross-section name recorded in cell info."""
    return cross_section.name.rsplit(".", 1)[-1]


def _resonator_straight(
    length: float,
    meanders: int,
    bend: Component,
    cross_section: CrossSectionSpec,
    *,
    start_with_bend: bool,
    end_with_bend: bool,
) -> tuple[int, Component | None, float]:
    """Return the snapped straight section and realized resonator length."""
    straight_count = meanders + 1 - int(start_with_bend) - int(end_with_bend)
    if straight_count < 0:
        raise ValueError(
            "Cannot have fewer than 0 straight sections. Reduce meanders or adjust bend start/end settings."
        )

    # v9 records each bend length to 3 decimals; matching it avoids 1 nm shifts on the grid.
    bend_length = meanders * round(bend.info["length"], 3)
    if straight_count == 0:
        return straight_count, None, bend_length

    straight_length = (length - bend_length) / straight_count
    if straight_length <= 0:
        raise ValueError(
            f"Resonator length {length} is too short for {meanders} meanders with current bend spec {bend}. "
            "Increase length, reduce meanders, or change the bend spec."
        )

    straight_comp = straight(length=straight_length, cross_section=cross_section)
    actual_length = bend_length + straight_count * straight_comp.info["length"]
    return straight_count, straight_comp, actual_length


def _add_etch_at_port(
    component: Component,
    etch_component: Component,
    connect_port_name: str,
    reference_port: gf.Port,
    etch_output_port: str,
    output_port: str,
) -> None:
    """Attach an etch patch to a resonator end and expose its outer port."""
    open_etch = component.add_ref(etch_component)
    open_etch.connect(
        connect_port_name,
        reference_port,
        allow_width_mismatch=True,
        allow_layer_mismatch=True,
    )
    component.add_port(output_port, port=open_etch.ports[etch_output_port])


@gf.cell(symbol="symbols/resonator.svg", tags=["resonators"])
def resonator(
    length: float = 4000.0,
    meanders: int = 6,
    bend_spec: ComponentSpec = bend_circular,
    cross_section: CrossSectionSpec = "cpw",
    *,
    start_with_bend: bool = False,
    end_with_bend: bool = False,
    open_start: bool = True,
    open_end: bool = False,
) -> Component:
    """Creates a meandering coplanar waveguide resonator.

    Changing `open_start` and `open_end` appropriately allows creating
    a shorted quarter-wave resonator or an open half-wave resonator.

    .. svgbob::

        o1 ─────┐
                │
        ┌───────┘
        │
        └───────┐
                │
        ┌───────┘
        │
        └────── o2

    See :cite:`m.pozarMicrowaveEngineering2012` for details

    Args:
        length: Length of the resonator in um.
        meanders: Number of meander sections to fit the resonator in a compact area.
        bend_spec: Specification for the bend component used in meanders.
        cross_section: Cross-section specification for the resonator.
        start_with_bend: If True, starts the resonator with a bend.
        end_with_bend: If True, ends the resonator with a bend.
        open_start: If True, adds an etch section at the start of the resonator.
        open_end: If True, adds an etch section at the end of the resonator.

    Returns:
        Component: A gdsfactory component with meandering resonator geometry.

    Raises:
        ValueError: If length is too short for the requested meanders.
    """
    c = Component()
    xs = _resolve_cross_section(cross_section)
    # A rehydrated callable spec arrives as its resolved default component.
    if isinstance(bend_spec, Component) and bend_spec.reference is not None:
        bend_spec = bend_spec.reference
    bend = gf.get_component(bend_spec, cross_section=xs, angle=180, angular_step=4)

    _, straight_comp, actual_length = _resonator_straight(
        length,
        meanders,
        bend,
        xs,
        start_with_bend=start_with_bend,
        end_with_bend=end_with_bend,
    )

    previous_port = None
    first_ref = None
    last_ref = None

    for i in range(meanders):
        if i == 0 and start_with_bend:
            bend_ref = c.add_ref(bend)
            if i % 2 == 0:
                bend_ref.mirror()
                bend_ref.rotate(90)
            first_ref = bend_ref
            previous_port = bend_ref.ports["o2"]
        else:
            if straight_comp is None:
                raise ValueError("straight_comp is required but not initialized.")
            straight_ref = c.add_ref(straight_comp)
            if i == 0:
                first_ref = straight_ref
            else:
                if previous_port is None:
                    raise ValueError("previous_port is required but not initialized.")
                straight_ref.connect("o1", previous_port)

            bend_ref = c.add_ref(bend)
            if i % 2 == 0:
                bend_ref.mirror()
                bend_ref.rotate(90)

            bend_ref.connect("o1", straight_ref.ports["o2"])
            previous_port = bend_ref.ports["o2"]

        last_ref = bend_ref

    if not end_with_bend:
        if straight_comp is None:
            raise ValueError("straight_comp is required but not initialized.")
        final_straight_ref = c.add_ref(straight_comp)
        if previous_port:
            final_straight_ref.connect("o1", previous_port)
        last_ref = final_straight_ref
        if first_ref is None:
            first_ref = final_straight_ref

    if first_ref is None or last_ref is None:
        raise ValueError("Resonator could not be generated correctly.")

    if open_end or open_start:
        etch_layer, etch_width = _etch_band(xs)
        open_etch_comp = gf.c.rectangle(
            size=(etch_width, 2 * etch_width + xs.width),
            layer=etch_layer,
            centered=True,
            port_type="electrical",
            port_orientations=(0, 180),
        )

        if open_end:
            _add_etch_at_port(
                c,
                open_etch_comp,
                "e1",
                last_ref.ports["o2"],
                "e2",
                "o2",
            )
        if open_start:
            _add_etch_at_port(
                c,
                open_etch_comp,
                "e2",
                first_ref.ports["o1"],
                "e1",
                "o1",
            )

    if not open_end:
        c.add_port("o2", port=last_ref.ports["o2"])

    if not open_start:
        c.add_port("o1", port=first_ref.ports["o1"])

    c.info["length"] = actual_length
    c.info["resonator_type"] = (
        "half_wave" if open_start and open_end else "quarter_wave"
    )
    c.info["cross_section_name"] = _cross_section_name(xs)

    return c


@gf.cell(symbol="symbols/resonator_quarter_wave.svg", tags=["resonators"])
def resonator_quarter_wave(
    length: float = 4000.0,
    meanders: int = 6,
    bend_spec: ComponentSpec = bend_circular,
    cross_section: CrossSectionSpec = "cpw",
    *,
    start_with_bend: bool = False,
    end_with_bend: bool = False,
    open_start: bool = False,
    open_end: bool = True,
) -> Component:
    """Return a quarter-wave resonator with its electrical model boundary.

    Args:
        length: Total resonator length in um.
        meanders: Number of meander bends.
        bend_spec: Component used for each bend.
        cross_section: Resonator cross section.
        start_with_bend: Start the path with a bend.
        end_with_bend: End the path with a bend.
        open_start: Leave the start open instead of shorting it.
        open_end: Leave the end open instead of shorting it.
    """
    return resonator(
        length=length,
        meanders=meanders,
        bend_spec=bend_spec,
        cross_section=cross_section,
        start_with_bend=start_with_bend,
        end_with_bend=end_with_bend,
        open_start=open_start,
        open_end=open_end,
    )


@gf.cell(symbol="symbols/resonator_half_wave.svg", tags=["resonators"])
def resonator_half_wave(
    length: float = 4000.0,
    meanders: int = 6,
    bend_spec: ComponentSpec = bend_circular,
    cross_section: CrossSectionSpec = "cpw",
    *,
    start_with_bend: bool = False,
    end_with_bend: bool = False,
    open_start: bool = True,
    open_end: bool = True,
) -> Component:
    """Return a half-wave resonator with its electrical model boundary.

    Args:
        length: Total resonator length in um.
        meanders: Number of meander bends.
        bend_spec: Component used for each bend.
        cross_section: Resonator cross section.
        start_with_bend: Start the path with a bend.
        end_with_bend: End the path with a bend.
        open_start: Leave the start open instead of shorting it.
        open_end: Leave the end open instead of shorting it.
    """
    return resonator(
        length=length,
        meanders=meanders,
        bend_spec=bend_spec,
        cross_section=cross_section,
        start_with_bend=start_with_bend,
        end_with_bend=end_with_bend,
        open_start=open_start,
        open_end=open_end,
    )


@gf.cell(tags=["resonators"])
def resonator_quarter_wave_bend_start(
    length: float = 4000.0,
    meanders: int = 6,
    bend_spec: ComponentSpec = bend_circular,
    cross_section: CrossSectionSpec = "cpw",
    *,
    start_with_bend: bool = True,
    end_with_bend: bool = False,
    open_start: bool = False,
    open_end: bool = True,
) -> Component:
    """Return a quarter-wave resonator that starts with a bend.

    Args:
        length: Total resonator length in µm.
        meanders: Number of meander bends.
        bend_spec: Component used for each bend.
        cross_section: Resonator cross section.
        start_with_bend: Start the path with a bend.
        end_with_bend: End the path with a bend.
        open_start: Leave the start open instead of shorting it.
        open_end: Leave the end open instead of shorting it.
    """
    return resonator_quarter_wave(
        length=length,
        meanders=meanders,
        bend_spec=bend_spec,
        cross_section=cross_section,
        start_with_bend=start_with_bend,
        end_with_bend=end_with_bend,
        open_start=open_start,
        open_end=open_end,
    )


@gf.cell(tags=["resonators"])
def resonator_half_wave_bend_start(
    length: float = 4000.0,
    meanders: int = 6,
    bend_spec: ComponentSpec = bend_circular,
    cross_section: CrossSectionSpec = "cpw",
    *,
    start_with_bend: bool = True,
    end_with_bend: bool = False,
    open_start: bool = True,
    open_end: bool = True,
) -> Component:
    """Return a half-wave resonator that starts with a bend.

    Args:
        length: Total resonator length in µm.
        meanders: Number of meander bends.
        bend_spec: Component used for each bend.
        cross_section: Resonator cross section.
        start_with_bend: Start the path with a bend.
        end_with_bend: End the path with a bend.
        open_start: Leave the start open instead of shorting it.
        open_end: Leave the end open instead of shorting it.
    """
    return resonator_half_wave(
        length=length,
        meanders=meanders,
        bend_spec=bend_spec,
        cross_section=cross_section,
        start_with_bend=start_with_bend,
        end_with_bend=end_with_bend,
        open_start=open_start,
        open_end=open_end,
    )


@gf.cell(tags=["resonators"])
def resonator_quarter_wave_bend_end(
    length: float = 4000.0,
    meanders: int = 6,
    bend_spec: ComponentSpec = bend_circular,
    cross_section: CrossSectionSpec = "cpw",
    *,
    start_with_bend: bool = False,
    end_with_bend: bool = True,
    open_start: bool = False,
    open_end: bool = True,
) -> Component:
    """Return a quarter-wave resonator that ends with a bend.

    Args:
        length: Total resonator length in µm.
        meanders: Number of meander bends.
        bend_spec: Component used for each bend.
        cross_section: Resonator cross section.
        start_with_bend: Start the path with a bend.
        end_with_bend: End the path with a bend.
        open_start: Leave the start open instead of shorting it.
        open_end: Leave the end open instead of shorting it.
    """
    return resonator_quarter_wave(
        length=length,
        meanders=meanders,
        bend_spec=bend_spec,
        cross_section=cross_section,
        start_with_bend=start_with_bend,
        end_with_bend=end_with_bend,
        open_start=open_start,
        open_end=open_end,
    )


@gf.cell(tags=["resonators"])
def resonator_half_wave_bend_end(
    length: float = 4000.0,
    meanders: int = 6,
    bend_spec: ComponentSpec = bend_circular,
    cross_section: CrossSectionSpec = "cpw",
    *,
    start_with_bend: bool = False,
    end_with_bend: bool = True,
    open_start: bool = True,
    open_end: bool = True,
) -> Component:
    """Return a half-wave resonator that ends with a bend.

    Args:
        length: Total resonator length in µm.
        meanders: Number of meander bends.
        bend_spec: Component used for each bend.
        cross_section: Resonator cross section.
        start_with_bend: Start the path with a bend.
        end_with_bend: End the path with a bend.
        open_start: Leave the start open instead of shorting it.
        open_end: Leave the end open instead of shorting it.
    """
    return resonator_half_wave(
        length=length,
        meanders=meanders,
        bend_spec=bend_spec,
        cross_section=cross_section,
        start_with_bend=start_with_bend,
        end_with_bend=end_with_bend,
        open_start=open_start,
        open_end=open_end,
    )


@gf.cell(tags=["resonators"])
def resonator_quarter_wave_bend_both(
    length: float = 4000.0,
    meanders: int = 6,
    bend_spec: ComponentSpec = bend_circular,
    cross_section: CrossSectionSpec = "cpw",
    *,
    start_with_bend: bool = True,
    end_with_bend: bool = True,
    open_start: bool = False,
    open_end: bool = True,
) -> Component:
    """Return a quarter-wave resonator that starts and ends with a bend.

    Args:
        length: Total resonator length in µm.
        meanders: Number of meander bends.
        bend_spec: Component used for each bend.
        cross_section: Resonator cross section.
        start_with_bend: Start the path with a bend.
        end_with_bend: End the path with a bend.
        open_start: Leave the start open instead of shorting it.
        open_end: Leave the end open instead of shorting it.
    """
    return resonator_quarter_wave(
        length=length,
        meanders=meanders,
        bend_spec=bend_spec,
        cross_section=cross_section,
        start_with_bend=start_with_bend,
        end_with_bend=end_with_bend,
        open_start=open_start,
        open_end=open_end,
    )


@gf.cell(tags=["resonators"])
def resonator_half_wave_bend_both(
    length: float = 4000.0,
    meanders: int = 6,
    bend_spec: ComponentSpec = bend_circular,
    cross_section: CrossSectionSpec = "cpw",
    *,
    start_with_bend: bool = True,
    end_with_bend: bool = True,
    open_start: bool = True,
    open_end: bool = True,
) -> Component:
    """Return a half-wave resonator that starts and ends with a bend.

    Args:
        length: Total resonator length in µm.
        meanders: Number of meander bends.
        bend_spec: Component used for each bend.
        cross_section: Resonator cross section.
        start_with_bend: Start the path with a bend.
        end_with_bend: End the path with a bend.
        open_start: Leave the start open instead of shorting it.
        open_end: Leave the end open instead of shorting it.
    """
    return resonator_half_wave(
        length=length,
        meanders=meanders,
        bend_spec=bend_spec,
        cross_section=cross_section,
        start_with_bend=start_with_bend,
        end_with_bend=end_with_bend,
        open_start=open_start,
        open_end=open_end,
    )


@gf.cell(
    symbol="symbols/resonator_coupled.svg",
    tags=["resonators", "couplers"],
)
def resonator_coupled(
    length: float = 4000.0,
    meanders: int = 6,
    bend_spec: ComponentSpec = bend_circular,
    cross_section: CrossSectionSpec = "cpw",
    *,
    start_with_bend: bool = False,
    end_with_bend: bool = False,
    open_start: bool = True,
    open_end: bool = False,
    cross_section_non_resonator: CrossSectionSpec = "cpw",
    coupling_straight_length: float = 200.0,
    coupling_gap: float = 20.0,
) -> Component:
    """Creates a meandering coplanar waveguide resonator with a coupling waveguide.

    This component combines a resonator with a parallel coupling waveguide placed
    at a specified gap for proximity coupling. Similar to the design described in
    :cite:`besedinQualityFactorTransmission2018a`.

    The coupling waveguide centre sits the non-resonator trace width plus
    ``coupling_gap`` above the resonator centre, matching the v9 displacement.
    The edge-to-edge gap is therefore ``coupling_gap`` only when both
    cross-sections have the same width.

    .. svgbob::

        coupling_o1 ─────────────── coupling_o2
                     coupling_gap
        resonator_o1 ───────┐
                            │
        ┌───────────────────┘
        │
        └───────────────────┐
                            │
        ┌───────────────────┘
        │
        └──── resonator_o2

    Args:
        length: Length of the resonator in um.
        meanders: Number of meander sections to fit the resonator in a compact area.
        bend_spec: Specification for the bend component used in meanders.
        cross_section: Cross-section specification for the resonator.
        start_with_bend: If True, starts the resonator with a bend.
        end_with_bend: If True, ends the resonator with a bend.
        open_start: If True, adds an etch section at the start of the resonator.
        open_end: If True, adds an etch section at the end of the resonator.
        cross_section_non_resonator: Cross-section specification for the coupling waveguide.
        coupling_straight_length: Length of the coupling waveguide section in um.
        coupling_gap: Nominal edge-to-edge gap between the resonator and
            coupling waveguide in um for equal trace widths.

    Returns:
        Component: A gdsfactory component with meandering resonator and coupling waveguide.
    """
    c = Component()

    resonator_ref = c.add_ref(
        resonator(
            length=length,
            meanders=meanders,
            bend_spec=bend_spec,
            cross_section=cross_section,
            start_with_bend=start_with_bend,
            end_with_bend=end_with_bend,
            open_start=open_start,
            open_end=open_end,
        )
    )

    xs_non_resonator = _resolve_cross_section(cross_section_non_resonator)
    coupling_wg = straight(
        length=coupling_straight_length,
        cross_section=xs_non_resonator,
    )
    coupling_ref = c.add_ref(coupling_wg)

    coupling_ref.movey(coupling_gap + xs_non_resonator.width)
    coupling_ref.xmin = resonator_ref.ports["o1"].x

    for port in resonator_ref.ports:
        c.add_port(f"resonator_{port.name}", port=port)

    for port in coupling_ref.ports:
        c.add_port(f"coupling_{port.name}", port=port)

    c.info.update(resonator_ref.cell.info)
    c.info["coupling_length"] = coupling_straight_length
    c.info["coupling_gap"] = coupling_gap

    return c


@gf.cell(
    symbol="symbols/quarter_wave_resonator_coupled.svg",
    tags=["resonators", "couplers"],
)
def quarter_wave_resonator_coupled(
    length: float = 4000.0,
    meanders: int = 6,
    bend_spec: ComponentSpec = bend_circular,
    cross_section: CrossSectionSpec = "cpw",
    *,
    start_with_bend: bool = False,
    end_with_bend: bool = False,
    cross_section_non_resonator: CrossSectionSpec = "cpw",
    coupling_straight_length: float = 200.0,
    coupling_gap: float = 20.0,
) -> Component:
    """Creates a quarter-wave resonator with a coupling waveguide.

    Composes a straight coupler, the meander, and explicit open and short
    terminations. The meander starts at the coupler output so that the trace
    leaves the coupling gap at ``coupling_straight_length``. Layouts with no
    usable first straight section retain the unsplit coupled-resonator cell.

    The coupling waveguide centre sits its own width plus ``coupling_gap``
    above the resonator centre, matching the v9 displacement. The edge-to-edge
    gap is therefore ``coupling_gap`` only when both cross-sections have the
    same width.

    The terminations are fixed: the coupled end is open and the far end is
    shorted. Use :func:`~qpdk.cells.resonator.resonator_coupled` if other
    terminations are needed.

    .. svgbob::

        coupling_o1 ─────────────── coupling_o2
                     coupling_gap
        resonator_o1 ───────┐
                            │
        ┌───────────────────┘
        │
        └───────────────────┐
                            │
        ┌───────────────────┘
        │
        └──── (shorted, no port)

    Args:
        length: Length of the resonator in um.
        meanders: Number of meander sections to fit the resonator in a compact area.
        bend_spec: Specification for the bend component used in meanders.
        cross_section: Cross-section specification for the resonator.
        start_with_bend: If True, starts the resonator with a bend.
        end_with_bend: If True, ends the resonator with a bend.
        cross_section_non_resonator: Cross-section specification for the coupling waveguide.
        coupling_straight_length: Length of the coupling waveguide section in um.
        coupling_gap: Nominal edge-to-edge gap between the resonator and
            coupling waveguide in um for equal trace widths.

    Returns:
        The coupled quarter-wave resonator component.

    Raises:
        ValueError: If the requested length is too short for its meanders.
    """
    c = Component()
    xs = _resolve_cross_section(cross_section)
    bend = gf.get_component(bend_spec, cross_section=xs, angle=180, angular_step=4)
    straight_count = 0
    first_straight_length = 0.0
    actual_length = length
    if not start_with_bend and meanders > 0:
        straight_count, first_straight, actual_length = _resonator_straight(
            length,
            meanders,
            bend,
            xs,
            start_with_bend=False,
            end_with_bend=end_with_bend,
        )
        if first_straight is None:
            raise ValueError("A coupling section requires a first straight section.")
        first_straight_length = gf.snap.snap_to_grid(first_straight.info["length"])

    # The split meander starts with a bend, so it needs a straight beyond the
    # first one; with only one straight the unsplit coupled cell is used.
    if (
        start_with_bend
        or meanders == 0
        or straight_count <= 1
        or coupling_straight_length >= first_straight_length
    ):
        res_ref = c << resonator_coupled(
            length=length,
            meanders=meanders,
            bend_spec=bend_spec,
            cross_section=cross_section,
            start_with_bend=start_with_bend,
            end_with_bend=end_with_bend,
            open_start=True,
            open_end=False,
            cross_section_non_resonator=cross_section_non_resonator,
            coupling_straight_length=coupling_straight_length,
            coupling_gap=coupling_gap,
        )
        coupling_center = res_ref.ports["coupling_o1"].center
        res_ref.move((-coupling_center[0], -coupling_center[1]))
        short_ref = c << short()
        short_ref.connect(
            "o1",
            res_ref.ports["resonator_o2"],
            allow_width_mismatch=True,
            allow_layer_mismatch=True,
        )
        for port in res_ref.ports:
            if port.name != "resonator_o2":
                c.add_port(port=port)
        c.info.update(res_ref.cell.info)
        return c

    coupling_ref = c << coupler_straight(
        length=coupling_straight_length,
        gap=coupling_gap,
        cross_section=xs,
        cross_section_non_resonator=_resolve_cross_section(cross_section_non_resonator),
        resonator_offset=_etch_band(xs)[1],
    )
    coupling_center = coupling_ref.ports["o2"].center
    coupling_ref.move((-coupling_center[0], -coupling_center[1]))
    open_ref = c << open_2_port(cross_section=xs)
    open_ref.connect("o1", coupling_ref.ports["o1"])
    # A straight lead-out here would run parallel to the probeline and make
    # the coupled length longer than ``coupling_straight_length``.
    meander_ref = c << resonator_meander(
        length=actual_length - coupling_straight_length,
        meanders=meanders,
        bend_spec=bend_spec,
        cross_section=cross_section,
        end_with_bend=end_with_bend,
    )
    meander_ref.connect("o1", coupling_ref.ports["o4"])

    short_ref = c << short()
    short_ref.connect(
        "o1",
        meander_ref.ports["o2"],
        allow_width_mismatch=True,
        allow_layer_mismatch=True,
    )
    c.add_port("coupling_o1", port=coupling_ref.ports["o2"])
    c.add_port("coupling_o2", port=coupling_ref.ports["o3"])
    c.add_port("resonator_o1", port=open_ref.ports["o2"])
    c.info["length"] = coupling_straight_length + meander_ref.cell.info["length"]
    c.info["resonator_type"] = "quarter_wave"
    c.info["cross_section_name"] = _cross_section_name(xs)
    c.info["coupling_length"] = coupling_straight_length
    c.info["coupling_gap"] = coupling_gap

    return c
