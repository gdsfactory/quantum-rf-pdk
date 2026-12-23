"""Transmons with resonators coupled."""

from __future__ import annotations

import math
from functools import partial
from typing import Any

import gdsfactory as gf
from gdsfactory.component import Component
from gdsfactory.routing.route_bundle import Route
from gdsfactory.typings import ComponentSpec, CrossSectionSpec

from qpdk.cells.capacitor import plate_capacitor_single
from qpdk.cells.resonator import resonator_quarter_wave
from qpdk.cells.transmon import flipmon_with_bbox
from qpdk.cells.waveguides import bend_circular, coupler_straight, straight
from qpdk.tech import _resolve_cross_section

__all__ = [
    "double_pad_transmon_with_resonator",
    "double_pad_transmon_with_resonator_and_probeline",
    "flipmon_with_resonator",
    "flipmon_with_resonator_and_probeline",
    "transmon_with_resonator",
    "transmon_with_resonator_and_probeline",
]

_ROUTE_RADIUS = 100.0
_FEEDLINE_GAP = 16.0
_DEFAULT_RESONATOR = partial(
    resonator_quarter_wave, length=4000, meanders=6, start_with_bend=True
)
_DEFAULT_COUPLER = partial(plate_capacitor_single, width=20, length=394)
_FLIPMON_COUPLER = partial(plate_capacitor_single, width=10, length=58)
_FLIPMON_ROTATED_WITH_BBOX = partial(flipmon_with_bbox, junction_position_rotation=180)


def _spec_component(spec: ComponentSpec, **kwargs: Any) -> Component:
    """Resolve a component spec while keeping keyword overrides after rehydration."""
    if isinstance(spec, Component) and spec.reference is not None:
        return gf.get_component(spec.reference, **kwargs)
    return gf.get_component(spec, **kwargs)


def _route_bundle_cpw(
    component: Component,
    ports1: list[gf.Port],
    ports2: list[gf.Port],
    cross_section: CrossSectionSpec = "coplanar_waveguide",
) -> list[Route]:
    """Return one CPW route on the given cross-section with the default bend and straight cells."""
    return gf.routing.route_bundle(
        component=component,
        ports1=ports1,
        ports2=ports2,
        cross_section=cross_section,
        bend=partial(bend_circular, allow_min_radius_violation=True),
        straight=straight,
        radius=_ROUTE_RADIUS,
    )


def _require_matching_layer(
    name: str,
    port: gf.Port,
    cross_section: gf.CrossSection,
) -> None:
    """Raise if a port and the route cross-section do not share a conductor layer."""
    port_layer = tuple(port.layer)
    layer = cross_section.layer
    if layer is None:
        raise ValueError(
            f"Route cross-section '{cross_section.name}' does not define a conductor layer."
        )
    route_layer = tuple(layer)
    if port_layer != route_layer:
        raise ValueError(
            f"Port '{name}' is on layer {port_layer}, but route cross-section "
            f"'{cross_section.name}' is on layer {route_layer}. "
            "Use a resonator cross-section and coupler on the same conductor layer."
        )


def _route_endpoint_port(route: Route, *, at_start: bool) -> gf.Port:
    """Return the placed route port at the start or end of a route."""
    instance = route.instances[0] if at_start else route.instances[-1]
    endpoint = route.start_port if at_start else route.end_port
    return min(
        instance.ports,
        key=lambda port: math.hypot(port.x - endpoint.x, port.y - endpoint.y),
    )


def _transmon_with_resonator_base(
    qubit: ComponentSpec = "double_pad_transmon_with_bbox",
    resonator: ComponentSpec = _DEFAULT_RESONATOR,
    resonator_meander_start: tuple[float, float] = (-700, -1300),
    resonator_length: float = 5000.0,
    resonator_meanders: int = 5,
    resonator_bend_spec: ComponentSpec = "bend_circular",
    resonator_cross_section: CrossSectionSpec = "cpw",
    resonator_open_start: bool = False,
    resonator_open_end: bool = True,
    coupler: ComponentSpec = _DEFAULT_COUPLER,
    qubit_rotation: float = 90,
    coupler_port: str = "left_pad",
    coupler_offset: tuple[float, float] = (-45, 0),
    with_probeline: bool = True,
    probeline_coupler: ComponentSpec = coupler_straight,
    probeline_coupling_gap: float = _FEEDLINE_GAP,
    probeline_coupling_length: float | None = None,
) -> Component:
    """Base function for creating a transmon coupled to a resonator, optionally with a probeline.

    Args:
        qubit: Qubit component.
        resonator: Resonator component.
        resonator_meander_start: (x, y) position of the start of the resonator meander.
        resonator_length: Length of the resonator in µm.
        resonator_meanders: Number of meander sections for the resonator.
        resonator_bend_spec: Specification for the bend component used in meanders.
        resonator_cross_section: Cross-section specification for the resonator.
        resonator_open_start: If True, adds an etch section at the start of the resonator.
        resonator_open_end: If True, adds an etch section at the end of the resonator.
        coupler: Coupler spec.
        qubit_rotation: Rotation angle for the qubit in degrees.
        coupler_port: Name of the qubit port to position the coupler relative to.
        coupler_offset: (x, y) offset for the coupler position.
        with_probeline: Whether to include a probeline coupler.
        probeline_coupler: Component spec for the probeline coupling section.
        probeline_coupling_gap: Gap between the resonator and probeline
            waveguides in the coupling section in µm.
        probeline_coupling_length: Length of the coupling section in µm.
            If None, it will be calculated based on the distance from the
            resonator meander start to the coupler position.

    Returns:
        Component: A gdsfactory component with the transmon, resonator, and optionally a probeline.

    Raises:
        RuntimeError: If the resonator connection port was not set.
        ValueError: If probeline_coupling_length is not provided and cannot be calculated.
    """
    c = Component()

    qubit_ref = c << gf.get_component(qubit)
    qubit_ref.rotate(qubit_rotation)
    coupler_ref = c << gf.get_component(coupler)

    qubit_port = qubit_ref.ports[coupler_port]
    angle = math.radians(qubit_port.orientation)
    offset_x = coupler_offset[0] * math.cos(angle) - coupler_offset[1] * math.sin(angle)
    offset_y = coupler_offset[0] * math.sin(angle) + coupler_offset[1] * math.cos(angle)
    coupler_ref.rotate(qubit_port.orientation + 180)
    coupler_ref.move((
        qubit_port.center[0] - offset_x,
        qubit_port.center[1] - offset_y,
    ))

    coupling_o1_port: gf.Port | None = None
    coupling_o2_port: gf.Port | None = None
    actual_start_port: gf.Port | None = None
    resonator_connect_port: gf.Port | None
    added_length = 0.0
    xs = _resolve_cross_section(resonator_cross_section)

    if with_probeline:
        coupling_length = probeline_coupling_length
        if coupling_length is None:
            radius = getattr(xs, "radius", None) or _ROUTE_RADIUS
            coupling_length = (
                abs(resonator_meander_start[0] - coupler_ref.ports["o1"].x) - radius
            )
            if coupling_length <= 0:
                raise ValueError(
                    f"Auto-computed probeline_coupling_length={coupling_length:.1f} µm is non-positive. "
                    "Increase the distance between resonator_meander_start and the coupler, "
                    "or pass an explicit probeline_coupling_length."
                )

        cs_ref = c << _spec_component(
            probeline_coupler,
            gap=probeline_coupling_gap,
            length=coupling_length,
            cross_section=resonator_cross_section,
        )
        cs_ref.move((
            resonator_meander_start[0] - cs_ref.ports["o2"].x,
            resonator_meander_start[1] - cs_ref.ports["o2"].y,
        ))
        route_start_port = cs_ref.ports["o3"]
        actual_start_port = route_start_port
        resonator_connect_port = cs_ref.ports["o2"]
        coupling_o1_port = cs_ref.ports["o1"]
        coupling_o2_port = cs_ref.ports["o4"]
        added_length = coupling_length
    else:
        route_start_port = gf.Port(
            name="o1",
            center=resonator_meander_start,
            width=xs.width,
            orientation=0,
            cross_section=xs,
        )
        resonator_connect_port = None

    route_profile = xs
    coupler_endpoint_port = coupler_ref.ports["o1"]
    _require_matching_layer("route start", route_start_port, route_profile)
    _require_matching_layer("coupler", coupler_endpoint_port, route_profile)
    start_route_port = gf.Port(
        name=route_start_port.name,
        center=route_start_port.center,
        width=route_start_port.width,
        orientation=route_start_port.orientation,
        cross_section=route_profile,
    )
    end_route_port = gf.Port(
        name=coupler_endpoint_port.name,
        center=coupler_endpoint_port.center,
        width=coupler_endpoint_port.width,
        orientation=coupler_endpoint_port.orientation,
        cross_section=route_profile,
    )
    route = _route_bundle_cpw(
        c, [start_route_port], [end_route_port], cross_section=route_profile
    )[0]
    route_length = route.route_length * c.kcl.dbu
    route_start_instance_port = _route_endpoint_port(route, at_start=True)
    route_end_instance_port = _route_endpoint_port(route, at_start=False)

    if actual_start_port is not None:
        c.record_route_connect(actual_start_port, route_start_instance_port)
    else:
        resonator_connect_port = route_start_instance_port
    c.record_route_connect(route_end_instance_port, coupler_endpoint_port)

    resonator_ref = c << _spec_component(
        resonator,
        length=resonator_length - route_length - added_length,
        meanders=resonator_meanders,
        bend_spec=resonator_bend_spec,
        cross_section=resonator_cross_section,
        open_start=resonator_open_start,
        open_end=resonator_open_end,
    )
    if resonator_connect_port is None:
        raise RuntimeError("resonator connection port was not set")
    resonator_ref.connect(
        "o1",
        resonator_connect_port,
        allow_width_mismatch=True,
    )

    c.info["qubit_type"] = qubit_ref.cell.info.get("qubit_type", None)
    c.info["resonator_type"] = resonator_ref.cell.info.get("resonator_type", None)
    c.info["coupler_type"] = coupler_ref.cell.info.get("coupler_type", None)
    c.info["length"] = (
        resonator_ref.cell.info.get("length", 0.0) + route_length + added_length
    )

    for port in qubit_ref.ports:
        if "junction" in port.name:
            c.add_port(port=port)
    if with_probeline and coupling_o1_port is not None and coupling_o2_port is not None:
        c.add_port("coupling_o1", port=coupling_o1_port)
        c.add_port("coupling_o2", port=coupling_o2_port)
    c.add_port(
        port=resonator_ref.ports["o1"],
        port_type="placement",
    )
    return c


@gf.cell(tags=["qubits", "transmons", "resonators", "couplers"])
def transmon_with_resonator_and_probeline(
    qubit: ComponentSpec = "double_pad_transmon_with_bbox",
    resonator: ComponentSpec = _DEFAULT_RESONATOR,
    resonator_meander_start: tuple[float, float] = (-900, -1200),
    resonator_length: float = 5000.0,
    resonator_meanders: int = 5,
    resonator_bend_spec: ComponentSpec = "bend_circular",
    resonator_cross_section: CrossSectionSpec = "cpw",
    resonator_open_start: bool = False,
    resonator_open_end: bool = True,
    coupler: ComponentSpec = _DEFAULT_COUPLER,
    qubit_rotation: float = 90,
    coupler_port: str = "left_pad",
    coupler_offset: tuple[float, float] = (-45, 0),
    probeline_coupler: ComponentSpec = coupler_straight,
    probeline_coupling_gap: float = _FEEDLINE_GAP,
    probeline_coupling_length: float | None = None,
) -> Component:
    """Returns a transmon qubit coupled to a quarter wave resonator and a probeline.

    Uses a :func:`~qpdk.cells.waveguides.coupler_straight` to couple the
    resonator to a probeline. The coupling section is inserted at the start
    of the resonator meander, with one waveguide carrying the resonator signal
    and the other providing ports for probeline routing.

    Args:
        qubit: Qubit component.
        resonator: Resonator component.
        resonator_meander_start: (x, y) position of the start of the resonator meander.
        resonator_length: Length of the resonator in µm.
        resonator_meanders: Number of meander sections for the resonator.
        resonator_bend_spec: Specification for the bend component used in meanders.
        resonator_cross_section: Cross-section specification for the resonator.
        resonator_open_start: If True, adds an etch section at the start of the resonator.
        resonator_open_end: If True, adds an etch section at the end of the resonator.
        coupler: Coupler spec.
        qubit_rotation: Rotation angle for the qubit in degrees.
        coupler_port: Name of the qubit port to position the coupler relative to.
        coupler_offset: (x, y) offset for the coupler position.
        probeline_coupler: Component spec for the probeline coupling section.
        probeline_coupling_gap: Gap between the resonator and probeline
            waveguides in the coupling section in µm.
        probeline_coupling_length: Length of the coupling section in µm.
    """
    return _transmon_with_resonator_base(
        qubit=qubit,
        resonator=resonator,
        resonator_meander_start=resonator_meander_start,
        resonator_length=resonator_length,
        resonator_meanders=resonator_meanders,
        resonator_bend_spec=resonator_bend_spec,
        resonator_cross_section=resonator_cross_section,
        resonator_open_start=resonator_open_start,
        resonator_open_end=resonator_open_end,
        coupler=coupler,
        qubit_rotation=qubit_rotation,
        coupler_port=coupler_port,
        coupler_offset=coupler_offset,
        with_probeline=True,
        probeline_coupler=probeline_coupler,
        probeline_coupling_gap=probeline_coupling_gap,
        probeline_coupling_length=probeline_coupling_length,
    )


@gf.cell(tags=["qubits", "transmons", "resonators"])
def transmon_with_resonator(
    qubit: ComponentSpec = "double_pad_transmon_with_bbox",
    resonator: ComponentSpec = _DEFAULT_RESONATOR,
    resonator_meander_start: tuple[float, float] = (-900, -1200),
    resonator_length: float = 5000.0,
    resonator_meanders: int = 5,
    resonator_bend_spec: ComponentSpec = "bend_circular",
    resonator_cross_section: CrossSectionSpec = "cpw",
    resonator_open_start: bool = False,
    resonator_open_end: bool = True,
    coupler: ComponentSpec = _DEFAULT_COUPLER,
    qubit_rotation: float = 90,
    coupler_port: str = "left_pad",
    coupler_offset: tuple[float, float] = (-45, 0),
) -> Component:
    """Returns a transmon qubit coupled to a quarter wave resonator.

    Args:
        qubit: Qubit component.
        resonator: Resonator component.
        resonator_meander_start: (x, y) position of the start of the resonator meander.
        resonator_length: Length of the resonator in µm.
        resonator_meanders: Number of meander sections for the resonator.
        resonator_bend_spec: Specification for the bend component used in meanders.
        resonator_cross_section: Cross-section specification for the resonator.
        resonator_open_start: If True, adds an etch section at the start of the resonator.
        resonator_open_end: If True, adds an etch section at the end of the resonator.
        coupler: Coupler spec.
        qubit_rotation: Rotation angle for the qubit in degrees.
        coupler_port: Name of the qubit port to position the coupler relative to.
        coupler_offset: (x, y) offset for the coupler position.
    """
    return _transmon_with_resonator_base(
        qubit=qubit,
        resonator=resonator,
        resonator_meander_start=resonator_meander_start,
        resonator_length=resonator_length,
        resonator_meanders=resonator_meanders,
        resonator_bend_spec=resonator_bend_spec,
        resonator_cross_section=resonator_cross_section,
        resonator_open_start=resonator_open_start,
        resonator_open_end=resonator_open_end,
        coupler=coupler,
        qubit_rotation=qubit_rotation,
        coupler_port=coupler_port,
        coupler_offset=coupler_offset,
        with_probeline=False,
    )


@gf.cell(tags=["qubits", "transmons", "resonators", "couplers"])
def double_pad_transmon_with_resonator_and_probeline(
    qubit: ComponentSpec = "double_pad_transmon_with_bbox",
    resonator: ComponentSpec = _DEFAULT_RESONATOR,
    resonator_meander_start: tuple[float, float] = (-900, -1200),
    resonator_length: float = 5000.0,
    resonator_meanders: int = 5,
    resonator_bend_spec: ComponentSpec = "bend_circular",
    resonator_cross_section: CrossSectionSpec = "cpw",
    resonator_open_start: bool = False,
    resonator_open_end: bool = True,
    coupler: ComponentSpec = _DEFAULT_COUPLER,
    qubit_rotation: float = 90,
    coupler_port: str = "left_pad",
    coupler_offset: tuple[float, float] = (-45, 0),
    probeline_coupler: ComponentSpec = coupler_straight,
    probeline_coupling_gap: float = _FEEDLINE_GAP,
    probeline_coupling_length: float | None = None,
) -> Component:
    """Return a double pad transmon with a resonator and probeline.

    Args:
        qubit: Component specification for the qubit, providing the coupler port.
        resonator: Component specification for the quarter-wave resonator.
        resonator_meander_start: Position of the resonator meander start in µm.
        resonator_length: Total resonator length in µm, including the route and probeline
            coupling section.
        resonator_meanders: Number of resonator meander bends.
        resonator_bend_spec: Component specification for the resonator bends.
        resonator_cross_section: Cross-section specification for the resonator and route.
        resonator_open_start: Leave the resonator start open instead of shorting it.
        resonator_open_end: Leave the resonator end open instead of shorting it.
        coupler: Component specification for the qubit-resonator coupler.
        qubit_rotation: Qubit rotation in degrees.
        coupler_port: Name of the qubit port the coupler attaches to.
        coupler_offset: Coupler offset from the qubit port in µm.
        probeline_coupler: Component specification for the probeline coupler section.
        probeline_coupling_gap: Gap between the probeline coupling section and resonator in µm.
        probeline_coupling_length: Length of the probeline coupling section in µm. Computed
            from the layout when None.
    """
    return transmon_with_resonator_and_probeline(
        qubit=qubit,
        resonator=resonator,
        resonator_meander_start=resonator_meander_start,
        resonator_length=resonator_length,
        resonator_meanders=resonator_meanders,
        resonator_bend_spec=resonator_bend_spec,
        resonator_cross_section=resonator_cross_section,
        resonator_open_start=resonator_open_start,
        resonator_open_end=resonator_open_end,
        coupler=coupler,
        qubit_rotation=qubit_rotation,
        coupler_port=coupler_port,
        coupler_offset=coupler_offset,
        probeline_coupler=probeline_coupler,
        probeline_coupling_gap=probeline_coupling_gap,
        probeline_coupling_length=probeline_coupling_length,
    )


@gf.cell(tags=["qubits", "transmons", "resonators", "couplers"])
def flipmon_with_resonator_and_probeline(
    qubit: ComponentSpec = _FLIPMON_ROTATED_WITH_BBOX,
    resonator: ComponentSpec = _DEFAULT_RESONATOR,
    resonator_meander_start: tuple[float, float] = (-900, -1200),
    resonator_length: float = 5000.0,
    resonator_meanders: int = 5,
    resonator_bend_spec: ComponentSpec = "bend_circular",
    resonator_cross_section: CrossSectionSpec = "cpw",
    resonator_open_start: bool = False,
    resonator_open_end: bool = True,
    coupler: ComponentSpec = _FLIPMON_COUPLER,
    qubit_rotation: float = -90,
    coupler_port: str = "outer_ring_outside",
    coupler_offset: tuple[float, float] = (-10, 0),
    probeline_coupler: ComponentSpec = coupler_straight,
    probeline_coupling_gap: float = _FEEDLINE_GAP,
    probeline_coupling_length: float | None = None,
) -> Component:
    """Return a flipmon with a resonator and probeline.

    Args:
        qubit: Component specification for the flipmon, providing the coupler port.
        resonator: Component specification for the quarter-wave resonator.
        resonator_meander_start: Position of the resonator meander start in µm.
        resonator_length: Total resonator length in µm, including the route and probeline
            coupling section.
        resonator_meanders: Number of resonator meander bends.
        resonator_bend_spec: Component specification for the resonator bends.
        resonator_cross_section: Cross-section specification for the resonator and route.
        resonator_open_start: Leave the resonator start open instead of shorting it.
        resonator_open_end: Leave the resonator end open instead of shorting it.
        coupler: Component specification for the qubit-resonator coupler.
        qubit_rotation: Qubit rotation in degrees.
        coupler_port: Name of the qubit port the coupler attaches to.
        coupler_offset: Coupler offset from the qubit port in µm.
        probeline_coupler: Component specification for the probeline coupler section.
        probeline_coupling_gap: Gap between the probeline coupling section and resonator in µm.
        probeline_coupling_length: Length of the probeline coupling section in µm. Computed
            from the layout when None.
    """
    return transmon_with_resonator_and_probeline(
        qubit=qubit,
        resonator=resonator,
        resonator_meander_start=resonator_meander_start,
        resonator_length=resonator_length,
        resonator_meanders=resonator_meanders,
        resonator_bend_spec=resonator_bend_spec,
        resonator_cross_section=resonator_cross_section,
        resonator_open_start=resonator_open_start,
        resonator_open_end=resonator_open_end,
        coupler=coupler,
        qubit_rotation=qubit_rotation,
        coupler_port=coupler_port,
        coupler_offset=coupler_offset,
        probeline_coupler=probeline_coupler,
        probeline_coupling_gap=probeline_coupling_gap,
        probeline_coupling_length=probeline_coupling_length,
    )


@gf.cell(tags=["qubits", "transmons", "resonators"])
def double_pad_transmon_with_resonator(
    qubit: ComponentSpec = "double_pad_transmon_with_bbox",
    resonator: ComponentSpec = _DEFAULT_RESONATOR,
    resonator_meander_start: tuple[float, float] = (-900, -1200),
    resonator_length: float = 5000.0,
    resonator_meanders: int = 5,
    resonator_bend_spec: ComponentSpec = "bend_circular",
    resonator_cross_section: CrossSectionSpec = "cpw",
    resonator_open_start: bool = False,
    resonator_open_end: bool = True,
    coupler: ComponentSpec = _DEFAULT_COUPLER,
    qubit_rotation: float = 90,
    coupler_port: str = "left_pad",
    coupler_offset: tuple[float, float] = (-45, 0),
) -> Component:
    """Return a double pad transmon coupled to a resonator.

    Args:
        qubit: Component specification for the qubit, providing the coupler port.
        resonator: Component specification for the quarter-wave resonator.
        resonator_meander_start: Position of the resonator meander start in µm.
        resonator_length: Total resonator length in µm, including the route.
        resonator_meanders: Number of resonator meander bends.
        resonator_bend_spec: Component specification for the resonator bends.
        resonator_cross_section: Cross-section specification for the resonator and route.
        resonator_open_start: Leave the resonator start open instead of shorting it.
        resonator_open_end: Leave the resonator end open instead of shorting it.
        coupler: Component specification for the qubit-resonator coupler.
        qubit_rotation: Qubit rotation in degrees.
        coupler_port: Name of the qubit port the coupler attaches to.
        coupler_offset: Coupler offset from the qubit port in µm.
    """
    return transmon_with_resonator(
        qubit=qubit,
        resonator=resonator,
        resonator_meander_start=resonator_meander_start,
        resonator_length=resonator_length,
        resonator_meanders=resonator_meanders,
        resonator_bend_spec=resonator_bend_spec,
        resonator_cross_section=resonator_cross_section,
        resonator_open_start=resonator_open_start,
        resonator_open_end=resonator_open_end,
        coupler=coupler,
        qubit_rotation=qubit_rotation,
        coupler_port=coupler_port,
        coupler_offset=coupler_offset,
    )


@gf.cell(tags=["qubits", "transmons", "resonators"])
def flipmon_with_resonator(
    qubit: ComponentSpec = "flipmon_with_bbox",
    resonator: ComponentSpec = _DEFAULT_RESONATOR,
    resonator_meander_start: tuple[float, float] = (-900, -1200),
    resonator_length: float = 5000.0,
    resonator_meanders: int = 5,
    resonator_bend_spec: ComponentSpec = "bend_circular",
    resonator_cross_section: CrossSectionSpec = "cpw",
    resonator_open_start: bool = False,
    resonator_open_end: bool = True,
    coupler: ComponentSpec = _FLIPMON_COUPLER,
    qubit_rotation: float = -90,
    coupler_port: str = "outer_ring_outside",
    coupler_offset: tuple[float, float] = (-10, 0),
) -> Component:
    """Return a flipmon coupled to a resonator.

    Args:
        qubit: Component specification for the flipmon, providing the coupler port.
        resonator: Component specification for the quarter-wave resonator.
        resonator_meander_start: Position of the resonator meander start in µm.
        resonator_length: Total resonator length in µm, including the route.
        resonator_meanders: Number of resonator meander bends.
        resonator_bend_spec: Component specification for the resonator bends.
        resonator_cross_section: Cross-section specification for the resonator and route.
        resonator_open_start: Leave the resonator start open instead of shorting it.
        resonator_open_end: Leave the resonator end open instead of shorting it.
        coupler: Component specification for the qubit-resonator coupler.
        qubit_rotation: Qubit rotation in degrees.
        coupler_port: Name of the qubit port the coupler attaches to.
        coupler_offset: Coupler offset from the qubit port in µm.
    """
    return transmon_with_resonator(
        qubit=qubit,
        resonator=resonator,
        resonator_meander_start=resonator_meander_start,
        resonator_length=resonator_length,
        resonator_meanders=resonator_meanders,
        resonator_bend_spec=resonator_bend_spec,
        resonator_cross_section=resonator_cross_section,
        resonator_open_start=resonator_open_start,
        resonator_open_end=resonator_open_end,
        coupler=coupler,
        qubit_rotation=qubit_rotation,
        coupler_port=coupler_port,
        coupler_offset=coupler_offset,
    )
