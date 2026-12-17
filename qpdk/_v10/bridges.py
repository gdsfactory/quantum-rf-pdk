"""Airbridge components for superconducting quantum circuits."""

import math
from collections.abc import Callable

import gdsfactory as gf
from gdsfactory._materializers import Spine, place_bends_at_corners, place_straights
from gdsfactory.component import Component
from gdsfactory.typings import LayerSpec

from qpdk._v10 import LAYER, coplanar_waveguide, straight


@gf.cell(tags=["interconnects"])
def airbridge(
    bridge_length: float = 30.0,
    bridge_width: float = 8.0,
    pad_width: float = 15.0,
    pad_length: float = 12.0,
    bridge_layer: LayerSpec = LAYER.AB_DRAW,
    pad_layer: LayerSpec = LAYER.AB_VIA,
) -> Component:
    """Generate a superconducting airbridge component.

    A suspended bridge span on ``bridge_layer`` lands on two contact pads on
    ``pad_layer``, letting one line cross another without electrical contact.
    The component is rotated 90 degrees so it crosses a horizontal line.

    Args:
        bridge_length: Total length of the airbridge span in um.
        bridge_width: Width of the suspended bridge in um.
        pad_width: Width of the landing pads in um.
        pad_length: Length of each landing pad in um.
        bridge_layer: Layer for the suspended bridge metal.
        pad_layer: Layer for the landing pads and contacts.

    Returns:
        Component containing the airbridge geometry and its ports.
    """
    c = gf.Component()

    c.add_ref(
        gf.components.rectangle(
            size=(bridge_length, bridge_width),
            layer=bridge_layer,
            centered=True,
        ),
        x=0,
        y=0,
        angle=90,
    )

    c.add_ref(
        gf.components.rectangle(
            size=(pad_length, pad_width),
            layer=pad_layer,
            centered=True,
        ),
        x=0,
        y=-(bridge_length / 2 + pad_length / 2),
        angle=90,
    )

    c.add_ref(
        gf.components.rectangle(
            size=(pad_length, pad_width),
            layer=pad_layer,
            centered=True,
        ),
        x=0,
        y=bridge_length / 2 + pad_length / 2,
        angle=90,
    )

    c.add_port(
        name="o1",
        center=(-bridge_width / 2, 0),
        width=bridge_width,
        orientation=180,
        layer=bridge_layer,
        port_type="placement",
    )
    c.add_port(
        name="o2",
        center=(bridge_width / 2, 0),
        width=bridge_width,
        orientation=0,
        layer=bridge_layer,
        port_type="placement",
    )
    c.add_port(
        name="e1",
        center=(0, -(bridge_length / 2 + pad_length)),
        width=pad_width,
        orientation=270,
        layer=pad_layer,
        port_type="electrical",
    )
    c.add_port(
        name="e2",
        center=(0, bridge_length / 2 + pad_length),
        width=pad_width,
        orientation=90,
        layer=pad_layer,
        port_type="electrical",
    )

    return c


def _place_airbridges_on_straight(
    component: Component,
    spine: Spine,
    bridge_component: Component,
    spacing: float,
    padding: float,
) -> None:
    """Place airbridge references at regular intervals along one straight spine."""
    first_point = spine.points[0]
    last_point = spine.points[-1]
    x0 = float(first_point[0])
    y0 = float(first_point[1])
    dx = float(last_point[0]) - x0
    dy = float(last_point[1]) - y0
    total_length = math.hypot(dx, dy)
    if total_length == 0:
        return

    length = round(total_length, 3)
    number = int((length - 2 * padding) // spacing + 1)
    if number <= 0:
        return
    first = (length - (number - 1) * spacing) / 2
    angle = math.degrees(math.atan2(dy, dx))
    for bridge_index in range(number):
        distance = min(first + bridge_index * spacing, total_length)
        fraction = distance / total_length
        component.add_ref(
            bridge_component,
            x=x0 + dx * fraction,
            y=y0 + dy * fraction,
            angle=angle,
        )


def cpw_with_airbridges(
    airbridge_spacing: float = 100.0,
    airbridge_padding: float = 10.0,
    bridge_component: Component | None = None,
    **cpw_kwargs,
) -> Callable[[Component, list[Spine]], list[Spine]]:
    """Create a routing materializer for a coplanar waveguide with airbridges.

    The returned callable materializes each spine with the configured CPW
    cross-section and places airbridges at regular intervals along its
    straight runs.

    Args:
        airbridge_spacing: Distance between airbridge centers in um.
        airbridge_padding: Minimum distance from path start to first airbridge in um.
        bridge_component: Custom airbridge component. If None, uses default airbridge.
        **cpw_kwargs: Additional arguments passed to :func:`coplanar_waveguide`.

    Returns:
        Materializer callable ``(component, spines) -> leftovers``.

    Raises:
        ValueError: If ``airbridge_spacing`` is not finite and positive, or
            ``airbridge_padding`` is not finite and non-negative.
    """
    if not math.isfinite(airbridge_spacing) or airbridge_spacing <= 0:
        raise ValueError(
            f"airbridge_spacing must be finite and positive, got {airbridge_spacing}"
        )
    if not math.isfinite(airbridge_padding) or airbridge_padding < 0:
        raise ValueError(
            f"airbridge_padding must be finite and non-negative, got {airbridge_padding}"
        )

    if bridge_component is None:
        bridge_component = airbridge()

    base_xs = coplanar_waveguide(**cpw_kwargs)
    bend = gf.get_component(
        gf.routing.utils.get_default_bend(base_xs.domain, base_xs),
        cross_section=base_xs,
    )

    def straight_cell(length: float, **_kwargs: object) -> Component:
        """Build a CPW straight with the configured cross-section."""
        return straight(length=length, cross_section=base_xs)

    def materialize(component: Component, spines: list[Spine]) -> list[Spine]:
        """Place CPW straights and bends with airbridges along the spines."""
        declined: list[Spine] = []
        for span in place_bends_at_corners(
            component,
            spines,
            bend,
            in_port="e1",
            out_port="e2",
        ):
            remaining = place_straights(component, [span], straight_cell)
            if remaining:
                declined.extend(remaining)
                continue
            _place_airbridges_on_straight(
                component,
                span,
                bridge_component,
                airbridge_spacing,
                airbridge_padding,
            )
        return declined

    return materialize
