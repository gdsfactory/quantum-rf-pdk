"""Neutral geometry preparation shared by the AEDT and COMSOL exporters.

This module is pure gdsfactory geometry: it turns a QPDK mask into the physical
metal a field solver actually sees. It has no PyAEDT, MPh, or COMSOL imports so
both exporters can depend on it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import gdsfactory as gf

if TYPE_CHECKING:
    from gdsfactory.component import Component

_GF_MAJOR = int(gf.__version__.split(".", 1)[0])

if _GF_MAJOR == 10:
    from qpdk._v10.metal import (
        prepare_metal_layout as _prepare_metal_layout_v10,
    )

    _prepare = _prepare_metal_layout_v10
else:

    def _prepare_metal_layout_v9(
        component: Component,
        margin_draw: float = 0.0,
        margin_etch: float = 0.0,
        *,
        name: str | None = None,
    ) -> Component:
        """Fold a QPDK mask into positive metal geometry with gdsfactory 9."""
        # Lazy so the gdsfactory 10 slice never imports the klayout-backed helpers.
        from qpdk.tech import LAYER  # ruff: ignore[import-outside-top-level]
        from qpdk.utils import (  # ruff: ignore[import-outside-top-level]
            add_margin_to_layer,
            apply_additive_metals,
            invert_mask_polarity,
            remove_metadata_layers,
        )

        c = gf.Component(name=name or f"{component.name}_metal")
        c << component.copy()
        if margin_etch > 0.0:
            c = add_margin_to_layer(
                c,
                layer_margins=[
                    (LAYER.M1_ETCH, margin_etch),
                    (LAYER.M2_ETCH, margin_etch),
                ],
            )
        c = apply_additive_metals(c)
        c = invert_mask_polarity(c)
        if margin_draw > 0.0:
            c = add_margin_to_layer(
                c,
                layer_margins=[
                    (LAYER.M1_DRAW, margin_draw),
                    (LAYER.M2_DRAW, margin_draw),
                ],
            )
        c = c.remove_layers([
            layer
            for layer in LAYER.__members__.values()
            if str(layer).endswith("_ETCH")
        ])
        c = remove_metadata_layers(c)
        c.add_ports(component.ports)
        return c

    _prepare = _prepare_metal_layout_v9


def prepare_metal_layout(
    component: Component,
    margin_draw: float = 0.0,
    margin_etch: float = 0.0,
    *,
    name: str | None = None,
) -> Component:
    """Fold a QPDK mask into positive metal geometry for a field solver.

    Applies the additive metals to the etch layer, inverts the mask polarity
    around the component bounding box, grows the ground by ``margin_draw``,
    drops the etch layers, and re-adds the original ports.

    Args:
        component: The component to prepare.
        margin_draw: Margin in µm added to the M1/M2 draw layers.
        margin_etch: Margin in µm added to the M1/M2 etch layers before
            inversion.
        name: Name for the initial preparation cell. Defaults to
            ``f"{component.name}_metal"``.

    Returns:
        A copy of the component prepared for simulation.
    """
    return _prepare(
        component,
        margin_draw=margin_draw,
        margin_etch=margin_etch,
        name=name,
    )
