"""First QPDK v10 migration slice: CPW cross-section and straight cell."""

import gdsfactory as gf
from gdsfactory.pdk import Pdk
from gdsfactory.technology.layer_map import LayerMap
from gdsfactory.typings import CrossSectionSpec, LayerSpec

LAYER = LayerMap(
    "qpdk",
    M1_DRAW=(1, 0),
    M1_ETCH=(1, 1),
    WG=(102, 0),
)


@gf.xsection
def coplanar_waveguide(
    width: float = 10,
    gap: float = 6,
    waveguide_layer: LayerSpec = (1, 0),
    etch_layer: LayerSpec = (1, 1),
) -> gf.CrossSection:
    """Return a coplanar waveguide cross-section.

    The cross-section is considered negative (etched) on the physical layer.

    Args:
        width: center conductor width in µm.
        gap: gap between center conductor and ground in µm.
        waveguide_layer: for the center conductor (positive) region.
        etch_layer: for the etch (negative) region.
    """
    draw = LAYER.get_layer_tuple(waveguide_layer)
    etch = LAYER.get_layer_tuple(etch_layer)
    return gf.CrossSection(
        "coplanar_waveguide",
        [
            (draw, -width / 2, width / 2),
            (etch, width / 2, width / 2 + gap),
            (etch, -width / 2 - gap, -width / 2),
            (LAYER.WG, -width / 2, width / 2),
        ],
        radius_min=(width + 2 * gap) / 2,
        domain="electrical",
    )


cpw = coplanar_waveguide
_DEFAULT_CROSS_SECTION = cpw


@gf.cell(tags=["waveguides"])
def straight(
    length: float = 10.0,
    cross_section: CrossSectionSpec = _DEFAULT_CROSS_SECTION,
    npoints: int = 2,
) -> gf.Component:
    """Return a straight waveguide.

    Args:
        length: Length of the straight waveguide in µm.
        cross_section: Cross-section specification.
        npoints: Number of points for the waveguide.
    """
    return gf.c.straight(length=length, cross_section=cross_section, npoints=npoints)


PDK = Pdk(name="qpdk", prefix="qpdk_v10", layers=LAYER)
