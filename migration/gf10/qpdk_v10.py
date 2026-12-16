"""QPDK v10 migration slice: CPW cross-section, straight, and open terminations."""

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


def _etch_band(cross_section: CrossSectionSpec) -> tuple[tuple[int, int], float]:
    """Return the etch layer and section width of a cross-section."""
    xs = gf.get_cross_section(cross_section)
    bands = xs.bands()
    core_layer, core_min, core_max = bands[0]
    for layer, low, high in bands[1:]:
        if layer != core_layer and (low >= core_max or high <= core_min):
            return layer, high - low
    raise ValueError(f"Cross-section '{xs.name}' has no etch section")


@gf.cell(tags=["terminations"])
def open_2_port(
    cross_section: CrossSectionSpec = _DEFAULT_CROSS_SECTION,
) -> gf.Component:
    """Return an etched open end with an isolated external model port.

    Args:
        cross_section: Cross section of the connected resonator trace.
    """
    component = gf.Component()
    xs = gf.get_cross_section(cross_section)
    etch_layer, etch_width = _etch_band(cross_section)
    etch_ref = component << gf.c.rectangle(
        size=(etch_width, xs.width + 2 * etch_width),
        layer=etch_layer,
        centered=True,
        port_type=None,
    )
    etch_ref.dmovex(-etch_width / 2)
    # Gives the internal port a conductor edge; it sits under the etch patch.
    stub = component << gf.c.rectangle(
        size=(1.0, xs.width),
        layer=xs.layer,
        centered=True,
        port_type=None,
    )
    stub.dmovex(-0.5)
    component.add_port(
        "o1",
        center=(0, 0),
        orientation=0,
        cross_section=cross_section,
    )
    component.add_port(
        "o2",
        center=(-etch_width, 0),
        orientation=180,
        width=xs.width + 2 * etch_width,
        layer=etch_layer,
        port_type="electrical",
    )
    return component


@gf.cell(tags=["waveguides", "resonators", "terminations"])
def straight_open(
    length: float = 10.0,
    cross_section: CrossSectionSpec = _DEFAULT_CROSS_SECTION,
    npoints: int = 2,
) -> gf.Component:
    """Return a straight waveguide with an etched gap at one end.

    Args:
        length: Length of the straight waveguide in µm.
        cross_section: Cross-section specification.
        npoints: Number of points for the waveguide.
    """
    c = gf.Component()
    straight_ref = c << straight(
        length=length, cross_section=cross_section, npoints=npoints
    )
    c.add_port(port=straight_ref.ports["o1"])
    c.add_port(port=straight_ref.ports["o2"], port_type="placement")
    xs = gf.get_cross_section(cross_section)
    etch_layer, etch_width = _etch_band(cross_section)
    etch_ref = c << gf.c.rectangle(
        size=(etch_width, xs.width + 2 * etch_width),
        layer=etch_layer,
        centered=True,
        port_type=None,
    )
    etch_ref.movex(length + etch_width / 2)
    return c


PDK = Pdk(name="qpdk", prefix="qpdk_v10", layers=LAYER)
