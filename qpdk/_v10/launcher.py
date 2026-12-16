"""Launcher component for RF applications.

This module provides a launcher component for RF wirebonding and probe testing.
The launcher consists of a straight section connected to a tapered section,
transitioning from a large cross-section suitable for probing to a smaller
cross-section for circuit integration.
"""

from __future__ import annotations

from functools import partial

import gdsfactory as gf
from gdsfactory.typings import CrossSectionSpec

from qpdk._v10 import LAYER, coplanar_waveguide, straight
from qpdk._v10.devices import _resolve_cross_section


@gf.xsection
def launcher_cross_section_big() -> gf.CrossSection:
    """Return a large coplanar waveguide cross-section for a launcher.

    The default dimensions are taken from :cite:`tuokkolaMethodsAchieveNearmillisecond2025`.
    """
    return coplanar_waveguide(width=200.0, gap=110.0, etch_layer=LAYER.M1_ETCH)


LAUNCHER_CROSS_SECTION_BIG = launcher_cross_section_big
LAUNCHER_CROSS_SECTION_SMALL = partial(coplanar_waveguide, etch_layer=LAYER.M1_ETCH)


@gf.cell(
    tags=[
        "waveguides",
        "interconnects",
    ],
)
def launcher(
    straight_length: float = 200.0,
    taper_length: float = 100.0,
    cross_section_big: CrossSectionSpec = LAUNCHER_CROSS_SECTION_BIG,
    cross_section_small: CrossSectionSpec = "cpw",
) -> gf.Component:
    """Generate an RF launcher pad for wirebonding or probe testing.

    Creates a launcher component consisting of a straight section with a large
    cross-section connected to a tapered transition down to a smaller cross-section.
    The large end provides an area for wirebonds or RF probes, and tapers to the
    small cross-section for circuit integration.

    The default dimensions are taken from :cite:`tuokkolaMethodsAchieveNearmillisecond2025`.

    Args:
        straight_length: Length of the straight, wirebond landing area, section in µm.
        taper_length: Length of the taper section in µm.
        cross_section_big: Cross-section specification for the large end
            of the launcher (probe/wirebond interface).
        cross_section_small: Cross-section specification for the small end
            of the launcher (circuit interface).

    Returns:
        A gdsfactory component containing the complete launcher geometry with two
        ports: ``o1`` at the small end for circuit connection, and ``waveport`` at
        the large end for reference and simulation purposes.
    """
    big_xs = _resolve_cross_section(cross_section_big)
    small_xs = _resolve_cross_section(cross_section_small)
    c = gf.Component()

    straight_ref = c << straight(length=straight_length, cross_section=big_xs)
    taper_ref = c << gf.c.taper_cross_section(
        length=taper_length,
        cross_section1=big_xs,
        cross_section2=small_xs,
        linear=True,
    )

    taper_ref.connect("o1", straight_ref.ports["o2"])

    c.add_port(port=taper_ref.ports["o2"], name="o1", cross_section=small_xs)
    c.add_port(
        port=straight_ref.ports["o1"],
        name="waveport",
        cross_section=big_xs,
    )

    return c
