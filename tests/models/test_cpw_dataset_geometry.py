"""The simulated ground must match the component's subtractive etch mask."""

import runpy
from pathlib import Path

import gdsfactory as gf
import pytest

from qpdk.cells import coupler_straight
from qpdk.tech import LAYER, coplanar_waveguide

EXPERIMENT = runpy.run_path(
    str(
        Path(__file__).resolve().parents[2]
        / "qpdk/models/datasets/recipes/cpw_coupling.py"
    )
)


@pytest.mark.parametrize(
    ("width", "cpw_gap", "gap"),
    [(10, 6, 8), (10, 6, 12), (10, 6, 16), (30, 20, 250), (2, 1, 2.5), (2, 6, 1)],
)
def test_ground_strip_matches_the_drawn_etch_mask(
    width: float, cpw_gap: float, gap: float
) -> None:
    """Check the simulated ground matches the drawn etch mask and strip width."""
    settings = EXPERIMENT["SETTINGS"]
    device = gf.Component()
    reference = device.add_ref(
        coupler_straight(
            length=settings.slice_length_um,
            gap=gap,
            cross_section=coplanar_waveguide(width=width, gap=cpw_gap),
        )
    )
    reference.dmovey(-(width + gap) / 2)
    etch = gf.boolean(
        device,
        device,
        operation="not",
        layer=LAYER.M1_DRAW,
        layer1=LAYER.M1_ETCH,
        layer2=LAYER.M1_DRAW,
    )
    arguments = dict(width=width, cpw_gap=cpw_gap, gap=gap, settings=settings)
    component, bounds = EXPERIMENT["geometry"](
        **arguments, topology=EXPERIMENT["Topology"].AS_DRAWN
    )
    footprint = gf.Component()
    left, bottom, right, top = bounds
    footprint.add_polygon(
        [(left, bottom), (right, bottom), (right, top), (left, top)],
        layer=LAYER.M1_DRAW,
    )
    simulated_etch = gf.boolean(
        footprint,
        component,
        operation="not",
        layer=LAYER.M1_DRAW,
        layer1=LAYER.M1_DRAW,
        layer2=LAYER.M1_DRAW,
    )
    difference = gf.boolean(
        simulated_etch,
        etch,
        operation="xor",
        layer=LAYER.M1_DRAW,
        layer1=LAYER.M1_DRAW,
        layer2=LAYER.M1_DRAW,
    )
    assert not difference.polygons(tuple(LAYER.M1_DRAW))
    unshielded, _ = EXPERIMENT["geometry"](**arguments)
    ground_difference = gf.boolean(
        component,
        unshielded,
        operation="not",
        layer=LAYER.M1_DRAW,
        layer1=LAYER.M1_DRAW,
        layer2=LAYER.M1_DRAW,
    )
    assert ground_difference.area(LAYER.M1_DRAW) == pytest.approx(
        settings.slice_length_um * max(gap - 2 * cpw_gap, 0)
    )
