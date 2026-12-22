"""Tests for the Josephson junction array cells and the fluxonium array inductor."""

import math
from functools import partial
from typing import Any

import gdsfactory as gf
import pytest
import scipy.constants

from qpdk.cells.fluxonium import fluxonium, fluxonium_with_bbox
from qpdk.cells.junction_array import (
    _check_island_contacts,
    josephson_junction_array,
    josephson_junction_array_compact,
)
from qpdk.tech import LAYER

_WORK = (0, 0)

MANHATTAN: dict[str, Any] = {
    "n_junctions": 10,
    "junction_area": 0.04,
    "island_width": 0.5,
    "island_length": 1.0,
    "pitch": 1.2,
    "layout_style": "manhattan",
}


def _layer_region(component: gf.Component, layer: gf.typings.LayerSpec) -> gf.Component:
    """Return flattened geometry on a layer as a work-layer component."""
    layer_tuple = gf.get_layer_tuple(layer)
    region = gf.Component()
    polygons = component.get_polygons(merge=True, by="tuple", layers=[layer_tuple]).get(
        layer_tuple, []
    )
    for polygon in polygons:
        region.add_polygon(polygon, layer=_WORK)
    return gf.merge(region, layer=_WORK)


def _junction_region(component: gf.Component) -> gf.Component:
    """Return a component's JJ_AREA geometry as a work-layer component."""
    return _layer_region(component, LAYER.JJ_AREA)


def _boolean(a: gf.Component, b: gf.Component, operation: str) -> gf.Component:
    """Return a native boolean operation between two work-layer regions."""
    return gf.boolean(
        a, b, operation=operation, layer=_WORK, layer1=_WORK, layer2=_WORK
    )


def _is_empty(region: gf.Component) -> bool:
    """Return whether a work-layer region holds no geometry."""
    return not region.get_polygons(merge=True, layer=_WORK)


def _polygon_count(region: gf.Component) -> int:
    """Return the number of merged polygons in a work-layer region."""
    return len(region.get_polygons(merge=True, layer=_WORK))


def _bounds_um(region: gf.Component) -> tuple[float, float, float, float]:
    """Return xmin, ymin, xmax and ymax of a work-layer region in um."""
    (xmin, ymin), (xmax, ymax) = region.dbbox_bounds(_WORK)
    return xmin, ymin, xmax, ymax


def _box_polygon(
    x0: float, x1: float, y0: float, y1: float
) -> list[tuple[float, float]]:
    """Return the corners of an axis-aligned box in micrometres."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _box_component(x0: float, x1: float, y0: float, y1: float) -> gf.Component:
    """Return a working-layer component holding an axis-aligned box in micrometres."""
    component = gf.Component()
    component.add_polygon(_box_polygon(x0, x1, y0, y1), layer=(0, 0))
    return component


def _port_on_polygon_edge(component: gf.Component, port_name: str) -> bool:
    """Return whether a port center lies on the merged JJ_AREA polygon."""
    region = _junction_region(component)
    port = component.ports[port_name]
    x, y = port.center
    probe = gf.Component()
    probe.add_rectangle(_WORK, x - 0.01, y - 0.01, x + 0.01, y + 0.01)
    return not _is_empty(_boolean(region, probe, "and"))


class TestJosephsonJunctionArrayCell:
    """Geometry and ``info`` of :func:`josephson_junction_array`."""

    @staticmethod
    def test_manucharyan_inductive_energy() -> None:
        """The default chain gives E_L ≈ 0.52 GHz as in Manucharyan et al. (2009)."""
        c = josephson_junction_array()
        e_l = (scipy.constants.hbar / (2 * scipy.constants.e)) ** 2 / (
            c.info["array_inductance_nH"] * 1e-9 * scipy.constants.h
        )
        assert e_l / 1e9 == pytest.approx(0.52, rel=0.01)
        assert c.info["chain_length"] == pytest.approx(20, rel=0.01)
        assert c.info["total_junction_area"] == pytest.approx(43 * 0.5)

    @staticmethod
    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            MANHATTAN,
            MANHATTAN | {"n_folds": 2, "fold_spacing": 3.0},
            {"n_junctions": 1},
            {"n_junctions": 3, "n_folds": 2},
        ],
    )
    def test_ports_on_chain(kwargs: dict) -> None:
        """Both ports sit on the drawn chain and face away from it."""
        c = josephson_junction_array(**kwargs)
        assert c.ports["o1"].orientation == 180
        assert c.ports["o2"].orientation == 0
        assert _port_on_polygon_edge(c, "o1")
        assert _port_on_polygon_edge(c, "o2")

    @staticmethod
    @pytest.mark.parametrize("n_folds", [0, 2])
    def test_dolan_islands_are_separate(n_folds: int) -> None:
        """Dolan islands are separated by the bridge gap: N + 1 islands, leads merged."""
        c = josephson_junction_array(n_folds=n_folds)
        assert _polygon_count(_junction_region(c)) == 43 + 1

    @staticmethod
    @pytest.mark.parametrize("n_folds", [0, 2])
    def test_manhattan_chain_is_connected(n_folds: int) -> None:
        """Manhattan fingers overlap at the junctions, so the chain is one polygon."""
        c = josephson_junction_array(**MANHATTAN, n_folds=n_folds, fold_spacing=3.0)
        assert _polygon_count(_junction_region(c)) == 1

    @staticmethod
    def test_odd_folds_turn_o2_west() -> None:
        """An odd number of folds turns the output port to face west."""
        c = josephson_junction_array(n_folds=1)
        assert c.ports["o2"].orientation == 180

    @staticmethod
    def test_folding_shrinks_length() -> None:
        """Folding reduces the footprint while keeping the unfolded chain length."""
        straight = josephson_junction_array()
        folded = josephson_junction_array(n_folds=2)
        assert folded.dxsize < straight.dxsize / 2
        assert folded.info["chain_length"] == straight.info["chain_length"]

    @staticmethod
    def test_ground_plane_distance() -> None:
        """The etch clears the drawn chain by ``ground_plane_distance`` on all sides."""
        c = josephson_junction_array(ground_plane_distance=5.0)
        etch = _layer_region(c, LAYER.M1_ETCH)
        assert _polygon_count(etch) == 1
        drawn = _boolean(_junction_region(c), _layer_region(c, LAYER.JJ_PATCH), "or")
        ex0, ey0, ex1, ey1 = _bounds_um(etch)
        dx0, dy0, dx1, dy1 = _bounds_um(drawn)
        assert (ex0, ey0, ex1, ey1) == pytest.approx((
            dx0 - 5.0,
            dy0 - 5.0,
            dx1 + 5.0,
            dy1 + 5.0,
        ))

    @staticmethod
    def test_manhattan_island_info() -> None:
        """The Manhattan island area includes the junction fingers beyond the body."""
        c = josephson_junction_array(**MANHATTAN)
        tip = math.sqrt(MANHATTAN["junction_area"])
        body = MANHATTAN["island_length"] * MANHATTAN["island_width"]
        assert c.info["island_area"] > body
        assert c.info["island_area"] < body + 2 * tip * MANHATTAN["pitch"]

    @staticmethod
    def test_compact_variant() -> None:
        """The compact variant matches the folded reference geometry and info."""
        c = josephson_junction_array_compact()
        reference = josephson_junction_array(n_folds=2)
        assert c.dbbox() == reference.dbbox()
        assert c.info == reference.info
        assert c.ports["o2"].orientation == 0

    @staticmethod
    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"n_junctions": 0}, "at least 1"),
            ({"n_folds": -1}, "non-negative"),
            ({"n_junctions": 2, "n_folds": 2}, "smaller than the number of rows"),
            ({"pitch": 0}, "must be positive"),
            ({"island_length": 0.5}, "bridge gap"),
            ({"junction_area": 1.0}, "exceeds island_length"),
            (MANHATTAN | {"pitch": 0.8}, "Manhattan geometry overlaps"),
            ({"layout_style": "bridge-free"}, "Unknown layout_style"),
            ({"n_folds": 2, "fold_spacing": 1.0}, "fold_spacing"),
            ({"ground_plane_distance": 0}, "ground_plane_distance"),
        ],
    )
    def test_invalid_geometry_raises(kwargs: dict, match: str) -> None:
        """Invalid array settings raise descriptive validation errors."""
        with pytest.raises(ValueError, match=match):
            josephson_junction_array(**kwargs)


class TestIslandContactCheck:
    """The geometry check behind every drawn chain."""

    @staticmethod
    def test_accepts_intended_overlaps() -> None:
        """Neighbouring islands overlapping by the junction area are accepted."""
        islands = [_box_component(0, 1, 0, 1), _box_component(0.8, 2, 0, 1)]
        _check_island_contacts(islands, junction_area=0.2)

    @staticmethod
    @pytest.mark.parametrize(
        ("islands", "area"),
        [
            ([_box_component(0, 1, 0, 1), _box_component(0.5, 2, 0, 1)], 0.2),
            ([_box_component(0, 1, 0, 1), _box_component(1.5, 2, 0, 1)], 0.2),
            ([_box_component(0, 1, 0, 1), _box_component(1, 2, 0, 1)], 0.0),
        ],
        ids=["too-large", "open", "dolan-touching"],
    )
    def test_malformed_junction(islands: list[gf.Component], area: float) -> None:
        """Malformed junctions raise with the offending junction index."""
        with pytest.raises(ValueError, match="Junction 0 is malformed"):
            _check_island_contacts(islands, junction_area=area)

    @staticmethod
    def test_non_neighbours_short() -> None:
        """Islands that overlap outside the chain order are rejected."""
        third = _box_component(1.8, 3, 0, 1)
        third.add_polygon(_box_polygon(0, 0.5, 0.5, 1), layer=(0, 0))
        islands = [
            _box_component(0, 1, 0, 1),
            _box_component(0.8, 2, 0, 1),
            third,
        ]
        with pytest.raises(ValueError, match="not neighbours"):
            _check_island_contacts(islands, junction_area=0.2)


class TestFluxoniumArrayInductor:
    """The ``inductor="array"`` option of :func:`fluxonium`."""

    @staticmethod
    def test_array_replaces_meander() -> None:
        """The array option replaces the meander and keeps the external ports."""
        meander = fluxonium()
        array = fluxonium(inductor="array")
        assert "inductor_n_turns" in meander.info
        assert array.info["inductor"] == "array"
        assert array.info["n_junctions"] == 43
        assert array.info["array_inductance_nH"] == pytest.approx(
            josephson_junction_array().info["array_inductance_nH"]
        )
        assert not _is_empty(_junction_region(array))
        assert {p.name for p in array.ports} == {p.name for p in meander.ports}

    @staticmethod
    def test_with_bbox_passes_through() -> None:
        """The bounding-box wrapper passes the array inductor option through."""
        meander = fluxonium_with_bbox()
        array = fluxonium_with_bbox(inductor="array")
        assert _polygon_count(_junction_region(array)) > _polygon_count(
            _junction_region(meander)
        )

    @staticmethod
    @pytest.mark.parametrize("lead_length", [0.2, 0.5, 1.0])
    def test_stubs_do_not_short_the_array(lead_length: float) -> None:
        """The M1 stubs touch only the two end islands, whatever ``lead_length``."""
        c = fluxonium(
            inductor="array",
            inductor_array_spec=partial(
                josephson_junction_array, lead_length=lead_length
            ),
        )
        m1 = _layer_region(c, LAYER.M1_DRAW)
        islands = _junction_region(c).get_polygons(merge=True, layer=_WORK)
        touched = 0
        for polygon in islands:
            island = gf.Component()
            island.add_polygon(polygon, layer=_WORK)
            if not _is_empty(_boolean(island, m1, "and")):
                touched += 1
        # The two chain ends plus the single junction of the fluxonium loop.
        assert touched == 3

    @staticmethod
    def test_unknown_inductor_raises() -> None:
        """An unknown inductor option raises a validation error."""
        with pytest.raises(ValueError, match="Unknown inductor"):
            fluxonium(inductor="coil")  # pyrefly: ignore[bad-argument-type]  # invalid on purpose

    @staticmethod
    def test_odd_folds_rejected() -> None:
        """An array whose output port faces west is rejected by fluxonium."""
        with pytest.raises(ValueError, match="o1 facing west"):
            fluxonium(
                inductor="array",
                inductor_array_spec=partial(josephson_junction_array, n_folds=1),
            )

    @staticmethod
    def test_array_too_long_rejected() -> None:
        """An array wider than the pad gap is rejected."""
        with pytest.raises(ValueError, match="does not fit"):
            fluxonium(
                inductor="array",
                inductor_array_spec=partial(josephson_junction_array, n_junctions=2000),
            )
