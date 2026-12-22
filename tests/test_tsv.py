"""Tests for the chip-aware through-silicon via cells."""

import json
from collections.abc import Callable

import gdsfactory as gf
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sax
import yaml
from gdsfactory.technology import LayerLevel, LogicalLayer

import qpdk
from qpdk.cells import (
    bump_transition,
    tsv,
    tsv_transition,
    tsv_transition_double_sided,
)
from qpdk.config import PATH
from qpdk.helper import get_circuit_netlist
from qpdk.models import models
from qpdk.samples._testchip_loader import _load_sample
from qpdk.tech import (
    CHIP_LAYERS,
    LAYER_CONNECTIVITY,
    LAYER_STACK_FLIP_CHIP_BACKSIDE,
    Chip,
    _resolve_cross_section,
)

TSV_CELLS = [tsv, tsv_transition, tsv_transition_double_sided]
CHIPS: list[Chip] = list(CHIP_LAYERS)
_WORK = (0, 0)


def _region(c: gf.Component, layer: tuple[int, int]) -> gf.Component:
    """Return flattened geometry on a layer as a component on the work layer."""
    layer_tuple = gf.get_layer_tuple(layer)
    region = gf.Component()
    for polygon in c.get_polygons(merge=True, by="tuple", layers=[layer_tuple]).get(
        layer_tuple, []
    ):
        region.add_polygon(polygon, layer=_WORK)
    return gf.merge(region, layer=_WORK)


def _is_empty(region: gf.Component) -> bool:
    """Return whether a work-layer region holds no geometry."""
    return not region.get_polygons(merge=True, layer=_WORK)


def _polygon_count(region: gf.Component) -> int:
    """Return the number of merged polygons in a work-layer region."""
    return len(region.get_polygons(merge=True, layer=_WORK))


def _without(a: gf.Component, b: gf.Component) -> gf.Component:
    """Return the native difference a minus b between work-layer regions."""
    return gf.boolean(a, b, operation="not", layer=_WORK, layer1=_WORK, layer2=_WORK)


def _is_layer(spec: object, layer: tuple[int, int]) -> bool:
    """Return whether a stack layer spec resolves to the given layer pair."""
    return isinstance(spec, LogicalLayer) and gf.get_layer(spec.layer) == gf.get_layer(
        layer
    )


def _level(layer: tuple[int, int]) -> LayerLevel:
    """Stack level drawn on, or whose derived conductor follows, ``layer``."""
    for level in LAYER_STACK_FLIP_CHIP_BACKSIDE.layers.values():
        if _is_layer(level.layer, layer) or _is_layer(level.derived_layer, layer):
            return level
    raise KeyError(layer)


@pytest.mark.parametrize("chip", CHIPS)
@pytest.mark.parametrize("cell", TSV_CELLS, ids=lambda f: f.__name__)
def test_cell_stays_on_its_chip(cell: Callable[..., gf.Component], chip: Chip) -> None:
    """Every TSV lands on both faces of its own chip and touches no other chip."""
    c = cell(chip=chip)
    layers = CHIP_LAYERS[chip]
    vias = _region(c, layers.tsv)
    assert not _is_empty(vias)
    assert _is_empty(_without(vias, _region(c, layers.front_draw)))
    assert _is_empty(_without(vias, _region(c, layers.back_draw)))
    for other_chip, other in CHIP_LAYERS.items():
        if other_chip == chip:
            continue
        for layer in (other.front_draw, other.back_draw, other.tsv):
            assert _is_empty(_region(c, layer)), (other_chip, layer)


@pytest.mark.parametrize("chip", CHIPS)
def test_tsv_spans_its_substrate(chip: Chip) -> None:
    """The via level runs exactly from the front metal to the backside metal."""
    layers = CHIP_LAYERS[chip]
    via = _level(layers.tsv)
    front = _level(layers.front_draw)
    back = _level(layers.back_draw)
    # Front metal faces the flip-chip gap, so the chips mirror each other.
    if front.zmin < back.zmin:
        via_ends = (front.zmin + front.thickness, back.zmin)
    else:
        via_ends = (back.zmin + back.thickness, front.zmin)
    assert (via.zmin, via.zmin + via.thickness) == pytest.approx(via_ends)


@pytest.mark.parametrize("chip", CHIPS)
def test_tsv_connects_its_faces(chip: Chip) -> None:
    """Each chip's front, via and back layers form a connectivity stack."""
    layers = CHIP_LAYERS[chip]
    names = tuple(
        gf.get_layer_name(layer)
        for layer in (layers.front_draw, layers.tsv, layers.back_draw)
    )
    assert names in LAYER_CONNECTIVITY


@pytest.mark.parametrize("chip", CHIPS)
def test_chip_cross_sections_use_chip_layers(chip: Chip) -> None:
    """The chip cross-sections resolve to that chip's front and back metal."""
    layers = CHIP_LAYERS[chip]
    for name, draw in (
        (layers.front_cross_section, layers.front_draw),
        (layers.back_cross_section, layers.back_draw),
    ):
        layer = _resolve_cross_section(name).layer
        assert layer is not None
        assert gf.get_layer(layer) == gf.get_layer(draw)


@pytest.mark.parametrize(
    "cell",
    [tsv_transition, tsv_transition_double_sided, bump_transition],
    ids=lambda f: f.__name__,
)
def test_transition_tapers_resolve_after_serialization(
    cell: Callable[..., gf.Component],
) -> None:
    """Taper cross-sections survive a JSON round trip, as GDSFactory+ sends them.

    An unregistered ``CrossSection`` is recorded as an ``xs_<hash>`` name that
    the ``taper_cross_section`` model cannot look up.
    """
    netlist = json.loads(
        json.dumps(cell().get_netlist(on_dangling_port="ignore"), default=str)
    )
    tapers = [
        inst["settings"]
        for inst in netlist["instances"].values()
        if inst["component"].rsplit(".", 1)[-1] == "taper_cross_section"
    ]
    assert tapers
    for settings in tapers:
        models["taper_cross_section"](
            length=settings["length"],
            cross_section1=settings["cross_section1"],
            cross_section2=settings["cross_section2"],
        )


def test_flip_chip_sample_sweeps_through_sax(
    recwarn: pytest.WarningsRecorder,
) -> None:
    """Both of the sample's lines transmit through a jitted SAX circuit.

    The sample is materialized with the QPDK test-chip loader so every route
    bundle is laid out and its links keep the circuit connected across both
    chips. GDSFactory+ builds the circuit from a JSON netlist and passes
    numeric settings as arrays, and ``jax.jit`` traces them all, so the
    transition models must not turn them into Python ints or cross-sections.
    The transition cells' own netlists have no path between their ports, so
    they need their own models.
    """
    sample = PATH.samples / "tsv_flip_chip_test_chip.pic.yml"
    document = yaml.safe_load(sample.read_text())
    component = _load_sample(sample, name="tsv_flip_chip_test_chip")
    external_ports = set(document["ports"])
    assert set(component.ports.names()) == external_ports
    expected_routes = {
        f"{bundle_name}-{source}-{destination}"
        for bundle_name, bundle in document["routes"].items()
        for source, destination in (bundle.get("links") or {}).items()
    }
    assert set(component.routes) == expected_routes
    netlist = json.loads(
        json.dumps(
            get_circuit_netlist(component, on_dangling_port="ignore"),
            default=str,
        )
    )
    assert netlist["ports"] == document["ports"]
    assert not any("Routing failed" in str(warning.message) for warning in recwarn)
    with jax.enable_x64():
        circuit, _ = sax.circuit(netlist, models=models)
        s = jax.jit(circuit)(f=jnp.linspace(4e9, 8e9, 3))
    assert set(sax.get_ports(s)) == external_ports
    assert set(s) == {
        (port_a, port_b) for port_a in external_ports for port_b in external_ports
    }
    np.testing.assert_allclose(jnp.abs(s["o1", "o2"]), 1.0, atol=1e-3)
    np.testing.assert_allclose(jnp.abs(s["o3", "o4"]), 1.0, atol=1e-3)


def test_taper_accepts_array_npoints() -> None:
    """SAX hands ``npoints`` over as a float array, not an int."""
    f = jnp.linspace(4e9, 8e9, 3)
    kwargs = {
        "f": f,
        "cross_section2": {"cross_section": "cpw", "settings": {"width": 20}},
    }
    expected = models["taper_cross_section"](**kwargs, npoints=7)
    actual = models["taper_cross_section"](**kwargs, npoints=jnp.asarray(7.0))
    np.testing.assert_allclose(actual["o1", "o2"], expected["o1", "o2"])


def test_bump_transition_has_single_signal_bump() -> None:
    """One indium bump joins the two pads, as in the published indium transition."""
    c = bump_transition()
    bumps = _region(c, qpdk.tech.LAYER.IND)
    assert _polygon_count(bumps) == 1
    for pad_layer in ("M1_DRAW", "M2_DRAW"):
        pad = _region(c, getattr(qpdk.tech.LAYER, pad_layer))
        assert _is_empty(_without(bumps, pad)), f"bump overhangs the {pad_layer} pad"
