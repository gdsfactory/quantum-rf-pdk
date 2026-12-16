"""Every cell with a SAX model builds a circuit from its own layout netlist."""

from __future__ import annotations

from functools import cache
from typing import Any

import gdsfactory as gf
import jax.numpy as jnp
import pytest
import sax
from gdsfactory.get_netlist import function_namer
from jax.errors import JaxRuntimeError
from sax.netlists import remove_unused_instances

from qpdk import PDK
from qpdk.helper import get_circuit_netlist
from qpdk.models import models as qpdk_models

PDK.activate()

_CELL_MODEL_ALIASES = {
    "double_pad_transmon_with_resonator_and_probeline": (
        "transmon_with_resonator_and_probeline"
    ),
    "flipmon": "flipmon_cell",
    "flipmon_with_bbox": "flipmon_cell",
    "gatemon": "gatemon_island",
}
_MODELS: dict[str, Any] = {
    **qpdk_models,
    **{
        cell: qpdk_models[model]
        for cell, model in _CELL_MODEL_ALIASES.items()
        if model in qpdk_models
    },
}

# Models that exist nowhere but are needed by cells that open issues track.
KNOWN_MISSING_MODELS = {
    "plate_capacitor_single": "#299",
    "transmon_with_resonator_and_probeline": "#299",
}
# Cells whose circuit fails to build or evaluate although every model exists.
EVALUATION_FAILURES = {
    "hyperbolic_lattice": (
        JaxRuntimeError,
        "sax's default KLU backend fails with an n_nz mismatch",
    ),
    "single_josephson_junction_wire": (
        ValueError,
        (
            "the straight model needs an etch section, which the junction"
            " cross-section of its straight instances lacks"
        ),
    ),
}


def _wrapper(cell: gf.Component | gf.ComponentAllAngle) -> gf.Component:
    """Return a one-instance component exposing all ports of ``cell``."""
    c = gf.Component()
    ref = (
        c.add_ref_off_grid(cell)
        if isinstance(cell, gf.ComponentAllAngle)
        else c << cell
    )
    c.add_ports(ref.ports)
    return c


@cache
def _model_ports(model_name: str) -> frozenset[str]:
    """Return the S-parameter ports of a registered model."""
    response = _MODELS[model_name](f=jnp.array([5e9]))
    return frozenset(port for pair in response for port in pair)


@cache
def _cell_model_name(name: str) -> str | None:
    """Return the model matching a cell's circuit ports, if one exists."""
    model_name = _CELL_MODEL_ALIASES.get(name, name)
    if model_name not in _MODELS:
        return None
    cell = gf.get_component(name)
    ports = frozenset(p.name for p in cell.ports if p.port_type != "placement")
    return model_name if _model_ports(model_name) == ports else None


@cache
def _resolved_model_name(component: str) -> str | None:
    """Return the model name for a netlist component."""
    leaf = component.rsplit(".", 1)[-1]
    if leaf in PDK.cells:
        return _cell_model_name(leaf)
    return component if component in _MODELS else None


def _missing_models(netlist: dict) -> set[str]:
    """Return the models ``sax.circuit`` needs for ``netlist`` but the catalog lacks."""
    instances = remove_unused_instances(netlist)["instances"]
    return {
        instance["component"]
        for instance in instances.values()
        if _resolved_model_name(instance["component"]) is None
    }


def _mark_unsimulatable(
    cell: gf.Component | gf.ComponentAllAngle,
    netlist: dict,
    request: pytest.FixtureRequest,
) -> None:
    """Xfail or skip a cell that is not in the model catalog and cannot use ``netlist``.

    ``netlist`` is the netlist the test will simulate. A netlist without circuit
    ports has nothing to simulate, so the cell is skipped.
    """
    if not cell.ports:
        pytest.skip("cell has no ports")
    if not netlist["ports"]:
        if all(p.port_type == "placement" for p in cell.ports):
            pytest.skip("cell has no circuit ports by design (only placement ports)")
        pytest.fail("cell's circuit ports are on no instance, so its netlist has none")
    missing = _missing_models(netlist)
    absent = sorted(missing)
    if any(m not in KNOWN_MISSING_MODELS for m in absent):
        pytest.skip(f"no SAX model for {absent}")
    if absent:
        issues = ", ".join(sorted({KNOWN_MISSING_MODELS[m] for m in absent}))
        request.applymarker(
            pytest.mark.xfail(
                reason=f"no SAX model for {absent} ({issues})",
                strict=True,
                raises=ValueError,
            )
        )


def _pdk_cell_names() -> list[str]:
    """Return sorted leaf names of the cells exposed by the PDK."""
    return sorted(
        {name.rsplit(".", 1)[-1] for name in PDK.cells} - {"transform_component"}
    )


@pytest.mark.parametrize("name", _pdk_cell_names())
def test_cell_builds_sax_circuit(name: str, request: pytest.FixtureRequest) -> None:
    """Build and evaluate SAX circuits from the cell's own netlist and its wrapper."""
    cell = gf.get_component(name)
    own = get_circuit_netlist(cell)
    missing = _missing_models(own)
    model_name = _cell_model_name(name)
    netlists = []
    if model_name is not None:
        netlists.append(get_circuit_netlist(_wrapper(cell)))
    if own["ports"] and not missing:
        netlists.append(own)
    elif model_name is None:
        # A leaf cell is simulated through its wrapper, which needs its model.
        netlist = own if own["instances"] else get_circuit_netlist(_wrapper(cell))
        _mark_unsimulatable(cell, netlist, request)
        netlists.append(netlist)

    if name in EVALUATION_FAILURES:
        raises, reason = EVALUATION_FAILURES[name]
        request.applymarker(
            pytest.mark.xfail(reason=reason, strict=True, raises=raises)
        )

    for netlist in netlists:
        assert netlist["ports"], "netlist has no circuit ports to simulate"
        circuit, _ = sax.circuit(netlist, models=_MODELS)
        result = circuit(f=jnp.array([5e9]))
        assert set(sax.get_ports(result)) == set(netlist["ports"])


def test_probeline_netlist_drops_placement_ports() -> None:
    """The circuit netlist keeps the probeline ports and drops the junction (#1172).

    ``transmon_with_resonator_and_probeline`` exports ``coupling_o1`` and
    ``coupling_o2``. Its raw netlist also exports the junction placement port,
    which no SAX model has.
    """
    cell = gf.get_component("transmon_with_resonator_and_probeline")
    circuit_ports = {p.name for p in cell.ports if p.port_type != "placement"}
    assert circuit_ports == {"coupling_o1", "coupling_o2"}

    def instance_namer(instance: Any) -> str:
        """Return the component factory name for an instance."""
        return function_namer(instance.cell)

    raw = cell.get_netlist(
        component_namer=function_namer,
        instance_namer=instance_namer,
    )
    netlist = get_circuit_netlist(
        cell,
        component_namer=function_namer,
        instance_namer=instance_namer,
    )

    assert "junction" in raw["ports"]
    assert set(netlist["ports"]) == circuit_ports
    assert netlist["ports"] == {name: raw["ports"][name] for name in netlist["ports"]}
    assert netlist["nets"] == raw["nets"]
    assert netlist["connections"] == raw["connections"]

    # Stand in for the missing plate_capacitor_single model (#299), which SAX
    # would otherwise report before it reaches the junction port.
    def plate_capacitor_single(
        f: sax.FloatArrayLike = 5e9,
        **_settings: object,
    ) -> sax.SDict:
        """Return a simple matched one-port response for the placeholder model."""
        return {("o1", "o1"): jnp.ones_like(jnp.asarray(f), dtype=complex)}

    models = {**_MODELS, "plate_capacitor_single": plate_capacitor_single}
    with pytest.raises(KeyError, match="junction"):
        sax.circuit(raw, models=models)
    circuit, _ = sax.circuit(netlist, models=models)
    assert set(circuit(f=jnp.array([5e9]))) == {
        (p1, p2) for p1 in circuit_ports for p2 in circuit_ports
    }
