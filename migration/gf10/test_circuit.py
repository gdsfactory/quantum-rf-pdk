"""Circuit netlist extraction tests for the QPDK gdsfactory 10 CPW slice."""

import gdsfactory as gf
import pytest

import qpdk
from qpdk.cells import straight, straight_open
from qpdk.helper import get_circuit_netlist


def _net_pairs(netlist: dict) -> set[frozenset[str]]:
    """Return each netlist net as a set of its two endpoint names."""
    return {frozenset(net.values()) for net in netlist["nets"]}


def test_public_helper_dispatch() -> None:
    """Expose the v10 circuit helper through qpdk.helper after import qpdk."""
    netlist = qpdk.helper.get_circuit_netlist(straight_open(length=15.0))
    assert set(netlist["ports"]) == {"o1"}
    assert all(name.isidentifier() for name in netlist["instances"])


def test_connected_two_straights() -> None:
    """Preserve instances, settings, ports, and recorded connectivity."""
    component = gf.Component()
    left = component.add_ref(straight(length=12.5), name="left")
    right = component.add_ref(straight(length=7.5), name="right")
    right.connect("o1", left.ports["o2"])
    component.add_port("o1", port=left.ports["o1"])
    component.add_port("o2", port=right.ports["o2"])

    netlist = get_circuit_netlist(component)

    assert set(netlist["instances"]) == {"left", "right"}
    assert netlist["instances"]["left"]["component"] == "straight"
    assert netlist["instances"]["right"]["component"] == "straight"
    assert netlist["instances"]["left"]["settings"]["length"] == pytest.approx(12.5)
    assert netlist["instances"]["right"]["settings"]["length"] == pytest.approx(7.5)
    assert netlist["ports"] == {"o1": "left,o1", "o2": "right,o2"}
    assert _net_pairs(netlist) == {frozenset({"left,o2", "right,o1"})}


def test_straight_open_drops_placement_port() -> None:
    """Drop the placement port while preserving the rest of the netlist."""
    component = straight_open(length=15.0)
    raw = component.get_netlist()
    assert set(raw["ports"]) == {"o1", "o2"}
    assert raw["ports"]["o2"].endswith(",o2")

    netlist = get_circuit_netlist(component)

    assert netlist["ports"] == {"o1": raw["ports"]["o1"]}
    assert len(netlist["instances"]) == 2
    by_component = {
        instance["component"]: instance for instance in netlist["instances"].values()
    }
    assert set(by_component) == {"straight", "rectangle"}
    assert by_component["straight"]["settings"]["length"] == pytest.approx(15.0)
    assert netlist["nets"] == raw["nets"]


def test_straight_open_recursive_drops_placement_port() -> None:
    """Recursive extraction returns one netlist with only the circuit port."""
    netlists = get_circuit_netlist(straight_open(length=15.0), recursive=True)
    assert len(netlists) == 1
    (netlist,) = netlists.values()
    assert set(netlist["ports"]) == {"o1"}


def test_straight_open_placement_connection_is_dropped() -> None:
    """Drop a false net between placement ports at flat and recursive levels."""
    component = gf.Component()
    a = component.add_ref(straight_open(length=15.0), name="a")
    b = component.add_ref(straight_open(length=15.0), name="b")
    b.connect("o2", a.ports["o2"])
    component.add_port("o1", port=a.ports["o1"])
    component.add_port("o2", port=b.ports["o1"])

    raw = component.get_netlist()
    assert _net_pairs(raw) == {frozenset({"a,o2", "b,o2"})}

    netlist = get_circuit_netlist(component)
    assert netlist["ports"] == {"o1": "a,o1", "o2": "b,o1"}
    assert list(netlist["nets"]) == []
    assert netlist.get("connections", {}) == {}

    recursive = get_circuit_netlist(component, recursive=True)
    root = next(
        netlist
        for netlist in recursive.values()
        if set(netlist["instances"]) == {"a", "b"}
    )
    assert root["ports"] == {"o1": "a,o1", "o2": "b,o1"}
    assert list(root["nets"]) == []
    assert root.get("connections", {}) == {}
