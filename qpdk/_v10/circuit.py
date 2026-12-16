"""Netlist extraction helpers for gdsfactory 10 circuits."""

from __future__ import annotations

from typing import Any

from gdsfactory import Component
from gdsfactory.get_netlist import function_namer

__all__ = ["get_circuit_netlist"]


def _placement_port_names(component: Component) -> set[str]:
    """Return the names of the component's placement ports."""
    return {port.name for port in component.ports if port.port_type == "placement"}


def _placement_endpoints(component: Component) -> tuple[set[str], set[str]]:
    """Return placement port names and direct instance placement endpoints."""
    ports = _placement_port_names(component)
    endpoints: set[str] = set()
    for instance in component.insts:
        child = instance.cell
        endpoints.update(
            f"{instance.name},{port.name}"
            for port in child.ports
            if port.port_type == "placement"
        )
    return ports, endpoints


def _drop_placement(
    netlist: dict[str, Any],
    ports: set[str],
    endpoints: set[str],
) -> dict[str, Any]:
    """Return a netlist without placement ports, nets, or connections."""
    netlist_ports = netlist.get("ports") or {}
    filtered = {
        **netlist,
        "ports": {
            name: endpoint
            for name, endpoint in netlist_ports.items()
            if name not in ports
        },
    }
    if "nets" in netlist:
        filtered["nets"] = tuple(
            net
            for net in netlist["nets"]
            if net.get("p1") not in endpoints and net.get("p2") not in endpoints
        )
    if "connections" in netlist:
        filtered["connections"] = {
            p1: p2
            for p1, p2 in netlist["connections"].items()
            if p1 not in endpoints and p2 not in endpoints
        }
    return filtered


def _placement_ports_by_cell(
    component: Component,
) -> dict[str, tuple[set[str], set[str]]]:
    """Map each cell name in a hierarchy to its placement data."""
    result: dict[str, tuple[set[str], set[str]]] = {}
    pending = [component]
    while pending:
        current = pending.pop()
        name = current.name or current.cell_name()
        if name in result:
            continue
        placement = _placement_endpoints(current)
        result[name] = placement
        result.setdefault(current.cell_name(), placement)
        pending.extend(instance.cell for instance in current.insts)
    return result


def get_circuit_netlist(component: Component, **kwargs: Any) -> dict[str, Any]:
    """Return a component netlist without placement ports, ready for ``sax.circuit``.

    Placement ports only mark where a neighbour goes, so SAX models do not
    have them. gdsfactory 10 records them as interface ports and connections;
    this drops them from ports, nets, and connections while preserving
    instances, settings, placements, and real electrical connectivity.

    Args:
        component: Component to extract the netlist from.
        **kwargs: Passed to ``Component.get_netlist``.

    Returns:
        The netlist without placement ports or placement endpoint pairs.
    """
    kwargs.setdefault("component_namer", function_namer)
    if kwargs.get("recursive"):
        netlists: dict[str, dict[str, Any]] = component.get_netlist(**kwargs)
        placement = _placement_ports_by_cell(component)
        return {
            name: _drop_placement(netlist, *placement.get(name, (set(), set())))
            for name, netlist in netlists.items()
        }
    netlist: dict[str, Any] = component.get_netlist(**kwargs)
    return _drop_placement(netlist, *_placement_endpoints(component))
