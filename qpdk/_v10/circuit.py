"""Netlist extraction helpers for gdsfactory 10 circuits."""

from __future__ import annotations

from typing import Any

from gdsfactory import Component, ComponentAllAngle
from gdsfactory.get_netlist import SmartNamer, function_namer

__all__ = ["get_circuit_netlist"]


def _instance_name(instance: Any) -> str | None:
    """Return an instance's recorded name from an object or netlist dict."""
    if isinstance(instance, dict):
        name = instance.get("name") or instance.get("instance")
    else:
        name = getattr(instance, "name", None)
    return name if isinstance(name, str) else None


class _IdentifierNamer:
    """Keep valid instance names and rename invalid ones with SmartNamer."""

    def __init__(self) -> None:
        """Create the fallback SmartNamer for invalid identifiers."""
        self._fallback = SmartNamer(function_namer)
        self._names: dict[str | None, str] = {}
        self._used: set[str] = set()

    def __call__(self, instance: Any) -> str:
        """Return a valid Python identifier for an instance name."""
        original = _instance_name(instance)
        if original in self._names:
            return self._names[original]
        if isinstance(original, str) and original.isidentifier():
            name = original
        else:
            name = self._fallback(instance)
        if name in self._used:
            base = name
            index = 2
            while f"{base}{index}" in self._used:
                index += 1
            name = f"{base}{index}"
        self._names[original] = name
        self._used.add(name)
        return name


def _placement_port_names(component: Component | ComponentAllAngle) -> set[str]:
    """Return the names of the component's placement ports."""
    return {port.name for port in component.ports if port.port_type == "placement"}


def _placement_endpoints(
    component: Component | ComponentAllAngle,
    instance_namer: Any | None = None,
) -> tuple[set[str], set[str]]:
    """Return placement port names and direct instance placement endpoints."""
    ports = _placement_port_names(component)
    endpoints: set[str] = set()
    for instance in component.insts:
        name = instance_namer(instance) if instance_namer is not None else instance.name
        child = instance.cell
        endpoints.update(
            f"{name},{port.name}"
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
    component: Component | ComponentAllAngle,
    instance_namer: Any | None = None,
) -> dict[str, tuple[set[str], set[str]]]:
    """Map each cell name in a hierarchy to its placement data."""
    result: dict[str, tuple[set[str], set[str]]] = {}
    pending = [component]
    while pending:
        current = pending.pop()
        name = current.name or current.cell_name()
        if name in result:
            continue
        placement = _placement_endpoints(current, instance_namer)
        result[name] = placement
        result.setdefault(current.cell_name(), placement)
        pending.extend(instance.cell for instance in current.insts)
    return result


def get_circuit_netlist(
    component: Component | ComponentAllAngle, **kwargs: Any
) -> dict[str, Any]:
    """Return a component netlist without placement ports, ready for ``sax.circuit``.

    Placement ports only mark where a neighbour goes, so SAX models do not
    have them. gdsfactory 10 records them as interface ports and connections;
    this drops them from ports, nets, and connections while preserving
    instances, settings, placements, and real electrical connectivity. Invalid
    instance names, such as derived names with negative coordinates, are
    replaced with valid identifiers; existing valid names are kept.

    Args:
        component: Component to extract the netlist from.
        **kwargs: Passed to ``Component.get_netlist``.

    Returns:
        The netlist without placement ports or placement endpoint pairs.
    """
    kwargs.setdefault("component_namer", function_namer)
    instance_namer = kwargs.get("instance_namer")
    if instance_namer is None:
        instance_namer = _IdentifierNamer()
        kwargs["instance_namer"] = instance_namer
    if kwargs.get("recursive"):
        netlists: dict[str, dict[str, Any]] = component.get_netlist(**kwargs)
        placement = _placement_ports_by_cell(component, instance_namer)
        return {
            name: _drop_placement(netlist, *placement.get(name, (set(), set())))
            for name, netlist in netlists.items()
        }
    netlist: dict[str, Any] = component.get_netlist(**kwargs)
    return _drop_placement(netlist, *_placement_endpoints(component, instance_namer))
