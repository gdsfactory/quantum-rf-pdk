"""Load sample test chips from their .pic.yml netlists."""

from __future__ import annotations

import math
from functools import partial
from pathlib import Path
from typing import Any

import gdsfactory as gf
import yaml
from gdsfactory.read import from_yaml

from qpdk import PDK
from qpdk.cells.waveguides import bend_circular, bend_s, straight
from qpdk.config import PATH
from qpdk.tech import DEFAULT_BEND_RADIUS

_BEND_CIRCULAR = partial(bend_circular, allow_min_radius_violation=True)
_DROPPED_ROUTE_SETTINGS = (
    "auto_taper",
    "allow_layer_mismatch",
    "allow_type_mismatch",
    "allow_width_mismatch",
)
_CROSS_SECTION_ALIASES = {
    "cpw": "coplanar_waveguide",
    "cpw_backside": "coplanar_waveguide_backside",
    "cpw_top": "coplanar_waveguide_top",
    "cpw_top_backside": "coplanar_waveguide_top_backside",
}


def _canonical_cross_section(cross_section: Any) -> Any:
    """Map sample netlist cross-section aliases to declared cross-section names."""
    if isinstance(cross_section, str):
        return _CROSS_SECTION_ALIASES.get(cross_section, cross_section)
    return cross_section


def _route_options(settings: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Return the route cross-section and the supported route options."""
    options = dict(settings)
    cross_section = _canonical_cross_section(
        options.pop("cross_section", "coplanar_waveguide")
    )
    for key in _DROPPED_ROUTE_SETTINGS:
        options.pop(key, None)
    return cross_section, options


def _route_bundle_cpw(
    component: gf.Component,
    ports1: list[gf.Port],
    ports2: list[gf.Port],
    **settings: Any,
) -> list[Any]:
    """Route CPW port pairs with the bundle router."""
    cross_section, options = _route_options(settings)
    return gf.routing.route_bundle(
        component,
        ports1=ports1,
        ports2=ports2,
        cross_section=cross_section,
        bend=_BEND_CIRCULAR,
        straight=straight,
        radius=DEFAULT_BEND_RADIUS,
        **options,
    )


def _routable_bend_s(
    size: tuple[float, float] = (20.0, 3.0),
    npoints: int = 99,
    cross_section: Any = "coplanar_waveguide",
    allow_min_radius_violation: bool = True,
    width: float | None = None,
    **_: Any,
) -> gf.Component:
    """Return an S-bend with a positive run for the bundle router.

    The S-bend fixes both end angles at zero, which crosses the polygon
    for a negative x size. Negating both size components lets the router
    rotate the bend to the same endpoints and mask geometry.
    """
    dx, dy = size
    if dx < 0:
        size = (-dx, -dy)
    return bend_s(
        size=size,
        npoints=npoints,
        cross_section=cross_section,
        allow_min_radius_violation=allow_min_radius_violation,
        width=width,
    )


def _route_bundle_sbend_cpw(
    component: gf.Component,
    ports1: list[gf.Port],
    ports2: list[gf.Port],
    **settings: Any,
) -> list[Any]:
    """Route CPW port pairs with the S-bend bundle router."""
    cross_section, options = _route_options(settings)
    return gf.routing.route_bundle_sbend(
        component,
        ports1=ports1,
        ports2=ports2,
        cross_section=cross_section,
        bend_s=_routable_bend_s,
        **options,
    )


def _route_single_cpw(
    component: gf.Component,
    ports1: list[gf.Port],
    ports2: list[gf.Port],
    **settings: Any,
) -> list[Any]:
    """Route explicit CPW paths with the single-port router."""
    options = dict(settings)
    cross_section = _canonical_cross_section(
        options.pop("cross_section", "coplanar_waveguide")
    )
    for key in ("allow_layer_mismatch", "allow_type_mismatch", "allow_width_mismatch"):
        options.pop(key, None)
    waypoints = options.pop("waypoints", None)
    routes = []
    for start, finish in zip(ports1, ports2, strict=True):
        route_waypoints = None
        if waypoints:
            route_waypoints = [
                tuple(start.center),
                *(tuple(point) for point in waypoints),
                tuple(finish.center),
            ]
        routes.append(
            gf.routing.route_single(
                component,
                start,
                finish,
                cross_section=cross_section,
                bend=_BEND_CIRCULAR,
                straight=straight,
                radius=DEFAULT_BEND_RADIUS,
                waypoints=route_waypoints,
                **options,
            )
        )
    return routes


_ROUTING_STRATEGIES = {
    "route_bundle_cpw": _route_bundle_cpw,
    "route_bundle_sbend_cpw": _route_bundle_sbend_cpw,
    "route_single_cpw": _route_single_cpw,
}


def _split_terminal(terminal: str) -> tuple[str, str]:
    """Split an ``instance,port`` terminal into its two names."""
    if "," not in terminal:
        raise ValueError(f"Terminal {terminal!r} must have the form 'instance,port'")
    instance, port = (part.strip() for part in terminal.split(",", 1))
    if not instance or not port:
        raise ValueError(f"Terminal {terminal!r} must name both an instance and a port")
    if "<" in terminal or ":" in port or "-" in port:
        raise ValueError(
            f"Terminal {terminal!r} uses a port range or array element, which "
            "the sample loader does not support; expand it to single "
            "'instance,port' links"
        )
    return instance, port


def _port_alias(port_name: str) -> str | None:
    """Return the legacy or native counterpart of an oN or eN port name."""
    if len(port_name) < 2 or port_name[0] not in "oe" or not port_name[1:].isdigit():
        return None
    prefix = "e" if port_name[0] == "o" else "o"
    return f"{prefix}{port_name[1:]}"


def _resolved_port_name(ports: Any, port_name: str) -> str:
    """Return an instance's actual port name, mapping legacy oN and native eN."""
    if port_name in ports:
        return port_name
    alias = _port_alias(port_name)
    if alias is not None and alias in ports:
        return alias
    return port_name


def _qualify_component_names(document: dict[str, Any]) -> None:
    """Resolve short netlist component names in the QPDK cell registry."""
    qpdk_names = {name.rsplit(".", 1)[-1]: name for name in PDK.cells}
    for spec in (document.get("instances") or {}).values():
        if not isinstance(spec, dict):
            continue
        component = spec.get("component")
        if isinstance(component, str) and "." not in component:
            spec["component"] = qpdk_names.get(component, component)


def _instance_components(document: dict[str, Any]) -> dict[str, gf.Component]:
    """Return realized components for every instance in a netlist document."""
    return {
        name: gf.get_component(spec["component"], **(spec.get("settings") or {}))
        for name, spec in (document.get("instances") or {}).items()
    }


def _rewrite_terminal(terminal: str, components: dict[str, gf.Component]) -> str:
    """Map a netlist terminal port to the instance's actual port name."""
    instance_name, port_name = _split_terminal(terminal)
    component = components.get(instance_name)
    if component is None:
        return terminal
    resolved = _resolved_port_name(component.ports, port_name)
    if resolved == port_name:
        return terminal
    return f"{instance_name},{resolved}"


def _normalize_port_references(
    document: dict[str, Any],
    components: dict[str, gf.Component],
) -> None:
    """Map netlist oN and eN port references to native instance port names."""
    connections = document.get("connections")
    if isinstance(connections, dict):
        document["connections"] = {
            _rewrite_terminal(source, components): _rewrite_terminal(
                destination, components
            )
            for source, destination in connections.items()
        }
    ports = document.get("ports")
    if isinstance(ports, dict):
        document["ports"] = {
            name: _rewrite_terminal(terminal, components)
            if isinstance(terminal, str)
            else terminal
            for name, terminal in ports.items()
        }
    nets = document.get("nets")
    if isinstance(nets, list):
        for net in nets:
            if isinstance(net, dict):
                for key in ("p1", "p2"):
                    if isinstance(net.get(key), str):
                        net[key] = _rewrite_terminal(net[key], components)
    placements = document.get("placements")
    if isinstance(placements, dict):
        for name, placement in placements.items():
            if not isinstance(placement, dict):
                continue
            port = placement.get("port")
            component = components.get(name)
            if port is not None and component is not None:
                placement["port"] = _resolved_port_name(component.ports, str(port))


def _is_absolute_placement(placement: dict[str, Any] | None) -> bool:
    """Return whether a placement pins an instance to an absolute anchor."""
    if not placement:
        return False
    return any(
        key in placement for key in ("x", "y", "xmin", "xmax", "ymin", "ymax", "port")
    )


def _parse_mirror(mirror: Any) -> bool:
    """Return whether a .pic.yml mirror value reflects the instance."""
    if mirror is None or isinstance(mirror, bool):
        return bool(mirror)
    if isinstance(mirror, str):
        normalized = mirror.strip().lower()
        if normalized in {"true", "yes", "on", "1"}:
            return True
        if normalized in {"false", "no", "off", "0", ""}:
            return False
    if isinstance(mirror, int) and mirror in {0, 1}:
        return bool(mirror)
    raise ValueError(f"Unsupported mirror placement: {mirror!r}")


def _apply_placement(ref: gf.Instance, placement: dict[str, Any]) -> None:
    """Apply a numeric .pic.yml placement to a scratch reference."""
    if _parse_mirror(placement.get("mirror")):
        ref.mirror_y(0.0)
    rotation = placement.get("rotation")
    if rotation:
        ref.rotate(float(rotation))
    port = placement.get("port")
    if port is not None:
        port_name = _resolved_port_name(ref.ports, str(port))
        anchor = ref.ports[port_name].center
        ref.move((-anchor[0], -anchor[1]))
    for key in ("xmin", "xmax", "ymin", "ymax"):
        if placement.get(key) is not None:
            setattr(ref, key, float(placement[key]))
    x = float(placement.get("x", 0.0) or 0.0)
    y = float(placement.get("y", 0.0) or 0.0)
    dx = float(placement.get("dx", 0.0) or 0.0)
    dy = float(placement.get("dy", 0.0) or 0.0)
    if x or y:
        ref.move((x, y))
    if dx or dy:
        ref.move((dx, dy))


def _resolve_placements(
    document: dict[str, Any],
    components: dict[str, gf.Component] | None = None,
) -> dict[str, Any]:
    """Fill in connection-derived instance placements for a .pic.yml netlist."""
    instances = document.get("instances") or {}
    placements = document.get("placements")
    if not placements:
        placements = {}
        document["placements"] = placements
    connections = document.get("connections") or {}
    if not connections or all(
        _is_absolute_placement(placements.get(name)) for name in instances
    ):
        return document
    if components is None:
        components = _instance_components(document)
    scratch = gf.Component()
    refs: dict[str, gf.Instance] = {}
    explicit: set[str] = set()
    placed: set[str] = set()
    for name, spec in instances.items():
        component = components.get(name)
        if component is None:
            component = gf.get_component(
                spec["component"], **(spec.get("settings") or {})
            )
        ref = scratch.add_ref(component)
        refs[name] = ref
        placement = placements.get(name)
        if placement:
            _apply_placement(ref, placement)
            if _is_absolute_placement(placement):
                explicit.add(name)
                placed.add(name)

    pending = list(connections.items())
    changed = True
    while changed:
        changed = False
        for source, destination in pending:
            source_name, source_port = _split_terminal(source)
            destination_name, destination_port = _split_terminal(destination)
            if (
                source_name in placed
                or destination_name not in placed
                or source_name not in refs
                or destination_name not in refs
            ):
                continue
            source_port = _resolved_port_name(refs[source_name].ports, source_port)
            destination_port = _resolved_port_name(
                refs[destination_name].ports, destination_port
            )
            refs[source_name].connect(
                source_port,
                refs[destination_name].ports[destination_port],
                allow_width_mismatch=True,
                allow_layer_mismatch=True,
                allow_type_mismatch=True,
            )
            placed.add(source_name)
            changed = True

    for name, ref in refs.items():
        if name in explicit:
            continue
        origin = ref.origin
        placements[name] = {
            "x": origin[0],
            "y": origin[1],
            "rotation": ref.angle % 360,
            "mirror": ref.mirrored,
        }
    return document


def _world_port(
    staging: gf.Component,
    component: gf.Component,
    terminal: str,
    cross_section: Any,
) -> gf.Port:
    """Add a netlist terminal's world port to a routing staging component."""
    instance_name, requested_port_name = _split_terminal(terminal)
    reference = component.instance(instance_name)
    if reference is None:
        raise ValueError(f"Unknown instance {instance_name!r} in route terminal")
    port_name = _resolved_port_name(reference.cell.ports, requested_port_name)
    # Instance.ports is empty on from_yaml-composed components; transform the cell port.
    local = reference.cell.ports[port_name]
    transform = reference.dtrans
    x, y = local.center
    if transform.mirror:
        y = -y
    angle = math.radians(transform.angle)
    world_x = x * math.cos(angle) - y * math.sin(angle) + transform.disp.x
    world_y = x * math.sin(angle) + y * math.cos(angle) + transform.disp.y
    orientation = (
        transform.angle - local.angle
        if transform.mirror
        else transform.angle + local.angle
    ) % 360
    return staging.add_port(
        f"{instance_name},{requested_port_name}",
        x=world_x,
        y=world_y,
        angle=orientation,
        cross_section=cross_section or local.cross_section,
    )


def _apply_routes(
    component: gf.Component,
    bundles: dict[str, Any],
) -> gf.Component:
    """Run a sample netlist's route bundles and add their geometry."""
    if bundles and component.key:
        component = component.copy()
    routes: dict[str, Any] = {}
    for bundle_name, bundle_data in bundles.items():
        bundle = bundle_data or {}
        links = list((bundle.get("links") or {}).items())
        if not links:
            continue
        settings = dict(bundle.get("settings") or {})
        strategy = bundle.get("routing_strategy") or "route_bundle"
        route_cross_section = _canonical_cross_section(
            settings.get("cross_section") or "coplanar_waveguide"
        )
        settings["cross_section"] = route_cross_section
        staging = gf.Component()
        first = [
            _world_port(staging, component, source, route_cross_section)
            for source, _ in links
        ]
        second = [
            _world_port(staging, component, destination, route_cross_section)
            for _, destination in links
        ]
        runner = _ROUTING_STRATEGIES.get(strategy)
        if runner is None:
            runner = getattr(gf.routing, strategy)
        result = runner(staging, first, second, **settings)
        for instance in list(staging.insts):
            transform = instance.dtrans
            component.add_ref(
                instance.cell,
                x=transform.disp.x,
                y=transform.disp.y,
                angle=transform.angle,
                reflection=bool(transform.mirror),
            )
        results = result if isinstance(result, list) else [result] * len(first)
        for index in range(len(links)):
            key = f"{bundle_name}-{first[index].name}-{second[index].name}"
            routes[key] = results[index]
    if routes:
        component.routes = routes
    return component


def _load_sample(
    yaml_path: str | Path,
    name: str | None = None,
) -> gf.Component:
    """Materialize one test chip layout from its .pic.yml netlist."""
    path = Path(yaml_path)
    if not path.is_absolute() and not path.is_file():
        path = PATH.samples / path
    document = yaml.safe_load(path.read_text())
    _qualify_component_names(document)
    components = _instance_components(document)
    _normalize_port_references(document, components)
    _resolve_placements(document, components)
    bundles = document.pop("routes", None) or {}
    connections = document.setdefault("connections", {})
    for bundle in bundles.values():
        for source, destination in ((bundle or {}).get("links") or {}).items():
            connections.setdefault(
                _rewrite_terminal(source, components),
                _rewrite_terminal(destination, components),
            )
    cell_name = name or path.name.removesuffix(".pic.yml")
    component = from_yaml(
        document,
        routing_strategies=_ROUTING_STRATEGIES,
        name=cell_name,
    )
    return _apply_routes(component, bundles)
