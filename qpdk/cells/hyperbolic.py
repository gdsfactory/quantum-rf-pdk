r"""Hyperbolic lattices of coplanar-waveguide resonators.

Layout for the edge-resonator scheme of Kollár et al.
:cite:`kollarHyperbolicLatticesCircuit2019`: identical CPW resonators sit on
the edges of a {p,q} tiling of the Poincaré disk (see
:mod:`qpdk.hyperbolic`) and meet at ``q``-pin capacitive couplers on its
vertices. Photons hop between resonators that share a coupler, so the lattice
realises a tight-binding model on the line graph of the tiling.

The tiling is drawn with straight chords, scaled so the unit disk has radius
``disk_radius``. Each resonator meanders inside the quadrilateral spanned by
its two end vertices and the centroids of the two faces next to it, so
resonators that do not share a coupler never come closer than twice the
``margin``.

Only the couplers and resonators are instances, placed by on-grid
translation; their rotation is a cell parameter because gdsfactory rejects
off-grid instances.

The vertex-resonator scheme of Xu et al.
:cite:`xuHyperbolicSuperconductingResonator2025` shares the tiling
(:meth:`qpdk.hyperbolic.HyperbolicTiling.distance_weighted_adjacency`) but
has no layout cell yet.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from functools import partial
from typing import Any

import gdsfactory as gf
import numpy as np
from gdsfactory.component import Component
from gdsfactory.typings import CrossSectionSpec

from qpdk.cells.launcher import launcher
from qpdk.hyperbolic import hyperbolic_tiling
from qpdk.tech import (
    _resolve_cross_section,
    _resolve_layer,
    get_etch_section,
)

__all__ = [
    "hyperbolic_cpw_path",
    "hyperbolic_edge_resonator",
    "hyperbolic_lattice",
    "hyperbolic_vertex_coupler",
]

_GRID = 1e-3  # µm, the database unit

# The arcs of bend_circular in the other resonators.
_arc = partial(gf.path.arc, angular_step=4)

# Default probe feed bend radius of the CPW cross-section.
_FEED_RADIUS = 100.0


def _unit(angle_deg: float) -> np.ndarray:
    """Unit vector at ``angle_deg`` degrees."""
    a = math.radians(angle_deg)
    return np.array([math.cos(a), math.sin(a)])


def _vertex_coupler_port_offsets(
    q: int, rotation: float, pin_radius: float, lead_length: float
) -> list[tuple[float, float]]:
    """On-grid port centres of :func:`hyperbolic_vertex_coupler` pins."""
    reach = pin_radius + lead_length
    out = []
    for k in range(q):
        d = _unit(rotation + 360 * k / q) * reach
        out.append((gf.snap.snap_to_grid(d[0]), gf.snap.snap_to_grid(d[1])))
    return out


def _grid_translation(point: Any) -> tuple[float, float]:
    """Return a placement translation snapped to the layout grid."""
    return (
        float(gf.snap.snap_to_grid(point[0])),
        float(gf.snap.snap_to_grid(point[1])),
    )


def _snap_points(points: Any) -> np.ndarray:
    """Snap polygon vertices to the 1 nm layout grid in µm."""
    return np.floor(np.asarray(points, dtype=float) / _GRID + 0.5) * _GRID


def _to_grid_points(points: Any) -> np.ndarray:
    """Round polygon vertices to integer 1 nm database units."""
    return np.floor(np.asarray(points, dtype=float) / _GRID + 0.5).astype(np.int64)


def _signed_area(points: np.ndarray) -> float:
    """Return the signed polygon area, positive for counter-clockwise order."""
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _is_convex_polygon(points: np.ndarray) -> bool:
    """Return whether the vertices form a non-degenerate convex polygon."""
    grid = _to_grid_points(points)
    if len(grid) < 3:
        return False
    edges = np.roll(grid, -1, axis=0) - grid
    next_edges = np.roll(edges, -1, axis=0)
    turns = edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]
    return bool(np.any(turns != 0) and (np.all(turns >= 0) or np.all(turns <= 0)))


def _point_in_convex_polygon(polygon: np.ndarray, point: np.ndarray) -> bool:
    """Return whether ``point`` lies inside or on a convex polygon."""
    if len(polygon) < 3:
        return False
    pts = polygon if _signed_area(polygon) > 0 else polygon[::-1]
    x, y = float(point[0]), float(point[1])
    for index in range(len(pts)):
        a = pts[index]
        b = pts[(index + 1) % len(pts)]
        cross = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
        if cross < -1e-9:
            return False
    return True


def _inset_convex_polygon(points: np.ndarray, distance: float) -> np.ndarray:
    """Shrink a convex polygon inward by ``distance`` with mitered corners.

    Returns:
        The inset polygon vertices in µm, or an empty array if it collapses.
    """
    grid = _to_grid_points(points).astype(float)
    if len(grid) < 3:
        return np.empty((0, 2))
    area = _signed_area(grid)
    if area == 0:
        return np.empty((0, 2))
    if area < 0:
        grid = grid[::-1]
    shift = float(round(float(distance) / _GRID))
    count = len(grid)
    lines: list[tuple[np.ndarray, np.ndarray]] = []
    for index in range(count):
        start = grid[index]
        edge = grid[(index + 1) % count] - start
        direction = edge / np.linalg.norm(edge)
        normal = np.array([-direction[1], direction[0]])
        offset = np.floor(normal * shift + 0.5)
        lines.append((start + offset, direction))
    out = np.empty((count, 2), dtype=float)
    for index in range(count):
        a0, d0 = lines[(index - 1) % count]
        a1, d1 = lines[index]
        denom = d0[0] * d1[1] - d0[1] * d1[0]
        if abs(denom) < 1e-12:
            out[index] = a1
        else:
            t = ((a1[0] - a0[0]) * d1[1] - (a1[1] - a0[1]) * d1[0]) / denom
            out[index] = a0 + t * d0
    for start, direction in lines:
        sides = direction[0] * (out[:, 1] - start[1]) - direction[1] * (
            out[:, 0] - start[0]
        )
        if np.any(sides < -1.0):
            return np.empty((0, 2))
    out = np.floor(out + 0.5)
    if _signed_area(out) <= 0:
        return np.empty((0, 2))
    return out * _GRID


def _open_ring(points: Any) -> list[tuple[float, float]]:
    """Return polygon vertices without a repeated closing point."""
    vertices = [(float(point[0]), float(point[1])) for point in points]
    if len(vertices) > 1 and vertices[0] == vertices[-1]:
        vertices.pop()
    return vertices


def _disk_polygon(radius: float, npoints: int = 128) -> np.ndarray:
    """Return a regular ``npoints``-gon disk polygon centred on the origin."""
    angles = 2.0 * math.pi * np.arange(npoints) / npoints
    points = np.column_stack((radius * np.cos(angles), radius * np.sin(angles)))
    return _snap_points(points)


def _strip_polygon(end: np.ndarray, length: float, width: float) -> np.ndarray:
    """Flat-ended strip polygon from ``end`` back towards the origin."""
    end_xy = np.asarray(end, dtype=float)
    start = end_xy * (1.0 - length / float(np.linalg.norm(end_xy)))
    direction = end_xy - start
    unit = direction / float(np.linalg.norm(direction))
    normal = np.array([-unit[1], unit[0]]) * (width / 2.0)
    polygon = np.array([
        start + normal,
        end_xy + normal,
        end_xy - normal,
        start - normal,
    ])
    return _snap_points(polygon)


def _polygon_component(
    polygons: Sequence[np.ndarray], layer: tuple[int, int]
) -> Component:
    """Return a flat component holding the polygons on one layer."""
    component = Component()
    for polygon in polygons:
        component.add_polygon(_open_ring(polygon), layer=layer)
    return component


def _copy_polygons(
    target: Component,
    source: Component,
    source_layer: tuple[int, int],
    target_layer: tuple[int, int] | None = None,
) -> None:
    """Copy merged polygons on one source layer into a target layer."""
    layer = source_layer if target_layer is None else target_layer
    polygons = source.get_polygons(merge=True, by="tuple", layers=[source_layer]).get(
        source_layer, []
    )
    for polygon in polygons:
        target.add_polygon(_open_ring(polygon), layer=layer)


def _segment_intersection(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray
) -> np.ndarray | None:
    """Intersection of open segments ``ab`` and ``cd``, or ``None``."""
    ab = b - a
    cd = d - c
    denom = ab[0] * cd[1] - ab[1] * cd[0]
    if abs(denom) < 1e-15:
        return None
    ac = c - a
    t = (ac[0] * cd[1] - ac[1] * cd[0]) / denom
    u = (ac[0] * ab[1] - ac[1] * ab[0]) / denom
    if 1e-12 < t < 1.0 - 1e-12 and 1e-12 < u < 1.0 - 1e-12:
        return a + t * ab
    return None


def _unmerged_etch_polygons(
    etch: Component,
    metal: Component,
    clearance: Sequence[np.ndarray],
    metal_layer: tuple[int, int],
    etch_layer: tuple[int, int],
) -> list[list[tuple[float, float]]]:
    """Insert boolean intersection vertices from an unmerged clearance.

    A planar boolean merges the operands first and drops grid-rounded
    crossings between the metal boundary and each clearance polygon even when
    those edges are interior to the clearance union, which shifts the mask by
    a few square nanometres.

    Returns:
        Etch polygons as vertices with intersection points inserted.
    """
    metal_polygons = metal.get_polygons(
        merge=True, by="tuple", layers=[metal_layer]
    ).get(metal_layer, [])
    metal_edges: list[tuple[np.ndarray, np.ndarray]] = []
    for polygon in metal_polygons:
        points = np.asarray(polygon, dtype=float)
        if np.allclose(points[0], points[-1]):
            points = points[:-1]
        metal_edges.extend(
            (points[index], points[(index + 1) % len(points)])
            for index in range(len(points))
        )
    clearance_edges: list[tuple[np.ndarray, np.ndarray]] = []
    for polygon in clearance:
        points = np.asarray(polygon, dtype=float)
        if np.allclose(points[0], points[-1]):
            points = points[:-1]
        clearance_edges.extend(
            (points[index], points[(index + 1) % len(points)])
            for index in range(len(points))
        )
    bounds = [
        (min(c[0], d[0]), max(c[0], d[0]), min(c[1], d[1]), max(c[1], d[1]), c, d)
        for c, d in clearance_edges
    ]
    candidates: set[tuple[float, float]] = set()
    for a, b in metal_edges:
        left, right = sorted((a[0], b[0]))
        bottom, top = sorted((a[1], b[1]))
        for x0, x1, y0, y1, c, d in bounds:
            if x1 < left or x0 > right or y1 < bottom or y0 > top:
                continue
            point = _segment_intersection(a, b, c, d)
            if point is not None:
                snapped = _snap_points(point)
                candidates.add((float(snapped[0]), float(snapped[1])))
    etch_polys = etch.get_polygons(merge=True, by="tuple", layers=[etch_layer]).get(
        etch_layer, []
    )
    out = []
    tolerance = 1.5 * _GRID
    for polygon in etch_polys:
        points = [(float(point[0]), float(point[1])) for point in polygon]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        inserted: list[tuple[float, float]] = []
        for index, a in enumerate(points):
            b = points[(index + 1) % len(points)]
            inserted.append(a)
            dx, dy = b[0] - a[0], b[1] - a[1]
            length2 = dx * dx + dy * dy
            if length2 == 0:
                continue
            near = []
            for q in candidates:
                if q in {a, b}:
                    continue
                t = ((q[0] - a[0]) * dx + (q[1] - a[1]) * dy) / length2
                if not 1e-9 < t < 1.0 - 1e-9:
                    continue
                distance = math.hypot(q[0] - (a[0] + t * dx), q[1] - (a[1] + t * dy))
                if distance <= tolerance:
                    near.append((t, q))
            near.sort()
            for _, q in near:
                if q not in inserted:
                    inserted.append(q)
        out.append(inserted)
    return out


def _offset_curve(
    points: np.ndarray,
    offset_distance: float,
    cos_mid: np.ndarray,
    sin_mid: np.ndarray,
    sin_half: np.ndarray,
    start_angle: float | None,
    end_angle: float | None,
) -> np.ndarray:
    """Offset a path centreline using the v9 miter formula."""
    new_points = points.copy()
    offset_array = offset_distance / sin_half
    new_points[:, 0] -= offset_array * cos_mid
    new_points[:, 1] -= offset_array * sin_mid
    if start_angle is not None:
        sa = start_angle * np.pi / 180
        sin_sa, cos_sa = np.sin(sa), np.cos(sa)
        new_points[0, :] = points[0, :] + (
            sin_sa * offset_array[0],
            -cos_sa * offset_array[0],
        )
    if end_angle is not None:
        ea = end_angle * np.pi / 180
        sin_ea, cos_ea = np.sin(ea), np.cos(ea)
        new_points[-1, :] = points[-1, :] + (
            sin_ea * offset_array[-1],
            -cos_ea * offset_array[-1],
        )
    return new_points


def _extrude_path(component: Component, path: gf.Path, xs: Any) -> None:
    """Extrude ``path`` with the v9 offset-curve polygon construction."""
    points = np.asarray(path.points, dtype=float)
    dx = np.diff(points[:, 0])
    dy = np.diff(points[:, 1])
    theta = np.unwrap(np.arctan2(dy, dx))
    theta = np.concatenate([theta[:1], theta, theta[-1:]])
    theta_mid = (np.pi + theta[1:] + theta[:-1]) / 2
    sin_half = np.sin((np.pi + theta[:-1] - theta[1:]) / 2)
    if np.any(np.abs(sin_half) < 1e-12):
        raise ValueError("Cannot offset a path with a 180° turn")
    cos_mid = np.cos(theta_mid)
    sin_mid = np.sin(theta_mid)
    start_angle = None if path.start_angle is None else float(path.start_angle)
    end_angle = None if path.end_angle is None else float(path.end_angle)
    for layer, low, high in xs.bands():
        offset = (low + high) / 2
        width = high - low
        points1 = _offset_curve(
            points,
            offset + width / 2,
            cos_mid,
            sin_mid,
            sin_half,
            start_angle,
            end_angle,
        )
        points2 = _offset_curve(
            points,
            offset - width / 2,
            cos_mid,
            sin_mid,
            sin_half,
            start_angle,
            end_angle,
        )
        polygon = np.concatenate([points1, points2[::-1, :]])
        component.add_polygon(_open_ring(polygon), layer=layer)


@gf.cell(
    symbol="symbols/hyperbolic_vertex_coupler.svg", tags=["couplers", "capacitors"]
)
def hyperbolic_vertex_coupler(
    q: int = 3,
    rotation: float = 0.0,
    pin_radius: float = 40.0,
    pin_gap: float = 4.0,
    ground_gap: float = 6.0,
    lead_length: float = 20.0,
    cross_section: CrossSectionSpec = "cpw",
) -> Component:
    r"""Return a ``q``-pin capacitive coupler for a hyperbolic lattice vertex.

    A metal disk of radius ``pin_radius`` is cut into ``q`` pie-slice pins by
    radial gaps of width ``pin_gap`` and isolated from ground by a ring of
    width ``ground_gap``. Each pin feeds a short CPW lead, so the resonators
    of the ``q`` lattice edges meeting at the vertex couple through the gaps
    :cite:`kollarHyperbolicLatticesCircuit2019`.
    Pin ``k`` points along ``rotation + 360 k / q`` degrees. Its port sits at
    the end of the lead, snapped to the 1 nm grid, and faces away from the
    disk centre along the snapped direction (generally not Manhattan).

    Args:
        q: Number of pins (edges meeting at the vertex).
        rotation: Direction of pin 0 in degrees.
        pin_radius: Radius of the metal disk in µm.
        pin_gap: Width of the radial gaps between pins in µm.
        ground_gap: Clearance between the disk and ground in µm.
        lead_length: Length of the CPW lead beyond the disk in µm.
        cross_section: CPW cross-section of the leads.

    Returns:
        Component with ports ``o1`` … ``oq``.

    Raises:
        ValueError: If ``q < 2`` or the pins are too narrow for the leads.
    """
    if q < 2:
        raise ValueError(f"q must be at least 2, got {q}.")
    xs = _resolve_cross_section(cross_section)
    if xs.layer is None:
        msg = f"Cross-section '{xs.name}' has no core layer."
        raise ValueError(msg)
    etch = get_etch_section(xs)
    width, gap = xs.width, etch.width
    metal_layer = _resolve_layer(xs.layer)
    etch_layer = _resolve_layer(etch.layer)
    # Lead must land on its pin: chord across the pin at the rim > lead width.
    pin_chord = 2 * pin_radius * math.sin(math.pi / q) - pin_gap
    # Leads overlap the disk by ``width``; their inner ends must stay apart.
    inner_chord = 2 * (pin_radius - width) * math.sin(math.pi / q) - pin_gap
    if min(pin_chord, inner_chord) <= width:
        raise ValueError(
            f"Pins of a {q}-pin coupler with pin_radius={pin_radius} µm are "
            f"narrower ({min(pin_chord, inner_chord):.1f} µm) than the lead "
            f"({width} µm)."
        )

    c = Component()
    metal = gf.boolean(
        _polygon_component([_disk_polygon(pin_radius)], metal_layer),
        _polygon_component(
            [
                _strip_polygon(
                    _unit(rotation + 360 * (k + 0.5) / q) * 2 * pin_radius,
                    2 * pin_radius,
                    pin_gap,
                )
                for k in range(q)
            ],
            metal_layer,
        ),
        operation="not",
        layer=metal_layer,
        layer1=metal_layer,
        layer2=metal_layer,
    )
    clearance_polygons = [_disk_polygon(pin_radius + ground_gap)]
    lead_polygons = []
    offsets = _vertex_coupler_port_offsets(q, rotation, pin_radius, lead_length)
    for k, (x, y) in enumerate(offsets):
        end = np.array([x, y], dtype=float)
        reach = float(np.linalg.norm(end)) - pin_radius + width
        lead_polygons.append(_strip_polygon(end, reach, width))
        clearance_polygons.append(_strip_polygon(end, reach, width + 2 * gap))
        c.add_port(
            name=f"o{k + 1}",
            center=(float(x), float(y)),
            orientation=math.degrees(math.atan2(y, x)),
            cross_section=xs,
        )
    metal = gf.boolean(
        metal,
        _polygon_component(lead_polygons, metal_layer),
        operation="or",
        layer=metal_layer,
        layer1=metal_layer,
        layer2=metal_layer,
    )
    clearance = _polygon_component(clearance_polygons, metal_layer)
    etch_region = gf.boolean(
        clearance,
        metal,
        operation="not",
        layer=etch_layer,
        layer1=metal_layer,
        layer2=metal_layer,
    )
    _copy_polygons(c, metal, metal_layer)
    for polygon in _unmerged_etch_polygons(
        etch_region,
        metal,
        clearance_polygons,
        metal_layer,
        etch_layer,
    ):
        c.add_polygon(polygon, layer=etch_layer)
    c.info["q"] = q
    return c


@gf.cell(symbol="symbols/hyperbolic_cpw_path.svg", tags=["waveguides"])
def hyperbolic_cpw_path(
    points: tuple[tuple[float, float], ...] = ((0.0, 0.0), (100.0, 0.0)),
    radius: float = 100.0,
    shorted: bool = False,
    cross_section: CrossSectionSpec = "cpw",
) -> Component:
    """CPW along ``points`` with rounded corners, ports at the first and last point.

    :func:`hyperbolic_lattice` uses it for the boundary stubs and probe
    feeds. The direction is baked into the cell so it can be placed off-axis
    without an off-grid rotation. With ``shorted`` the far end is a short like
    :func:`~qpdk.cells.waveguides.straight_shorted` and ``o2`` only marks it.

    Args:
        points: Waypoints in µm; consecutive segments must leave room for the arcs.
        radius: Corner radius in µm.
        shorted: Short the far end instead of leaving a port there.
        cross_section: CPW cross-section.

    Returns:
        Component with ports ``o1`` (start) and ``o2`` (end).
    """
    pts = np.asarray(points, dtype=float)
    c = Component()
    path = _rounded_path(pts, radius)
    xs = _resolve_cross_section(cross_section)
    _extrude_path(c, path, xs)
    for name, (a, b) in (("o1", (pts[1], pts[0])), ("o2", (pts[-2], pts[-1]))):
        d = b - a
        if shorted and name == "o2":
            c.add_port(
                name=name,
                center=(float(b[0]), float(b[1])),
                orientation=math.degrees(math.atan2(d[1], d[0])),
                cross_section=xs,
                port_type="placement",
            )
        else:
            c.add_port(
                name=name,
                center=(float(b[0]), float(b[1])),
                orientation=math.degrees(math.atan2(d[1], d[0])),
                cross_section=xs,
            )
    c.info["length"] = path.length()
    return c


def _reach(region: np.ndarray, origin: np.ndarray, direction: np.ndarray) -> float:
    """Distance from ``origin`` along ``direction`` to the edge of ``region``.

    Returns:
        The distance in µm, or ``0`` if ``origin`` lies outside ``region``.
    """
    if len(region) < 3:
        return 0.0
    pts = region if _signed_area(region) > 0 else region[::-1]
    origin_xy = np.asarray(origin, dtype=float)
    origin_s = _snap_points(origin_xy)
    extent = float(
        (pts[:, 0].max() - pts[:, 0].min()) + (pts[:, 1].max() - pts[:, 1].min())
    )
    far = origin_xy + np.asarray(direction, dtype=float) * extent
    far_s = _snap_points(far)
    ray = far_s - origin_s
    if not np.any(ray):
        return 0.0
    if not _point_in_convex_polygon(pts, origin_s):
        return 0.0
    best = math.inf
    for index in range(len(pts)):
        a = pts[index]
        b = pts[(index + 1) % len(pts)]
        edge = b - a
        a0 = edge[0] * (origin_s[1] - a[1]) - edge[1] * (origin_s[0] - a[0])
        if a0 < -1e-9:
            return 0.0
        slope = edge[0] * ray[1] - edge[1] * ray[0]
        if slope < -1e-12:
            t = -a0 / slope
            if 0.0 <= t < best:
                best = t
    if not math.isfinite(best):
        return 0.0
    exit_point = origin_s + best * ray
    exit_snapped = _snap_points(exit_point)
    length = float(np.linalg.norm(exit_snapped - origin_s))
    # Report whole database units.
    return round(length / _GRID) * _GRID


def _turn(a: np.ndarray, b: np.ndarray) -> float:
    """Unsigned angle in radians between directions ``a`` and ``b``."""
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.acos(max(-1.0, min(1.0, cos)))


def _corners(
    points: np.ndarray, radius: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Headings, signed turns and straight lengths of ``points`` with rounded corners.

    Returns:
        Heading of the first segment in degrees, the turn at every corner in
        degrees and the straight left of every segment between the arcs.
    """
    seg = np.diff(points, axis=0)
    heading = np.degrees(np.arctan2(seg[:, 1], seg[:, 0]))
    turns = (np.diff(heading) + 180) % 360 - 180
    cut = radius * np.tan(np.radians(np.abs(turns)) / 2)
    straights = np.linalg.norm(seg, axis=1) - np.r_[0, cut] - np.r_[cut, 0]
    return heading[0], turns, straights


def _smoothed_length(points: np.ndarray, radius: float) -> float:
    """Length of ``points`` after rounding every corner with a circular arc."""
    _, turns, straights = _corners(points, radius)
    return float(straights.sum() + radius * np.radians(np.abs(turns)).sum())


def _rounded_path(points: np.ndarray, radius: float) -> gf.Path:
    """Path along ``points`` with every corner rounded by an arc of ``radius``.

    Unlike :func:`gdsfactory.path.smooth`, corners may abut with no straight
    between them, so two quarter turns ``2 radius`` apart form one U-turn.

    Returns:
        The path, starting at ``points[0]``.
    """
    heading, turns, straights = _corners(points, radius)
    path = gf.Path()
    for k, straight in enumerate(straights):
        if straight > 1e-6:
            path.append(gf.path.straight(length=straight))
        if k < len(turns) and abs(turns[k]) > 1e-9:
            path.append(_arc(radius=radius, angle=turns[k]))
    return path.rotate(float(heading)).move(tuple(points[0]))


def _meander_points(
    *,
    length: float,
    end: np.ndarray,
    start_dir: np.ndarray,
    end_dir: np.ndarray,
    region: np.ndarray,
    bend_radius: float,
    end_straight: float,
) -> np.ndarray:
    """Waypoints of a serpentine of smoothed ``length`` from the origin to ``end``.

    The path leaves the origin along ``start_dir``, runs a serpentine with
    legs perpendicular to the axis between the two lead ends and enters
    ``end`` along ``end_dir``. Neighbouring legs are ``2 bend_radius`` apart,
    so they join in U-turns like the meanders of
    :func:`~qpdk.cells.resonator.resonator`. Legs alternate sides and are
    clipped to the convex ``region``; a common height cap is found by
    bisection so the smoothed path has the requested length.

    Returns:
        Waypoints, shape ``(N, 2)``, for :func:`_rounded_path`.

    Raises:
        ValueError: If the region cannot hold a path of this length.
    """
    r = bend_radius
    pitch = 2 * r
    p1 = start_dir * end_straight
    q1 = end - end_dir * end_straight
    axis = q1 - p1
    span = float(np.linalg.norm(axis))
    if span < 1e-6:
        raise ValueError("end is too close to the start for the end straights.")
    ux = axis / span
    uy = np.array([-ux[1], ux[0]])
    # Room needed between a lead corner and the first leg.
    u_lo = r * math.tan(_turn(start_dir, ux) / 2) + r + 1e-3
    u_hi = span - r * math.tan(_turn(ux, end_dir) / 2) - r - 1e-3
    lead_room = end_straight - r * math.tan(
        max(_turn(start_dir, ux), _turn(ux, end_dir)) / 2
    )

    def polyline(us: Sequence[float], ys: Sequence[float]) -> np.ndarray:
        """Waypoint array for legs at positions ``us`` and tips ``ys``."""
        m = len(ys)
        pts = np.empty((2 * m + 4 + (2 if m else 0), 2))
        pts[0] = 0.0
        pts[1] = p1
        stop = 2 + 2 * m
        if m:
            u = np.asarray(us[:m])
            y = np.asarray(ys)
            before = np.concatenate(([0.0], y[:-1]))
            base = p1 + ux * u[:, None]
            pts[2:stop:2] = base + uy * before[:, None]
            pts[3:stop:2] = base + uy * y[:, None]
            pts[stop] = p1 + ux * us[m] + uy * y[-1]
            pts[stop + 1] = p1 + ux * us[m]
        pts[-2] = q1
        pts[-1] = end
        return pts

    direct = polyline([], [])
    base = _smoothed_length(direct, r)
    if lead_room < 0:
        raise ValueError("end_straight is too short for the turn onto the axis.")
    if math.isclose(base, length, abs_tol=1e-6):
        return direct
    if base > length:
        raise ValueError(
            f"Endpoints are {base:.1f} µm apart along the path; cannot fit "
            f"length={length} µm."
        )

    n_slots = math.floor((u_hi - u_lo) / pitch) + 1 if u_hi > u_lo else 0
    best: tuple[float, list[float], list[float]] | None = None
    for m in range(n_slots - 1, 0, -1):
        offset = u_lo + ((u_hi - u_lo) - m * pitch) / 2
        options = []
        for start in (1.0, -1.0):
            us = [offset + j * pitch for j in range(m + 1)]
            caps = []
            for j in range(m):
                side = start * (-1) ** j
                caps.append(
                    side
                    * min(
                        _reach(region, p1 + ux * us[j], uy * side),
                        _reach(region, p1 + ux * us[j + 1], uy * side),
                    )
                )
            if all(abs(y) >= 2 * r + 1e-3 for y in caps):
                options.append((_smoothed_length(polyline(us, caps), r), us, caps))
        if not options:
            continue
        top = max(options, key=operator.itemgetter(0))
        lowest = [math.copysign(2 * r + 1e-3, y) for y in top[2]]
        if _smoothed_length(polyline(top[1], lowest), r) <= length <= top[0]:
            best = top
            break
        if best is None or top[0] > best[0]:
            best = top
    if best is None or best[0] < length:
        room = 0.0 if best is None else best[0]
        raise ValueError(
            f"Region holds at most {room:.0f} µm of meander, need {length} µm; "
            "enlarge the region (e.g. a larger disk_radius) or reduce the bend radius."
        )
    _, us, caps = best

    def capped(h: float) -> np.ndarray:
        """Waypoints with every leg tip clipped to height ``h``."""
        ys = [math.copysign(min(abs(y), h), y) for y in caps]
        return polyline(us, ys)

    lo, hi = 2 * r + 1e-3, max(abs(y) for y in caps)
    if _smoothed_length(capped(lo), r) > length:
        raise ValueError(
            f"Cannot shorten the meander to length={length} µm with bend_radius={r} µm."
        )
    for _ in range(80):
        mid = (lo + hi) / 2
        if mid in {lo, hi}:
            break
        if _smoothed_length(capped(mid), r) < length:
            lo = mid
        else:
            hi = mid
    return capped((lo + hi) / 2)


@gf.cell(symbol="symbols/hyperbolic_edge_resonator.svg", tags=["resonators"])
def hyperbolic_edge_resonator(
    length: float = 4000.0,
    end: tuple[float, float] = (1000.0, 0.0),
    start_angle: float = 0.0,
    end_angle: float = 0.0,
    region: Sequence[tuple[float, float]] | None = None,
    bend_radius: float = 30.0,
    margin: float = 25.0,
    end_straight: float = 70.0,
    cross_section: CrossSectionSpec = "cpw",
) -> Component:
    r"""Return a meandered CPW resonator of exact length between two points.

    The resonator starts at port ``o1`` at the origin travelling along
    ``start_angle`` and ends at port ``o2`` at ``end`` travelling along
    ``end_angle``, so both ends can meet couplers at arbitrary angles. In
    between it meanders with legs perpendicular to the line between its two
    end straights, ``2 bend_radius`` apart and joined by U-turns as in
    :func:`~qpdk.cells.resonator.resonator`, alternating sides and staying at
    least ``margin`` from the edges of the convex ``region``. The leg height
    is solved so the centreline length equals ``length``; ``info["length"]``
    holds the extruded length.

    Both ends are left as plain CPW ends: in
    :func:`hyperbolic_lattice` they connect galvanically to coupler pins,
    which set the open-end boundary condition.

    Args:
        length: Centreline length in µm.
        end: Position of ``o2`` relative to ``o1`` in µm.
        start_angle: Travel direction at ``o1`` in degrees.
        end_angle: Travel direction at ``o2`` in degrees.
        region: Convex polygon the meander must stay inside, relative to
            ``o1``. Defaults to a square with ``o1`` and ``end`` on a diagonal.
        bend_radius: Radius of the meander bends in µm; the legs are twice
            this apart.
        margin: Minimum distance from the centreline to the ``region`` edge in µm.
        end_straight: Straight run at each end before the first bend in µm.
        cross_section: CPW cross-section.

    Returns:
        Component with ports ``o1`` and ``o2``.

    Raises:
        ValueError: If ``region`` cannot hold a resonator of this length.
    """
    end_xy = np.asarray(end, dtype=float)
    if region is None:
        mid = end_xy / 2
        half = np.array([-end_xy[1], end_xy[0]]) / 2
        poly = np.array([[0.0, 0.0], mid + half, end_xy, mid - half])
    else:
        poly = np.asarray(region, dtype=float)
    poly = _snap_points(poly)
    if not _is_convex_polygon(poly):
        raise ValueError("region must be a convex polygon.")
    margin_grid = round(margin / _GRID)
    inner = _inset_convex_polygon(poly, margin_grid * _GRID)
    axis_start = _snap_points(_unit(start_angle) * end_straight)
    axis_end = _snap_points(end_xy - _unit(end_angle) * end_straight)
    if not (
        _point_in_convex_polygon(poly, axis_start)
        and _point_in_convex_polygon(poly, axis_end)
    ):
        raise ValueError("The path between the end straights leaves region.")

    xs = _resolve_cross_section(cross_section)

    def build(target: float) -> gf.Path:
        """Build the rounded meander path of the requested length."""
        pts = _meander_points(
            length=target,
            end=end_xy,
            start_dir=_unit(start_angle),
            end_dir=_unit(end_angle),
            region=inner,
            bend_radius=bend_radius,
            end_straight=end_straight,
        )
        return _rounded_path(pts, bend_radius)

    # Arcs are polygonised, so correct the analytic length once.
    path = build(length)
    path = build(length + (length - path.length()))

    c = Component()
    _extrude_path(c, path, xs)
    c.add_port(
        name="o1",
        center=(0.0, 0.0),
        orientation=float(start_angle + 180),
        cross_section=xs,
    )
    c.add_port(
        name="o2",
        center=(float(end_xy[0]), float(end_xy[1])),
        orientation=float(end_angle),
        cross_section=xs,
    )
    c.info["length"] = path.length()
    return c


def _far(edge: Sequence[int], v: int) -> int:
    """The end of ``edge`` that is not vertex ``v``."""
    return edge[1] if edge[0] == v else edge[0]


def _clip_to_bisector(
    apex: np.ndarray,
    mid: np.ndarray,
    vertex: np.ndarray,
    own: np.ndarray,
    other: np.ndarray,
) -> np.ndarray:
    """Pull ``apex`` towards ``mid`` until it lies on the ``own`` side of a bisector.

    The bisector of the edges ``vertex``–``own`` and ``vertex``–``other``
    splits the plane between two boundary edges that meet at ``vertex``.
    Keeping each outer apex on its own side keeps the two outer triangles
    disjoint, so their resonators stay ``2 margin`` apart.

    Returns:
        The clipped apex.
    """
    u1 = (own - vertex) / np.linalg.norm(own - vertex)
    u2 = (other - vertex) / np.linalg.norm(other - vertex)
    w = u1 + u2
    if np.linalg.norm(w) < 1e-9:
        w = np.array([-u1[1], u1[0]])
    normal = np.array([-w[1], w[0]])
    if normal @ u1 < 0:
        normal = -normal
    side_apex = normal @ (apex - vertex)
    if side_apex >= 0:
        return apex
    side_mid = normal @ (mid - vertex)
    return mid + (apex - mid) * side_mid / (side_mid - side_apex)


@gf.cell(
    symbol="symbols/hyperbolic_lattice.svg", tags=["resonators", "lattices", "chips"]
)
def hyperbolic_lattice(
    p: int = 7,
    q: int = 3,
    shells: int = 1,
    disk_radius: float = 6000.0,
    resonator_length: float = 7500.0,
    stub_length: float = 400.0,
    probe_pins: Sequence[int] = (11, 0),
    pin_radius: float = 40.0,
    pin_gap: float = 4.0,
    ground_gap: float = 6.0,
    lead_length: float = 20.0,
    bend_radius: float = 30.0,
    margin: float = 25.0,
    boundary_apex: float = 0.6,
    feed_length: float = 1000.0,
    cross_section: CrossSectionSpec = "cpw",
) -> Component:
    r"""Return a Kollár-type hyperbolic lattice of CPW edge resonators.

    Every edge of the {p,q} tiling from :func:`qpdk.hyperbolic.hyperbolic_tiling`
    carries a :func:`hyperbolic_edge_resonator` and every vertex a
    :func:`hyperbolic_vertex_coupler`
    :cite:`kollarHyperbolicLatticesCircuit2019`. The line between two pin
    rims is ``resonator_length`` long, so the couplers' leads count towards
    it. In full-wave operation the lattice realises line-graph tight binding
    with :math:`t < 0` and a flat band at :math:`\omega_0 - 2|t|`; for
    :math:`q > 3` only approximately, since the coupler disk couples only
    neighbouring pins.

    Free coupler pins on the boundary get a shorted CPW stub of
    ``stub_length`` (a :math:`\lambda/4` resonator far above the band), so
    boundary resonators see the same end loading as interior ones. The free
    pins listed in ``probe_pins`` instead route to launchers, exposed as
    ports ``o1``, ``o2``, … in that order.

    Each resonator meanders inside the quadrilateral of its two vertices and
    the centroids of the two adjacent faces. A boundary edge has only one
    face; its outer apex is that centroid mirrored across the edge and
    pulled in by ``boundary_apex`` and clipped to the bisector with each
    neighbouring boundary edge.

    The defaults fit {7,3} and {5,4} with one shell. More shells or larger
    ``p`` need a larger ``disk_radius`` (two shells of {7,3} fit at
    12000 µm), and the default ``probe_pins`` need at least 12 free pins.

    Simulate the lattice with :func:`qpdk.models.hyperbolic.hyperbolic_lattice`;
    a SAX circuit built from the netlist is too large to compile.

    Args:
        p: Polygon side count of the tiling.
        q: Polygons per vertex, i.e. coupler pins.
        shells: Polygon rings around the central polygon.
        disk_radius: Radius of the Poincaré disk on the chip in µm.
        resonator_length: Pin-rim to pin-rim length of each edge resonator in µm.
        stub_length: Pin-rim to short length of each boundary stub in µm.
        probe_pins: Indices into :attr:`qpdk.hyperbolic.HyperbolicTiling.free_pins`
            routed to launchers.
        pin_radius: Coupler disk radius in µm.
        pin_gap: Coupler radial gap in µm.
        ground_gap: Coupler ground clearance in µm.
        lead_length: Coupler lead length in µm.
        bend_radius: Meander bend radius in µm; the legs are twice this apart.
        margin: Minimum distance from a resonator centreline to its region edge in µm.
        boundary_apex: Scale of the mirrored outer apex of boundary edges.
        feed_length: Straight run from a probe pin before turning to its launcher in µm.
        cross_section: CPW cross-section.

    Returns:
        Component with one port per probe pin.

    Raises:
        ValueError: If ``probe_pins`` is invalid or a resonator does not fit.
    """
    tiling = hyperbolic_tiling(p, q, shells)
    free = tiling.free_pins
    probe_pins = tuple(probe_pins)
    if len(set(probe_pins)) != len(probe_pins) or not all(
        0 <= k < len(free) for k in probe_pins
    ):
        raise ValueError(
            f"probe_pins must be distinct indices below {len(free)}, got {probe_pins}."
        )

    c = Component()
    centres = [
        np.array(gf.snap.snap_to_grid([z.real * disk_radius, z.imag * disk_radius]))
        for z in tiling.vertices
    ]
    couplers = []
    for v, (rotation, _) in enumerate(tiling.pins):
        ref = c << hyperbolic_vertex_coupler(
            q=q,
            # Rounded so cell names do not depend on platform float noise.
            rotation=round(math.degrees(rotation), 6),
            pin_radius=pin_radius,
            pin_gap=pin_gap,
            ground_gap=ground_gap,
            lead_length=lead_length,
            cross_section=cross_section,
        )
        ref.name = f"c{v}"
        ref.dmove(_grid_translation(centres[v]))
        couplers.append(ref)

    def pin_port(v: int, k: int) -> gf.Port:
        """Return the port of pin ``k`` on the coupler at vertex ``v``."""
        return couplers[v].ports[f"o{k + 1}"]

    edge_length = resonator_length - 2 * lead_length
    edges = tiling.edges.tolist()
    edge_faces = tiling.edge_faces
    boundary_at: dict[int, list[int]] = {}
    for e, (i, j) in enumerate(edges):
        if len(edge_faces[e]) == 1:
            boundary_at.setdefault(i, []).append(e)
            boundary_at.setdefault(j, []).append(e)
    for e, (i, j) in enumerate(edges):
        ki = tiling.pins[i][1].index(e)
        kj = tiling.pins[j][1].index(e)
        a, b = pin_port(i, ki), pin_port(j, kj)
        origin = np.array(a.center)
        apexes = [
            np.mean([centres[w] for w in tiling.faces[f]], axis=0)
            for f in edge_faces[e]
        ]
        if len(apexes) == 1:
            mid = (centres[i] + centres[j]) / 2
            chord = centres[j] - centres[i]
            n = np.array([-chord[1], chord[0]]) / np.linalg.norm(chord)
            inward = (apexes[0] - mid) @ n
            apex = mid - n * inward * boundary_apex
            for v, w in ((i, j), (j, i)):
                for other in boundary_at[v]:
                    if other != e:
                        apex = _clip_to_bisector(
                            apex,
                            mid,
                            centres[v],
                            centres[w],
                            centres[_far(edges[other], v)],
                        )
            apexes.append(apex)
        region = [centres[i], apexes[0], centres[j], apexes[1]]
        try:
            resonator = hyperbolic_edge_resonator(
                length=edge_length,
                end=(
                    round(float(b.center[0] - origin[0]), 3),
                    round(float(b.center[1] - origin[1]), 3),
                ),
                start_angle=round(float(a.orientation), 6),
                end_angle=round(float(b.orientation + 180), 6),
                region=tuple(
                    (round(float(x - origin[0]), 3), round(float(y - origin[1]), 3))
                    for x, y in region
                ),
                bend_radius=bend_radius,
                margin=margin,
                end_straight=2 * bend_radius + 10,
                cross_section=cross_section,
            )
        except ValueError as err:
            raise ValueError(f"Edge {e} between vertices {i} and {j}: {err}") from err
        ref = c << resonator
        ref.name = f"r{e}"
        ref.dmove(_grid_translation(origin))
        # dmove places without connect, so record the nets explicitly.
        c.record_route_connect(a, ref.ports["o1"])
        c.record_route_connect(ref.ports["o2"], b)

    probe_index = {free[k]: n for n, k in enumerate(probe_pins)}
    for v, k in free:
        port = pin_port(v, k)
        start = np.array(port.center)
        d = _unit(port.orientation)
        if (v, k) not in probe_index:
            tip = d * (stub_length - lead_length)
            ref = c << hyperbolic_cpw_path(
                points=(
                    (0.0, 0.0),
                    (round(float(tip[0]), 3), round(float(tip[1]), 3)),
                ),
                shorted=True,
                cross_section=cross_section,
            )
            ref.name = f"stub{v}_{k}"
            ref.dmove(_grid_translation(start))
            c.record_route_connect(port, ref.ports["o1"])
            continue
        heading = round(port.orientation / 90) * 90
        m = _unit(heading)
        radius = _FEED_RADIUS
        corner = start + d * feed_length
        tip = corner + m * 3 * radius
        tip = np.array(gf.snap.snap_to_grid(tip))
        lead_in = start + d * 2 * radius
        points = [start, lead_in, tip - m * 2 * radius, tip]
        ref = c << hyperbolic_cpw_path(
            points=tuple(
                (round(float(x - start[0]), 3), round(float(y - start[1]), 3))
                for x, y in points
            ),
            radius=radius,
            cross_section=cross_section,
        )
        ref.name = f"feed{probe_index[v, k] + 1}"
        ref.dmove(_grid_translation(start))
        c.record_route_connect(port, ref.ports["o1"])
        pad = c << launcher(cross_section_small=cross_section)
        pad.name = f"launcher{probe_index[v, k] + 1}"
        pad.rotate(heading + 180)
        pad.dmove(
            _grid_translation((
                tip[0] - pad.ports["o1"].center[0],
                tip[1] - pad.ports["o1"].center[1],
            ))
        )
        c.record_route_connect(ref.ports["o2"], pad.ports["o1"])
        c.add_port(name=f"o{probe_index[v, k] + 1}", port=pad.ports["waveport"])

    c.info["num_resonators"] = tiling.num_edges
    c.info["num_couplers"] = tiling.num_vertices
    return c
