"""Geometry kernel helpers shared across QPDK modules."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import gdsfactory as gf
from gdsfactory._gdsf import kernel


def box_region(x0: int, y0: int, x1: int, y1: int) -> kernel.Region:
    """Return a box region from database-unit bounds."""
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    return kernel.Region([kernel.Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])])


def region_from_polygons(polygons: Sequence[Any], dbu: float) -> kernel.Region:
    """Return a merged kernel region from polygon walks, preserving holes."""
    contours = []
    for polygon in polygons:
        vertices: list[tuple[int, int]] = []
        for x, y in polygon:
            vertex = (round(float(x) / dbu), round(float(y) / dbu))
            if not vertices or vertices[-1] != vertex:
                vertices.append(vertex)
        if len(vertices) > 1 and vertices[0] == vertices[-1]:
            vertices.pop()
        if len(vertices) >= 3:
            contours.append(kernel.Contour(vertices))
    if not contours:
        return kernel.Region()
    return kernel.Region.from_walks(contours, kernel.FillRule.NonZero).merged()


def region_from_component(
    component: gf.Component, layer: Any, *, merge: bool = False
) -> kernel.Region:
    """Return a merged kernel region of one component layer."""
    layer_tuple = gf.get_layer_tuple(layer)
    dbu = float(component.kcl.dbu)
    polygons = component.get_polygons(
        by="tuple", layers=[layer_tuple], merge=merge
    ).get(layer_tuple, [])
    return region_from_polygons(polygons, dbu)
