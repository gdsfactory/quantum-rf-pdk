"""Geometry helpers for MATLAB field solves."""

import gdsfactory as gf
import numpy as np
from gdsfactory.technology import LayerStack

from qpdk.cells.capacitor import interdigital_capacitor
from qpdk.tech import LAYER, material_properties


def component_to_terminal_polygons(
    component: gf.Component, layer: tuple[int, int] = LAYER.M1_DRAW
) -> list[np.ndarray]:
    """Return merged layer polygons in component port order."""
    layer_tuple = tuple(layer)
    metal = component.get_polygons(merge=True, by="tuple", layers=[layer_tuple]).get(
        layer_tuple, []
    )
    ports = tuple(component.ports)
    polygons: list[np.ndarray | None] = [None] * len(ports)
    for points in metal:
        hull = np.asarray(points, dtype=float)
        x0, y0 = hull.min(axis=0)
        x1, y1 = hull.max(axis=0)
        for index, port in enumerate(ports):
            px, py = port.center
            if x0 - 1e-3 <= px <= x1 + 1e-3 and y0 - 1e-3 <= py <= y1 + 1e-3:
                if polygons[index] is not None:
                    raise ValueError(f"Multiple polygons contain port {port.name}")
                polygons[index] = hull

    if any(polygon is None for polygon in polygons):
        raise ValueError("Every port must lie on a metal polygon")
    return [polygon for polygon in polygons if polygon is not None]


def interdigital_capacitor_fem_geometry(
    layer_stack: LayerStack,
    *,
    fingers: int,
    finger_length: float,
    finger_gap: float,
    finger_width: float,
) -> tuple[list[np.ndarray], np.ndarray, float, float, float]:
    """Return IDC conductors, bounds, film thickness, and dielectric constants."""
    idc = interdigital_capacitor(
        fingers=fingers,
        finger_length=finger_length,
        finger_gap=finger_gap,
        thickness=finger_width,
        etch_layer=None,
    )
    box = idc.dbbox()
    stack = layer_stack.layers
    eps_r = {
        name: props["relative_permittivity"]
        for name, props in material_properties.items()
    }

    def permittivity(level: str) -> float:
        material = stack[level].material
        if material is None:
            raise ValueError(f"Layer stack level {level!r} has no material")
        return eps_r[material]

    return (
        component_to_terminal_polygons(idc),
        np.array([box.left, box.bottom, box.right, box.top]),
        stack["M1"].thickness,
        permittivity("Substrate"),
        permittivity("Vacuum"),
    )
