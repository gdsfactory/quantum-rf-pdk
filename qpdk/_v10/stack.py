"""QPDK physical layer stacks for gdsfactory 10."""

from __future__ import annotations

import math
from collections.abc import Collection
from functools import cache
from typing import Any

import gdsfactory as gf
from gdsfactory.technology import DerivedLayer, LayerLevel, LayerStack, LogicalLayer

from qpdk._v10 import LAYER

L = LAYER
nm = 1e-3


def _layer_pair(spec: Any) -> tuple[int, int]:
    """Resolve a layer spec to a concrete (layer, datatype) pair."""
    return L.get_layer_tuple(spec)


def _logical_layer(spec: Any) -> LogicalLayer:
    """Return a LogicalLayer on a concrete (layer, datatype) pair."""
    return LogicalLayer(layer=_layer_pair(spec))


def _level_kwargs(level: LayerLevel) -> dict[str, Any]:
    """Return the constructor keyword arguments that recreate a level."""
    kwargs: dict[str, Any] = {
        "layer": level.layer,
        "thickness": level.thickness,
        "zmin": level.zmin,
        "mesh_order": level.mesh_order,
        "sidewall_angle": level.sidewall_angle,
        "background": level.background,
    }
    if level.name is not None:
        kwargs["name"] = level.name
    if level.material is not None:
        kwargs["material"] = level.material
    if level.derived_layer is not None:
        kwargs["derived_layer"] = level.derived_layer
    if level.background_exclude_layers:
        kwargs["background_exclude_layers"] = list(level.background_exclude_layers)
    info = level.info
    if info is not None:
        kwargs["info"] = info
    return kwargs


def _replace_level(level: LayerLevel, **updates: Any) -> LayerLevel:
    """Return a copy of a level with the given fields replaced."""
    kwargs = _level_kwargs(level)
    kwargs.update(updates)
    return LayerLevel(**kwargs)


def _sizing_offsets(layer: LogicalLayer) -> list[int]:
    """Return validated isotropic sizing offsets in database units."""
    xs = list(layer.sizings_xoffsets)
    ys = list(layer.sizings_yoffsets)
    modes = list(layer.sizings_modes)
    if not (len(xs) == len(ys) == len(modes)):
        raise ValueError(
            "LogicalLayer sizing offsets and modes must have equal lengths"
        )
    if any(mode != 2 for mode in modes):
        raise ValueError("get_level_geometry supports only sizing mode 2")
    if any(x != y for x, y in zip(xs, ys, strict=True)):
        raise ValueError("get_level_geometry supports only isotropic sizing")
    return [offset for offset in xs if offset != 0]


def _evaluate_layer(
    polygons_by_layer: dict[tuple[int, int], list[Any]],
    layer: Any,
    output_layer: tuple[int, int],
    dbu: float,
) -> gf.Component:
    """Evaluate a QPDK layer expression onto one output layer."""
    if isinstance(layer, LogicalLayer):
        offsets = _sizing_offsets(layer)
        source = _layer_pair(layer.layer)
        polygons = polygons_by_layer.get(source, [])
        result = gf.Component()
        if not polygons:
            return result
        for polygon in polygons:
            result.add_polygon(polygon, output_layer)
        for offset in offsets:
            result.offset(layer=output_layer, distance=offset * dbu)
        return result
    if isinstance(layer, DerivedLayer):
        left = _evaluate_layer(polygons_by_layer, layer.layer1, output_layer, dbu)
        right = _evaluate_layer(polygons_by_layer, layer.layer2, output_layer, dbu)
        operation = layer.operation
        if operation not in {"and", "or", "xor", "not"}:
            raise ValueError(f"Unsupported QPDK layer operation: {operation!r}")
        return gf.boolean(
            left,
            right,
            operation=operation,
            layer=output_layer,
            layer1=output_layer,
            layer2=output_layer,
        )
    raise ValueError(f"Unsupported QPDK layer expression: {layer!r}")


def get_level_geometry(component: gf.Component, level: LayerLevel) -> gf.Component:
    """Return one layer stack level's geometry on its output layer.

    Evaluates QPDK logical and derived layer expressions recursively with
    native gdsfactory 10 booleans. Sized polygons are offset in database units.
    The returned component contains geometry only on the level's output layer.

    Args:
        component: Layout whose layers feed the level expression.
        level: Layer stack level to evaluate.

    Raises:
        ValueError: If the expression or its sizing is not a supported QPDK
            expression.
    """
    polygons_by_layer = component.get_polygons(by="tuple")
    if level.derived_layer is not None:
        output_layer = _layer_pair(level.derived_layer.layer)
    elif isinstance(level.layer, LogicalLayer):
        output_layer = _layer_pair(level.layer.layer)
    else:
        raise ValueError("Derived layer level requires derived_layer")
    return _evaluate_layer(
        polygons_by_layer,
        level.layer,
        output_layer,
        component.kcl.dbu,
    )


material_properties: dict[str, dict[str, float]] = {
    "vacuum": {"relative_permittivity": 1},
    "Nb": {"relative_permittivity": float("inf")},
    "NbTiN": {"relative_permittivity": float("inf")},
    # Loss tangent from `checchinMeasurementLowTemperatureLoss2022`
    "Si": {"relative_permittivity": 11.45, "loss_tangent": 2.7e-6},
    "AlOx/Al": {"relative_permittivity": float("inf")},
    # Room-temperature mass density of bulk aluminium in kg/m³
    "Al": {"relative_permittivity": float("inf"), "density": 2700.0},
    "TiN": {"relative_permittivity": float("inf")},
    "In": {"relative_permittivity": float("inf")},
    "Au": {"relative_permittivity": float("inf")},
    "SiO2": {"relative_permittivity": 3.9},
    # Out-of-plane static value, https://arxiv.org/abs/2201.05826.
    "hBN": {"relative_permittivity": 3.4},
    # ALD gate dielectric, value of the compact model in `gamaethigeVeroligACodeJosephson2026`
    "Al2O3": {"relative_permittivity": 7.0},
}


def _ground_level(
    name: str,
    draw: Any,
    etch: Any,
    *,
    thickness: float,
    zmin: float,
) -> LayerLevel:
    """Return a ground-plane level: SIM_AREA minus the etch-or-draw mask."""
    return LayerLevel(
        name=name,
        layer=DerivedLayer(
            layer1=_logical_layer(L.SIM_AREA),
            layer2=DerivedLayer(
                layer1=_logical_layer(etch),
                layer2=_logical_layer(draw),
                operation="or",
            ),
            operation="not",
        ),
        # Separate outputs keep the ground and additive faces disjoint.
        derived_layer=_logical_layer(etch),
        thickness=thickness,
        zmin=zmin,
        material="Nb",
        mesh_order=1,
    )


@cache
def get_layer_stack() -> LayerStack:
    """Return the physical layer stack for simulations.

    The stack roughly corresponds to that of :cite:`tuokkolaMethodsAchieveNearmillisecond2025`.
    The vacuum gap and membrane thickness of suspended drum capacitors follow
    :cite:`pirkkalainenSqueezingQuantumNoise2015`.
    """
    m1_thickness = 200e-9 * 1e6
    vacuum_gap = 70e-9 * 1e6  # between the top of M1 and the VG_TOP membrane
    return LayerStack(
        layers={
            # Base metal film (e.g., 200 nm of Nb)
            "M1": LayerLevel(
                name="M1",
                layer=_logical_layer(L.M1_DRAW),
                thickness=200e-9 * 1e6,
                zmin=0.0,
                material="Nb",
                mesh_order=1,
            ),
            "M1_ground": _ground_level(
                "M1_ground",
                L.M1_DRAW,
                L.M1_ETCH,
                thickness=200e-9 * 1e6,
                zmin=0.0,  # top of substrate
            ),
            "NbTiN": LayerLevel(
                name="NbTiN",
                layer=_logical_layer(L.NbTiN),
                thickness=15e-9 * 1e6,
                zmin=0.0,  # top of substrate
                material="NbTiN",
                mesh_order=1,
            ),
            "Substrate": LayerLevel(
                name="Substrate",
                layer=_logical_layer(L.SIM_AREA),
                thickness=500,  # 500 microns of silicon
                zmin=-500,  # below metal
                material="Si",
                mesh_order=4,
                background=True,
            ),
            "Vacuum": LayerLevel(
                name="Vacuum",
                layer=_logical_layer(L.SIM_AREA),
                thickness=500e-6 * 1e6,  # 500 microns of vacuum above metal
                zmin=200e-9 * 1e6,  # above metal
                material="vacuum",
                mesh_order=99,
            ),
            # Airbridge metal sitting above M1 (example: +300 nm)
            "Airbridge": LayerLevel(
                name="Airbridge",
                layer=_logical_layer(L.AB_DRAW),
                thickness=200e-9 * 1e6,
                zmin=300e-9 * 1e6,  # stacked above via
                material="Nb",
            ),
            "Airbridge_Via": LayerLevel(
                name="Airbridge_Via",
                layer=_logical_layer(L.AB_VIA),
                thickness=100e-9 * 1e6,
                zmin=200e-9 * 1e6,  # stacked above M1
                material="Nb",
            ),
            # Suspended 120 nm Al membrane of a vacuum-gap capacitor, one vacuum
            # gap above M1 :cite:`pirkkalainenSqueezingQuantumNoise2015`.
            # The gap is the distance between the top of M1 and this level.
            "VacuumGap_Top": LayerLevel(
                name="VacuumGap_Top",
                layer=_logical_layer(L.VG_TOP),
                thickness=120e-9 * 1e6,
                zmin=m1_thickness + vacuum_gap,  # top of M1 + vacuum gap
                material="Al",
            ),
            # Posts where the membrane lands on M1 outside the release region
            "VacuumGap_Post": LayerLevel(
                name="VacuumGap_Post",
                layer=DerivedLayer(
                    layer1=_logical_layer(L.VG_TOP),
                    layer2=_logical_layer(L.VG_SAC),
                    operation="not",
                ),
                derived_layer=_logical_layer(L.VG_TOP),
                thickness=vacuum_gap,
                zmin=m1_thickness,  # stacked above M1
                material="Al",
            ),
            # JJ_AREA can be exported as a thin film if you use it in EM
            "JosephsonJunction": LayerLevel(
                name="JosephsonJunction",
                layer=_logical_layer(L.JJ_AREA),
                thickness=70e-9 * 1e6,
                zmin=0,
                material="AlOx/Al",
                mesh_order=2,
            ),
            "TSV": LayerLevel(
                name="TSV",
                layer=_logical_layer(L.TSV),
                thickness=500,  # full substrate thickness
                zmin=-500,  # starting at bottom
                material="TiN",
                mesh_order=3,
            ),
            "IndiumBump": LayerLevel(
                name="IndiumBump",
                layer=_logical_layer(L.IND),
                thickness=10,  # 10 microns
                zmin=200e-9 * 1e6,  # stacked above M1
                material="In",
                mesh_order=3,
            ),
        }
    )


LAYER_STACK = get_layer_stack()


def get_gatemon_layer_stack(hbn_thickness: float = 0.03) -> LayerStack:
    """Return a planar approximation of the nanotube gatemon fabrication stack.

    Film thicknesses follow the device A recipe in Appendix I of
    :cite:`riechertCarbonNanotubeGatemon2025`. Heights are in µm, with zero
    at the oxide surface. The hBN thickness defaults to a nominal 30 nm;
    use the measured flake thickness for a particular device.

    The nanotube placement trace is deliberately not extruded as PEC metal.
    Its weak link belongs in the circuit model. The Al reconnection patches
    bridge the contact and M1 heights. Flake sag and conformal metal step
    coverage need a dedicated mesh for quantitative local electrostatics.
    The scalar hBN permittivity approximates the out-of-plane response.

    Args:
        hbn_thickness: Measured dielectric thickness in µm.

    Raises:
        ValueError: If the dielectric thickness is not positive.
    """
    if hbn_thickness <= 0:
        raise ValueError("hbn_thickness must be positive")
    return LayerStack(
        layers={
            "Substrate": _replace_level(LAYER_STACK.layers["Substrate"], zmin=-500.15),
            "Oxide": LayerLevel(
                layer=_logical_layer(L.SIM_AREA),
                thickness=0.15,
                zmin=-0.15,
                material="SiO2",
                mesh_order=3,
            ),
            "M1": _replace_level(LAYER_STACK.layers["M1"], thickness=0.155),
            "ContactNb": LayerLevel(
                name="ContactNb",
                layer=_logical_layer(L.CNT_CONTACT),
                thickness=0.035,
                zmin=0,
                material="Nb",
                mesh_order=1,
            ),
            "ContactAu": LayerLevel(
                name="ContactAu",
                layer=_logical_layer(L.CNT_CONTACT),
                thickness=0.01,
                zmin=0.035,
                material="Au",
                mesh_order=1,
            ),
            "hBN": LayerLevel(
                name="hBN",
                layer=_logical_layer(L.HBN),
                thickness=hbn_thickness,
                zmin=0.045,
                material="hBN",
                mesh_order=2,
            ),
            "TopGate": LayerLevel(
                name="TopGate",
                layer=_logical_layer(L.TOP_GATE),
                thickness=0.1,
                zmin=0.045 + hbn_thickness,
                material="Al",
                mesh_order=1,
            ),
            "Reconnection": LayerLevel(
                name="Reconnection",
                layer=_logical_layer(L.JJ_PATCH),
                thickness=0.1,
                zmin=0.045,
                material="Al",
                mesh_order=1,
            ),
            "Vacuum": _replace_level(LAYER_STACK.layers["Vacuum"], zmin=0),
        }
    )


LAYER_STACK_GATEMON = get_gatemon_layer_stack()
LAYER_STACK_GATEMON_NO_VACUUM = LayerStack(
    layers={
        name: level
        for name, level in LAYER_STACK_GATEMON.layers.items()
        if name != "Vacuum"
    }
)


def get_jofet_layer_stack(*, dbu: float = nm) -> LayerStack:
    r"""Return a planar approximation of the graphene JoFET fabrication stack.

    The films follow the wafer-scale top-gated CVD-graphene process of
    :cite:`generalovWaferscaleCMOScompatibleGraphene2024`: a silicon wafer with
    90 nm thermal :math:`\text{SiO}_2`, graphene encapsulated by evaporated Al
    oxidised in the chamber, 5 nm Ti / 30 nm Al source and drain contacts, a
    blanket 30 nm ALD :math:`\text{Al}_2\text{O}_3` gate dielectric and a Ti/Al
    top gate. Heights are in µm, with zero at the :math:`\text{SiO}_2` surface
    where the graphene lies.

    Not stated in the paper, so illustrative:

    - The 2 nm encapsulation, taken as the 32 nm gate-dielectric thickness of
      the compact model :cite:`gamaethigeVeroligACodeJosephson2026` minus the
      30 nm ALD film.
    - The 55 nm gate (5 nm Ti / 50 nm Al); the paper gives only the metals.
    - The :math:`\text{Al}_2\text{O}_3` permittivity of 7, the compact model's
      value. ALD films typically lie between 7 and 9.

    Ti is folded into the Al of each metal film. The graphene sheet is not
    extruded: like the gatemon's nanotube, its bias-dependent weak link belongs
    in the circuit model.

    Planar levels approximate the conformal films:

    - ``GateOxide`` fills ``SIM_AREA`` from the oxide surface to the top of
      the ALD film over the contacts, :math:`t_\text{SD} + t_\text{ALD}
      = 65\,\text{nm}`. Metals take precedence where they overlap it. Away
      from the device this overstates the conformal film by
      :math:`t_\text{SD}`.
    - ``TopGate`` extrudes ``TOP_GATE`` from the top of that film.
    - ``TopGateChannel`` fills ``TOP_GATE`` outside the contacts grown by
      :math:`t_\text{ALD}`, down to the dielectric over the graphene at
      :math:`t_\text{enc} + t_\text{ALD} = 32\,\text{nm}`. Gate and contacts
      stay at least :math:`t_\text{ALD}` apart, vertically and laterally.
      Over the channel the two levels stack to 88 nm of gate metal, not the
      conformal 55 nm.

    Unlike :func:`get_gatemon_layer_stack`, this stack has no ``M1`` level: the
    JoFET cells draw their leads and pads in the contact and gate metals.
    They draw no ``SIM_AREA`` either, so ``Oxide`` and ``GateOxide`` appear
    only once a simulation region is added; the 3D preview notes in
    ``docs/customizing.md`` show how.

    Args:
        dbu: Database unit in µm of the layout that consumes the stack.

    Raises:
        ValueError: If the database unit is not positive and finite.
    """
    if not math.isfinite(dbu) or dbu <= 0:
        raise ValueError("dbu must be positive and finite")
    t_oxide = 90 * nm
    t_encapsulation = 2 * nm
    t_contact = 35 * nm
    t_ald = 30 * nm
    t_gate = 55 * nm
    growth = math.ceil(t_ald / dbu)
    gate_on_channel = DerivedLayer(
        layer1=_logical_layer(L.TOP_GATE),
        layer2=LogicalLayer(
            layer=_layer_pair(L.GRAPHENE_CONTACT),
            sizings_xoffsets=[growth],
            sizings_yoffsets=[growth],
            sizings_modes=[2],
        ),
        operation="not",
    )
    return LayerStack(
        layers={
            "Substrate": _replace_level(
                LAYER_STACK.layers["Substrate"], zmin=-500 - t_oxide
            ),
            "Oxide": LayerLevel(
                layer=_logical_layer(L.SIM_AREA),
                thickness=t_oxide,
                zmin=-t_oxide,
                material="SiO2",
                mesh_order=3,
            ),
            "GrapheneContact": LayerLevel(
                layer=_logical_layer(L.GRAPHENE_CONTACT),
                thickness=t_contact,
                zmin=0,
                material="Al",
                mesh_order=1,
            ),
            "GateOxide": LayerLevel(
                layer=_logical_layer(L.SIM_AREA),
                thickness=t_contact + t_ald,
                zmin=0,
                material="Al2O3",
                mesh_order=2,
            ),
            "TopGate": LayerLevel(
                layer=_logical_layer(L.TOP_GATE),
                thickness=t_gate,
                zmin=t_contact + t_ald,
                material="Al",
                mesh_order=1,
            ),
            "TopGateChannel": LayerLevel(
                layer=gate_on_channel,
                derived_layer=_logical_layer(L.TOP_GATE),
                thickness=t_contact - t_encapsulation,
                zmin=t_encapsulation + t_ald,
                material="Al",
                mesh_order=1,
            ),
            "Vacuum": _replace_level(LAYER_STACK.layers["Vacuum"], zmin=0),
        }
    )


LAYER_STACK_JOFET = get_jofet_layer_stack()
LAYER_STACK_JOFET_NO_VACUUM = LayerStack(
    layers={
        name: level
        for name, level in LAYER_STACK_JOFET.layers.items()
        if name != "Vacuum"
    }
)


def _footprint_minus(
    footprint: Any, etch: Any, draw: Any, operation: str
) -> DerivedLayer:
    """Ground plane inside a die footprint: ``footprint - (etch <operation> draw)``."""
    return DerivedLayer(
        layer1=_logical_layer(footprint),
        layer2=DerivedLayer(
            layer1=_logical_layer(etch),
            layer2=_logical_layer(draw),
            operation=operation,
        ),
        operation="not",
    )


def get_layer_stack_3d() -> LayerStack:
    """Return a mask preview with ground bounded by the layout extent.

    Includes the gatemon contact, dielectric and gate films at their nominal
    process heights. The flip-chip and backside faces follow the die footprints:
    ``SUBSTRATE_TOP`` gives the top chip's substrate and its M2 and MB2 ground
    planes, and ``SUBSTRATE`` gives the bottom chip's MB ground plane. Without a
    footprint, only the drawn M2, MB, MB2 and TSV2 shapes render. The bottom
    substrate and M1 ground follow the layout bounds. The M1 ground is an
    unconditional blanket film, even without an M1 etch mask. It can cover
    lower films and fill additive-only gaps.
    Use a physical process stack for those devices, simulations and already
    prepared positive metal geometry.
    """
    stack = LAYER_STACK.model_copy()
    stack.layers["M1_ground"] = _replace_level(
        stack.layers["M1_ground"],
        layer=_logical_layer(L.M1_ETCH),
        derived_layer=None,
        background=True,
        background_exclude_layers=[_layer_pair(L.M1_ETCH), _layer_pair(L.M1_DRAW)],
    )
    for name in ("ContactNb", "ContactAu", "hBN", "TopGate", "Reconnection"):
        stack.layers[name] = _replace_level(LAYER_STACK_GATEMON.layers[name])
    # JJ_PATCH is shared by base-process junctions and gatemon contacts.
    stack.layers["Reconnection"] = _replace_level(
        stack.layers["Reconnection"],
        zmin=stack.layers["JosephsonJunction"].zmin,
    )
    # The other chip faces render inside the die footprints, so layouts that
    # draw neither SUBSTRATE nor SUBSTRATE_TOP show only their drawn metal there.
    # The bottom substrate keeps the layout bounds, like the M1 ground.
    # ``info["opacity"]`` keeps vias inside the dies visible in renderers that
    # support it and is ignored elsewhere.
    translucent = {"opacity": 0.3}
    stack.layers["Substrate"] = _replace_level(
        stack.layers["Substrate"],
        layer=_logical_layer(L.SUBSTRATE),
        info=dict(translucent),
    )
    physical = LAYER_STACK_FLIP_CHIP_BACKSIDE.layers
    for name in ("M2", "TSV2"):
        stack.layers[name] = _replace_level(physical[name])
    stack.layers["Substrate_top"] = _replace_level(
        physical["Substrate_top"],
        layer=_logical_layer(L.SUBSTRATE_TOP),
        background=False,
        info=dict(translucent),
    )
    stack.layers["M2_ground"] = _replace_level(
        physical["M2_ground"],
        layer=_footprint_minus(L.SUBSTRATE_TOP, L.M2_ETCH, L.M2_DRAW, "or"),
    )
    for name, footprint, draw, etch in (
        ("MB", L.SUBSTRATE, L.MB_DRAW, L.MB_ETCH),
        ("MB2", L.SUBSTRATE_TOP, L.MB2_DRAW, L.MB2_ETCH),
    ):
        stack.layers[name] = _replace_level(
            physical[name],
            layer=DerivedLayer(
                layer1=_footprint_minus(footprint, etch, draw, "not"),
                layer2=_logical_layer(draw),
                operation="or",
            ),
        )
    return stack


def get_vacuum_gap(layer_stack: LayerStack | None = None) -> float:
    """Return the vacuum gap of suspended vacuum-gap capacitors in µm.

    The gap is a layer-stack parameter: the distance between the top of the
    ``M1`` film and the bottom of the ``VacuumGap_Top`` membrane.

    Args:
        layer_stack: Layer stack to read. Defaults to ``LAYER_STACK``.

    Raises:
        ValueError: If the stack lacks the ``M1`` or ``VacuumGap_Top`` level,
            or the membrane does not sit above the top of ``M1``.
    """
    stack = layer_stack or LAYER_STACK
    try:
        m1 = stack.layers["M1"]
        top = stack.layers["VacuumGap_Top"]
    except KeyError as err:
        raise ValueError(f"Layer stack has no {err} level") from err
    gap = round(top.zmin - (m1.zmin + m1.thickness), 9)
    if gap <= 0:
        raise ValueError(
            f"VacuumGap_Top must sit above the top of M1, got a gap of {gap} µm"
        )
    return gap


def get_layer_material_properties(
    layer_name: str, layer_stack: LayerStack | None = None
) -> dict[str, float]:
    """Returns the ``material_properties`` entry for a layer stack level's material.

    Simulation setups should read physical constants through this function so the
    numbers stay defined once, by the layer stack and ``material_properties``.

    Args:
        layer_name: Name of the level in the layer stack, e.g. ``"Substrate"``.
        layer_stack: Layer stack to look the level up in. Defaults to ``LAYER_STACK``.

    Raises:
        KeyError: If the level is not in the layer stack, or its material is not
            in ``material_properties``.
    """
    stack = layer_stack or LAYER_STACK
    material = stack.layers[layer_name].material
    if material not in material_properties:
        raise KeyError(
            f"Material {material!r} of layer {layer_name!r} is not in material_properties"
        )
    return material_properties[material]


def _drop_levels(stack: LayerStack, names: Collection[str]) -> LayerStack:
    """Return a copy of a stack without the named levels."""
    return LayerStack(
        layers={
            name: level for name, level in stack.layers.items() if name not in names
        }
    )


# Nicer for 3D visualization
LAYER_STACK_NO_VACUUM = _drop_levels(LAYER_STACK, {"Vacuum"})

LAYER_STACK_FLIP_CHIP = LayerStack(
    layers={
        **LAYER_STACK.layers,
        "M2": LayerLevel(
            name="M2",
            layer=_logical_layer(L.M2_DRAW),
            thickness=0.2,
            zmin=10.0,
            material="Nb",
            mesh_order=1,
        ),
        "M2_ground": _ground_level(
            "M2_ground",
            L.M2_DRAW,
            L.M2_ETCH,
            thickness=0.2,
            zmin=10.0,
        ),
        "Substrate_top": LayerLevel(
            name="Substrate_top",
            layer=_logical_layer(L.SIM_AREA),
            thickness=500,  # 500 microns of silicon
            zmin=10.2,  # below metal
            material="Si",
            mesh_order=4,
            background=True,
        ),
    }
)
LAYER_STACK_FLIP_CHIP_NO_VACUUM = _drop_levels(LAYER_STACK_FLIP_CHIP, {"Vacuum"})


def _backside_metal_level(name: str, draw: Any, etch: Any, zmin: float) -> LayerLevel:
    """Ground-plane style backside metal: ``SIM_AREA - (ETCH - DRAW)``."""
    return LayerLevel(
        name=name,
        layer=DerivedLayer(
            layer1=_logical_layer(L.SIM_AREA),
            layer2=DerivedLayer(
                layer1=_logical_layer(etch),
                layer2=_logical_layer(draw),
                operation="not",
            ),
            operation="not",
        ),
        derived_layer=_logical_layer(draw),
        thickness=0.2,
        zmin=zmin,
        material="Nb",
        mesh_order=1,
    )


def _without_vacuum(stack: LayerStack) -> LayerStack:
    """Copy of ``stack`` without its vacuum levels, for solvers that add their own."""
    return LayerStack(
        layers={
            name: level
            for name, level in stack.layers.items()
            if not name.startswith("Vacuum")
        }
    )


# Backside (side B) metal on the bottom face of the substrate, see
# :cite:`mallekFabricationSuperconductingThroughsilicon2021`
_BACKSIDE_LEVELS = {
    "MB": _backside_metal_level("MB", L.MB_DRAW, L.MB_ETCH, zmin=-500.2),
    "Vacuum_bottom": LayerLevel(
        name="Vacuum_bottom",
        layer=_logical_layer(L.SIM_AREA),
        thickness=500,  # 500 microns of vacuum below backside metal
        zmin=-1000.2,
        material="vacuum",
        mesh_order=99,
    ),
}

LAYER_STACK_BACKSIDE = LayerStack(layers={**LAYER_STACK.layers, **_BACKSIDE_LEVELS})
LAYER_STACK_BACKSIDE_NO_VACUUM = _without_vacuum(LAYER_STACK_BACKSIDE)

# Both chips of the flip-chip assembly with metal on both faces: the bottom
# chip as in LAYER_STACK_BACKSIDE, and the top chip mirrored about the gap,
# with TSV2 through Substrate_top joining M2 to MB2 on its outer face.
_TOP_CHIP_OUTER_FACE = 10.2 + 500  # M2 film plus Substrate_top
LAYER_STACK_FLIP_CHIP_BACKSIDE = LayerStack(
    layers={
        **LAYER_STACK_FLIP_CHIP.layers,
        **_BACKSIDE_LEVELS,
        "TSV2": LayerLevel(
            name="TSV2",
            layer=_logical_layer(L.TSV2),
            thickness=500,  # full top substrate thickness
            zmin=10.2,  # from M2 up through Substrate_top
            material="TiN",
            mesh_order=3,
        ),
        "MB2": _backside_metal_level(
            "MB2", L.MB2_DRAW, L.MB2_ETCH, zmin=_TOP_CHIP_OUTER_FACE
        ),
        "Vacuum_top": LayerLevel(
            name="Vacuum_top",
            layer=_logical_layer(L.SIM_AREA),
            thickness=500,  # 500 microns of vacuum above the top chip
            zmin=_TOP_CHIP_OUTER_FACE + 0.2,
            material="vacuum",
            mesh_order=99,
        ),
    }
)
LAYER_STACK_FLIP_CHIP_BACKSIDE_NO_VACUUM = _without_vacuum(
    LAYER_STACK_FLIP_CHIP_BACKSIDE
)

LAYER_STACK_3D = get_layer_stack_3d()
