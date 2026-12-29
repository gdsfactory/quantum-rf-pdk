"""QPDK technology definitions."""

import functools
import math
import sys
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache, partial
from typing import Any, Literal, Protocol, cast, override

import gdsfactory as gf
import yaml
from gdsfactory.pdk import Technology
from gdsfactory.technology import (
    DerivedLayer,
    LayerLevel,
    LayerMap,
    LayerStack,
    LayerView,
    LayerViews,
    LogicalLayer,
)
from gdsfactory.typings import (
    CrossSectionSpec,
    Layer,
    LayerSpec,
)

from qpdk.config import PATH

nm = 1e-3
DEFAULT_BEND_RADIUS = 100.0
"""Default CPW bend radius in µm."""


class LayerMapQPDK(LayerMap):
    """Layer map for QPDK technology."""

    # Base metals
    M1_DRAW: Layer = (1, 0)  # Additive metal / positive mask regions
    M1_ETCH: Layer = (1, 1)  # Subtractive etch / negative mask regions
    # Additive wins over subtractive where they overlap
    # i.e., you can draw metal over an etched region to "fill it back in"

    # flip-chip equivalents
    M2_DRAW: Layer = (2, 0)
    M2_ETCH: Layer = (2, 1)

    # Backside (side B) metal, connected to M1 through TSVs
    MB_DRAW: Layer = (3, 0)
    MB_ETCH: Layer = (3, 1)

    # Backside metal of the flip-chip top chip, connected to M2 through TSV2
    MB2_DRAW: Layer = (4, 0)
    MB2_ETCH: Layer = (4, 1)

    # Airbridges
    AB_DRAW: Layer = (10, 0)  # Bridge metal
    AB_VIA: Layer = (10, 1)  # Landing pads / contacts

    # Suspended vacuum-gap capacitors (drums)
    VG_TOP: Layer = (40, 0)  # Suspended top electrode (membrane)
    VG_SAC: Layer = (40, 1)  # Sacrificial layer / release region

    # Junctions
    JJ_AREA: Layer = (20, 0)  # Optional bridge/overlap definition
    JJ_PATCH: Layer = (20, 1)

    # Hybrid junction contacts, insulated gate and transferred materials
    CNT_CONTACT: Layer = (21, 0)  # Nb/Au contact evaporation
    TOP_GATE: Layer = (22, 0)  # Local Al gate, separate from its M1 feed
    HBN: Layer = (23, 0)  # Transferred dielectric footprint
    CNT: Layer = (24, 0)  # Nanotube placement trace, not an etched metal wire

    # Graphene JoFET mesa and its source/drain contacts; the gate uses TOP_GATE
    GRAPHENE: Layer = (26, 0)  # Graphene mesa, not an etched metal wire
    GRAPHENE_CONTACT: Layer = (27, 0)  # Ti/Al source/drain contact evaporation

    # Nanowire
    NbTiN: Layer = (25, 0)

    # Packaging / 3D integration / backside / misc.
    IND: Layer = (30, 0)
    TSV: Layer = (31, 0)  # Throughs / vias / backside features
    TSV2: Layer = (32, 0)  # Through-silicon vias in the flip-chip top chip
    DICE: Layer = (70, 0)  # Dicing lanes

    # Alignment / admin
    ALN_TOP: Layer = (80, 0)  # Frontside alignment
    ALN_BOT: Layer = (81, 0)  # Backside alignment

    ###################
    # Non-fabrication #
    ###################

    TEXT: Layer = (90, 0)  # Mask text / version labels

    # Die footprints for 3D previews: the bottom chip and the flip-chip top chip
    SUBSTRATE: Layer = (95, 0)
    SUBSTRATE_TOP: Layer = (96, 0)

    # labels for gdsfactory
    LABEL_SETTINGS: Layer = (100, 0)
    LABEL_INSTANCE: Layer = (101, 0)

    # Simulation-only helpers (never sent to fab)
    SIM_AREA: Layer = (98, 0)
    SIM_ONLY: Layer = (99, 0)

    # Marker layer for waveguides
    WG: Layer = (102, 0)

    # Declared near-field coupling region, emitted by cells that couple two
    # nets on purpose. The design-profile DRC rules waive crosstalk warnings
    # inside it and strip it before tapeout.
    COUPLING: Layer = (103, 0)

    # Error marker layer (used by gdsfactory to highlight routing/DRC errors)
    ERROR_PATH: Layer = (1000, 0)


L = LAYER = LayerMapQPDK


class _LayerMapProtocol(Protocol):
    """Typed lookup methods provided by the runtime layer map."""

    def get_layer_tuple(self, spec: Any) -> tuple[int, int]:
        """Resolve a layer specification to a (layer, datatype) pair."""
        ...

    def get_layer_name(self, spec: Any) -> str:
        """Return the name bound to a layer specification, or an empty string."""
        ...


_LAYER_MAP = cast(_LayerMapProtocol, LAYER)


NON_METADATA_LAYER_NAMES = (
    "M1_DRAW",
    "M1_ETCH",
    "M2_DRAW",
    "M2_ETCH",
    "MB_DRAW",
    "MB_ETCH",
    "MB2_DRAW",
    "MB2_ETCH",
    "AB_DRAW",
    "AB_VIA",
    "VG_TOP",
    "VG_SAC",
    "JJ_AREA",
    "JJ_PATCH",
    "CNT_CONTACT",
    "TOP_GATE",
    "HBN",
    "CNT",
    "GRAPHENE",
    "GRAPHENE_CONTACT",
    "IND",
    "TSV",
    "TSV2",
    "DICE",
    "ALN_TOP",
    "ALN_BOT",
    "NbTiN",
)
NON_METADATA_LAYERS = {
    _LAYER_MAP.get_layer_tuple(getattr(LAYER, name))
    for name in NON_METADATA_LAYER_NAMES
}


def _resolve_layer(spec: Any) -> tuple[int, int]:
    """Resolve a QPDK layer spec to a GDS layer and datatype pair."""
    return _LAYER_MAP.get_layer_tuple(spec)


def _logical_layer(spec: Any) -> LogicalLayer:
    """Return a LogicalLayer on a concrete (layer, datatype) pair."""
    return LogicalLayer(layer=_resolve_layer(spec))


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
        source = _resolve_layer(layer.layer)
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
    native gdsfactory booleans. Sized polygons are offset in database units.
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
        output_layer = _resolve_layer(level.derived_layer.layer)
    elif isinstance(level.layer, LogicalLayer):
        output_layer = _resolve_layer(level.layer.layer)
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
            layer=_resolve_layer(L.GRAPHENE_CONTACT),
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
        background_exclude_layers=[
            _resolve_layer(L.M1_ETCH),
            _resolve_layer(L.M1_DRAW),
        ],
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


def _layer_view_from_entry(name: str, entry: Mapping[str, Any]) -> LayerView:
    """Build one native layer view from a ``layers.yaml`` entry."""
    layer = entry.get("layer")
    members = entry.get("group_members")
    return LayerView(
        name=name,
        info=entry.get("info"),
        layer=tuple(layer) if layer is not None else None,
        layer_in_name=entry.get("layer_in_name", False),
        color=entry.get("color"),
        frame_color=entry.get("frame_color"),
        fill_color=entry.get("fill_color"),
        frame_brightness=entry.get("frame_brightness", 0),
        fill_brightness=entry.get("fill_brightness", 0),
        hatch_pattern=entry.get("hatch_pattern"),
        line_style=entry.get("line_style"),
        valid=entry.get("valid", True),
        visible=entry.get("visible", True),
        transparent=entry.get("transparent", False),
        width=entry.get("width"),
        marked=entry.get("marked", False),
        xfill=entry.get("xfill", False),
        animation=entry.get("animation", 0),
        group_members=(
            {
                member_name: _layer_view_from_entry(member_name, member)
                for member_name, member in members.items()
            }
            if members
            else None
        ),
    )


def _load_layer_views() -> LayerViews:
    """Load the layer views from ``layers.yaml`` with groups and visibility intact.

    gdsfactory's native ``LayerViews.from_lyp`` only reads top-level group
    entries and drops their members and properties, so the YAML source is
    converted into native view objects here.

    Returns:
        The layer views loaded from ``layers.yaml``.
    """
    data = yaml.safe_load(PATH.lyp_yaml.read_text(encoding="utf-8"))
    return LayerViews(
        layer_views={
            name: _layer_view_from_entry(name, entry)
            for name, entry in data["LayerViews"].items()
        }
    )


LAYER_VIEWS = _load_layer_views()

# gdsfactory connectivity rules require three layers. The KLayout LVS deck
# extracts GRAPHENE_CONTACT as a standalone conductor, so it has no rule here.
LAYER_CONNECTIVITY: Sequence[tuple[str, str, str]] = [
    ("M1_DRAW", "TSV", "M2_DRAW"),
    ("M1_DRAW", "TSV", "MB_DRAW"),
    ("M2_DRAW", "TSV2", "MB2_DRAW"),
    ("M1_DRAW", "IND", "M2_DRAW"),
    ("M1_DRAW", "AB_DRAW", "M1_DRAW"),
    ("M2_DRAW", "AB_DRAW", "M2_DRAW"),
    ("M1_DRAW", "JJ_PATCH", "CNT_CONTACT"),
    ("M1_DRAW", "TOP_GATE", "M1_DRAW"),
]


# Cross-sections and profile resolution
def _declare_xsection_alias(
    factory: Callable[..., gf.CrossSection], qualified: str
) -> None:
    """Declare an extra registered name for an existing cross-section factory.

    Args:
        factory: Decorated cross-section factory to alias.
        qualified: Qualified store name for the alias.
    """
    gf.xsection(getattr(factory, "__wrapped__", factory), name=qualified)


@gf.xsection
def coplanar_waveguide(
    width: float = 10,
    gap: float = 6,
    waveguide_layer: LayerSpec = LAYER.M1_DRAW,
    etch_layer: LayerSpec = LAYER.M1_ETCH,
) -> gf.CrossSection:
    """Return a coplanar waveguide cross_section.

    The cross_section is considered negative (etched) on the physical layer.

    Note:
        Assuming a silicon substrate thickness of 500 µm and a metal thickness of 100 nm,
        the default center conductor width and gap dimensions give a characteristic
        impedance of approximately 50 Ω.

    Args:
        width: center conductor width in µm.
        gap: gap between center conductor and ground in µm.
        waveguide_layer: for the center conductor (positive) region.
        etch_layer: for the etch (negative) region.
    """
    draw = _LAYER_MAP.get_layer_tuple(waveguide_layer)
    etch = _LAYER_MAP.get_layer_tuple(etch_layer)
    return gf.CrossSection(
        "coplanar_waveguide",
        [
            (draw, -width / 2, width / 2),
            (etch, width / 2, width / 2 + gap),
            (etch, -width / 2 - gap, -width / 2),
            (LAYER.WG, -width / 2, width / 2),
        ],
        radius_min=(width + 2 * gap) / 2,
        domain="electrical",
    )


cpw = coplanar_waveguide


@gf.xsection
def etch(
    width: float = 10,
    gap: float = 6,
    waveguide_layer: LayerSpec = LAYER.M1_ETCH,
    etch_layer: LayerSpec = LAYER.M1_ETCH,
) -> gf.CrossSection:
    """Return the etched CPW cross-section used for etch-only shapes.

    Args:
        width: center conductor width in µm.
        gap: gap between center conductor and ground in µm.
        waveguide_layer: for the center conductor (positive) region.
        etch_layer: for the etch (negative) region.
    """
    return coplanar_waveguide(
        width=width,
        gap=gap,
        waveguide_layer=waveguide_layer,
        etch_layer=etch_layer,
    )


etch_only = etch


@gf.xsection
def coplanar_waveguide_backside() -> gf.CrossSection:
    """Return a coplanar waveguide cross-section on the backside (side B) metal.

    Same default dimensions as :func:`coplanar_waveguide`, drawn on ``MB_DRAW`` and
    ``MB_ETCH``. Connects to front-side ``M1`` through TSVs, see
    :func:`~qpdk.cells.tsv_transition_double_sided`.
    """
    return coplanar_waveguide(
        width=10.0,
        gap=6.0,
        waveguide_layer=LAYER.MB_DRAW,
        etch_layer=LAYER.MB_ETCH,
    )


cpw_backside = coplanar_waveguide_backside


@gf.xsection
def coplanar_waveguide_top() -> gf.CrossSection:
    """Return a coplanar waveguide cross-section on the flip-chip top chip metal.

    Same default dimensions as :func:`coplanar_waveguide`, drawn on ``M2_DRAW`` and
    ``M2_ETCH``.
    """
    return coplanar_waveguide(
        width=10.0,
        gap=6.0,
        waveguide_layer=LAYER.M2_DRAW,
        etch_layer=LAYER.M2_ETCH,
    )


cpw_top = coplanar_waveguide_top


@gf.xsection
def coplanar_waveguide_top_backside() -> gf.CrossSection:
    """Return a coplanar waveguide cross-section on the top chip backside metal.

    Same default dimensions as :func:`coplanar_waveguide`, drawn on ``MB2_DRAW`` and
    ``MB2_ETCH``. Connects to ``M2`` through ``TSV2``, see :data:`CHIP_LAYERS`.
    """
    return coplanar_waveguide(
        width=10.0,
        gap=6.0,
        waveguide_layer=LAYER.MB2_DRAW,
        etch_layer=LAYER.MB2_ETCH,
    )


cpw_top_backside = coplanar_waveguide_top_backside


@dataclass(frozen=True)
class ChipLayers:
    """Layers of one chip that carries metal on both faces.

    The front face looks into the flip-chip gap (``M1`` on the bottom chip,
    ``M2`` on the top chip) and the back face is the outer face of the
    substrate. The TSV layer runs through the substrate between them.
    Backside geometry is drawn in the same top-down frame as the front face.
    """

    front_draw: tuple[int, int]
    front_etch: tuple[int, int]
    back_draw: tuple[int, int]
    back_etch: tuple[int, int]
    tsv: tuple[int, int]
    front_cross_section: CrossSectionSpec
    back_cross_section: CrossSectionSpec


Chip = Literal["bottom", "top"]

CHIP_LAYERS: dict[Chip, ChipLayers] = {
    "bottom": ChipLayers(
        front_draw=_resolve_layer(LAYER.M1_DRAW),
        front_etch=_resolve_layer(LAYER.M1_ETCH),
        back_draw=_resolve_layer(LAYER.MB_DRAW),
        back_etch=_resolve_layer(LAYER.MB_ETCH),
        tsv=_resolve_layer(LAYER.TSV),
        front_cross_section="cpw",
        back_cross_section="cpw_backside",
    ),
    "top": ChipLayers(
        front_draw=_resolve_layer(LAYER.M2_DRAW),
        front_etch=_resolve_layer(LAYER.M2_ETCH),
        back_draw=_resolve_layer(LAYER.MB2_DRAW),
        back_etch=_resolve_layer(LAYER.MB2_ETCH),
        tsv=_resolve_layer(LAYER.TSV2),
        front_cross_section="cpw_top",
        back_cross_section="cpw_top_backside",
    ),
}


def _is_etch_layer(layer: LayerSpec) -> bool:
    """Return whether a band layer is named as an etch layer in the layer map."""
    return "etch" in _LAYER_MAP.get_layer_name(layer).lower()


def get_etch_sections(cross_section: CrossSectionSpec) -> Iterator[gf.Section]:
    """Yields all etch sections of a cross-section.

    Args:
        cross_section: The cross-section to search for etch sections.

    Yields:
        Generator of sections with "etch" in their name.
    """
    xs = _resolve_cross_section(cross_section)
    bands = xs.bands()
    if not bands:
        return
    core_index = xs.core_bands[0] if xs.core_bands else 0
    for index, (layer, low, high) in enumerate(bands):
        if index == core_index:
            continue
        if _is_etch_layer(layer):
            yield gf.Section(
                width=high - low,
                offset=(low + high) / 2,
                layer=layer,
                name="etch",
            )


def get_etch_section(cross_section: CrossSectionSpec) -> gf.Section:
    """Returns the first etch section of a cross-section.

    Args:
        cross_section: The cross-section to search for an etch section.

    Returns:
        The first section with "etch" in its name.

    Raises:
        ValueError: If no etch section is found.
    """
    try:
        return next(get_etch_sections(cross_section))
    except StopIteration as e:
        xs = _resolve_cross_section(cross_section)
        msg = (
            f"Cross-section '{xs.name}' does not have a section with 'etch' "
            f"in the name. Found bands: {xs.bands()}"
        )
        raise ValueError(msg) from e


def get_meander_wire_gap(
    cross_section: gf.CrossSection,
    wire_gap: float | None = None,
) -> float:
    """Resolve the run-to-run gap of a meander inductor.

    An explicit gap wins. Otherwise the gap is twice the etch section width,
    so the etched regions of adjacent runs do not overlap, falling back to
    the wire width for cross-sections without an etch section.

    Shared by the meander inductor cell and its SAX model so the two cannot
    drift apart.

    Args:
        cross_section: Resolved cross-section of the meander wire.
        wire_gap: Explicit gap between adjacent meander runs in µm, if given.

    Returns:
        Gap between adjacent meander runs in µm.

    Raises:
        ValueError: If an explicit wire_gap is not positive.
    """
    if wire_gap is not None:
        if _is_concrete(wire_gap) and not wire_gap > 0:
            raise ValueError(f"wire_gap must be positive, got {wire_gap}")
        return wire_gap
    try:
        return 2 * get_etch_section(cross_section).width
    except ValueError:
        return cross_section.width


MeanderCornerStyle = Literal["sharp", "chamfer", "round", "optimal"]
"""Corner treatment of the meander inductor's U-turns."""

SHARP_CORNER_SQUARES = 0.559
"""Squares of a sharp 90° corner square :cite:`hagedornRightAngleBendsThin1963`."""

CHAMFER_CORNER_SQUARES = 0.577
"""Squares of a 90° corner with a constant-width 45° mitre."""

MEANDER_SQUARES_CONVENTIONS: dict[str, str] = {
    "sharp": "Hagedorn-Hall: a w x w sharp 90 deg corner counts 0.559 squares",
    "chamfer": (
        "constant-width 45 deg mitre: a w x w mitred corner counts 0.577 squares"
    ),
    "round": "annular sector: (pi/2)/ln((2R+w)/(2R-w)) per quarter arc",
    "optimal": "Clem-Berggren hairpin: 2d/w + 2(p+w)ln(2)/(pi w) per hairpin",
}
"""Short description of the corner rule behind ``n_squares_drawn`` per style."""


def _math_for(*values: Any) -> Any:
    """Return :mod:`jax.numpy` if any value is a JAX array or tracer, else :mod:`math`.

    Keeps the meander helpers importable without JAX, which is optional, while
    letting the SAX models trace and differentiate them.
    """
    if any(type(v).__module__.startswith("jax") for v in values):
        import jax.numpy as jnp  # ruff: ignore[import-outside-top-level]

        return jnp
    return math


def _is_concrete(*values: Any) -> bool:
    """Whether all values are concrete scalars, so they can be validated.

    Args:
        *values: Values to check.

    Returns:
        ``False`` if any value is a JAX tracer or has more than one element.
    """
    jax = sys.modules.get("jax")
    return all(
        isinstance(v, int | float)
        or (
            getattr(v, "shape", None) == ()
            and not (jax is not None and isinstance(v, jax.core.Tracer))
        )
        for v in values
    )


def meander_round_radius(
    wire_width: float, wire_gap: float, radius: float | None = None
) -> float:
    """Resolve and validate the centreline radius of rounded meander corners.

    Args:
        wire_width: Wire width in µm.
        wire_gap: Gap between adjacent runs in µm.
        radius: Centreline radius in µm. ``None`` gives half the pitch, which
            makes each U-turn a semicircle.

    Returns:
        Centreline radius in µm.

    Raises:
        ValueError: If the radius is not in ``(wire_width / 2, pitch / 2]``.
    """
    pitch = wire_width + wire_gap
    if radius is None:
        return pitch / 2
    if _is_concrete(wire_width, wire_gap, radius) and not (
        wire_width / 2 < radius <= pitch / 2
    ):
        raise ValueError(
            f"radius must satisfy wire_width/2 < radius <= pitch/2 "
            f"({wire_width / 2} < radius <= {pitch / 2}), got {radius}"
        )
    return radius


def optimal_hairpin_tip_x(wire_width: float, pitch: float) -> float:
    r"""Position of the Clem-Berggren hairpin contour on its symmetry axis.

    The optimal contour of :cite:`clemGeometrydependentCriticalCurrents2011`
    is the streamline of the flow in a strip :math:`|y| < a`,
    :math:`a = (p + w)/2`, around a slit along the negative real axis with
    its tip at the origin. The complex potential is
    :math:`W = \ln\bigl((t - 1)/(t + 1)\bigr)` with
    :math:`t = \sqrt{1 - \text{e}^{\pi s / a}}`. The streamline that carries the
    fraction :math:`w/a` of the current crosses the symmetry axis at

    .. math::

        x_\text{tip} = -\frac{2a}{\pi} \ln \sin \frac{\pi w}{2a}.

    Args:
        wire_width: Wire width :math:`w` in µm.
        pitch: Centre-to-centre pitch :math:`p` of the hairpin arms in µm.

    Returns:
        :math:`x_\text{tip}` in µm, measured from the slit tip.
    """
    m = _math_for(wire_width, pitch)
    a = (pitch + wire_width) / 2
    return -2 * a / math.pi * m.log(m.sin(math.pi * wire_width / (2 * a)))


def meander_n_squares_drawn(
    n_turns: int,
    turn_length: float,
    wire_width: float,
    wire_gap: float,
    corner_style: MeanderCornerStyle = "sharp",
    radius: float | None = None,
) -> float:
    r"""Number of squares of the drawn meander inductor polygon.

    With :math:`N` runs of length :math:`\ell`, width :math:`w`, gap :math:`g`,
    pitch :math:`p = w + g` and centreline length
    :math:`\ell_\text{c} = N \ell + (N - 1) g`, each U-turn has two 90° corners:

    * ``"sharp"``: :math:`\ell_\text{c}/w - 2(N - 1)(1 - 0.559)`, the corner value of
      :cite:`hagedornRightAngleBendsThin1963`.
    * ``"chamfer"``: :math:`\ell_\text{c}/w - 2(N - 1)(1 - 0.577)`, see
      :data:`CHAMFER_CORNER_SQUARES`.
    * ``"round"``: straight segments count :math:`\ell/w` and each quarter arc of
      centreline radius :math:`R` counts the exact annular-sector value
      :math:`(\pi/2)/\ln\bigl((2R + w)/(2R - w)\bigr)`. Straight-to-arc junction
      corrections are neglected.
    * ``"optimal"``: each Clem-Berggren hairpin counts
      :math:`2d/w + 2(p + w)\ln 2/(\pi w)` from the conformal map of
      :func:`optimal_hairpin_tip_x`, where :math:`d` is the distance from its ports
      to the slit tip, and the two half-run leads count :math:`\ell/w`.

    Corners are treated as independent, which holds when the gap is not much
    smaller than the width.

    Args:
        n_turns: Number of horizontal runs :math:`N`.
        turn_length: Length of each run :math:`\ell` in µm.
        wire_width: Wire width :math:`w` in µm.
        wire_gap: Gap between adjacent runs :math:`g` in µm.
        corner_style: Corner treatment of the U-turns.
        radius: Centreline radius for ``"round"`` corners in µm.

    Returns:
        Number of squares between the two ports.

    Raises:
        ValueError: If ``corner_style`` is unknown, or the geometry does not fit.
    """
    m = _math_for(turn_length, wire_width, wire_gap, radius)
    n_bends = max(0, n_turns - 1)
    pitch = wire_width + wire_gap
    centreline = n_turns * turn_length + n_bends * wire_gap
    match corner_style:
        case "sharp":
            return centreline / wire_width - 2 * n_bends * (1 - SHARP_CORNER_SQUARES)
        case "chamfer":
            return centreline / wire_width - 2 * n_bends * (1 - CHAMFER_CORNER_SQUARES)
        case "round":
            r = meander_round_radius(wire_width, wire_gap, radius)
            straight = n_turns * turn_length + n_bends * (wire_gap - 4 * r)
            arc = (math.pi / 2) / m.log((2 * r + wire_width) / (2 * r - wire_width))
            return straight / wire_width + 2 * n_bends * arc
        case "optimal":
            if n_bends == 0:
                return turn_length / wire_width
            arm = optimal_hairpin_arm_length(turn_length, wire_width, pitch)
            hairpin = 2 * arm / wire_width + 2 * (pitch + wire_width) * math.log(2) / (
                math.pi * wire_width
            )
            return n_bends * hairpin + turn_length / wire_width
        case _:
            raise ValueError(f"Unknown corner_style {corner_style!r}")


def optimal_hairpin_arm_length(
    turn_length: float, wire_width: float, pitch: float
) -> float:
    r"""Distance from a meander hairpin's ports to the slit tip of its contour.

    The hairpin spans half a run, ``turn_length / 2``, and its outer box extends
    ``pitch + wire_width`` beyond the contour tip, which leaves a truncation
    error of order :math:`\text{e}^{-2\pi}` in the square count.

    Args:
        turn_length: Length of each meander run in µm.
        wire_width: Wire width in µm.
        pitch: Centre-to-centre pitch in µm.

    Returns:
        Arm length :math:`d` in µm.

    Raises:
        ValueError: If the hairpin does not fit in half a run.
    """
    tip = optimal_hairpin_tip_x(wire_width, pitch)
    arm = turn_length / 2 - tip - (pitch + wire_width)
    if _is_concrete(arm) and arm < pitch + wire_width:
        min_length = 2 * (tip + 2 * (pitch + wire_width))
        raise ValueError(
            f"turn_length={turn_length} is too short for optimal corners; "
            f"need at least {min_length:.4g} µm"
        )
    return arm


@gf.xsection
def meander_inductor_cross_section() -> gf.CrossSection:
    """Return a narrow coplanar waveguide cross-section for meander inductors.

    The default dimensions are width=2.0 µm and gap=2.0 µm.
    """
    return coplanar_waveguide(width=2.0, gap=2.0)


@gf.xsection
def superinductor_cross_section() -> gf.CrossSection:
    """Return an ultra-narrow coplanar waveguide cross-section for fluxonium superinductors.

    The default dimensions (width=0.04 µm, gap=0.09 µm) are based on NbTiN superinductor and SNSPD
    reports :cite:`hazardNanowireSuperinductanceFluxonium2019,yangComparisonSuperconductingNanowire2018`.
    """
    return coplanar_waveguide(
        width=0.04,
        gap=0.09,
        waveguide_layer=LAYER.NbTiN,
        etch_layer=LAYER.M1_ETCH,
    )


@gf.xsection
def launcher_cross_section_big() -> gf.CrossSection:
    """Return a large coplanar waveguide cross-section for a launcher.

    This cross-section is designed for the wide end of the launcher,
    providing a large area for probe pads and wirebonding.

    The default dimensions are taken from :cite:`tuokkolaMethodsAchieveNearmillisecond2025`.
    """
    return coplanar_waveguide(width=200.0, gap=110.0, etch_layer=LAYER.M1_ETCH)


LAUNCHER_CROSS_SECTION_BIG = launcher_cross_section_big


@gf.xsection
def josephson_junction_cross_section_wide() -> gf.CrossSection:
    """Return cross-section for the wide end of a Josephson junction wire.

    The default dimensions are taken from :cite:`tuokkolaMethodsAchieveNearmillisecond2025`.
    """
    return gf.CrossSection(
        "josephson_junction_cross_section_wide",
        [(_LAYER_MAP.get_layer_tuple(LAYER.JJ_AREA), -0.1, 0.1)],
        domain="electrical",
    )


@gf.xsection
def josephson_junction_cross_section_narrow() -> gf.CrossSection:
    """Return cross-section for the narrow end of a Josephson junction wire.

    The default dimensions are taken from :cite:`tuokkolaMethodsAchieveNearmillisecond2025`.
    """
    return gf.CrossSection(
        "josephson_junction_cross_section_narrow",
        [(_LAYER_MAP.get_layer_tuple(LAYER.JJ_AREA), -0.045, 0.045)],
        domain="electrical",
    )


@gf.xsection
def microstrip(
    width: float = 10,
    layer: LayerSpec = "M1_DRAW",
) -> gf.CrossSection:
    """Return a microstrip cross_section.

    The cross_section is considered additive (positive) on the layer.
    """
    draw = _LAYER_MAP.get_layer_tuple(layer)
    return gf.CrossSection(
        "microstrip",
        [(draw, -width / 2, width / 2)],
        radius_min=7.0,
        domain="electrical",
    )


strip = strip_metal = microstrip

_declare_xsection_alias(coplanar_waveguide, "qpdk.tech.cpw")
_declare_xsection_alias(coplanar_waveguide_backside, "qpdk.tech.cpw_backside")
_declare_xsection_alias(coplanar_waveguide_top, "qpdk.tech.cpw_top")
_declare_xsection_alias(coplanar_waveguide_top_backside, "qpdk.tech.cpw_top_backside")
_declare_xsection_alias(etch, "qpdk.tech.etch_only")
_declare_xsection_alias(microstrip, "qpdk.tech.strip")
_declare_xsection_alias(microstrip, "qpdk.tech.strip_metal")


_PROFILE_FACTORIES: dict[str, Callable[..., gf.CrossSection]] = {
    "cpw": coplanar_waveguide,
    "coplanar_waveguide": coplanar_waveguide,
    "etch": etch,
    "etch_only": etch,
    "cpw_backside": coplanar_waveguide_backside,
    "coplanar_waveguide_backside": coplanar_waveguide_backside,
    "cpw_top": coplanar_waveguide_top,
    "coplanar_waveguide_top": coplanar_waveguide_top,
    "cpw_top_backside": coplanar_waveguide_top_backside,
    "coplanar_waveguide_top_backside": coplanar_waveguide_top_backside,
    "microstrip": microstrip,
    "strip": microstrip,
    "strip_metal": microstrip,
}


def _profile_factory(name: str) -> Callable[..., gf.CrossSection] | None:
    """Look up a named QPDK CPW profile by full or leaf name."""
    factory = _PROFILE_FACTORIES.get(name)
    if factory is None:
        factory = _PROFILE_FACTORIES.get(name.rsplit(".", 1)[-1])
    return factory


def _resolve_cross_section_dict(spec: dict[str, object]) -> gf.CrossSection:
    """Resolve a cross-section dict spec or stored profile reference."""
    if "kind" in spec or "definition" in spec:
        return gf.get_cross_section(spec)
    name = spec.get("cross_section")
    if not isinstance(name, str):
        msg = f"cross_section name must be a string: {spec!r}"
        raise TypeError(msg)
    raw_settings = spec.get("settings") or {}
    if not isinstance(raw_settings, dict):
        msg = f"cross_section settings must be a dictionary: {spec!r}"
        raise TypeError(msg)
    settings = dict(raw_settings)
    # gdsfactory profiles carry radius_min only; the bend-radius key is inert here.
    settings.pop("radius", None)
    factory = _profile_factory(name)
    if factory is not None:
        return factory(**settings)
    return gf.get_cross_section({"cross_section": name, "settings": settings})


def _resolve_cross_section(cross_section: CrossSectionSpec) -> gf.CrossSection:
    """Resolve a named QPDK CPW profile, dict spec, factory, or profile."""
    if isinstance(cross_section, gf.CrossSection):
        return cross_section
    if isinstance(cross_section, str):
        factory = _profile_factory(cross_section)
        if factory is not None:
            return factory()
        return gf.get_cross_section(cross_section)
    if isinstance(cross_section, dict):
        return _resolve_cross_section_dict(cross_section)
    if callable(cross_section):
        return _resolve_cross_section(cross_section())
    raise TypeError(f"Unsupported cross-section specification: {cross_section!r}")


_PROFILE_FACTORIES.update({
    "meander_inductor_cross_section": meander_inductor_cross_section,
    "superinductor_cross_section": superinductor_cross_section,
    "launcher_cross_section_big": launcher_cross_section_big,
    "josephson_junction_cross_section_wide": josephson_junction_cross_section_wide,
    "josephson_junction_cross_section_narrow": josephson_junction_cross_section_narrow,
})
MODEL_CHIP_LAYERS = {
    chip: replace(
        layers,
        front_cross_section=_PROFILE_FACTORIES[str(layers.front_cross_section)],
        back_cross_section=_PROFILE_FACTORIES[str(layers.back_cross_section)],
    )
    for chip, layers in CHIP_LAYERS.items()
}


def _etch_band(cross_section: CrossSectionSpec) -> tuple[tuple[int, int], float]:
    """Return the etch layer and section width of a cross-section."""
    xs = _resolve_cross_section(cross_section)
    bands = xs.bands()
    core_layer, core_min, core_max = bands[0]
    for layer, low, high in bands[1:]:
        if layer != core_layer and (low >= core_max or high <= core_min):
            return layer, high - low
    raise ValueError(f"Cross-section '{xs.name}' has no etch section")


def _etch_layer_and_width(
    cross_section: gf.CrossSection,
) -> tuple[tuple[int, int], float]:
    """Return the etch layer and slot width of a resolved CPW profile."""
    bands = cross_section.bands()
    if not bands:
        raise ValueError(f"Cross-section '{cross_section.name}' has no bands")
    core_layer, core_min, core_max = bands[0]
    for layer, low, high in bands[1:]:
        if layer == core_layer:
            continue
        if low >= core_max or high <= core_min:
            return layer, high - low
    raise ValueError(f"Cross-section '{cross_section.name}' has no etch section")


NANOWIRE_WIDTH_RANGE = (0.05, 1.0)
"""Allowed nanowire width range in µm."""


def validate_nanowire_layout(
    *,
    wire_width: float,
    n_turns: int,
    wire_gap: float,
    wire_length: float,
    lead_length: float,
    pad_width: float,
    pad_height: float,
    pad_ground_gap: float,
    coupling_gap: float,
    feedline_length: float | None = None,
) -> None:
    """Check that a nanowire resonator layout can be drawn.

    Shared by :func:`qpdk.cells.nanowire_resonator` and its SAX model so both
    reject the same settings. Traced values are skipped, as they cannot be
    compared under JIT.

    Args:
        wire_width: Nanowire width in µm.
        n_turns: Number of nanowire runs.
        wire_gap: Gap between runs in µm.
        wire_length: Length of each nanowire run in µm.
        lead_length: Length of each lead between the meander and a pad in µm.
        pad_width: Pad size along the feedline in µm.
        pad_height: Pad size across the feedline in µm.
        pad_ground_gap: Gap between the pads and the side grounds in µm.
        coupling_gap: Gap between the upper pad and the feedline in µm.
        feedline_length: Length of the feedline in µm. ``None`` skips the
            feedline check.

    Raises:
        ValueError: If the wire width is out of range, ``n_turns`` is even or
            not positive, a length or gap is not positive, the meander is wider
            than the pads, or the feedline is shorter than the ground window.
    """
    w_min, w_max = NANOWIRE_WIDTH_RANGE
    if _is_concrete(wire_width) and not w_min <= wire_width <= w_max:
        raise ValueError(
            f"wire_width must be between {w_min} and {w_max} µm, got {wire_width}"
        )
    if n_turns < 1 or n_turns % 2 == 0:
        raise ValueError(
            f"n_turns must be a positive odd number so the wire ends on the "
            f"opposite pad, got {n_turns}"
        )
    for name, value in {
        "wire_gap": wire_gap,
        "wire_length": wire_length,
        "lead_length": lead_length,
        "pad_width": pad_width,
        "pad_height": pad_height,
        "pad_ground_gap": pad_ground_gap,
        "coupling_gap": coupling_gap,
        "feedline_length": feedline_length,
    }.items():
        if value is not None and _is_concrete(value) and value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    wire_extent = n_turns * wire_width + (n_turns - 1) * wire_gap
    if _is_concrete(wire_extent, pad_width) and wire_extent > pad_width:
        raise ValueError(
            f"The meander is {wire_extent} µm wide, more than pad_width={pad_width}"
        )
    if feedline_length is None:
        return
    window_width = pad_width + 2 * pad_ground_gap
    if _is_concrete(feedline_length, window_width) and feedline_length < window_width:
        raise ValueError(
            f"feedline_length={feedline_length} must be at least "
            f"pad_width + 2 * pad_ground_gap = {window_width}"
        )


_FLUX_QUANTUM = 2.067833848e-15
"""Magnetic flux quantum :math:`\\Phi_0 = h / (2 e)` in Wb (exact in the 2019 SI).

Defined here rather than imported from :mod:`qpdk.models.constants`, because
cells must import without the optional ``models`` dependencies.
"""


def vortex_trapping_threshold(width: float, prefactor: float = 1.65) -> float:
    r"""Return the field above which vortices are trapped in a strip of given width.

    Field-cooled threshold of a thin-film strip in a perpendicular field,

    .. math::

        B_\text{th} = \alpha \frac{\Phi_0}{w^2}.

    The default :math:`\alpha = 1.65` is the vortex-antivortex energy model of
    Kuit *et al.* :cite:`kuitVortexTrappingExpulsion2008`. Stan, Field and
    Martinis :cite:`stanCriticalFieldComplete2004` measured
    :math:`\alpha \approx 1` in Nb strips. Measured thresholds in wider strips
    fall between the two :cite:`nsanzinezaTrappingSingleVortex2014`.
    Use the value to compare widths, not as an absolute prediction. It does not
    apply to zero-field cooling, where entry is limited by the edge barrier and
    depends on history, nor to strong microwave drive, which lowers the entry
    field :cite:`shulgaObservationIndividualVortex2026`.

    Args:
        width: Strip width in µm.
        prefactor: Dimensionless prefactor :math:`\alpha`.

    Returns:
        Threshold field in T.

    Raises:
        ValueError: If ``width`` or ``prefactor`` is not positive.
    """
    if not width > 0:
        raise ValueError(f"width must be positive, got {width}.")
    if not prefactor > 0:
        raise ValueError(f"prefactor must be positive, got {prefactor}.")
    return prefactor * _FLUX_QUANTUM / (width * 1e-6) ** 2


############################
# Routing functions
############################


def _route_cross_section(
    cross_section: CrossSectionSpec, width: float | None
) -> CrossSectionSpec:
    """Fold the router's separate width into the cross-section specification."""
    if width is None or width == _resolve_cross_section(cross_section).width:
        return cross_section
    if isinstance(cross_section, str):
        return {"cross_section": cross_section, "settings": {"width": width}}
    if callable(cross_section) and hasattr(cross_section, "__name__"):
        return {
            "cross_section": cross_section.__name__,
            "settings": {"width": width},
        }
    if isinstance(cross_section, dict):
        raw_settings = cross_section.get("settings", {})
        if not isinstance(raw_settings, Mapping):
            msg = f"cross_section settings must be a mapping: {cross_section!r}"
            raise TypeError(msg)
        settings: dict[str, Any] = {**raw_settings, "width": width}
        return {**cross_section, "settings": settings}
    return gf.get_cross_section(cross_section, width=width)


def _route_component(
    component: str,
    width: float | None = None,
    cross_section: CrossSectionSpec = cpw,
    **settings: Any,
) -> gf.Component:
    """Build a routing cell with width owned by its cross-section."""
    return gf.get_cell(component)(
        cross_section=_route_cross_section(cross_section, width),
        **settings,
    )


def _route_all_angle_component(
    component: str,
    width: float | None = None,
    cross_section: CrossSectionSpec = cpw,
    **settings: Any,
) -> gf.ComponentAllAngle:
    """Build an all-angle routing cell with width owned by its cross-section."""
    return _route_component(
        component, width=width, cross_section=cross_section, **settings
    )


route_bundle = route_bundle_cpw = partial(
    gf.routing.route_bundle,
    cross_section="coplanar_waveguide",
    bend=partial(_route_component, "bend_circular", allow_min_radius_violation=True),
    straight=partial(_route_component, "straight"),
)
route_bundle_all_angle = route_bundle_all_angle_cpw = partial(
    gf.routing.route_bundle_all_angle,
    cross_section="coplanar_waveguide",
    separation=3,
    bend=partial(
        _route_all_angle_component,
        "bend_circular_all_angle",
        allow_min_radius_violation=True,
    ),
    straight=partial(_route_all_angle_component, "straight_all_angle"),
)
route_bundle_sbend = route_bundle_sbend_cpw = partial(
    gf.routing.route_bundle_sbend,
    cross_section="coplanar_waveguide",
    bend_s=partial(_route_component, "bend_s", allow_min_radius_violation=True),
)


def _route_single_cpw(
    component: gf.Component,
    ports1: Sequence[gf.Port],
    ports2: Sequence[gf.Port],
    cross_section: CrossSectionSpec = cpw,
    **settings: Any,
) -> list[Any]:
    """Place each explicit CPW path without the bundle router's fanout detours."""
    if "waypoints" in settings:
        settings["waypoints"] = [tuple(point) for point in settings["waypoints"]]
    return [
        gf.routing.route_single(
            component,
            start,
            finish,
            cross_section=cross_section,
            bend="bend_circular",
            straight="straight",
            **settings,
        )
        for start, finish in zip(ports1, ports2, strict=True)
    ]


routing_strategies: dict[str, Callable[..., Any]] = {
    "route_bundle": route_bundle,
    "route_bundle_cpw": route_bundle_cpw,
    "route_bundle_all_angle": route_bundle_all_angle,
    "route_bundle_all_angle_cpw": route_bundle_all_angle_cpw,
    "route_bundle_sbend": route_bundle_sbend,
    "route_bundle_sbend_cpw": route_bundle_sbend_cpw,
    "route_single_cpw": _route_single_cpw,
}


def _strategy_name(strategy: Callable[..., Any]) -> str:
    """Return the importable dotted name of a routing strategy."""
    while isinstance(strategy, functools.partial):
        strategy = strategy.func
    return f"{strategy.__module__}.{strategy.__name__}"


class _Declarations(Mapping[str, Callable[..., Any]]):
    """The QPDK factories of one kind, keyed by qualified name or leaf."""

    def __init__(self, kind: str, prefix: str = "qpdk") -> None:
        """Store the factory kind and package prefix."""
        self.kind = kind
        self.prefix = prefix

    def _names(self) -> list[str]:
        """Return the qualified QPDK factory names, sorted."""
        return sorted(
            name
            for name in gf._gdsf.factory_names(self.kind)
            if name.startswith(self.prefix + ".")
        )

    def _factory(self, qualified: str) -> Callable[..., Any] | None:
        """Return the registered factory only if it belongs to this package."""
        if not qualified.startswith(self.prefix + "."):
            return None
        return gf._gdsf.factory(qualified, self.kind)

    def __getitem__(self, key: str) -> Callable[..., Any]:
        """Return a QPDK factory by qualified name or unique leaf name."""
        if not isinstance(key, str):
            raise KeyError(key)
        qualified = key
        if "." not in key:
            matches = [name for name in self._names() if name.rpartition(".")[2] == key]
            if not matches:
                raise KeyError(key)
            if len(matches) > 1:
                raise ValueError(f"{key!r} is ambiguous: {', '.join(matches)}")
            qualified = matches[0]
        factory = self._factory(qualified)
        if factory is None:
            raise KeyError(key)
        return factory

    def __iter__(self) -> Iterator[str]:
        """Iterate over the qualified QPDK factory names."""
        return iter(self._names())

    def __len__(self) -> int:
        """Return the number of QPDK factories of this kind."""
        return len(self._names())

    @override
    def __contains__(self, key: object) -> bool:
        """Return whether a qualified or leaf name resolves to a QPDK factory."""
        if not isinstance(key, str):
            return False
        if "." in key:
            return self._factory(key) is not None
        return any(name.rpartition(".")[2] == key for name in self._names())


class QPdkTechnology(Technology):
    """QPDK technology value with the QPDK registry views."""

    @property
    def prefix(self) -> str:
        """Package prefix of the QPDK factories."""
        return "qpdk"

    @property
    def cells(self) -> Mapping[str, Callable[..., Any]]:
        """QPDK cell factories registered in this process."""
        return _Declarations("cell")

    @property
    def cross_sections(self) -> Mapping[str, Callable[..., Any]]:
        """QPDK cross-section factories registered in this process."""
        return _Declarations("xsection")

    @staticmethod
    def activate() -> None:
        """Open the project store so script and notebook cells share it."""
        gf.open_store(gf.store_path())

    @staticmethod
    def get_cross_section(cross_section: CrossSectionSpec) -> gf.CrossSection:
        """Resolve a QPDK cross-section specification."""
        return _resolve_cross_section(cross_section)

    def get_layer_views(self) -> LayerViews:
        """QPDK layer views."""
        return cast(LayerViews, self.layer_views)

    def get_layer_stack(self) -> LayerStack:
        """QPDK 3D layer stack."""
        return cast(LayerStack, self.layer_stack)

    @staticmethod
    def get_routing_strategies() -> dict[str, Callable[..., Any]]:
        """QPDK routing strategies by name."""
        return routing_strategies


TECH = QPdkTechnology(
    name="qpdk",
    layers=LAYER,
    layer_stack=LAYER_STACK_3D,
    layer_views=LAYER_VIEWS,
    connectivity=LAYER_CONNECTIVITY,
    routing_strategies={
        name: _strategy_name(strategy) for name, strategy in routing_strategies.items()
    },
)


__all__ = [
    "CHIP_LAYERS",
    "DEFAULT_BEND_RADIUS",
    "LAYER",
    "LAYER_CONNECTIVITY",
    "LAYER_STACK",
    "LAYER_STACK_3D",
    "LAYER_STACK_BACKSIDE",
    "LAYER_STACK_BACKSIDE_NO_VACUUM",
    "LAYER_STACK_FLIP_CHIP",
    "LAYER_STACK_FLIP_CHIP_BACKSIDE",
    "LAYER_STACK_FLIP_CHIP_BACKSIDE_NO_VACUUM",
    "LAYER_STACK_FLIP_CHIP_NO_VACUUM",
    "LAYER_STACK_GATEMON",
    "LAYER_STACK_GATEMON_NO_VACUUM",
    "LAYER_STACK_JOFET",
    "LAYER_STACK_JOFET_NO_VACUUM",
    "LAYER_STACK_NO_VACUUM",
    "LAYER_VIEWS",
    "MODEL_CHIP_LAYERS",
    "NANOWIRE_WIDTH_RANGE",
    "NON_METADATA_LAYERS",
    "TECH",
    "Chip",
    "ChipLayers",
    "cpw",
    "cpw_backside",
    "cpw_top",
    "cpw_top_backside",
    "etch",
    "etch_only",
    "get_etch_section",
    "get_etch_sections",
    "get_gatemon_layer_stack",
    "get_jofet_layer_stack",
    "get_layer_material_properties",
    "get_layer_stack",
    "get_layer_stack_3d",
    "get_level_geometry",
    "get_meander_wire_gap",
    "get_vacuum_gap",
    "material_properties",
    "meander_n_squares_drawn",
    "meander_round_radius",
    "microstrip",
    "optimal_hairpin_arm_length",
    "optimal_hairpin_tip_x",
    "route_bundle",
    "route_bundle_all_angle",
    "route_bundle_all_angle_cpw",
    "route_bundle_cpw",
    "route_bundle_sbend",
    "route_bundle_sbend_cpw",
    "routing_strategies",
    "strip",
    "strip_metal",
    "validate_nanowire_layout",
    "vortex_trapping_threshold",
]
