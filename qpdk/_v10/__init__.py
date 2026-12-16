"""QPDK gdsfactory 10 migration slice: layers, CPW cross-section, and cells."""

import gdsfactory as gf
from gdsfactory.pdk import Pdk
from gdsfactory.technology.layer_map import LayerMap
from gdsfactory.typings import CrossSectionSpec, LayerSpec

from qpdk.config import PATH as PATH
from qpdk.logger import logger as logger

LAYER = LayerMap(
    "qpdk",
    M1_DRAW=(1, 0),
    M1_ETCH=(1, 1),
    M2_DRAW=(2, 0),
    M2_ETCH=(2, 1),
    MB_DRAW=(3, 0),
    MB_ETCH=(3, 1),
    MB2_DRAW=(4, 0),
    MB2_ETCH=(4, 1),
    AB_DRAW=(10, 0),
    AB_VIA=(10, 1),
    VG_TOP=(40, 0),
    VG_SAC=(40, 1),
    JJ_AREA=(20, 0),
    JJ_PATCH=(20, 1),
    CNT_CONTACT=(21, 0),
    TOP_GATE=(22, 0),
    HBN=(23, 0),
    CNT=(24, 0),
    GRAPHENE=(26, 0),
    GRAPHENE_CONTACT=(27, 0),
    NbTiN=(25, 0),
    IND=(30, 0),
    TSV=(31, 0),
    TSV2=(32, 0),
    DICE=(70, 0),
    ALN_TOP=(80, 0),
    ALN_BOT=(81, 0),
    TEXT=(90, 0),
    SUBSTRATE=(95, 0),
    SUBSTRATE_TOP=(96, 0),
    LABEL_SETTINGS=(100, 0),
    LABEL_INSTANCE=(101, 0),
    SIM_AREA=(98, 0),
    SIM_ONLY=(99, 0),
    WG=(102, 0),
    COUPLING=(103, 0),
    ERROR_PATH=(1000, 0),
)
L = LAYER


@gf.xsection
def coplanar_waveguide(
    width: float = 10,
    gap: float = 6,
    waveguide_layer: LayerSpec = (1, 0),
    etch_layer: LayerSpec = (1, 1),
) -> gf.CrossSection:
    """Return a coplanar waveguide cross-section.

    The cross-section is considered negative (etched) on the physical layer.

    Args:
        width: center conductor width in µm.
        gap: gap between center conductor and ground in µm.
        waveguide_layer: for the center conductor (positive) region.
        etch_layer: for the etch (negative) region.
    """
    draw = LAYER.get_layer_tuple(waveguide_layer)
    etch = LAYER.get_layer_tuple(etch_layer)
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
_DEFAULT_CROSS_SECTION = cpw


@gf.cell(tags=["waveguides"])
def straight(
    length: float = 10.0,
    cross_section: CrossSectionSpec = _DEFAULT_CROSS_SECTION,
    npoints: int = 2,
) -> gf.Component:
    """Return a straight waveguide.

    Args:
        length: Length of the straight waveguide in µm.
        cross_section: Cross-section specification.
        npoints: Number of points for the waveguide.
    """
    return gf.c.straight(length=length, cross_section=cross_section, npoints=npoints)


def _etch_band(cross_section: CrossSectionSpec) -> tuple[tuple[int, int], float]:
    """Return the etch layer and section width of a cross-section."""
    xs = gf.get_cross_section(cross_section)
    bands = xs.bands()
    core_layer, core_min, core_max = bands[0]
    for layer, low, high in bands[1:]:
        if layer != core_layer and (low >= core_max or high <= core_min):
            return layer, high - low
    raise ValueError(f"Cross-section '{xs.name}' has no etch section")


@gf.cell(tags=["terminations"])
def open_2_port(
    cross_section: CrossSectionSpec = _DEFAULT_CROSS_SECTION,
) -> gf.Component:
    """Return an etched open end with an isolated external model port.

    Args:
        cross_section: Cross section of the connected resonator trace.
    """
    component = gf.Component()
    xs = gf.get_cross_section(cross_section)
    etch_layer, etch_width = _etch_band(cross_section)
    etch_ref = component << gf.c.rectangle(
        size=(etch_width, xs.width + 2 * etch_width),
        layer=etch_layer,
        centered=True,
        port_type=None,
    )
    etch_ref.dmovex(-etch_width / 2)
    # Gives the internal port a conductor edge; it sits under the etch patch.
    stub = component << gf.c.rectangle(
        size=(1.0, xs.width),
        layer=xs.layer,
        centered=True,
        port_type=None,
    )
    stub.dmovex(-0.5)
    component.add_port(
        "o1",
        center=(0, 0),
        orientation=0,
        cross_section=cross_section,
    )
    component.add_port(
        "o2",
        center=(-etch_width, 0),
        orientation=180,
        width=xs.width + 2 * etch_width,
        layer=etch_layer,
        port_type="electrical",
    )
    return component


@gf.cell(tags=["waveguides", "resonators", "terminations"])
def straight_open(
    length: float = 10.0,
    cross_section: CrossSectionSpec = _DEFAULT_CROSS_SECTION,
    npoints: int = 2,
) -> gf.Component:
    """Return a straight waveguide with an etched gap at one end.

    Args:
        length: Length of the straight waveguide in µm.
        cross_section: Cross-section specification.
        npoints: Number of points for the waveguide.
    """
    c = gf.Component()
    straight_ref = c << straight(
        length=length, cross_section=cross_section, npoints=npoints
    )
    c.add_port(port=straight_ref.ports["o1"])
    c.add_port(port=straight_ref.ports["o2"], port_type="placement")
    xs = gf.get_cross_section(cross_section)
    etch_layer, etch_width = _etch_band(cross_section)
    etch_ref = c << gf.c.rectangle(
        size=(etch_width, xs.width + 2 * etch_width),
        layer=etch_layer,
        centered=True,
        port_type=None,
    )
    etch_ref.movex(length + etch_width / 2)
    return c


from qpdk._v10.stack import (  # ruff: ignore[module-import-not-at-top-of-file]
    LAYER_STACK as LAYER_STACK,
    LAYER_STACK_3D as LAYER_STACK_3D,
    LAYER_STACK_BACKSIDE as LAYER_STACK_BACKSIDE,
    LAYER_STACK_BACKSIDE_NO_VACUUM as LAYER_STACK_BACKSIDE_NO_VACUUM,
    LAYER_STACK_FLIP_CHIP as LAYER_STACK_FLIP_CHIP,
    LAYER_STACK_FLIP_CHIP_BACKSIDE as LAYER_STACK_FLIP_CHIP_BACKSIDE,
    LAYER_STACK_FLIP_CHIP_BACKSIDE_NO_VACUUM as LAYER_STACK_FLIP_CHIP_BACKSIDE_NO_VACUUM,
    LAYER_STACK_FLIP_CHIP_NO_VACUUM as LAYER_STACK_FLIP_CHIP_NO_VACUUM,
    LAYER_STACK_GATEMON as LAYER_STACK_GATEMON,
    LAYER_STACK_GATEMON_NO_VACUUM as LAYER_STACK_GATEMON_NO_VACUUM,
    LAYER_STACK_JOFET as LAYER_STACK_JOFET,
    LAYER_STACK_JOFET_NO_VACUUM as LAYER_STACK_JOFET_NO_VACUUM,
    LAYER_STACK_NO_VACUUM as LAYER_STACK_NO_VACUUM,
    get_gatemon_layer_stack as get_gatemon_layer_stack,
    get_jofet_layer_stack as get_jofet_layer_stack,
    get_layer_material_properties as get_layer_material_properties,
    get_layer_stack as get_layer_stack,
    get_layer_stack_3d as get_layer_stack_3d,
    get_level_geometry as get_level_geometry,
    get_vacuum_gap as get_vacuum_gap,
    material_properties as material_properties,
)

PDK = Pdk(
    name="qpdk",
    prefix="qpdk._v10",
    layers=LAYER,
    layer_stack=LAYER_STACK_3D,
)


def get_pdk() -> Pdk:
    """Return the QPDK gdsfactory 10 PDK value."""
    return PDK


from qpdk._v10.bends import (  # ruff: ignore[module-import-not-at-top-of-file]
    bend_circular as bend_circular,
    bend_euler as bend_euler,
    bend_s as bend_s,
)
from qpdk._v10.bridges import (  # ruff: ignore[module-import-not-at-top-of-file]
    airbridge as airbridge,
    cpw_with_airbridges as cpw_with_airbridges,
)
from qpdk._v10.caps import (  # ruff: ignore[module-import-not-at-top-of-file]
    interdigital_capacitor as interdigital_capacitor,
    interdigital_capacitor_half as interdigital_capacitor_half,
    plate_capacitor as plate_capacitor,
)
from qpdk._v10.couplers import (  # ruff: ignore[module-import-not-at-top-of-file]
    coupler_ring as coupler_ring,
    coupler_straight as coupler_straight,
    half_circle_coupler as half_circle_coupler,
)
from qpdk._v10.devices import (  # ruff: ignore[module-import-not-at-top-of-file]
    plate_capacitor_single as plate_capacitor_single,
    straight_double_open as straight_double_open,
    straight_shorted as straight_shorted,
)
from qpdk._v10.fluxonium import (  # ruff: ignore[module-import-not-at-top-of-file]
    fluxonium as fluxonium,
    fluxonium_with_bbox as fluxonium_with_bbox,
    superinductor_cross_section as superinductor_cross_section,
)
from qpdk._v10.gates import (  # ruff: ignore[module-import-not-at-top-of-file]
    gatemon as gatemon,
    gatemon_coupler as gatemon_coupler,
    jofet as jofet,
    jofet_dc_witness as jofet_dc_witness,
    jofet_gate_access as jofet_gate_access,
)
from qpdk._v10.inductors import (  # ruff: ignore[module-import-not-at-top-of-file]
    CHAMFER_CORNER_SQUARES as CHAMFER_CORNER_SQUARES,
    MEANDER_SQUARES_CONVENTIONS as MEANDER_SQUARES_CONVENTIONS,
    SHARP_CORNER_SQUARES as SHARP_CORNER_SQUARES,
    MeanderCornerStyle as MeanderCornerStyle,
    get_etch_section as get_etch_section,
    get_etch_sections as get_etch_sections,
    get_meander_wire_gap as get_meander_wire_gap,
    lumped_element_resonator as lumped_element_resonator,
    meander_inductor as meander_inductor,
    meander_inductor_cross_section as meander_inductor_cross_section,
    meander_n_squares_drawn as meander_n_squares_drawn,
    meander_round_radius as meander_round_radius,
    optimal_hairpin_arm_length as optimal_hairpin_arm_length,
    optimal_hairpin_tip_x as optimal_hairpin_tip_x,
)
from qpdk._v10.junction_array import (  # ruff: ignore[module-import-not-at-top-of-file]
    josephson_junction_array as josephson_junction_array,
    josephson_junction_array_compact as josephson_junction_array_compact,
)
from qpdk._v10.junctions import (  # ruff: ignore[module-import-not-at-top-of-file]
    josephson_junction as josephson_junction,
    josephson_junction_cross_section_narrow as josephson_junction_cross_section_narrow,
    josephson_junction_cross_section_wide as josephson_junction_cross_section_wide,
    josephson_junction_long as josephson_junction_long,
    single_josephson_junction_wire as single_josephson_junction_wire,
    squid_junction as squid_junction,
    squid_junction_long as squid_junction_long,
)
from qpdk._v10.launcher import (  # ruff: ignore[module-import-not-at-top-of-file]
    LAUNCHER_CROSS_SECTION_BIG as LAUNCHER_CROSS_SECTION_BIG,
    LAUNCHER_CROSS_SECTION_SMALL as LAUNCHER_CROSS_SECTION_SMALL,
    launcher as launcher,
    launcher_cross_section_big as launcher_cross_section_big,
)
from qpdk._v10.lines import (  # ruff: ignore[module-import-not-at-top-of-file]
    nxn as nxn,
    open as open,
    rectangle as rectangle,
    short as short,
    tee as tee,
)
from qpdk._v10.membranes import (  # ruff: ignore[module-import-not-at-top-of-file]
    NANOWIRE_WIDTH_RANGE as NANOWIRE_WIDTH_RANGE,
    drum_lc_resonator as drum_lc_resonator,
    nanowire_resonator as nanowire_resonator,
    vacuum_gap_capacitor as vacuum_gap_capacitor,
    validate_nanowire_layout as validate_nanowire_layout,
)
from qpdk._v10.resonators import (  # ruff: ignore[module-import-not-at-top-of-file]
    quarter_wave_resonator_coupled as quarter_wave_resonator_coupled,
    resonator as resonator,
    resonator_coupled as resonator_coupled,
    resonator_half_wave as resonator_half_wave,
    resonator_half_wave_bend_both as resonator_half_wave_bend_both,
    resonator_half_wave_bend_end as resonator_half_wave_bend_end,
    resonator_half_wave_bend_start as resonator_half_wave_bend_start,
    resonator_meander as resonator_meander,
    resonator_quarter_wave as resonator_quarter_wave,
    resonator_quarter_wave_bend_both as resonator_quarter_wave_bend_both,
    resonator_quarter_wave_bend_end as resonator_quarter_wave_bend_end,
    resonator_quarter_wave_bend_start as resonator_quarter_wave_bend_start,
)
from qpdk._v10.snspd import (  # ruff: ignore[module-import-not-at-top-of-file]
    snspd as snspd,
)
from qpdk._v10.transitions import (  # ruff: ignore[module-import-not-at-top-of-file]
    CHIP_LAYERS as CHIP_LAYERS,
    Chip as Chip,
    ChipLayers as ChipLayers,
    bump_transition as bump_transition,
    coplanar_waveguide_backside as coplanar_waveguide_backside,
    coplanar_waveguide_top as coplanar_waveguide_top,
    coplanar_waveguide_top_backside as coplanar_waveguide_top_backside,
    cpw_backside as cpw_backside,
    cpw_top as cpw_top,
    cpw_top_backside as cpw_top_backside,
    taper_cross_section as taper_cross_section,
    tsv_transition as tsv_transition,
    tsv_transition_double_sided as tsv_transition_double_sided,
)
from qpdk._v10.transmons import (  # ruff: ignore[module-import-not-at-top-of-file]
    double_pad_transmon as double_pad_transmon,
    double_pad_transmon_with_bbox as double_pad_transmon_with_bbox,
    flipmon as flipmon,
    flipmon_with_bbox as flipmon_with_bbox,
    xmon_transmon as xmon_transmon,
)
from qpdk._v10.unimon import (  # ruff: ignore[module-import-not-at-top-of-file]
    unimon as unimon,
    unimon_arm as unimon_arm,
    unimon_coupled as unimon_coupled,
)
from qpdk._v10.vertical import (  # ruff: ignore[module-import-not-at-top-of-file]
    indium_bump as indium_bump,
    indium_bump_array as indium_bump_array,
    tsv as tsv,
)
from qpdk._v10.vortex import (  # ruff: ignore[module-import-not-at-top-of-file]
    cpw_bulge as cpw_bulge,
    neck_termination as neck_termination,
    resonator_half_wave_bulge as resonator_half_wave_bulge,
    resonator_quarter_wave_neck as resonator_quarter_wave_neck,
    vortex_trapping_threshold as vortex_trapping_threshold,
)
