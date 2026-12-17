"""Model definitions for qpdk."""

# ruff: file-ignore[module-import-not-at-top-of-file]

import gdsfactory as _gf
import jax
import sax

_GF10 = int(_gf.__version__.split(".", 1)[0]) == 10

from qpdk.models.capacitor import (
    interdigital_capacitor,
    plate_capacitor,
    plate_capacitor_analytical,
)
from qpdk.models.hyperbolic import (
    hyperbolic_cpw_path,
    hyperbolic_edge_resonator,
    hyperbolic_lattice,
    hyperbolic_vertex_coupler,
    hyperbolic_vertex_coupler_capacitances,
)

if not _GF10:
    from qpdk.models.inductor import (
        lumped_element_resonator,
        meander_inductor,
        meander_inductor_fullwave_model,
        meander_inductor_ground_capacitance,
        meander_inductor_inductance_analytical,
    )
from qpdk.models.jofet import (
    JofetParameters,
    graphene_quantum_capacitance,
    jofet_carrier_density,
    jofet_critical_current,
    jofet_gate_capacitance,
    jofet_normal_resistance,
    jofet_stewart_mccumber,
    rsj_mean_voltage,
    stewart_mccumber,
)
from qpdk.models.jofet_capacitance import (
    jofet_capacitances,
    jofet_gate_capacitances,
    jofet_gate_ground_capacitances,
)
from qpdk.models.junction import (
    josephson_junction,
    josephson_junction_array,
    squid_junction,
    squid_termination,
)

if not _GF10:
    from qpdk.models.nanowire import (
        grounded_pad_capacitance_analytical,
        nanowire_pad_capacitances_analytical,
        nanowire_resonator,
    )

sax.set_port_naming_strategy("optical")

from qpdk.models.constants import (
    DEFAULT_FREQUENCY,
)
from qpdk.models.couplers import (
    coupler_ring,
    coupler_straight,
    cpw_cpw_coupling_capacitance,
)
from qpdk.models.cpw import (
    cbcpw_parameters,
    cpw_epsilon_eff,
    cpw_parameters,
    cpw_thickness_correction,
    cpw_z0,
    cpw_z0_from_cross_section,
    microstrip_epsilon_eff,
    microstrip_thickness_correction,
    microstrip_z0,
    propagation_constant,
    transmission_line_s_params,
)

if not _GF10:
    from qpdk.models.drum import (
        drum_capacitance_reduction,
        drum_capacitances,
        drum_effective_mass,
        drum_electromechanical_coupling,
        drum_lc_resonator,
        drum_lc_resonator_fem_model,
        drum_single_photon_coupling,
        drum_zero_point_motion,
        vacuum_gap_capacitance_analytical,
        vacuum_gap_capacitor,
    )
    from qpdk.models.esr import (
        esr_lc_resonator,
        esr_lc_resonator_parameters,
        esr_mode_volume,
        thin_strip_magnetic_field,
    )
from qpdk.models.gatemon import (
    andreev_bound_state_energies,
    gatemon,
    gatemon_capacitances,
    gatemon_coupler,
    gatemon_energies,
    gatemon_fem_model,
    gatemon_frequency_and_anharmonicity,
    gatemon_hamiltonian,
    gatemon_island,
    gatemon_josephson_energy,
    gatemon_potential,
    gatemon_supercurrent,
)
from qpdk.models.generic import (
    abcd_to_sdict,
    admittance,
    capacitor,
    electrical_open,
    electrical_short,
    electrical_short_2_port,
    gamma_0_load,
    impedance,
    inductor,
    lc_resonator,
    lc_resonator_coupled,
    open,
    open_2_port,
    series_impedance,
    short,
    short_2_port,
    shunt_admittance,
)
from qpdk.models.perturbation import (
    dispersive_shift,
    dispersive_shift_to_coupling,
    ej_ec_to_frequency_and_anharmonicity,
    measurement_induced_dephasing,
    purcell_decay_rate,
    resonator_linewidth_from_q,
)
from qpdk.models.qubit import (
    coupling_strength_to_capacitance,
    double_island_transmon,
    double_island_transmon_with_bbox,
    double_island_transmon_with_resonator,
    double_pad_transmon,
    double_pad_transmon_capacitance,
    double_pad_transmon_fem_model,
    double_pad_transmon_with_bbox,
    double_pad_transmon_with_resonator,
    ec_to_capacitance,
    ej_to_inductance,
    el_to_inductance,
    flipmon,
    flipmon_cell,
    flipmon_ideal_bond_model,
    flipmon_readout_coupon_model,
    flipmon_unbonded_model,
    flipmon_with_bbox,
    flipmon_with_resonator,
    fluxonium,
    fluxonium_coupled,
    fluxonium_with_bbox,
    fluxonium_with_resonator,
    qubit_with_resonator,
    shunted_transmon,
    transmon_coupled,
    transmon_readout_coupon_model,
    transmon_with_resonator,
    xmon_transmon,
)

if not _GF10:
    from qpdk.models.readout_assembly import (
        flipmon_with_resonator_and_probeline,
        transmon_with_resonator_and_probeline,
    )
from qpdk.models.resonator import (
    quarter_wave_resonator_coupled,
    resonator,
    resonator_coupled,
    resonator_frequency,
    resonator_half_wave,
    resonator_quarter_wave,
)
from qpdk.models.resonator_sections import (
    resonator_meander,
)
from qpdk.models.unimon import (
    el_to_arm_inductance,
    unimon_coupled,
    unimon_energies,
    unimon_frequency_and_anharmonicity,
    unimon_hamiltonian,
)
from qpdk.models.vortex import (
    cpw_bulge,
    neck_termination,
    resonator_half_wave_bulge,
    resonator_quarter_wave_neck,
)
from qpdk.models.waveguides import (
    airbridge,
    bend_circular,
    bend_circular_all_angle,
    bend_euler,
    bend_euler_all_angle,
    bend_s,
    bump_transition,
    indium_bump,
    launcher,
    nxn,
    rectangle,
    straight,
    straight_all_angle,
    straight_double_open,
    straight_microstrip,
    straight_open,
    straight_shorted,
    taper_cross_section,
    tee,
    tsv,
    tsv_transition_double_sided,
)

__all__ = [
    "DEFAULT_FREQUENCY",
    "JofetParameters",
    "abcd_to_sdict",
    "admittance",
    "airbridge",
    "andreev_bound_state_energies",
    "bend_circular",
    "bend_circular_all_angle",
    "bend_euler",
    "bend_euler_all_angle",
    "bend_s",
    "bump_transition",
    "capacitor",
    "cbcpw_parameters",
    "coupler_ring",
    "coupler_straight",
    "coupling_strength_to_capacitance",
    "cpw_bulge",
    "cpw_cpw_coupling_capacitance",
    "cpw_epsilon_eff",
    "cpw_parameters",
    "cpw_thickness_correction",
    "cpw_z0",
    "cpw_z0_from_cross_section",
    "dispersive_shift",
    "dispersive_shift_to_coupling",
    "double_island_transmon",
    "double_island_transmon_with_bbox",
    "double_island_transmon_with_resonator",
    "double_pad_transmon",
    "double_pad_transmon_capacitance",
    "double_pad_transmon_fem_model",
    "double_pad_transmon_with_bbox",
    "double_pad_transmon_with_resonator",
    "drum_capacitance_reduction",
    "drum_capacitances",
    "drum_effective_mass",
    "drum_electromechanical_coupling",
    "drum_lc_resonator",
    "drum_lc_resonator_fem_model",
    "drum_single_photon_coupling",
    "drum_zero_point_motion",
    "ec_to_capacitance",
    "ej_ec_to_frequency_and_anharmonicity",
    "ej_to_inductance",
    "el_to_arm_inductance",
    "el_to_inductance",
    "electrical_open",
    "electrical_short",
    "electrical_short_2_port",
    "esr_lc_resonator",
    "esr_lc_resonator_parameters",
    "esr_mode_volume",
    "flipmon",
    "flipmon_cell",
    "flipmon_ideal_bond_model",
    "flipmon_readout_coupon_model",
    "flipmon_unbonded_model",
    "flipmon_with_bbox",
    "flipmon_with_resonator",
    "flipmon_with_resonator_and_probeline",
    "fluxonium",
    "fluxonium_coupled",
    "fluxonium_with_bbox",
    "fluxonium_with_resonator",
    "gamma_0_load",
    "gatemon",
    "gatemon_capacitances",
    "gatemon_coupler",
    "gatemon_energies",
    "gatemon_fem_model",
    "gatemon_frequency_and_anharmonicity",
    "gatemon_hamiltonian",
    "gatemon_island",
    "gatemon_josephson_energy",
    "gatemon_potential",
    "gatemon_supercurrent",
    "graphene_quantum_capacitance",
    "grounded_pad_capacitance_analytical",
    "hyperbolic_cpw_path",
    "hyperbolic_edge_resonator",
    "hyperbolic_lattice",
    "hyperbolic_vertex_coupler",
    "hyperbolic_vertex_coupler_capacitances",
    "impedance",
    "indium_bump",
    "inductor",
    "interdigital_capacitor",
    "jofet_capacitances",
    "jofet_carrier_density",
    "jofet_critical_current",
    "jofet_gate_capacitance",
    "jofet_gate_capacitances",
    "jofet_gate_ground_capacitances",
    "jofet_normal_resistance",
    "jofet_stewart_mccumber",
    "josephson_junction",
    "josephson_junction_array",
    "launcher",
    "lc_resonator",
    "lc_resonator_coupled",
    "lumped_element_resonator",
    "meander_inductor",
    "meander_inductor_fullwave_model",
    "meander_inductor_ground_capacitance",
    "meander_inductor_inductance_analytical",
    "measurement_induced_dephasing",
    "microstrip_epsilon_eff",
    "microstrip_thickness_correction",
    "microstrip_z0",
    "models",
    "nanowire_pad_capacitances_analytical",
    "nanowire_resonator",
    "neck_termination",
    "nxn",
    "open",
    "open_2_port",
    "plate_capacitor",
    "plate_capacitor_analytical",
    "propagation_constant",
    "purcell_decay_rate",
    "quarter_wave_resonator_coupled",
    "qubit_with_resonator",
    "rectangle",
    "resonator",
    "resonator_coupled",
    "resonator_frequency",
    "resonator_half_wave",
    "resonator_half_wave_bulge",
    "resonator_linewidth_from_q",
    "resonator_meander",
    "resonator_quarter_wave",
    "resonator_quarter_wave_neck",
    "rsj_mean_voltage",
    "series_impedance",
    "short",
    "short_2_port",
    "shunt_admittance",
    "shunted_transmon",
    "squid_junction",
    "squid_termination",
    "stewart_mccumber",
    "straight",
    "straight_all_angle",
    "straight_double_open",
    "straight_microstrip",
    "straight_open",
    "straight_shorted",
    "taper_cross_section",
    "tee",
    "thin_strip_magnetic_field",
    "transmission_line_s_params",
    "transmon_coupled",
    "transmon_readout_coupon_model",
    "transmon_with_resonator",
    "transmon_with_resonator_and_probeline",
    "tsv",
    "tsv_transition_double_sided",
    "unimon_coupled",
    "unimon_energies",
    "unimon_frequency_and_anharmonicity",
    "unimon_hamiltonian",
    "vacuum_gap_capacitance_analytical",
    "vacuum_gap_capacitor",
    "xmon_transmon",
]


# TODO(Python 3.14): annotationlib.get_annotations(obj, format=Format.VALUE) (PEP 649)
# always yields objects, so the string fallbacks below collapse to identity tests.
def _is_sax_model(obj: object) -> bool:
    """Check if an object is a SAX model function."""
    if not callable(obj) or isinstance(obj, type):
        return False

    # Skip functions that return jax.Array or tuple (these are Hamiltonian models)
    if hasattr(obj, "__annotations__") and "return" in obj.__annotations__:
        ret = obj.__annotations__["return"]
        # If it returns jax.Array or a tuple of floats, it's not a SAX S-parameter model
        if ret in {jax.Array, "jax.Array"}:
            return False
        # Match names like tuple[float, float]
        if hasattr(ret, "__name__") and ret.__name__ == "tuple":
            return False
        if str(ret).startswith("tuple") or str(ret).startswith("Tuple"):
            return False
        # Parameter helpers return dict[str, ...]; an SDict is keyed by port pairs
        if str(ret).startswith("dict[str,"):
            return False

    # Check if return type is sax.SType or sax.SDict
    for target in [obj, getattr(obj, "__wrapped__", None)]:
        if target is None:
            continue
        if hasattr(target, "__annotations__") and "return" in target.__annotations__:
            ret = target.__annotations__["return"]
            if hasattr(ret, "__name__") and ret.__name__ in {"SType", "SDict"}:
                return True
            # Also check identity for standard cases
            if ret in {sax.SType, sax.SDict}:
                return True
    return sax.try_into[sax.Model](obj) is not None


models = {
    k: v
    for k, v in globals().items()
    if k in __all__ and k != "models" and _is_sax_model(v)
}

if _GF10:
    __all__ = [name for name in __all__ if name in globals()]
