############
 Simulation
############

.. meta::
    :description: Circuit-model hierarchy and field-solver simulation helpers for QPDK components.

*******************************
 Circuit-level model hierarchy
*******************************

SAX simulations expand unmodeled assemblies until they reach cells with declared models.
Model declarations therefore define hierarchy boundaries instead of relying on a fixed
depth.

Coupled resonators declare their own models so the coupling is preserved. Chip
assemblies remain unmodeled and expand to these boundaries and other modeled primitives.

The transmon and flipmon readout assemblies load a distributed CPW circuit with
capacitances from the nominal Palace electrostatic coupons. The loads use the 16 µm
feedline gap and 800 µm coupling length from those coupons, even when the distributed
coupling section has a different length. The model supports the nominal CPW geometry.
Its small-signal resonances are circuit predictions that still need comparison with
driven FEM, eigenmode simulations, or measurements.

For new components, attach the compact model through ``schematic_function`` and keep its
``port_order`` consistent with the layout ports.

.. automodule:: qpdk.simulation

*****
 FEM
*****

.. automodule:: qpdk.simulation.fem
    :members:
    :show-inheritance:

.. _subtractive-to-positive:

****************************************
 From etch layers to simulation regions
****************************************

The PDK and a volumetric solver describe metal in opposite ways, and every FEM workflow
in qpdk starts by converting between them.

qpdk draws metal **subtractively**: ``M1_ETCH`` marks where metal is removed from a full
sheet, and additive shapes on ``M1_DRAW`` punch back through it, so the conductor is
``SIM_AREA - (M1_ETCH - M1_DRAW)``. This matches ``get_layer_stack()``'s M1 definition
and is how the transmon pads are drawn.

A volumetric solver needs the **positive** form instead: explicit conductor and
dielectric bodies. :func:`~qpdk.simulation.to_fem_regions` performs that conversion and
copies conductor, substrate and vacuum onto dedicated GDS layers that the FEM layer
stack maps to materials. The zero-thickness conductor sheet becomes a
perfect-electric-conductor boundary.

Two consequences are worth seeing rather than reading: everything the etch mask covers
turns into vacuum, and an additive shape sitting inside an etched gap survives as an
*isolated* metal island.

.. plot::
    :include-source: false

    import klayout.db as kdb
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MplPath

    import gdsfactory as gf

    def region_patch(region, **kwargs):
        dbu = gf.kcl.dbu
        vertices, codes = [], []
        for polygon in region.merged().each():
            loops = [polygon.each_point_hull()]
            loops += [polygon.each_point_hole(i) for i in range(polygon.holes())]
            for loop in loops:
                points = [(pt.x * dbu, pt.y * dbu) for pt in loop]
                vertices += [*points, points[0]]
                codes += [MplPath.MOVETO,
                          *[MplPath.LINETO] * (len(points) - 1),
                          MplPath.CLOSEPOLY]
        return PathPatch(MplPath(vertices, codes), **kwargs)

    def box(x0, y0, x1, y1):
        return kdb.Region(kdb.DBox(x0, y0, x1, y1).to_itype(gf.kcl.dbu))

    sim = box(0, 0, 100, 60)
    etch = box(10, 10, 90, 22) + box(10, 38, 90, 50) + box(40, 22, 60, 38)
    draw = box(46, 26, 54, 34)
    conductor = (sim - etch) | (draw & sim)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2))
    axes[0].add_patch(region_patch(sim, facecolor="none", edgecolor="0.45",
                                   linestyle="--", linewidth=1.2,
                                   label="SIM_AREA"))
    axes[0].add_patch(region_patch(etch, facecolor="#d1495b", alpha=0.75,
                                   edgecolor="none", label="M1_ETCH (removed)"))
    axes[0].add_patch(region_patch(draw, facecolor="#1b7f9e", edgecolor="none",
                                   label="M1_DRAW (added back)"))
    axes[0].set_title("Subtractive: what qpdk draws")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncols=3,
                   frameon=False, fontsize=8)
    axes[1].add_patch(region_patch(conductor, facecolor="#c9a227",
                                   edgecolor="black", linewidth=0.6))
    axes[1].set_title("Positive: what the solver meshes")
    for ax in axes:
        ax.set_xlim(-5, 105)
        ax.set_ylim(-8, 65)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()

The same rule applies per metal level for flip-chip stacks, where
:func:`~qpdk.simulation.to_flip_chip_regions` converts both levels and copies the indium
bump layer to its own region.

***************************************************
 Batched layout optimisation and cluster execution
***************************************************

The Palace optimisation notebook defines its transmon layout and loss objective. The
generic runner keeps trials in flight and sends that callable to Slurm or Ray workers.
gsim provides single-node local execution and text-result loading; these helpers add
multi-node MPI launching, domain-energy requests and port-connectivity checks.

A two-pad transmon's ``junction`` port is a placement marker along the junction wire,
not a lumped port. :func:`~qpdk.simulation.palace_run.align_junction_port` turns it 90°
to bridge the pads, sizes the sheet to the measured pad gap and returns the length for
gsim's ``add_port``. It applies
:func:`~qpdk.simulation.palace_run.verify_lumped_port_sheet`, which raises when a sheet
overlaps metal or does not reach both pads. Pass a hand-specified port length to
:func:`~qpdk.simulation.palace_run.verify_lumped_port_sheet` before meshing, because
:func:`~qpdk.simulation.palace_run.solve` does not check it. A sheet over the pads still
solves, but in :doc:`notebooks/palace_eigenmode_qubit_resonator` it moves the junction
mode at a fixed 10 nH from 6.32 to 2.24 GHz.

.. automodule:: qpdk.simulation.palace_run
    :members:
    :show-inheritance:

.. automodule:: qpdk.simulation.study
    :members:
    :show-inheritance:

.. automodule:: qpdk.simulation.trial
    :members:
    :show-inheritance:

.. automodule:: qpdk.simulation.cluster
    :members:
    :show-inheritance:

********
 Common
********

.. automodule:: qpdk.simulation.layout
    :members:

*************************
 Ansys HFSS, Q3D and Q2D
*************************

QPDK does not wrap Ansys AEDT. Use :mod:`gplugins.ansys` (installed by the ``hfss``
extra) directly. Pass ``layer_stack=qpdk.tech.LAYER_STACK`` explicitly to its ``HFSS``,
``Q3D`` and ``Q2D`` classes. The PDK default is :data:`~qpdk.tech.LAYER_STACK_3D`, which
adds an implicit ground plane for mask previews and must not be used for simulations.
Pass ``material_properties=qpdk.tech.material_properties`` to use QPDK's material table,
and prepare components with :func:`~qpdk.simulation.layout.prepare_metal_layout`. The
HFSS notebooks show the full workflow.

********
 VACASK
********

The external simulator runs :doc:`notebooks/vacask_lumped_parametric_amplifier` and
:doc:`notebooks/vacask_cpw_parametric_amplifier` with released VACASK. Native
cold-network and subprocess checks also use the release. The TWPA notebook,
:doc:`notebooks/josephsoncircuits_twpa`, uses JosephsonCircuits.jl instead.

.. automodule:: qpdk.simulation.vacask
    :members:
    :imported-members:

********
 COMSOL
********

Build COMSOL models with :mod:`gplugins.comsol` directly: its ``COMSOL`` class
subclasses :class:`mph.Model`, holds the layout, and chains the sheet or metal builder,
the RF or electrostatic study, and the mesh helpers. Plotting and result helpers live in
``gplugins.comsol.plotting`` and ``gplugins.comsol.results``.

:mod:`qpdk.simulation.comsol` adds only what is specific to QPDK:
:func:`~qpdk.simulation.comsol.prepare_comsol_layout`, which inverts the QPDK
``M1_ETCH`` mask into metal with a ground margin before the gplugins extraction, and the
technology permittivities :data:`~qpdk.simulation.comsol.SILICON_RELATIVE_PERMITTIVITY`
and :data:`~qpdk.simulation.comsol.AIR_RELATIVE_PERMITTIVITY`, which are passed
explicitly to ``COMSOL.create_sheet``.

The module needs the ``comsol`` extra, which installs ``gplugins[comsol]``; building and
solving a model also needs COMSOL. :mod:`qpdk.simulation` does not import it, so the
rest of the package works without the extra.

.. automodule:: qpdk.simulation.comsol
    :members:

**************
 FEM datasets
**************

A dataset is nothing but its files: Parquet parts, or a Delta Lake table, each carrying
the dataset metadata (units, terminals, quantities, provenance) inside it. Lookups read
the table with Polars and return jittable SAX models. Requires the ``models`` extra. See
:doc:`notebooks/fem_dataset_lookup` for a walkthrough.

Curated datasets ship in ``qpdk/models/datasets/data/`` as Parquet in Git LFS. From a
checkout, fetch only these with ``git lfs pull
--include="qpdk/models/datasets/data/**"``. Wheels on PyPI ship the resolved Parquet
files, so installed users need no Git LFS.

Results can also live outside Git, in a `Delta Lake <https://delta.io>`_ table on a
cloud bucket (``gs://``, ``s3://``, ``az://``) or a local path, optionally pinned to a
table version. Credentials are passed when opening the dataset and never stored in it.
Requires the ``delta`` extra.

.. code-block:: python

    from qpdk.models.datasets import Dataset

    options = {"google_service_account": "key.json"}
    dataset = Dataset("gs://my-bucket/plate_capacitor", delta=True, storage_options=options)
    dataset.append(new_rows)  # one atomic Delta commit

    pinned = Dataset(
        "gs://my-bucket/plate_capacitor", delta=True, version=3, storage_options=options
    )

Dataset inspection
==================

``Dataset.describe()`` returns a small JSON-compatible summary of the metadata and the
actual table. For each axis it gives the unit, actual minimum, maximum and unique value
count, with any validated interval kept separate. It also reports the discrete variant
values, terminals in matrix order, reference ground, reference planes and impedance,
quantities, the synthetic flag, status counts, solver and versions.
``Dataset.validation_report()`` summarizes the keys of ``provenance["validation"]``. Its
``passed`` field is a boolean only when the validation block records an explicit boolean
under ``passed``, and is null (unknown) otherwise. Subcheck passes such as a nested
interpolation result never imply a blanket pass. Both methods are read-only and keep the
dataset schema unchanged.

.. code-block:: python

    from qpdk.models.datasets import Dataset

    summary = Dataset("meander_sparameters_palace").describe()
    report = Dataset("meander_sparameters_palace").validation_report()

Datasets and models
===================

Every model below takes geometry in µm and frequency ``f`` in Hz. Values outside the
stored grid return NaN, an omitted geometry argument falls back to the model's stored
default, usually the middle grid coordinate, and discrete variants such as the turn
count are fixed when the model is created. The generation recipe for each dataset lives
in ``qpdk/models/datasets/recipes/``.

.. list-table::
    :header-rows: 1
    :widths: 22 16 24 18 20

    - - Model
      - Dataset
      - Gives you
      - Geometry inputs
      - Notes
    - - ``flipmon_unbonded_model()``
      - ``flipmon_unbonded_palace``
      - Maxwell matrix, ports ``inner_pad``, ``outer_ring``, ``top_pad``
      - ``chip_gap``, ``alignment``, ``inner_radius``, ``top_radius``
      - Separate electrodes between two 300 µm chips, no junction or bonding bump
    - - ``flipmon_ideal_bond_model(inductance, junction_capacitance=0.0)``
      - ``flipmon_unbonded_palace``
      - Ports ``inner_pad`` and ``outer_ring`` with a linearized junction
      - same as above
      - Ideal wire from the inner pad to the top pad; no bump field or inductance
    - - ``double_pad_transmon_capacitance()``
      - ``double_pad_transmon_palace``
      - Differential pad capacitance :math:`C_\text{diff}` in F
      - ``pad_width``, ``pad_height``, ``pad_gap``, ``ground_clearance``
      - Junction excluded; add :math:`C_\text{J}` in parallel before computing
        :math:`E_\text{C} = e^2/[2(C_\text{diff}+C_\text{J})]`
    - - ``double_pad_transmon_fem_model(inductance, junction_capacitance=0.0)``
      - ``double_pad_transmon_palace``
      - Ports ``left_pad`` and ``right_pad`` with a linearized junction
      - same as above
      - Both ports use the coupon's finite 300 µm ground frame; no readout, package or
        backside ground
    - - ``gatemon_capacitances()``
      - ``gatemon_palace``
      - :math:`C_\Sigma` in F, which sets :math:`E_\text{C}`; :math:`C_\text{g}`, which
        sets :math:`n_\text{g} = C_\text{g}V_\text{g}/2e`; :math:`C_\text{c}`
      - ``island_size``, ``pocket_gap``, ``pocket_gap_top``, ``gate_tip_gap``
      - Only M1 sheets, so :math:`C_\text{g}` is the M1 feed coupling, not the nanotube
        gate lever arm. :math:`C_\Sigma` already includes both branches
    - - ``gatemon_fem_model(delta_ghz=50.0, transmissions=(0.8,))``
      - ``gatemon_palace``
      - Ports ``island``, ``gate``, ``readout``, with the ABS junction linearized
        between island and ground
      - same as above, plus ``delta_ghz``, ``transmissions``, ``junction_capacitance``
      - Electrostatic solve, since :math:`E_\text{J}` is gate-tuned rather than set by
        the geometry. ``readout`` is open, so do not add its self-capacitance to a
        distributed resonator
    - - ``jofet_capacitances(layout="intrinsic")``
      - ``jofet_palace``
      - :math:`C_\text{dg}`, :math:`C_\text{sg}`, :math:`C_\text{ds}` in F, graphene
        excluded
      - ``channel_length``, ``channel_width``; ``layout`` is ``intrinsic`` or ``access``
      - Default cell geometry only. Geometry sweeps and derivatives require a dataset
        with multiple valid points. The reference is an ideal grounded back-gate plate.
        :math:`C_\text{ds}` is the contact contribution. Add the junction capacitance
        separately
    - - ``jofet_gate_capacitances(quantum_capacitance=inf)``
      - ``jofet_palace``, ``jofet_channel_palace``
      - Gate-to-drain and gate-to-source mutual terms :math:`C_\text{gd}` and
        :math:`C_\text{gs}` in F
      - same as above, plus ``quantum_capacitance`` in F
      - :math:`C_\text{q}` is in series with the sheet share. The mutual sum matches the
        ideal-channel value at ``+inf`` and the graphene-excluded value at ``0``
    - - ``jofet_gate_ground_capacitances()``
      - ``jofet_palace``, ``jofet_channel_palace``
      - Gate-to-reference branches in F for the graphene-excluded and ideal-channel
        cases
      - ``channel_length``, ``channel_width``, ``layout``
      - With drain and source grounded, add each branch to the corresponding mutual sum
        to recover the Maxwell diagonal :math:`C_\text{gg}`
    - - ``flipmon_readout_coupon_model()``
      - ``flipmon_readout_coupon_palace``
      - Ports ``island_a``, ``island_b``, ``readout``, ``feedline``, ``top_pad``
      - ``pad_length``, ``pad_offset``, ``feedline_gap``, ``coupling_length``
      - Feedline cut open and the whole conductor at one potential, so this is not a
        resonator mode. Needs RF validation
    - - ``transmon_readout_coupon_model()``
      - ``transmon_readout_coupon_palace``
      - Ports ``island_a``, ``island_b``, ``readout``, ``feedline``
      - same as above
      - Same caveat. Feedline gaps of 14 to 20 µm retain the ground strip
    - - ``plate_capacitor()``, registered as ``qpdk.models.plate_capacitor``
      - ``coupling_pad_palace``
      - Ports ``o1`` and ``o2``, with both pad-to-ground branches and the coupling
        between the pads
      - ``length``, ``width``, ``gap``, ``offset``
      - Matches ``qpdk.cells.plate_capacitor`` and its finite ground frame. Connect the
        pair directly without adding the ground branches again.
        ``plate_capacitor_analytical`` is the closed form without them
    - - ``meander_inductor_ground_capacitance(turn_length=200, wire_width=2, wire_gap=4,
        n_turns=3)``
      - ``meander_ground_capacitance_palace``
      - Winding-to-ground capacitance in F, from 54 extractions
      - ``turn_length``, ``wire_width``, ``wire_gap``
      - Both winding ends at one potential, so this is common mode only: no differential
        parasitics, inductance or self-resonance
    - - ``meander_inductor_fullwave_model(n_turns=5)``
      - ``meander_sparameters_palace``
      - Complex S-parameters on ports ``o1`` and ``o2``, 0.5 to 20 GHz, 50 ohm, no
        de-embedding, from 243 sweeps
      - ``turn_length`` (100 to 300), ``wire_width`` (1 to 2), ``wire_gap`` (2 to 8)
      - Fixed 0.4 pH per square on both winding and frame, no material loss, radiation
        allowed. Use ``meander_inductor`` for an analytical model with adjustable film
        properties
    - - ``qpdk.models.couplers.cpw_coupling_model()``
      - ``cpw_coupling_ground_strip_palace`` by default, ``cpw_coupling_palace`` for a
        fully etched gap
      - Four-port quasi-TEM coupled section of a uniform slice
      - ``width``, ``cpw_gap``, and ``gap`` or ``ground_strip_width``
      - Interpolates logarithmically once a ground strip is present.
        ``coupler_straight`` uses the same lookup
    - - ``drum_capacitances()``
      - ``drum_lc_resonator_palace``
      - Coupling :math:`C_\text{c}`, parasitic :math:`C_\text{p}` and drum
        :math:`C_\text{d}` in F, from 54 electrostatic solves
      - ``coupling_gap``, ``coupling_pad_size``, ``radius``, ``turn_length``
      - The other cell arguments are fixed at their defaults, including 75 meander runs.
        Values outside the grid return NaN
    - - ``drum_lc_resonator_fem_model()``
      - ``drum_lc_resonator_palace``
      - Two-port lumped SAX model with the extracted capacitances in place of the
        analytical ones
      - same as above, plus ``gap`` and ``sheet_inductance``
      - The extracted :math:`C_\text{d}` replaces the analytical value at the stack gap,
        so ``gap`` still moves only the analytical parallel-plate term

``flipmon_ideal_bond_model`` and ``double_pad_transmon_fem_model`` build on
:func:`~qpdk.models.datasets.junction_model`, which documents the circuit convention.

The ``double_pad_transmon_with_bbox`` layout uses ``boxed_transmon_fem`` for SAX. The
pad size, gap and box extension select the capacitance matrix. The default geometry
gives about 89 fF of differential capacitance before adding the junction. Set
``inductance_nh`` and ``junction_capacitance_ff`` on the layout to specify the
linearized junction. The extraction uses a 300 µm ground frame and omits the junction
metal, readout and package. It does not predict nonlinear transitions or distributed
modes. For an explicit lumped capacitance, call
``qpdk.models.double_pad_transmon_with_bbox`` directly.

The winding and ground frame of the full-wave coupon share its sheet inductance, so the
terminal response includes both. For a straight strip with nearly uniform current, sheet
inductance times length over width estimates only the strip's contribution; compare
against a control solve with a PEC ground return, and keep the frame's sheet inductance
on when generating a device dataset.

For the hybrid process, use ``qpdk.tech.LAYER_STACK_GATEMON`` and measure the flake
thickness before meshing a local electrostatics solve.

Bonded flipmon
==============

``flipmon_bonded_model(inductance=10e-9)`` uses the finite 15 um bump and the two chip
ground frames in ``flipmon_bonded_palace``. Its ``island`` and ``ring`` ports share the
ground reference. The model accepts ``chip_gap``, ``alignment``, ``inner_radius`` and
``top_radius`` in um, and optional extra ``junction_capacitance`` in F. Explicitly open
an unused island port. Omitting it from a SAX circuit would apply a matched load. This
bare block excludes a readout paddle, routes, bump inductance and nonlinear spectra. Its
boundary differs from both the unbonded coupon and a local readout block, so do not add
those capacitances together. Generate the geometry with
``qpdk/models/datasets/recipes/flipmon_bonded.py``.

The boxed ``flipmon_with_bbox`` layout binds this FEM circuit through a one-port adapter
named ``flipmon_with_bbox_fem``. Only ``outer_ring_outside`` is external. The bonded
island has zero injected current internally. Layout settings expose ``chip_gap``,
``alignment``, ``inductance_nh`` and ``junction_capacitance_ff``. Alignment moves the
top pad and its moat together, leaving the bump and bottom mask fixed. Chip gap changes
the circuit model, while the 3D viewer uses its selected PDK stack. The adapter assumes
the standard layers, ring dimensions and ground clearances. The layout accepts custom
bump diameters. The FEM adapter returns NaN for diameters other than 15 µm and for
geometry outside the dataset.

Reflection sweeps require a GDSFactory+ runtime that supports one external port and
excludes placement markers from the circuit boundary. Older runtimes that require two
ports can use this model in a two-port tee circuit instead.

Gatemon validation
==================

The bundled ``gatemon_palace`` dataset holds all 144 geometries and 3024 records,
including the complete three-terminal Maxwell matrices and solver diagnostics. A
representative convergence study re-solved four M1 island geometries on a finer 0.6 µm /
40 µm mesh with fourth-order elements and a larger domain: :math:`C_\Sigma`,
:math:`C_\text{g}` and :math:`C_\text{c}` moved by at most 0.74%, inside their 1%, 5%
and 1% tolerances. Three independent holdout solves interpolate to within 2.61%, inside
the 3%, 10% and 5% limits. Every matrix gives a finite, reciprocal, lossless response
over 1 to 10 GHz. At the default geometry the M1 values are 51.93 fF, 1.582 fF and 5.731
fF, for the finite extraction coupon without the hybrid process's local capacitances.
Full-grid coverage and interpolation are checked separately.

Both reports sit in each Parquet part's ``qpdk.dataset`` metadata under
``provenance.validation``, so read them through the dataset API:

.. code-block:: python

    from qpdk.models.datasets import Dataset

    validation = Dataset("gatemon_palace").metadata.provenance["validation"]
    convergence = validation["convergence"]
    verification = validation["verification"]

The verification report hashes the result rows independently of the metadata. Its source
provenance retains the original solver-file hashes, while Git LFS identifies the
published Parquet file including the embedded reports.

JoFET validation
================

The bundled ``jofet_palace`` and ``jofet_channel_palace`` datasets hold the default
:func:`~qpdk.cells.jofet` and :func:`~qpdk.cells.jofet_gate_access` channels, 0.35 µm by
20 µm. At the selected 25 nm near-device mesh, the intrinsic layout has 7.62 fF of
gate-to-contact mutual capacitance on each side and 0.061 fF directly between source and
drain. Joining the contacts through an ideal channel raises the gate-to-signal mutual
sum from 15.24 to 25.85 fF. The access leads have little effect on that mutual sum. They
increase the gate-to-reference capacitance, so with the signal terminals grounded the
access layout has a gate input capacitance of 24.26 fF with graphene excluded and 33.04
fF with the ideal channel.

Palace re-solved both layouts at 35, 25 and 17.5 nm, with 4 µm domain padding and
natural outer boundary conditions. The mesh comparison uses the full Maxwell matrices
and tracks the gate-to-signal mutuals, total gate input capacitance and source-drain
coupling. From 25 to 17.5 nm, the gate capacitances change by at most 0.6% and the
source-drain term by less than 0.0002 fF. The home PC and Triton reproduced the same 25
nm access result. At 25 nm, increasing the access layout padding from 4 to 12 µm at the
same 4 µm far mesh shifts the gate input terms by less than 0.01 fF and the source-drain
term by about 0.003 fF. The linear residual was at most :math:`10^{-9}` in all reported
solves. Both datasets carry the mesh report and the independent runs under
``provenance.validation``. To rebuild the mesh provenance, run ``jofet.py convergence``
for each layout with separate output directories, and then run ``jofet.py
embed-validation INTRINSIC_REPORT ACCESS_REPORT EXCLUDED_DATASET CHANNEL_DATASET`` on
the two completed datasets. Pass the independent campaign summary as
``--independent-study`` to preserve the extra runs.

The shipped model puts a grounded PEC plate directly below the 90 nm oxide. The weakly
doped Si substrate in the reference process shows cryogenic freeze-out
:cite:`generalovWaferscaleCMOScompatibleGraphene2024`. At the same 25 nm mesh and 8 µm
padding, adding 2 µm of dielectric silicon below the oxide lowers the access gate input
capacitance from 24.26 to 18.51 fF with graphene excluded and from 33.05 to 27.90 fF
with the ideal channel. The direct source-drain term rises from 0.068 to 0.665 fF. With
10 µm of silicon, the two gate input terms are 17.93 and 27.33 fF, and the source-drain
term reaches 1.429 fF. Both silicon runs agree within 1% on these three quantities
between the 35 and 25 nm meshes. In these controls the finite plate extends 2 µm past
the device. The lateral domain was varied only at zero silicon depth. These runs test
sensitivity to the reference. They do not establish the capacitance or RF isolation of a
frozen-out chip without a local metallic back gate.

The gatemon test chip
=====================

The ``gatemon_test_chip`` sample follows Fig. 1a of
:cite:`riechertCarbonNanotubeGatemon2025`: two independent transmission resonators with
series coupling capacitors at both ends, both targeting device A's 5.056 GHz bare-cavity
frequency. A capacitor-to-capacitor CPW path is a 600 µm coupling straight, a 9946.135
µm meander and a 1400 µm tail, giving about 5.14 fF of end capacitance each. The
capacitor geometry and the 10 µm / 6 µm CPW width and gap are QPDK design choices, not
published dimensions. The targets are :math:`E_\text{C}/h = 260\,\text{MHz}` and
:math:`g \approx 50\,\text{MHz}` for device A, and 330 MHz and about 120 MHz for device
B, which stay targets for electromagnetic calibration of the island and readout gap.

``gatemon_coupler`` models the coupling CPW with a lumped 5.4 fF branch to the island,
its third port referencing the island edge across the etched gap without adding metal
there. ``gatemon_island`` adds the grounded Josephson inductance, a 49.1 fF island
shunt, 20 fF island-to-gate and 35 fF gate-to-ground. Each contact overlaps the top gate
by 18 µm², and 30 nm hBN of relative permittivity 3.4 puts a parallel-plate contact near
18 fF. These are nominal hybrid estimates that still need a measured flake thickness and
a full-stack extraction.

The junction is linearized, so the simulation gives the qubit's loading and the
gate-tuned readout response but not the nonlinear spectrum or decoherence. The gate
ports use a 50 ohm reference, so a matched gate loads the qubit; the paper's bias tee
grounds its RF branch and acts as a reflective filter, so use an ideal RF-grounded gate
for frequency and coupling checks. The nonlinear ABS Hamiltonian instead gives an
isolated :math:`f_{01}` near 4.447 GHz for the nominal charging energy, and reproducing
the paper's quantum-dot parity transitions needs its extended Hamiltonian
:cite:`riechertCarbonNanotubeGatemon2025`. Broad sweeps can miss the maxima of narrow
resonances, so use a local frequency sweep before interpreting their heights.

Drum LC resonator
=================

``drum_capacitances`` returns, in F, the coupling :math:`C_\text{c}`, the parasitic
:math:`C_\text{p}` and the drum capacitance :math:`C_\text{d}` of a
``drum_lc_resonator`` layout, from ``coupling_gap``, ``coupling_pad_size``, ``radius``
and ``turn_length`` in um. ``drum_lc_resonator_fem_model()`` returns the lumped SAX
model with these values in place of its ``coupling_capacitance`` and
``parasitic_capacitance`` inputs. The extracted :math:`C_\text{d}` replaces the
analytical one at the stack gap, and the ``gap`` argument still tunes the analytical
parallel-plate term. The bundled ``drum_lc_resonator_palace`` dataset holds 54 Palace
solves over ``coupling_gap``, ``coupling_pad_size``, ``radius`` and ``turn_length``, and
both functions interpolate it.

The recipe ``qpdk/models/datasets/recipes/drum.py`` is a 3D electrostatic solve of the
whole cell with its feedline in a finite coplanar ground. Its terminals are the node
(pad, wiring and bottom electrode), the ``VG_TOP`` membrane one vacuum gap above it, the
feedline cut open beyond the ports, and seventeen blocks of meander runs separated by 1
um slits. The recipe weights the Maxwell matrix with the node at 1, the membrane and
feed at 0 and each meander block at its mean position along the wire: the feed and
membrane charges give :math:`C_\text{c}` and :math:`C_\text{d}`, and the remaining
energy gives :math:`C_\text{p}`. The full matrix is stored so other weightings can be
applied. A 2D sheet solve cannot hold the membrane, so the recipe is 3D. Conductors are
zero-thickness sheets by default; ``conductors="solid"`` extrudes M1 and the membrane. A
gmsh box field sets 0.14 um elements in the plane of the 70 nm gap. The 1 um near-metal
and 60 um far-field sizes, 600 um padding and third-order basis functions are the
published settings. At the default geometry the solve gives 5.05 fF, 82.46 fF and 26.82
fF. With the analytical meander those values put the lumped transmission zero near 4.0
GHz, below the 6.7 GHz that the analytical defaults predict with the paper's 16 fF
parasitic.

The embedded convergence study compares that setting with a 0.07 um gap mesh, a 2 um
near-metal mesh, fourth-order elements and a 1200 um domain, all at the default geometry
and the published segmentation. The coupling moves by 0.05 %, 1.33 %, 0.55 % and less
than 0.01 % respectively, inside the 2 % tolerance, and the parasitics by at most 0.73
%, inside their 1 % tolerance. The segmentation is the largest approximation: block
midpoint weights form a staircase of the linear voltage profile, :math:`C_\text{c}`
rises 1.92 % from five blocks to nine and 0.33 % from thirteen to seventeen, so the
published seventeen still sit about 0.7 % under the continuous profile while the other
quantities stay within 0.1 %. Solid conductors are a different model rather than a
refinement, and they move :math:`C_\text{d}` by -6.4 %, a difference a 0.14 um mesh
cannot resolve through a 120 nm membrane. Three holdout solves at off-grid points
interpolate high by 4.6 to 5.1 % in :math:`C_\text{c}`, the chord error of a doubling
gap axis on an exponentially decaying coupling, and by at most 3.3 % in
:math:`C_\text{d}`.

Run ``uv run --script qpdk/models/datasets/recipes/drum.py convergence`` to reproduce
the study at the default geometry. The linear voltage profile is a lumped approximation:
the default meander is about 23 mm of wire, a substantial fraction of a guided
wavelength near 7 GHz, so the driven meander recipe is the reference for its distributed
response.

Generating Palace datasets
==========================

The bundled ``plate_capacitor_palace`` and ``cpw_coupling_palace`` datasets contain real
Palace electrostatic extractions. Their standalone scripts in
``qpdk/models/datasets/recipes/`` define the grid, settings, metadata and solver
function. Inline dependencies select the Python 3.12 environment required by gsim;
generation scripts are excluded from the installed package.

Preview or run the bundled 27-point sweep from a checkout:

::

    uv run --script qpdk/models/datasets/recipes/plate_capacitor.py --dry-run
    uv run --script qpdk/models/datasets/recipes/plate_capacitor.py --processes 4
    uv run --script qpdk/models/datasets/recipes/plate_capacitor.py --sif /path/to/palace.sif

Copy the script beside the original in ``qpdk/models/datasets/recipes/`` and edit
``GRID`` and ``SETTINGS`` for another experiment. Meshwell meshes labelled conductor
sheets and the surrounding air and silicon volumes. The shared experiment helper uses
gsim to write the Palace configuration, run ``ElectrostaticSim`` and load capacitance
matrices. Lookup models need none of these simulation dependencies.

Each geometry retains its inputs, mesh, config, solver log and results under
``--workdir``. Rerunning reuses matching completed solves. Extend the grid while
retaining the work directory to solve only new points. ``--output`` is replaced only
after the sweep succeeds. The output Parquet files contain all dataset metadata, so
lookups need no generator or solver. Container runs fingerprint the complete SIF; native
runs fingerprint only the supplied executable.

Set ``save_fields=True`` for ParaView outputs. Compare representative geometries at
finer ``near_mesh`` sizes and larger ``domain_pad`` before relying on small differences.
Every solve stores ``solver_relative_residual``, ``solver_iterations`` and
``fem_error_indicator_norm`` alongside its capacitance. Missing diagnostics and
unconverged terminal solves prevent publication. The FEM indicator is Palace's
energy-normalized recovered-flux estimate, not a capacitance error bound. Scan and rank
it to select refinement candidates. The CPW script also refines every geometry until all
raw matrix entries change by at most ``--mesh-tolerance`` (default 1%) and the identical
traces agree within 1%. It stores ``mesh_relative_change``, ``mesh_refinement_level``
and the accepted ``mesh_near_size`` / ``mesh_far_size`` in SI units. Exhausting
``--max-refinements`` blocks publication. This refinement measures mesh sensitivity
only; check larger domains and held-out-geometry interpolation separately. The notebook
demonstrates a lazy diagnostic scan and outlier flag.

The plate example has a separate ground frame. The CPW example is a uniform slice of two
identical traces with outer ground rails, sweeping trace width, outer slot width and
inter-trace gap. Use Palace 0.17 or newer for its two-dimensional transverse mesh.
``Model.Lc`` sets the implicit depth to ``slice_length_um``, so the stored capacitances
remain in F. Divide by the depth in meters for capacitance per length.

Select ``--topology as-drawn`` to retain the ground strip of width ``max(gap - 2 *
cpw_gap, 0)`` left between the component's CPW etch masks. This topology produces
``cpw_coupling_ground_strip_palace``, used by ``coupler_straight`` and the default
distributed model. The default ``fully-etched`` experiment produces
``cpw_coupling_palace`` for comparison with the unshielded analytical ECCPW formula. The
two geometries agree when the CPW slots touch or overlap. Above that gap, their
difference measures the shielding from the intervening ground strip. The grounded sweep
uses ``ground_strip_width = gap - 2 * cpw_gap`` as its third axis, with logarithmic
sampling from 0.01 to 248 µm. The CPW models interpolate coordinates and capacitance
magnitudes logarithmically in this regime and use the fully etched grid where the slots
touch or overlap. Positive strips narrower than the sampled minimum return NaN.
``cpw_coupling_model()`` converts its capacitance lookup into a jittable four-port
quasi-TEM SAX model; see the notebook for geometry heatmaps and S-parameters.

Both scripts support disjoint rectangular shards with ``--shard INDEX --shards COUNT``.
Use separate output and work directories for each worker, then merge after all succeed.
For the smaller CPW development grid, use two workers with the generic Slurm helper:

::

    generator=qpdk/models/datasets/recipes/cpw_coupling.py
    sbatch --array=0-1 --cpus-per-task=4 qpdk/models/datasets/recipes/slurm_array.sh "$generator" build/cpw-shards build/cpw-runs --sif /path/to/palace.sif
    shards=()
    for i in {0..1}; do shards+=(--merge-shards "build/cpw-shards/shard-$i"); done
    uv run --script "$generator" "${shards[@]}" --output build/datasets/cpw_coupling_palace

Supply your scheduler's partition and resource options to ``sbatch``. Merging checks
matching provenance, successful results and exact coverage before publishing. Keep the
experiment, runtime and array size fixed when resuming.

Without Slurm, run the generator directly to solve the full grid sequentially. The
notebook also shows a local shard loop with the same merge step. Each Palace solve
defaults to four MPI ranks; the Slurm helper reserves four CPUs and sets one thread per
rank. Supply the array range explicitly at submission, starting at zero.

``qpdk.models.datasets.s_parameters_model`` loads a stored complex scattering matrix as
a jittable SAX model with any number of labelled ports. ``capacitance_model`` converts a
real Maxwell matrix into a lumped N-port model, including capacitances to ground.
Distributed CPW physics lives in ``qpdk.models.couplers.cpw_coupling_model``;
``coupler_straight`` uses the same Palace mutual-capacitance lookup through
``cpw_cpw_coupling_capacitance``.

**Driven CPW reference coupon**

Load the stored sweeps with ``s_parameters_model("cpw_driven_palace")``. The extra 200
µm gives about 1.68 ps of phase delay at all three sampled frequencies. At 8 GHz the
delay changes from 1.680 to 1.673 ps when the near and far mesh targets change from 2
and 80 µm to 1 and 40 µm. The magnitude of S11 shifts by up to 10 dB across the two
lengths. Use this pilot for delay comparisons. Reflection has not converged.

Run ``uv run --script qpdk/models/datasets/recipes/cpw_driven.py --dry-run`` to preview
the two lengths. Omit ``--dry-run`` to solve at 4, 6 and 8 GHz. Load the output with
``s_parameters_model("build/datasets/cpw_driven_palace")`` and pass ``length`` in µm and
``f`` in Hz.

For a mesh study, run ``uv run --script qpdk/models/datasets/recipes/cpw_local_mesh.py
build/local --length 200 --edge 1 --launch 0.7``. Run Palace on ``config.json`` in the
new directory. This prepares a separate benchmark for the fixed pilot geometry. It uses
the pilot port map and solver settings, then rebuilds the rectangular cross section in
Gmsh. The target grows with distance from the slot edges. Each 5 µm launch sheet has its
own sizing box. Both sizes are in µm.

Add ``--amr`` to solve at 8 GHz with up to three adaptive mesh refinements. Palace marks
elements that account for 18% of the estimated error at each step. Use ``--amr-steps 6``
for a longer run. The limit is 1.5 million unknowns for up to three steps and 1.7
million for four through six steps. Palace checks the limit before refining, so the
final mesh can exceed it. Compare the saved ``iteration*/port-S.csv`` tables in order,
then the final ``port-S.csv`` in ``output/palace``. The indicator norm measures field
error and does not bound the error in any one S-parameter.

With 1 µm edge and 0.7 µm launch targets, both lines reached the three-step limit. The
indicator fell from about 0.202 to 0.177 at 200 µm and 0.176 at 400 µm, above the 0.01
target. The extra 200 µm of line gave a phase delay of 1.6716, 1.6721, 1.6728 and 1.6735
ps across the four meshes. The absolute change in complex S11 on the last step was
0.00019 and 0.00034 respectively, larger than on either earlier step. Treat reflections
as mesh sensitive.

With ``--amr-steps 6``, both line indicators fell to about 0.141. The phase delay
reached 1.6745 ps at step four and 1.6718 ps at step six. The short line's S11 passed
close to zero at step five. Its magnitude went from -68.8 to -103.8 to -70.5 dB over the
last three steps. The last absolute changes in complex S11 were 0.00031 at 200 µm and
0.00060 at 400 µm. The small delay variation does not establish convergence of the
reflections.

Load the 1 µm edge and 0.7 µm launch sweep with
``s_parameters_model("cpw_local_palace")``. At 8 GHz the extra 200 µm gives 1.672 ps of
delay. Tightening the targets to 0.5 and 0.35 µm gives 1.669 ps. S11 on the short line
passes close to zero and changes phase by nearly 180 degrees between the last two
meshes. Use complex differences when comparing weak reflections.

Magnetic walls close the box so the launch faces do not absorb the CPW field. The two 50
ohm ports span the slots over the last 5 µm at each end. Compare the phase of S21
between the 200 and 400 µm coupons to check the delay of the extra 200 µm. Keep the same
port orientation and normalization in both runs. The finite grounds and launches can
affect the absolute phase. Doubling the ground margin to 200 µm changes the through
phase by at most 0.008 degrees. Increasing only the vacuum height from 300 to 450 µm
changes it by at most 0.002 degrees. Both comparisons include remeshing.

The stored grid omits 300 µm and 5 and 7 GHz. At the nine independent test points,
complex S interpolation differs from direct solves by at most 0.00090 per entry. It adds
up to 0.0078 dB of apparent through loss. Do not interpret that loss as dissipation. The
dataset provenance records the mesh, box and interpolation comparisons under
``validation.studies``, including a finer mesh at 300 µm.

For a full-wave dataset, copy ``meander_inductor.py`` and use the shared
``_driven.Recipe`` and ``_driven.run_cli`` helpers. Supply your geometry grid,
frequencies in Hz and port names in matrix order. The ``prepare`` function builds and
meshes a driven simulation, sets an independent excitation at each port, writes the
config, and returns the simulation. Record the reference impedances, reference planes
and materials in the recipe provenance.

The helper runs the complete frequency sweep once per geometry, retains all complex
matrix entries and resumes completed solves. Geometry shards retain the full frequency
axis. Missing ports, frequencies or failed solves cannot be merged into a complete
dataset. Passivity and optional reciprocity checks apply to any number of ports. These
checks do not replace mesh refinement or held-out interpolation checks. For
nonreciprocal media, set ``reciprocal=False`` in the recipe.

Load the results with ``s_parameters_model(path, **variants)``. The returned SAX model
interpolates frequency and continuous geometry axes together and returns NaN outside the
stored domain. Select discrete variants when loading. Complex linear interpolation can
introduce apparent loss between sample points, so check withheld frequencies near
resonances before choosing the frequency spacing.

For a weakly coupled qubit, ``s_parameters_model(path, interpolation="admittance")``
interpolates normalized admittance and converts back to scattering at the original
reference planes. With fixed positive real port impedances, this preserves losslessness
between lossless samples and retains physical dissipation in lossy samples. It avoids
the artificial damping that complex S interpolation can introduce after internal ports
are connected to a junction. Admittance must be finite and smooth throughout each cell.
Check independent frequencies and loaded resonances before choosing this representation,
since an admittance pole between samples can still invalidate interpolation.

Connect every internal junction terminal explicitly when building the SAX circuit. For
two ground-referenced arm terminals, connect them to the two ports of
``qpdk.models.junction.josephson_junction`` and expose only the readout terminal. Its
critical current and bias set the operating-point Josephson inductance. Set its
capacitance to the additional junction capacitance and choose its shunt resistance
explicitly. The FEM network already contains the arm fields. Omitting an internal port
applies a matched load and changes the circuit's damping.

The unimon's half-flux operating point has a negative Josephson curvature
:cite:`hyyppaUnimonQubit2022`. Represent a signed small-signal inductance with a
floating ``lc_resonator`` branch. Keep ``grounded=False`` fixed inside a branch factory
and expose numeric inductance and capacitance settings to SAX. The full circuit must
still have a stable operating point. The zero-voltage current-biased
``josephson_junction`` model selects the positive-curvature branch and should not be
given a negative critical current to mimic this bias.

Qubit capacitance boundaries
============================

The stored double-pad transmon matrix describes two floating islands and a finite
coplanar ground frame. The flipmon matrix describes three unbonded electrodes between
two silicon chips. Its ideal-bond reduction preserves capacitance but omits finite-bump
fields. Neither table includes a readout coupler. Their independent mesh, element-order,
domain and off-grid references are stored in the Parquet provenance, under
``Dataset(name).metadata.provenance["validation"]``.

``double_pad_readout.py`` and ``xmon_readout.py`` define new local coupling experiments.
They keep the qubit and a separate coupling paddle, ending at the paddle's CPW pin. They
vary the qubit geometry, coupling gap and paddle length. The bundled
``xmon_readout_palace`` table contains 270 native Palace geometries. It passes 15
independent mesh, element-order and domain comparisons at five geometries, plus 135
direct-solve reference comparisons covering all 80 interpolation cells and both ends of
every axis. Matrix entries, ground capacitances and qubit charge capacitances with
grounded and floating readout are checked separately at 2 percent plus 0.01 fF. The
direct matrices, settings, sources and checks are embedded in its Parquet metadata. The
735-point double-pad candidate still awaits complete production and interpolation
checks. The full local Maxwell matrix includes both coupling and capacitances to ground.
The distributed readout line starts outside this boundary, so its capacitance is counted
once. A full-resonator electrostatic coupon cannot replace this local block.

The Xmon dataset models an equipotential island and paddle on silicon. It omits
distributed arm modes and the junction, which the circuit supplies separately. For
example, ``junction_model("xmon_readout_palace", junction=("island", None),
inductance=12e-9, exposed_ports=("readout",))`` keeps the island internal and exposes
only the physical paddle pin. The inductance is an explicit operating-point input.

The double-pad grid includes the default assembly's 394 um paddle and 35 um coupling
gap. Its nominal point is explicit rather than inferred from the middle grid coordinate.
Pocket clearance is sampled more densely below 200 um, where initial held-out checks
found the largest paddle-to-ground errors.

The ``xmon_readout`` layout cell exposes only the paddle's ``readout`` pin. Its SAX
adapter retains the full local matrix and closes the internal island through a
linearized junction. Connect this pin directly to the distributed readout line, without
an extra coupling capacitor. Set ``inductance_nh`` in nH and ``junction_capacitance_ff``
in fF on the layout to specify the junction. The dataset omits the junction metal and
distributed line and package fields. This model predicts the harmonic response, not the
nonlinear transition spectrum.

GDSFactory+ can simulate this block as a branch of a readout circuit. Standalone
reflection sweeps also require a GFP runtime and Python SDK with one-port SAX support.
Older versions reject the single ``readout`` pin during simulation preflight.

Once a local dataset has passed numerical validation, ``junction_model`` can keep its
qubit electrodes internal and expose just the readout pin:

.. code-block:: python

    from qpdk.models.datasets import junction_model

    model = junction_model(
        "build/datasets/double_pad_readout_palace",
        junction=("left_pad", "right_pad"),
        inductance=10e-9,
        junction_capacitance=2e-15,
        exposed_ports=("readout",),
    )

Internal electrodes have zero injected current. They are not omitted SAX ports with
implicit matched loads. For an Xmon, the four arms share one island potential, and
``junction=("island", None)`` connects the junction to reference ground. These are
small-signal Josephson inductances, not nonlinear qubit transition models. Josephson
energy, operating flux and additional junction capacitance remain explicit circuit
inputs. The nonlinear Hamiltonian uses the same capacitance network with the chosen
physical boundary conditions :cite:`voolIntroductionQuantumElectromagnetic2017`.

Fluxonium and unimon need additional inductive and distributed validation. A connected
fluxonium meander is a DC short in an electrostatic solve; assigning separate pad
potentials requires an explicit cut or a distributed winding model. A unimon's grounded
CPW arms have a position-dependent mode voltage, so a static total capacitance cannot
determine its charging energy or coupling by itself
:cite:`hyyppaUnimonQubit2022,tuohinoMultimodePhysicsUnimon2024`. The qubit and readout
reference planes, arm modes and film inductance must agree before such a model is
registered for layout or schematic simulation.

Bare Xmon
---------

The default ``xmon_transmon`` cell uses the qualified ``xmon_palace`` table. Its four
arm ports share one island capacitance and one explicit grounded junction. Arm lengths
scale uniformly from (160, 120, 160, 120) um, while widths remain (30, 20, 30, 20) um.
The table covers arm scales from 0.8 to 1.2 and etched gaps from 8 to 12 um. Unsupported
shapes return NaN. Unused arm ports need explicit open terminations in SAX circuits.

The table contains 25 production geometries, mesh, order and domain controls at four
anchors, and 20 held-out solves covering every interpolation cell and both faces of each
axis. Their raw matrices, diagnostics, source fingerprints and geometry checks are
embedded in the Parquet metadata. The recipe is ``qpdk/models/datasets/recipes/xmon.py``
and the verifier is ``python -m qpdk.models.datasets.recipes.curate_xmon``. This is a
bare island within a finite ground frame. Readout paddles, distributed arms, packaging
and nonlinear transition frequencies remain outside the model.

For the lumped LC model with a user-supplied capacitance, call
``qpdk.models.qubit.xmon_transmon`` directly.

Dataset API
===========

.. automodule:: qpdk.models.datasets

.. automodule:: qpdk.models.datasets.metadata
    :members:

.. automodule:: qpdk.models.datasets.table
    :members:

.. automodule:: qpdk.models.datasets.generate
    :members:

.. automodule:: qpdk.models.datasets.store
    :members:

.. automodule:: qpdk.models.datasets.interpolation
    :members:

.. automodule:: qpdk.models.datasets.capacitance
    :members:

.. automodule:: qpdk.models.datasets.models
    :members:

************
 References
************

.. bibliography::
    :filter: docname in docnames
