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

A model can combine a distributed circuit with loads extracted at a fixed geometry.
Changing the circuit length then leaves the loads unchanged. Check the extraction
geometry before applying the model to a new layout.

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

A finite element sweep samples a component over a grid of geometries and, for driven
simulations, frequencies. A circuit model can then interpolate the stored results
without running a field solver. See :doc:`notebooks/fem_dataset_lookup` for a worked
example.

Storage and lookup
==================

Install the ``models`` extra for lookup. The package ships Parquet files under
``qpdk/models/datasets/data/``. In a source checkout, fetch them with ``git lfs pull
--include="qpdk/models/datasets/data/**"``. The ``delta`` extra also supports local or
cloud Delta Lake tables. Open these with ``delta=True``. Pass credentials via
``storage_options`` and use ``version`` to pin a snapshot.

Open a bundled dataset by name or pass a local directory to ``Dataset``. Read
``dataset.metadata`` for the axes, units, terminal order, quantities and provenance. Use
``dataset.scan()`` to select rows lazily without validation. Accessing ``dataset.table``
loads the full table and validates it against the metadata.

Use ``dataset.describe()`` to inspect the sampled ranges, units, discrete variants,
terminal order and run status counts. It reports validated intervals separately from
sampled ranges. ``dataset.validation_report()`` summarizes the validation metadata. Its
``passed`` field is ``None`` unless the report explicitly records an overall pass or
failure. A successful subcheck alone leaves the overall result unknown.

Circuit models
==============

Use ``capacitance_model`` to turn a Maxwell capacitance matrix into a lumped SAX model
including capacitances to ground. Use ``s_parameters_model`` for a complex scattering
matrix. Check the port order, reference impedances and reference planes before
connecting the model to a circuit.

Select discrete variants when you create the model. The resulting JAX function
interpolates continuous geometry parameters and returns NaN outside the sampled range.
For driven results, frequency ``f`` in Hz is another interpolation axis. Linear
interpolation of complex S-parameters can introduce apparent loss between samples. The
``interpolation="admittance"`` option works best where admittance is smooth and finite.
Check for poles between samples.

Sweep generation
================

The standalone scripts in ``qpdk/models/datasets/recipes/`` define the geometry grid,
materials, solver settings and output quantities. Run a recipe from a source checkout
with ``uv run --script`` and use ``--help`` to see its options. Keep the work directory
so you can inspect solver logs and reuse matching completed solves.

For driven sweeps, the shared ``_driven.Recipe`` and ``_driven.run_cli`` helpers run the
frequency sweep for each geometry. Excite each port independently and record port names
in matrix order. To distribute a sweep, split the geometry grid into shards and keep all
frequencies together. Give each worker separate work and output directories. The merge
checks coverage and provenance.

Validation
==========

Table validation checks the records against their metadata. A complete grid and small
solver residuals alone cannot establish the accuracy of a circuit prediction. Check
passivity and, for reciprocal devices, reciprocity at the sampled frequencies.

Refine the mesh and enlarge the simulation domain separately. Compare the quantity you
plan to use at each step. For weak signals, compare complex amplitudes as well as
magnitudes in dB. Test interpolation against independent solves between grid points,
especially near resonances. Record these checks in the dataset provenance. Before using
a result, check the scope of any validation report in ``dataset.metadata.provenance``.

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
