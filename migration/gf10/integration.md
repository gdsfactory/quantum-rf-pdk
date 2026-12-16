# gdsfactory 10 integration checks

The root `qpdk` package targets gdsfactory 10 directly. Run the automated integration file from this directory against
the root project:

```sh
cd migration/gf10
uv run --project ../.. --locked --python 3.13 --extra models --extra fem pytest test_integration.py -q
```

`test_integration.py` checks public `qpdk` exports (`PDK`, `LAYER`, `cells.straight`, `tech.cpw`), the `qpdk` prefix,
PDK cell and cross-section discovery, GDS export and readback with electrical ports, and GDS geometry for the CPW trace,
both etch slots and the intended gap at default and custom dimensions. It does not run GDSFactory+ or any solver.

## Upcoming integration gates

These checks need external tools or full-scope runs outside the migration pytest job. Pass them before treating the
direct gdsfactory 10 root package as complete.

### GDSFactory+ checks

Static indexing can be checked from the repository root with the bundled CLI:

```sh
build/gfp-vsix/bin/gfp index --module qpdk --factories
```

Expect `qpdk.PDK` and `qpdk.cells.waveguides.straight` among the indexed names. This checks static indexing only, not
the running extension, project server or simulation.

By hand, in a clean gdsfactory 10 environment open the project in VS Code with the GDSFactory+ extension. Confirm `qpdk`
appears in the sidebar and that `straight` generates a layout with `o1` and `o2` ports on `M1_DRAW` 1/0, `M1_ETCH` 1/1
and `WG` 102/0. Edit and save a schematic using the cells, materialize its layout, and check the 3D view, layer stack
and schematic model bindings. Record extension, SDK, Python and gdsfactory 10 versions.

### FEM solver checks

The automated test checks masks and ports from GDS readback only. By hand, export a CPW layout and run positive
conductor conversion (`SIM_AREA - (M1_ETCH - M1_DRAW)`): confirm the 10 um trace survives, both 6 um slots remove metal,
and the stack places a zero-thickness PEC sheet with the intended substrate and vacuum. Place a lumped CPW port
(`s_width=10`, `gap_width=6`) on a straight lead, verify its sheet spans the gap and contacts trace and ground without
overlap (`verify_lumped_port_sheet`, `verify_port_connectivity`), and solve a driven or eigenmode example at two mesh
refinements. Compare S-parameters or eigenfrequencies with v9 under identical stack, port settings and reference
impedance, run affected notebooks and docs builds, and record solver versions and gaps such as missing stacks or
unsupported port contacts.

### Package, models and docs checks

CI job `test-gf10` builds the root wheel and runs a clean-environment import and export smoke test. Before the migration
is complete, run the full root test suite, model regression tests, notebook executions and both Sphinx documentation
builds against gdsfactory 10. GDSFactory+ and gsim remain unavailable until they support gdsfactory 10, so rerun their
jobs once they do.
