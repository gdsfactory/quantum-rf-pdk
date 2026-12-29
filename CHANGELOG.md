# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.4] - 2026-12-05

### Added

- Added the graphene JoFET cell, layer stack, design rules and LVS cases, Palace capacitance datasets, a compact model,
  and a gated JoFET switch branch sample with VACASK notebooks.
- Added a Dynamiqs dispersive readout notebook and a Palace driven-simulation notebook for a coupled CPW resonator.
- Added a junction-port helper and sheet check for Palace.
- Added qubit readout chip simulations in GDSFactory+ and checks of the QPDK SAX models through GDSFactory+ layout
  simulation.

### Changed

- SAX circuit netlists no longer include placement ports.
- Sped up the pad taper, meander, coupler, straight and hyperbolic lattice code paths.
- The docs kwasm viewer embeds the layer stack so 3D mode works, the models page hides float64 round-off in S-parameter
  plots, and the COMSOL CPW field map fills its corners.
- Bumped circulax to 0.2.7.

### Fixed

- The `qpdk` KLayout technology loads again. The `M1_DRAW`/`TOP_GATE` connection is now a three-layer spec, and
  `tech.lyt` is regenerated so it also carries the `TSV2` back-chip connection.
- `flipmon`, `flipmon_with_bbox` and `xmon_transmon` now bind their SAX models through their schematics, so they are
  registered in `PDK.models`. Both flipmon cells use the new `flipmon_cell` model, which exposes `outer_ring_outside`
  and terminates the inner island with its own capacitance to ground. Its defaults come from the
  `flipmon_unbonded_palace` dataset with an ideal bond. The generic `flipmon` and `flipmon_with_bbox` models are
  unchanged. **Breaking:** the `xmon_transmon` model exposes its four arm ports joined at the island instead of
  `o1`/`o2`.
- `double_pad_transmon_with_bbox` is now its own model instead of an alias of `double_pad_transmon`. Its defaults come
  from the `double_pad_transmon_palace` dataset at the cell's default geometry: 51.4 fF between the pads and 75.1 fF
  from each pad to ground, instead of 100 fF and no ground capacitance.
- Re-anchored the resonator test-chip schematic to the current resonator bounding box, kept sample schematic and YAML
  layouts in sync, and refreshed the resonator sample texture keys.
- Made CI tolerate transient 503s, cancel superseded runs on `main`, run the required coverage check on fork PRs and
  wait for the Pages artifact before deploying.

## [0.4.3] - 2026-11-07

### Added

- Added `bump_transition` (M1 to M2 CPW transition through a single indium bump, after the published indium transitions)
  and `indium_bump_array` cells, schematic symbols for both TSV and bump transitions, and a TSV flip-chip test-chip
  sample with both GDSFactory+ schematic views.
- Added the `SUBSTRATE` and `SUBSTRATE_TOP` die-footprint layers and `chip_edge(footprint_layer=...)`. The 3D preview
  draws the top chip's substrate and the `M2`, `MB` and `MB2` ground planes inside them, with translucent substrates.
- Added vortex-trapping neck terminations and bulge resonator cells and models.
- Added the Josephson junction array cell, its chain model and the fluxonium array inductor.
- Added meander corner styles and `nanowire_resonator`.
- Added the ESR LC resonator cell and model.
- Added the Kollár hyperbolic lattice of edge resonators.
- Added superconducting TSV CPW transitions with backside metal and a Palace simulation workflow.
- Added a flip-chip sample chip routed through TSVs and indium bumps, and literature-based constant loss in the TSV and
  indium bump models.
- Added the vacuum-gap drum capacitor and drum LC resonator with a Palace capacitance dataset.
- Added the `COUPLING` intent layer, a flux-driven CPW JPA layout example and a design-rule guide.

### Changed

- The PDK default layer stack is now an approximate 3D mask preview. Simulation code must pass `qpdk.tech.LAYER_STACK`,
  `LAYER_STACK_FLIP_CHIP` or `LAYER_STACK_GATEMON` explicitly instead of relying on the active PDK's default.
- Referenced the gdsfactory LayerViews JSON Schema from `layers.yaml`.
- Grouped the DRC rule table by layer with layer swatches and added a Process landing page for the layer stack and
  design rules.
- Linked type annotations and KLayout types in the API docs to their upstream documentation.
- Expanded the NetKet notebook to build Hamiltonians from layouts, and gave the Samples page static and dynamic views
  with categories.

### Fixed

- Fixed the CPW Qucs-S comparison to use 50 Ω ports and the Qucs substrate.
- Used the α = −E_C convention and fixed the sign of `dispersive_shift`.
- Required `kwasm>=0.3.3` so the Dynamic docs viewer renders.
- Fixed the Update Badges workflow startup failure and made Codecov coverage statuses informational.
- Removed the unused imports and variables CodeQL flagged.

## [0.4.2] - 2026-10-27

### Added

- Added gatemon cells, analytical and FEM-backed models, and a declarative test-chip example.
- Added coupling-pad, planar readout, and meander ground-capacitance datasets and models, plus full-wave meander
  simulation recipes.
- Added schematic symbols for the remaining device cells.
- Added software citation metadata and Zenodo release integration.
- Added OpenVAF-Reloaded linting for Verilog-A models.

### Changed

- Grouped the PCells documentation by component tags and embedded layer properties in the layout viewer.
- Registered circuit models from component declarations and aligned schematic and layout ports.
- Updated Palace test coverage and parallelized independent CI setup steps.

### Fixed

- Fixed GDSFactory+ layer-stack loading and paired the test binary with the installed SDK.
- Used the SAX reference impedance for junction models.
- Kept gatemon models finite at an open junction and differentiable at zero transmission.

## [0.4.1] - 2026-10-15

### Added

- Added an FEM dataset format with JAX grid-lookup models, Delta Lake and object-store result stores, dataset generation
  recipes and a notebook walkthrough, along with Palace CPW coupling datasets and SAX lookup models (the new `delta` and
  `palace` extras).
- Added COMSOL sheet simulations and solved CPW resonator and transmon notebooks, with a new `comsol` extra.
- Added an Elmer interdigital-capacitor capacitance notebook.
- Added a JAX backend notebook comparing CPU, CUDA and Apple Silicon.
- Added MATLAB examples for consuming SAX models from the RF Toolbox, electrostatic FEM of an interdigital capacitor
  with the PDE Toolbox, and the Optimization, Statistics, Global Optimization and Parallel Computing toolboxes.
- Added schematic symbol artwork for GDSFactory+.
- Added Typst concept figures explaining microwave models, readout and fabrication variation.
- Added dark renders for plot-directive figures and svgbob diagrams.
- Added `llms.txt` to the documentation site with sphinx-llm.
- Added `qpdk` and `qpdk-dark` sequential colormaps as the default plotting colormaps.
- Added a picture gallery to the Samples page and redesigned the notebooks page with sphinx-design cards.
- Added PEP 723 inline script metadata to notebook sources.
- Added a Touchstone reader and writer that does not depend on scikit-rf.

### Changed

- Aligned cell SAX model ports with their layouts. Fluxonium models now use `left_pad` and `right_pad`, Josephson
  junctions use `left_wide` and `right_wide`, and coupled Unimons use `coupling_o3`. `double_pad_transmon_with_bbox` now
  shares the `double_pad_transmon` model and its pad ports.
- Derived PDK models and aliases from schematic declarations and read schematic metadata from the cell factory registry.
- Replaced numpy with JAX in tests and notebooks where possible.
- Organized the tests into subfolders by tool.
- Installed the GDSFactory+ v2 SDK from PyPI instead of the VS Code extension.
- Read simulation notebook stack parameters from the `LayerStack`.
- Set units and descriptive scripts upright in math mode and in the Typst figures.
- Showed the source tag or commit hash on the PDF cover and hid the noise that only affects PDF builds.

### Fixed

- Kept taper and launcher SAX models JAX-jittable, fixed the analytical airbridge network and the quarter-wave resonator
  termination contract, and passed the meander wire gap to the SAX model.
- Fixed the unimon Hamiltonian phase operator.
- Fixed the GDSFactory+ 3D view by spelling derived-layer boolean operations as `not`.
- Fixed Codecov reporting 0% coverage.
- Fixed README links to the contributing guide.
- Kept bibliography names as UTF-8 so citation labels abbreviate.
- Hid notebook folders from the GDSFactory+ sidebar.
- Made the HFSS notebooks survive a headless AEDT session.
- Put `quarter_wave_resonator_coupled` `resonator_o1` bottom-left in the schematic.

## [0.4.0] - 2026-09-18

### Added

- Added schematic-symbol capability to cells.
- Added Static/Dynamic layout viewer tabs to the cells page, served through the kwasm viewer.
- Added a Circulax transmon optimization notebook with harmonic-balance and transient analysis.
- Added `llms.txt` to the documentation site per llmstxt.org.
- Added Python 3.14 to the test matrix and Codecov upload of coverage and test results.

### Changed

- Built the PDF documentation with Typst (typsphinx) instead of LaTeX, and made PDF build failures fail CI.
- Modernized chip-level schematics and simulation for GDSFactory+ v2.
- Updated `gdsfactory` to `~=9.51.0`.
- Bounded the caches in models to prevent unbounded memory growth during sweeps.

### Removed

- Removed the `doroutes` dependency and the A\* routing strategies.

### Fixed

- Preserved RF resonances in recursive SAX simulations.
- Removed the silent gap fallback in the CPW coupling capacitance model.
- Fixed `JosephsonJunction` layer thickness units and added a `LAYER_STACK` thickness range test.
- Fixed the `snspd` cell to honour `port_type` and validate `num_meanders`.
- Made `lumped_element_resonator` port types consistent with the rest of the PDK.
- Fixed the unimon `meander_radius` metadata fallback and forwarded `cross_section` to the nxn junction in `tee`.
- Fixed Q3D assigning PEC to all renamed objects including the substrate.
- Fixed the resonator test chip schematic simulation.

## [0.3.8] - 2026-05-21

### Added

- Added a MATLAB integration notebook demonstrating `qpdk` usage from MATLAB.
- Added a PCells gallery section to the cells page with clickable card thumbnails.
- Added dielectric loss tangent to the CPW models.
- Added HFSS field plots and improved Q2D geometry visualization.
- Added SBOM generation to the release workflow and a `lychee` link-checking pre-commit hook.

### Changed

- Updated branding to QPDK across the codebase, with a new documentation theme and logo.
- Enabled `sbend="bend_s"` in `route_bundle` strategies.
- Updated `gdsfactory` to `~=9.43.0`, `gplugins` to `~=2.1.0`, and `doroutes` to `~=0.6.0`.
- Matched matplotlib figure fonts to the Sphinx theme and used Fira Math for math rendering.
- Added fzf caching and background loading to component selection.

### Fixed

- Fixed the "Edit on GitHub" links for notebook pages pointing to the wrong path.
- Fixed Sphinx image paths programmatically in `conf.py`.
- Resolved pyright errors and the `jnp.clip` `a_min` TypeError.
- Avoided an artifact name collision in the docs deployment job.

## [0.3.7] - 2026-04-28

### Added

- Added a DRC workflow and DRC configuration.
- Implemented model regression tests for SAX S-parameter models.
- Added metric badges, an auto-label workflow, and labeler coverage for all repository labels.
- Added a test for GDSFactory+ integration.

### Changed

- Centralized the pre-commit hooks and standardized the project configuration.
- Migrated CI to the centralized reusable PDK workflows and reduced the Makefile to a thin shim for `just`.
- Refactored the documentation index and expanded the README with a component gallery and test chip images.
- Lazy-loaded the `sample_functions` dictionary in `qpdk/__init__.py`.

### Fixed

- Fixed the meander inductor monotonicity test tolerance.
- Improved `install-tech` output and fixed its symlink logic.
- Fixed deprecated `jnp.clip` arguments and suppressed third-party warnings.
- Fixed math rendering in the API docs for `sax` re-exported functions.
- Removed the `virtual` flag from `launcher_top` in the qubit test chip YAML.

## [0.3.6] - 2026-04-14

### Fixed

- Initial pre-commit hook fixes.
- Resolved circular imports and implemented lazy-loading for model dependencies.
- Fixed import redundancy issues ("Module is imported with 'import' and 'import from'").

### Added

- Added fluxonium qubit layout with superinductor and Josephson junction.
- Introduced Monte Carlo CPW tolerance analysis for resonator simulations.
- Added component tags and improved svgbob ASCII art diagrams for docstrings.
- Enabled Google Colab support for notebooks.

### Changed

- Refactored waveguide models to use `sax[rf]`.
- Switched PyPI publishing to OIDC Trusted Publisher.

## [0.3.5] - 2026-03-29

### Added

- Implemented unimon qubit layout, SAX model, and Hamiltonian.
- Added `just show` command for interactive component visualization.
- Added lumped-element resonator with meander inductor.

### Fixed

- Fixed `M1_ETCH` overlap with `M1_DRAW` in `half_circle_coupler`.
- Resolved LaTeX PDF documentation build warnings and errors.

### Changed

- Increased test coverage from 86% to 93%.
- Upgraded `pyrefly` to 0.58.0 for stricter type checking.

## [0.3.4] - 2026-03-25

### Added

- Added pulse-level simulation notebook with JAX backend via `qutip-qip`.
- Introduced NetKet transmon qubit design notebook.
- Added a component designer agent for quantum device visualization.

### Changed

- Removed `scikit-rf` dependency in favor of consolidated CPW models.
- Refactored resonator length optimization to utilize Optax and JAX.
- Migrated documentation from Jupyter Book to pure Sphinx.

## [0.3.3] - 2026-03-12

### Added

- Added HFSS simulation support via PyAEDT and Q2D impedance extraction helpers.
- Enabled collision checking for CPW route bundles.

### Changed

- Standardized logging using `gf.logger` across the library.
- Refactored AEDT simulation utilities into a class-based structure.

## [0.3.0] - 2026-03-09

### Added

- Replaced `scikit-rf` backend with JAX-native transmission line models.
- Added `pymablock` dispersive shift notebook and perturbation theory helpers.

### Changed

- Enhanced models for airbridge physics and SQUID junctions.
- Optimized cell layouts using `gf.pack`.
