# AI Agent Best Practices for QPDK

This is a Python-based superconducting microwave Process Design Kit (PDK) built on gdsfactory for designing quantum
devices and circuits. It provides components like transmons, resonators, couplers, and quantum layouts. Please follow
these guidelines when contributing:

## General Agent Behavior

Behavioral guidelines to reduce common LLM coding mistakes. Adapted from
[Andrej Karpathy's observations](https://x.com/karpathy/status/2015883857489522876) on LLM coding pitfalls
([source](https://raw.githubusercontent.com/multica-ai/andrej-karpathy-skills/main/CLAUDE.md)). These guidelines bias
toward caution over speed — for trivial tasks, use judgment.

### Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them — don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

### Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

### Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:

- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it — don't delete it.

When your changes create orphans:

- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: every changed line should trace directly to the user's request.

### Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:

- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:

```text
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Example for this PDK:

```text
1. Add new cell in qpdk/cells/ → verify: pre-commit hooks pass
2. Register in qpdk/cells/__init__.py → verify: component importable
3. Generate regression tests → verify: just test-gds passes
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

### Check the Boundary That Failed

For a bug fix, start with the issue's failing input and the entry point that exposed it. Where you can, show that the
same check fails before the fix and passes after it. When a failure recurs, record the smallest test or review rule that
would have caught it.

- **Layout to simulation.** Exercise the public path from a representative PCell through its netlist or FEM geometry to
  the consumer. For SAX, build and evaluate the circuit with `qpdk.models.models` and compare the circuit ports with the
  intended electrical ports. For a lumped FEM port, check the sheet against the extracted conductors, including the
  intended contact at each end and clearance from metal across the gap.
- **Physics comparisons.** Write down the sign convention, units, reference impedance, and material or solver settings
  that matter to the comparison. Match them on both sides before changing the model or its reference data. For a change
  to a formula, check an independent result such as exact diagonalization or a known limiting case.
- **Generated artifacts.** Open the generated output in the tool that reads it. Load a regenerated `.lyt` in KLayout and
  check its connectivity against the source. For docs viewer or renderer changes, exercise the affected 2D or 3D mode in
  a browser or inspect the rendered figure with the pinned fonts.
- **Required CI checks.** Trace artifact names and dependencies from producer to consumer. Check the reusable workflow's
  permission requirements and the exact check name in the `main` ruleset. Verify that the check is emitted for
  same-repository PRs, fork PRs, and the merge queue when the workflow applies to those events.

### Subagent review before a PR

We strongly recommend a subagent review before opening a pull request if your AI tool supports it. Give the subagent the
diff and the draft PR description or a short explanation of the change. Keep the review read-only.

Have the subagent read `.github/copilot-instructions.md`. For each changed file, have it apply every instruction file
under `.github/instructions/` with a matching `applyTo` glob. See the matching rules in
[GitHub's guide to path-specific instructions][copilot-path-instructions].

Ask the subagent to try to break the change. Have it trace the code through its callers and check the author's claims
against the implementation and test evidence. Ask it to look for edge cases the tests miss and flag any important claim
it can't verify. Each finding should name the file and line, describe what triggers the failure, and explain the impact.

If the PR changes a physical model or makes a scientific claim, have the subagent check the relevant primary literature.
Ask it to read the original derivations or results and check that their assumptions and range of validity apply. Have it
look for close prior work when the PR claims novelty and, where practical, check a changed prediction against an
independent result or a known limiting case. Ask it to cite the relevant sources and flag claims that go beyond what the
derivation, simulation, or measurement supports.

Check the findings and fix the issues you confirm before opening the PR.

## Writing Prose

Use the principles from [SciWrite](https://github.com/labarba/sciwrite) or a similar scientific writing guide when
drafting and reviewing comments, docstrings, documentation, and notebook prose. Lead with the main point, use direct
verbs and consistent technical terms, and cut words that add no information. Keep comments focused on the reason for a
choice. In docstrings and documentation, explain assumptions, units, and limits where they affect how readers use the
code or interpret results. Preserve the meaning and strength of technical claims when editing.

## Code Standards

### Required Before Each Commit

- **ALWAYS** run pre-commit hooks before committing any changes by using `uvx prek run --all-files`
- Pre-commit hooks will automatically run code formatting (ruff), linting, YAML formatting, and other quality checks
- All pre-commit hooks must pass before any changes can be committed

### Development Flow

- **Install dependencies**: `just install` (uses `uv sync --all-extras`)
- **Test**: `just test` (runs the default pytest suite in parallel with its test extras)
- **Test gdsfactory 10 migration suite**: from `migration/gf10`, run
  `uv run --project ../.. --locked --python 3.13 --extra models --extra fem pytest -q` (matches CI job `test-gf10`; use
  `pytest test_integration.py -q` from the same directory for the integration file)
- **Test GDS components**: `just test-gds` (runs only GDS regression tests in `tests/test_pdk.py`)
- **Regenerate GDS regression tests**: `just test-gds-force` (regenerates reference GDS files)
- **Test with fail-fast**: `just test-gds-fail-fast` (stops at first test failure for debugging)
- **Run pre-commit hooks**: `just run-pre` (runs all pre-commit hooks on all files)
- **Update pre-commit hooks**: `just update-pre` (updates pre-commit hooks to latest versions)
- **Build package**: `just build` (creates distribution packages)
- **Build documentation**: `just docs` (builds Sphinx documentation, this needs to succeed in order to be mergeable to
  main)

## Repository Structure

- `qpdk/`: Core Python package containing quantum device components and PDK configuration
- `qpdk/cells/`: Device cell, or gdsfactory component, definitions (transmons, resonators, couplers, etc.)
- `qpdk/models/`: S-parameter and circuit models for quantum RF components
- `qpdk/models/datasets/`: Dataset schema, storage and lookup. `data/` holds the Parquet datasets, `recipes/` the
  standalone Palace experiment scripts and their shared helpers
- `qpdk/symbols/`: Hand-drawn SVG schematic symbols attached to cells with `@gf.cell(symbol=...)`, checked by `svglint`
  and `tests/test_schematic.py`
- `qpdk/klayout/`: KLayout technology files and layer definitions
- `qpdk/tech.py`: Layer stack and main technology cross sections etc.
- `tests/`: Test suite using pytest
- `migration/gf10/`: gdsfactory 10 migration test suite and integration gates, run from that directory against the root
  project
- `docs/`: Documentation built with Sphinx
- `install_tech.py`: Script to symlink technology files to KLayout, rarely needed for AI agents

## Technology and Tools

- **Python versions**: Specified in `pyproject.toml` (currently >=3.12,\<3.15)
- **Package manager**: `uv` (preferred over pip/conda)
- **Main dependencies**: gdsfactory (==10.0.0rc3), a 10 prerelease pinned to a git revision in `[tool.uv.sources]` of
  `pyproject.toml`
- **Testing**: pytest with regression testing using `pytest_regressions`, hypothesis for property-based testing
- **Linting**: ruff for Python code formatting and linting, pyrefly for type checking
- **Layout tool**: KLayout for viewing and editing GDS layouts
- **Documentation**: Sphinx for building documentation, jupytext for notebook management
- **Simulation tools** (optional): sax, scqubits, jaxellip (install with `uv sync --extra models`). Palace also needs
  gsim, which still requires gdsfactory 9 and is unavailable in the root gdsfactory 10 environment until it supports
  gdsfactory 10; the `palace` dependency group stays empty until then. GDSFactory+ similarly remains unavailable until
  it supports gdsfactory 10.

## Git and Version Control

- **Git LFS Required**: This repository uses Git LFS (Large File Storage) for test data files. Install Git LFS before
  cloning or testing: <https://git-lfs.github.com/>
- **Binary files**: GDS and OAS files are tracked as binary in `.gitattributes` to prevent merge conflicts
- **Test data with LFS**: CSV files in `tests/models/data/` are stored with Git LFS (`filter=lfs diff=lfs merge=lfs`)
- **Datasets with LFS**: Parquet parts in `qpdk/models/datasets/data/*/` are stored with Git LFS and carry their own
  dataset metadata. Fetch only these with `git lfs pull --include="qpdk/models/datasets/data/**"`
- **Branching**: Work on feature branches, not directly on `main`. Pull requests are required for merging to `main`
- **Commit messages**: Write clear, concise commit messages. Use imperative mood (e.g., "Add component" not "Added
  component")

## CI/CD and Automation

### GitHub Actions Workflows

The repository uses several automated workflows:

- **test.yml**: Runs on every PR and push to main. Executes pre-commit hooks and the pytest test suite, including the
  gdsfactory 10 migration slice and wheel smoke test in `test-gf10`
- **pages.yml**: Builds HTML and PDF documentation, deploys to GitHub Pages on push to main
- **build.yml**: Builds Python package distribution files
- **release.yml**: Tags new versions on `main` and publishes releases to PyPI and GitHub

### Automated Checks

All PRs must pass:

1. Pre-commit hooks (linting, formatting, type checking, etc.)
1. Test suite, including regression tests and the applicable integration jobs
1. Documentation build (both HTML and PDF must build successfully)

### Release Process

1. Bump the version in `pyproject.toml` with `uv version` and update `qpdk/__init__.py` to match. Add the version's
   entry to `CHANGELOG.md` in the same change.
1. Merge the release PR to `main`. The release workflow creates the `v<version>` tag, publishes the package to PyPI, and
   publishes the GitHub release.

## Key Guidelines

1. **Follow quantum device design patterns**: This PDK is specifically for superconducting quantum circuits
1. **Maintain layer stack consistency**: All layer definitions must match between `qpdk/layers.yaml` and `qpdk/tech.py`
1. **Keep the layer stack figure current**: When a level is added to, removed from, or changed in `LAYER_STACK`,
   `LAYER_STACK_FLIP_CHIP`, `LAYER_STACK_BACKSIDE`, `LAYER_STACK_FLIP_CHIP_BACKSIDE`, `get_gatemon_layer_stack()` or
   `get_jofet_layer_stack()` in `qpdk/tech.py`, or a new stack is added, update `docs/figures/layer-stack.yaml` (the
   figure's level data, checked against `qpdk.tech` by `tests/test_layer_stack_figure.py`), draw any new level in
   `docs/figures/layer-stack.typ`, and update the notes in `docs/layer_stack.md`. Colours and GDS numbers come from
   `qpdk/layers.yaml` automatically.
1. **Use regression testing**: New components should have regression tests for both settings and netlists, the files are
   generated automatically with `just test-gds-force`
1. **Prefer Justfile commands**: Use `just` commands instead of direct tool invocation if possible
1. **Write comprehensive tests**: Add tests for new functionality following existing patterns in `tests/`
1. **Document quantum-specific behavior**: Include docstrings explaining the quantum physics and device characteristics,
   ideally with citations. Use `:math:` notation for inline LaTeX math (avoid `$` or `$$`).
1. **Set non-variables upright in math**: Follow ISO 80000-2 — italic is for variables only, everything else is upright
   via `\text{}`. That means units (`\,\text{GHz}`, `\,\text{fF}`, `\,\text{µm}`) and any subscript or superscript that
   names a thing rather than an index (`E_\text{J}`, `C_\text{q}`, `\omega_\text{r}`, `Q_\text{ext}`,
   `\kappa_\text{Purcell}`). Numeric and mathematical indices stay italic (`S_{21}`, `T_1`, `f_{01}`, `\sum_k a_k`).
   Prefer `\text{}` over `\mathrm{}` or `\textrm{}`, and keep `\mathtt{}` for literal Python identifiers. This applies
   to every math carrier: `:math:` roles, `.. math::` directives, `$...$` and ```` ```{math} ```` blocks in notebooks,
   and matplotlib labels — the last need a raw string (`r"..."` / `rf"..."`), or `\text` becomes a tab character.
1. **Expose new components to PDK**: Import new all components from new files with the form `from ... import *` in
   `qpdk/cells/__init__.py`
1. **Use predefined layers**: Prefer predefined layers from the `LAYER` enumerable in `qpdk/tech.py`. An agent rarely
   needs to create a new layer.
1. **Use centralized physical constants**: Prefer using physical constants (like `e`, `h`, `Φ_0`, `ε_0`) from
   `qpdk/models/constants.py` instead of defining them locally.
1. **Use the centralized logger**: ALWAYS prefer using the fancy `qpdk.logger` instead of raw `print` statements for
   reporting information, warnings, or errors. Import it as `from qpdk import logger`.
1. **Use JAX for analytical models**: When implementing analytical models for S-parameters, prefer using JAX-compatible
   functions (e.g., `jnp` instead of `np`, `jaxellip` for elliptic integrals) and enable JIT compilation with
   `@partial(jax.jit, inline=True)` for helper functions.
1. **Prefer JAX over numpy**: Outside the models too, reach for `jax.numpy` (`jnp`) or `jax.*` instead of `numpy` in
   tests, notebooks, and any code that already depends on jax. Keep `numpy` only where JAX has no equivalent or would
   break things: `qpdk/` code that must import without jax (it is not a core dependency), `np.testing`, file I/O
   (`np.loadtxt`, `np.savetxt`, `np.load`), `np.random.default_rng`, in-place array mutation, and arrays handed to tools
   that need real numpy (MATLAB, HFSS, COMSOL, scqubits, netket).
1. **Keep SAX models jittable**: S-parameter (SAX) models must always support JAX JIT compilation. Avoid Python features
   that break jitting, e.g. control flow that depends on traced values (`if`/`for`/`while` on array values), in-place
   array mutation, or data-dependent shapes. Use `jnp` operations and `jax.lax` control flow (`lax.cond`, `lax.scan`,
   `lax.fori_loop`) instead, and double-check that the finished model actually jits.
1. **Expect SAX settings as arrays**: SAX circuits (and the GDSFactory+ simulation pane) pass every numeric instance
   setting to a model as a JAX float array, so `npoints=10` arrives as `Array(10.)`. Python that needs a plain number,
   such as `range(npoints)`, list indexing, or a segment count, then fails with "Only integer scalar arrays can be
   converted to a scalar index". Convert structural settings with `int(...)` before use (see `taper_cross_section`).
   Validation must not be skipped for arrays (`isinstance(x, int | float)` is false for them); skip it only for traced
   values (`isinstance(x, jax.core.Tracer)`). Test the model with its numeric defaults wrapped in
   `jnp.asarray(float(...))`.
1. **Manage bibliography entries cleanly**: When editing the `bibliography.bib` file, ensure that if a reference
   contains a valid `doi` field, it should **not** include a `url` or `urldate` field to avoid redundant citation
   information.
1. **Python imports**: Place imports at the top of the file, not inside functions, unless the dependency is missing from
   `pyproject.toml` or is exceptionally heavy without lazy loading.
1. **Keep the fork guide current**: `docs/customizing.md` tells downstream forks where QPDK hardcodes its identity, how
   cells and models are registered, and which paths conflict on an upstream merge. Update its identity table and
   ownership map when you add a new hardcoded `qpdk` name, change how `get_pdk()`, `qpdk/cells/__init__.py`, or the
   `models` catalog in `qpdk/models/__init__.py` register things, move the process definition or regression references,
   change the Git LFS or `binary` patterns in `.gitattributes`, or change how `release.yml` tags releases.
1. **Mark blocked Python upgrades**: When a newer Python feature would simplify the code but the minimum supported
   version in `pyproject.toml` rules it out, leave a marker instead of silently working around it. Use
   `# TODO(Python 3.X): <feature> - <what to change>`, keep it to one line (two at most), and let the adjacent code
   imply the rest. Then `rg "TODO\(Python"` lists the cleanups unlocked by a version bump.

## Testing Guidelines

- **Component tests**: Each new component should be added to the cell registry with `@gf.cell` and categorized with
  `tags`.
- **Netlist validation**: Components must generate valid netlists that can be round-tripped (component -> netlist ->
  component). This is tested by `test_netlists` in `tests/test_pdk.py`.
- **Model tests**: New models should have unit tests in `tests/models/` verifying their behavior, passivity, and
  reciprocity. Public SAX models are registered by re-exporting them in `qpdk/models/__init__.py` and listing them in
  `__all__`; `qpdk.models.models` is the public catalog, checked by `tests/test_model_registration.py`. Keep model port
  names aligned with the non-placement layout ports; `tests/test_schematic.py` checks the contract for listed cells.
- **Prefer using the `hypothesis` library**: Use the `hypothesis` library to generate tests with generic arguments with
  appropriate types. Note the following gotchas when using `hypothesis`:
  - **Do NOT use `@staticmethod`**: When using the `@given` decorator from Hypothesis, do not add `@staticmethod` to the
    test function. Hypothesis inspects the `__code__` attribute of the decorated function during test collection, which
    causes `AttributeError` on staticmethod descriptors.
  - **Handle JAX JIT compilation overhead**: When testing JAX JIT-compiled functions with Hypothesis, the first run
    incurs a compilation overhead which often causes `DeadlineExceeded` errors. Add `@settings(deadline=None)` to
    Hypothesis `@given` tests that call JIT-compiled code to prevent flaky tests.

## Creating New Components

When adding new quantum device components:

1. Define the component in `qpdk/cells/`
1. Categorize the component using the `tags` parameter in the `@gf.cell` decorator (e.g.,
   `@gf.cell(tags=("qubits", "transmons"))`). The docs PCells page groups cells by these tags using the `SECTIONS` list
   in `.github/write_cells.py`, so use at least one tag that names a section there.
1. Add it to the `cells` registry in `qpdk/cells/__init__.py`, with `from ... import *`
1. Create appropriate layer assignments using the defined `LAYER` enum from `qpdk/tech.py`
1. Add regression tests following the existing parametrized test pattern, generated by running `just test-gds-force`
   multiple times
1. If it has a compact model, add it under `qpdk/models/`, expose it through the `qpdk.models.models` catalog, and keep
   its port names aligned with the layout's non-placement ports
1. Ensure the component works with the netlist extraction system
1. Document the quantum device physics and design parameters

## Schematic Symbols

Cells can carry a GDSFactory+ / Mosaic schematic symbol, and its artwork is hand drawn. Add `qpdk/symbols/<name>.svg`
and attach it with `@gf.cell(symbol="symbols/<name>.svg")`. `tests/test_schematic.py` checks the geometry below and the
`svglint` pre-commit hook (`.github/.svglintrc.mjs`) checks the ink rules, so a malformed symbol fails instead of
quietly rendering as an empty box. The models page in `.github/write_models.py` shows the artwork next to a SAX model
when the model function has a `symbol` (or `model_symbol`) attribute, when a native `@gf.model(symbol=..., cells=[...])`
declaration names it, or when a cell with the same name declares the symbol.

- **Canvas**: 100 units per grid cell, viewBox starting at `0 0` with the root `width` and `height` matching it. The
  symbol's non-placement ports must match the layout's port names, edges and clockwise order;
  `gf.validate_layout_vs_symbol_port_order` enforces this for every cell that declares a symbol. Two ports on the left
  and one on the right is `100x300`, not a square.
- **Native port anchors**: each non-placement port is a `<line class="port" data-name="<port>">` whose first endpoint
  sits on the canvas edge where the layout port lands and whose second endpoint points outward along the edge normal.
  Start or end a lead path exactly on every anchor; the tests check that anchors lie on the correct edge and that a lead
  endpoint meets each one. Do not guess slot positions; follow the layout ports.
- **Placement markers stay out**: `port_type="placement"` says where a neighbour goes, so it never becomes a schematic
  port or gets an anchor. Cells that only have placement ports (unimon, tsv, indium bump) get artwork with no ports at
  all.
- **Ink**: one `<style>` block as the first child, `.s` for strokes (`fill:none`, `stroke:#3c3c3c`, width 4, round caps
  and joins), `.f` for a 25 percent fill, `.t` for 18px bold labels, and all three flipped to `#cccccc` inside
  `@media (prefers-color-scheme:dark)` for the editor's dark canvas. Never set `color-scheme`, a background, or inline
  ink attributes; the root `<svg>` carries only `xmlns`, `viewBox`, `width` and `height`. The `svglint` hook enforces
  this.
- **Vocabulary**: a waveguide is a stroke, or a rounded rect when it is a distributed section. A capacitor is two
  plates, an interdigital capacitor is two combs with interleaved teeth. A Josephson junction is a cross drawn over the
  conductor, a SQUID is a loop carrying one cross per junction, a qubit is its island shape with a cross at the
  junction, and a resonator names its length (`λ/4`, `λ/2`) in `.t`. When the layout has a recognisable silhouette,
  follow it: the XMON as a cross of arms, the half circle coupler as an arc hugging the meander it couples to.
- **Leads have to land**: a stroke that stops short of a port reads as a broken connection, and the tests only see the
  canvas edge and path endpoints, so check that the inner end of each lead meets the glyph as well.

## Models and Simulation

The `qpdk/models/` directory contains S-parameter and circuit models for quantum RF components:

- **Models available**: Resonators, couplers, waveguides, generic components
- **Simulation frameworks**: Uses `sax` for S-parameter simulations, `scqubits` for quantum circuit analysis
- **Media definitions**: `qpdk/models/cpw.py` defines coplanar waveguide (CPW) parameters
- **Installing simulation tools**: Run `uv sync --extra models` to install optional simulation dependencies
- **Model structure**: Each model typically provides functions that return S-parameters or network parameters as
  functions of frequency
- **Model registration**: SAX models are plain functions in `qpdk/models/`. Re-export each public model in
  `qpdk/models/__init__.py` and list it in `__all__`; the `models` catalog defined there collects every exported SAX
  model without constructing layout geometry, and `qpdk.models.models` exposes it. Analytical helpers and classes stay
  out of the catalog. The catalog is not attached to cells: keep model port names aligned with the layout ports, and use
  the same name for a cell's compact model so netlist extraction finds it. There is no schematic metadata layer in
  gdsfactory 10.
- **Integration with components**: `qpdk.helper.get_circuit_netlist` treats a cell whose name matches a model key as a
  compact-model boundary; models without a layout cell are still usable directly.
- **Circuits from layout**: Build SAX circuits with `qpdk.helper.get_circuit_netlist`, which drops placement ports

### SAX Port Terminations

Omitting a model port from a SAX circuit applies a matched load, not an open circuit:

- Matched load: $Z\_\\text{L} = Z_0$ and $\\Gamma = 0$, so incident power is absorbed.
- Open circuit: $Z\_\\text{L} \\to \\infty$ and $\\Gamma = +1$.
- Short circuit: $Z\_\\text{L} = 0$ and $\\Gamma = -1$.

Do not leave a port disconnected when the model requires an open or short boundary. For a quarter-wave coupled
resonator, `resonator_o1` is open and `resonator_o2` is shorted. Prefer `quarter_wave_resonator_coupled`, which applies
the short internally, or connect an explicit short model.

### Example Model Usage

Models are typically used in notebooks and sample scripts (see `notebooks/` and `qpdk/samples/simulate_resonator.py`)
for examples of:

- Calculating resonator frequencies
- Simulating S-parameters for coupled systems
- Optimizing component parameters
- Comparing simulated results with measurements

## Notebooks and Samples

### Jupytext Workflow

- **Notebook source**: Notebook source files live in `notebooks/src/`. Python notebooks use `.py`; the MATLAB-kernel
  notebook uses `.m` (see `notebooks/src/matlab_integration.m`) and the Julia-kernel notebook uses `.jl` (see
  `notebooks/src/josephsoncircuits_twpa.jl`). The PEP 723 and Colab cells below apply to Python notebooks only

- **Conversion**: Run `just convert-notebooks` for the Python notebooks, or pass specific `.py`, `.m` or `.jl` sources
  to `./.github/convert-notebooks.sh` to update their `.ipynb` files.

- **Pre-commit hook**: Notebooks are automatically converted when `.py`, `.m` or `.jl` files in `notebooks/src/` are
  modified

- **Format**: Python and Julia notebooks use the "percent" format with `# %%` cell markers; MATLAB notebooks use `% %%`
  markers

- **Inline script metadata**: Each Python notebook source carries a PEP 723 `# /// script` block in a
  `# %% [raw] tags=["remove-cell"]` cell, so it can be run with `uv run --script`. Update its `dependencies` whenever
  the Colab install cell changes

- **Documentation**: The docs build copies the jupytext sources into `docs/notebooks/` and executes them. For notebooks
  listed in `docs/precalculated_notebooks.txt`, it copies the committed `.ipynb` with its outputs and skips execution.
  Update those outputs after changing a calculation they show.

- **Julia notebook**: `josephsoncircuits_twpa` runs on a Julia 1.12 kernel with the environment in
  `notebooks/data/josephsoncircuits_twpa/julia/`, and reaches QPDK through PythonCall using the checkout's `.venv`. The
  `test-julia` CI job executes it; the docs use its committed outputs. Re-execute it after changing the source

- **JAX benchmark notebook**: `jax_backend_comparison` loads Parquet records and renders its plots during documentation
  CI. Strip notebook outputs and keep raw machine measurements in `notebooks/data/jax_backend_comparison/*.parquet`,
  tracked with Git LFS. Each file is one typed nested machine record, including all repetitions, reference traces,
  workload settings, hardware, and package versions.

- **Recording benchmarks**: Run
  `uv run --extra models --with "jax[cuda12]" python -m qpdk.samples.benchmark_jax_backends notebooks/data/jax_backend_comparison/cuda.parquet`
  on CUDA hardware with `QPDK_REQUIRE_GPU=1`. The recorder checks precision and device, warms up JIT compilation, and
  synchronizes every timed evaluation. Use `QPDK_REQUIRE_MPS=1` for Apple Silicon after SAX allows the JAX 0.11 version
  required by `jax-mps` (gdsfactory/sax#133); do not override the dependency constraint. Changing only the analysis or
  styling does not require new hardware measurements.

### Samples Directory

- **Location**: `qpdk/samples/` contains example layout and simulation scripts
- **Purpose**: Demonstrates how to use PDK components to create complete designs
- **Examples include**:
  - Simple component demonstrations (`sample0.py` through `sample6.py`)
  - Resonator test chips (`resonator_test_chip.py`)
  - Filled test chips with multiple components (`filled_test_chip.py`)
  - Routing examples with airbridges (`route_with_airbridges.py`)
  - Simulation workflows (`simulate_resonator.py`)
- **Discovery and docs**: Public Python factories defined in modules under `qpdk/samples/` are discovered by
  `qpdk.get_sample_functions()`. A sample can also ship as a paired `.gsch` schematic and `.pic.yml` layout with no
  Python wrapper; the docs build loads the `.pic.yml` when no registered cell has that name. Add each sample's short
  name to `SAMPLE_SECTIONS` in `.github/write_cells.py` so the Samples page groups it instead of warning and placing it
  under "Other samples".
- **Testing**: Public sample factories are run by `tests/test_pdk.py::test_sample_generates`, and paired schematic
  samples are checked by the schematic parity and wiring tests; the `.gsch` and `.pic.yml` files must stay in sync.

### Creating New Notebooks or Samples

1. For notebooks: Create `.py` file in `notebooks/src/` using jupytext percent format with proper YAML header. Ensure
   the first code cell contains the Google Colab installation snippet with `tags=["hide-input", "hide-output"]` so it
   can be run online without cluttering the docs.

1. For notebooks: Directly after the jupytext header, add a [PEP 723](https://peps.python.org/pep-0723/) inline script
   metadata cell so the source runs standalone with `uv run --script notebooks/src/<name>.py`. Use a raw cell tagged
   `remove-cell`, and list the same packages as the Colab install cell:

   ```python
   # %% [raw] tags=["remove-cell"]
   # /// script
   # requires-python = ">=3.12,<3.15"
   # dependencies = [
   #   "qpdk[models] @ git+https://github.com/gdsfactory/quantum-rf-pdk.git",
   # ]
   # ///
   ```

   Keep it a raw cell, not a code cell: a code cell would have no execution count in the pre-executed notebooks, which
   fails the Elmer notebook check in CI. Keep it after the header, not before, or jupytext stops stripping the header.

1. For samples: Create `.py` file in `qpdk/samples/` following existing examples. New or substantively changed
   standalone Python scripts must start with a PEP 723 `# /// script` block (after an optional shebang), declaring
   `requires-python` consistent with the project's supported range and `dependencies` including the QPDK extras they
   use. This lets `uv run --script qpdk/samples/<name>.py` install the required environment. Library modules and
   `__init__.py` do not need script metadata.

1. Include docstrings and comments explaining the design and physics

1. Add citations where appropriate using Sphinx citation syntax

1. Test that the script runs without errors

1. For samples, add the short name to `SAMPLE_SECTIONS` in `.github/write_cells.py` so the Samples page groups it.
   `qpdk.get_sample_functions()` discovers public sample factories automatically, and paired `.gsch`/`.pic.yml`
   schematic samples need no Python wrapper.

1. **Update `docs/notebooks.rst`** when adding or removing notebooks — this page describes each notebook and categorizes
   it by simulation approach

## Pre-commit Hooks Details

The repository uses extensive pre-commit hooks Including, but not limited to:

- `ruff`: Python code formatting and linting
- `yamlfmt`: YAML file formatting
- `codespell`: Spell checking
- `nbstripout`: Jupyter notebook cleaning
- `actionlint`: GitHub Actions validation
- `uv-lock`: Lock file validation
- `openvaf-check-system`: Checks Verilog-A models with OpenVAF-Reloaded (`--dry-run --deny warnings`). Put `openvaf-r`
  on `PATH` or set `OPENVAF_R` to the executable path. CI installs a pinned upstream build.

## Common Pitfalls and Troubleshooting

### Git LFS Issues

**Problem**: Tests fail with "File not found" errors for CSV data files, or GDS files appear as text pointers

**Solution**: Install Git LFS and run `git lfs pull` to download large files

```bash
# Install Git LFS (varies by OS)
# Ubuntu/Debian:
sudo apt-get install git-lfs
# RHEL/Rocky
sudo dnf install git-lfs
# macOS:
brew install git-lfs

# Initialize and pull
git lfs install
git lfs pull
```

### Pre-commit Hooks Not Running

**Problem**: CI fails with formatting or linting errors

**Solution**: Always run pre-commit hooks before committing

```bash
just run-pre
# or
uvx prek run --all-files
```

### Layer Consistency Issues

**Problem**: Components render incorrectly in KLayout or documentation

**Solution**: Ensure layers are defined in both `qpdk/layers.yaml` AND `qpdk/tech.py`. Layer numbers and datatypes must
match exactly.

### Documentation Build Failures

**Problem**: `just docs` fails with import errors or missing cells

**Solution**:

1. Ensure all dependencies are installed: `just install`
1. Build through `just docs` (or `just docs-pdf`), which points `IPYTHONDIR` and `MPLCONFIGDIR` at the docs config in
   `build/docs-config`
1. Check that all components are properly registered in `qpdk/cells/__init__.py`
1. Check that public SAX models are re-exported in `qpdk/models/__init__.py` and listed in `__all__` so
   `qpdk.models.models` collects them
1. Verify that notebooks in `notebooks/src/` are valid Python files with correct jupytext format

### Regression Test Failures

**Problem**: GDS regression tests fail after making changes

**Solution**:

1. If changes are intentional, regenerate reference files: `just test-gds-force`
1. Review the diff to ensure changes are expected
1. Commit both code and updated reference files in `tests/gds_ref/`
1. Note: GDS reference files may change between gdsfactory versions

### Import Errors in Models

**Problem**: `ModuleNotFoundError` when importing simulation modules

**Solution**: Install optional model dependencies: `uv sync --extra models`

### Type Checking Errors

**Problem**: Pyrefly or mypy report type errors in pre-commit

**Solution**:

1. Review the specific error message
1. Add type hints where missing
1. Use `cast()` for type conversions only when absolutely necessary
1. Check `pyproject.toml` for any type checking configuration that may be ignoring specific errors
1. Pyrefly reads third-party types from `.venv`; run `uv sync --all-extras --group palace` first to match CI, then
   `uv run prek run pyrefly-check --all-files`

[copilot-path-instructions]: https://docs.github.com/en/copilot/how-tos/copilot-on-github/customize-copilot/add-custom-instructions/add-repository-instructions#creating-path-specific-custom-instructions
