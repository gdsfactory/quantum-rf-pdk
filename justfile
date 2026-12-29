set minimum-version := '1.55.0'
set default-list
set dotenv-load

pdk := env('pdk', 'qpdk')
cpus := num_cpus()

import 'tests/test.just'
import 'docs/docs.just'

# Download Git LFS data (FEM datasets and model test references)
[group('setup')]
[unix]
install-data:
    #!/usr/bin/env bash
    set -euo pipefail
    if ! git lfs version >/dev/null 2>&1; then
        echo "Error: git-lfs is not installed, so the LFS data cannot be pulled." >&2
        echo "The FEM datasets and model test references are stored in Git LFS." >&2
        echo "Install git-lfs (https://git-lfs.github.com/), then re-run 'just install-data'." >&2
        exit 1
    fi
    git lfs pull

# Download Git LFS data (FEM datasets and model test references)
[group('setup')]
[script('powershell.exe')]
[windows]
install-data:
    git lfs version 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Error: git-lfs is not installed, so the LFS data cannot be pulled." -ForegroundColor Red
        Write-Host "The FEM datasets and model test references are stored in Git LFS." -ForegroundColor Red
        Write-Host "Install git-lfs (https://git-lfs.github.com/), then re-run 'just install-data'." -ForegroundColor Red
        exit 1
    }
    git lfs pull
    exit $LASTEXITCODE

# Install the package and all development dependencies
[group('setup')]
install extras="--all-extras": install-data
    @uv sync {{ extras }}

# Install KLayout technology files for the PDK
[group('setup')]
install-tech:
    @uv run --dev {{ pdk }}/install_tech.py

# Clean up all build, test, coverage and Python artifacts
[confirm]
[group('setup')]
[unix]
clean:
    @rm -rf dist build *.egg-info docs/_build docs/notebooks .hypothesis .pytest_cache .ruff_cache
    @find . -path ./.venv -prune -o -path ./.git -prune -o -type d -name __pycache__ -exec rm -rf {} +

# Clean up all build, test, coverage and Python artifacts
[confirm]
[group('setup')]
[script('powershell.exe')]
[windows]
clean:
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue dist, build, *.egg-info, docs/_build, docs/notebooks, .hypothesis, .pytest_cache, .ruff_cache
    Get-ChildItem -Recurse -Directory -Filter __pycache__ -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -notmatch '\\\.venv\\' -and $_.FullName -notmatch '\\\.git\\' } |
        Remove-Item -Recurse -Force

# Update pre-commit hooks to the latest revisions
[group('lint')]
update-pre:
    @uvx prek autoupdate -j $(( {{ cpus }} / 2 + {{ cpus }} % 2 ))  # use half the available CPUs, rounding up

# Run all pre-commit hooks on all files
[group('lint')]
run-pre:
    @uvx prek run --all-files

# Install pre-commit hooks to run on `git commit`
[group('lint')]
install-pre:
    @uvx prek install

# Build the Python package (install build tool and create dist)
[group('build')]
build:
    @rm -rf dist
    uv build

# Time a fresh build of the registered library cells with their default settings
[group('build')]
[script('bash')]
[unix]
bench:
    set -euo pipefail
    export BENCH_PDK={{ quote(pdk) }}
    python_code=$(cat <<'PY'
    import os
    from importlib import import_module
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import gdsfactory as gf

    # gdsfactory resolves the project settings from the store location.
    with TemporaryDirectory(dir=Path.cwd()) as directory:
        gf.open_store(str(Path(directory) / "library.gdsf"))
        package = os.environ["BENCH_PDK"]
        cells = import_module(package).PDK.cells
        names = [name for name in cells if name.startswith(f"{package}.cells.")]
        if not names:
            raise RuntimeError(f"No library cells registered for {package}")
        with gf.build():
            for name in names:
                cells[name]()
        print(f"Built {len(names)} {package} library cells")
    PY
    )
    uv run --locked --no-default-groups hyperfine --warmup 1 --runs 10 --show-output \
        --command-name "$BENCH_PDK library, fresh store" "python -c '$python_code'"

# Generate and show a PDK component by name (opens interactive chooser by default), saving its GDS to build/
[group('build')]
[script('uv', 'run', 'python')]
show component_name="":
    import importlib
    import shutil
    import subprocess
    import sys
    import threading
    from pathlib import Path

    component_name = "{{ component_name }}"
    cache_path = Path("build/cell_names.cache")

    if not component_name:
        if not shutil.which("fzf"):
            print("Error: 'fzf' is not installed.")
            print("Please install it (see https://github.com/junegunn/fzf#installation) or provide a component name: 'just show <name>'")
            sys.exit(1)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        # Use a descriptive header and a prompt that implies background activity
        process = subprocess.Popen(
            ["fzf", "--header=PDK Components", "--prompt=Select Component> "],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )
        sent_cells = set()

        def feed_fzf():
            fresh_process = None
            try:
                # 1. Feed from cache immediately
                if cache_path.exists():
                    with open(cache_path, "r") as f:
                        for line in f:
                            cell = line.strip()
                            if cell and cell not in sent_cells:
                                try:
                                    process.stdin.write(cell + "\n")
                                    sent_cells.add(cell)
                                except (BrokenPipeError, ValueError) as e:
                                    print(f"Stopping cached component feed: {e}", file=sys.stderr)
                                    return
                    try: process.stdin.flush()
                    except (BrokenPipeError, ValueError) as e:
                        print(f"Stopping cached component feed during flush: {e}", file=sys.stderr)
                        return

                # 2. Feed fresh list in background (unbuffered)
                list_cmd = ["uv", "run", "python", "-u", "-c", "from {{ pdk }} import PDK; print('\\n'.join(sorted(PDK.cells.keys())))"]
                fresh_process = subprocess.Popen(list_cmd, stdout=subprocess.PIPE, text=True, stderr=subprocess.DEVNULL)
                new_cells = []
                if fresh_process.stdout:
                    for line in fresh_process.stdout:
                        cell = line.strip()
                        if cell:
                            new_cells.append(cell)
                            if cell not in sent_cells:
                                try:
                                    process.stdin.write(cell + "\n")
                                    sent_cells.add(cell)
                                    process.stdin.flush()
                                except (BrokenPipeError, ValueError): break

                if new_cells:
                    with open(cache_path, "w") as f: f.write("\n".join(new_cells) + "\n")
            except Exception as e:
                print(f"Error in background component loading: {e}", file=sys.stderr)
            finally:
                try:
                    if process.stdin: process.stdin.close()
                except Exception: pass
                if fresh_process:
                    try: fresh_process.terminate()
                    except Exception: pass

        # Start background feeder
        thread = threading.Thread(target=feed_fzf, daemon=True)
        thread.start()

        # Wait for selection WITHOUT using communicate() as it closes stdin immediately
        try:
            stdout_data = process.stdout.read()
            process.wait()
            if process.returncode not in (0, 130) and not stdout_data:
                print(f"Component selection process exited unexpectedly with code {process.returncode}.", file=sys.stderr)
                sys.exit(process.returncode)
            component_name = stdout_data.strip()
        except KeyboardInterrupt:
            process.terminate()
            print("Component selection cancelled by user. Exiting.", file=sys.stderr)
            sys.exit(1)

        if not component_name:
            print("No component selected; exiting without running any layout.", file=sys.stderr)
            sys.exit(0)

    import gdsfactory as gf
    pdk_module_name = "{{ pdk }}"
    pdk_module = importlib.import_module(pdk_module_name)
    pdk_config_module = importlib.import_module(f"{pdk_module_name}.config")
    PDK = pdk_module.PDK
    logger = pdk_module.logger
    PATH = pdk_config_module.PATH
    PDK.activate()
    (build_dir := PATH.gds).mkdir(parents=True, exist_ok=True)
    component = gf.get_component(component_name)
    gds_path = build_dir / f"{component.name}.gds"
    component.write_gds(gds_path)
    logger.info(f"Saved GDS for {component_name} to '{gds_path}'")
    component.show()

# Run all tests, pre-commit hooks, build wheel and documentation in parallel
[group('all')]
[parallel]
all: test run-pre build docs
