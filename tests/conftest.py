"""Configuration for pytest."""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import gdsfactory as gf
import pytest
from gdsfactory import _context

from qpdk import PDK

# jpype.imports, loaded with the COMSOL dependency, registers a meta-path finder
# that raises for Java top-level names like "com" during find_spec. gdsfactory's
# technology root scan probes optional imports, so treat those as absent.
_import_root = _context._import_root


def _safe_import_root(top: str) -> str | None:
    """Return the import root for a top-level module, ignoring Java names."""
    try:
        return _import_root(top)
    except ImportError:
        return None


_context._import_root = _safe_import_root

if TYPE_CHECKING:
    from types import ModuleType

#: When set to "1", tests needing gdsfactoryplus fail instead of skipping.
GFP_REQUIRED_ENV = "GFP_REQUIRED"
_REPOSITORY_ROOT = str(Path(__file__).resolve().parents[1])


def _is_gdsfactory_10() -> bool:
    """Return whether the installed gdsfactory uses the v10 store API."""
    return not hasattr(gf.kcl, "each_cell_top_down")


def import_gfp_module(module: str = "gdsfactoryplus") -> ModuleType:
    """Import a gdsfactoryplus module, skipping only when the package is absent.

    A missing ``gdsfactoryplus.*`` submodule while the package itself imports
    means upstream changed the API these tests guard against — that must fail
    loudly, never silently skip. Set ``GFP_REQUIRED=1`` to also turn the
    "package absent" skip and any missing transitive dependency into
    failures (used in the gfp CI job, where ``just test-gfp`` provisions
    everything); otherwise a silently missing dependency would green the CI
    with the SAX/LVS coverage gone.

    gdsfactoryplus comes from the ``gdsfactoryplus`` extra (Python 3.12 only);
    ``just test-gfp`` installs it.

    Returns:
        The imported module.

    Raises:
        AssertionError: Unreachable; satisfies the type checker since
            ``pytest.skip``/``pytest.fail`` only raise.
    """
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        required = os.environ.get(GFP_REQUIRED_ENV) == "1"
        if missing == "gdsfactoryplus":
            hint = "install the gdsfactoryplus extra on Python 3.12"
            if required:
                pytest.fail(
                    f"gdsfactoryplus is required (GFP_REQUIRED=1) but not "
                    f"importable — {hint}"
                )
            pytest.skip(
                f"gdsfactoryplus not installed ({hint})", allow_module_level=True
            )
        if missing.startswith("gdsfactoryplus"):
            if required:
                pytest.fail(
                    f"gdsfactoryplus is installed but {module!r} is unavailable "
                    f"({missing!r} missing) — upstream API changed?"
                )
            pytest.skip(
                f"gdsfactoryplus v2 API unavailable ({missing!r} missing)",
                allow_module_level=True,
            )
        if required:
            pytest.fail(
                f"gdsfactoryplus is required (GFP_REQUIRED=1) but its "
                f"dependency {missing!r} is not importable — the SDK "
                "provisioning is broken; install the gdsfactoryplus extra"
            )
        pytest.skip(
            f"optional dependency {missing!r} not installed", allow_module_level=True
        )
    raise AssertionError("unreachable")


def pytest_collection_modifyitems(
    config: pytest.Config,  # ruff: ignore[unused-function-parameter]
    items: list[pytest.Item],
) -> None:
    """Skip tests marked with skip_windows on Windows platform."""
    if sys.platform == "win32":
        skip_windows = pytest.mark.skip(reason="Not supported on Windows")
        for item in items:
            if "skip_windows" in item.keywords:
                item.add_marker(skip_windows)


@pytest.fixture(autouse=True)
def activate_pdk() -> None:
    """Activate the global PDK on gdsfactory 9; gdsfactory 10 needs no activation."""
    if hasattr(gf.kcl, "each_cell_top_down"):
        PDK.activate()


@pytest.fixture(autouse=True)
def ensure_v10_project_root() -> Iterator[None]:
    """Keep the open v10 store's project context rooted at this repository.

    A shared store opened outside the repository (for example a test harness's
    temporary ``public.gdsf``) otherwise leaves from-YAML composition without
    the project flavor, so its instances have no realization.
    """
    if not _is_gdsfactory_10():
        yield
        return
    from gdsfactory import _session  # ruff: ignore[import-outside-top-level]

    previous = _session._PROJECT_ROOT
    _session._PROJECT_ROOT = _REPOSITORY_ROOT
    try:
        yield
    finally:
        _session._PROJECT_ROOT = previous


def _capture_store_state() -> tuple[
    Any, str | None, str | None, str | None, str | None
]:
    """Capture the v10 store session globals for later restoration."""
    from gdsfactory import _gdsf, _session  # ruff: ignore[import-outside-top-level]

    return (
        _gdsf.current_session(),
        _session._STORE_PATH,
        _session._PROJECT_ROOT,
        _session._PINNED_STORE,
        _session._ACTIVE_LIBRARY,
    )


def _open_store(path: Path) -> None:
    """Open a v10 store at ``path`` while keeping this repository as project root.

    ``gf.open_store`` derives the project root from the store's location, so a
    store under a temporary directory would lose the repository's project
    flavor. Re-bind the session and declared grid to the repository.
    """
    from gdsfactory import _gdsf, _session  # ruff: ignore[import-outside-top-level]

    gf.open_store(str(path))
    _session._PROJECT_ROOT = _REPOSITORY_ROOT
    session = _gdsf.current_session()
    if session is not None:
        _gdsf.set_current_session(session, _REPOSITORY_ROOT)


def _restore_store_state(
    state: tuple[Any, str | None, str | None, str | None, str | None],
) -> None:
    """Restore v10 store session globals captured by ``_capture_store_state``."""
    from gdsfactory import _gdsf, _session  # ruff: ignore[import-outside-top-level]

    (
        prev_session,
        prev_store_path,
        prev_project_root,
        prev_pinned,
        prev_library,
    ) = state
    _session._flush()
    _session._STORE_PATH = prev_store_path
    _session._PROJECT_ROOT = prev_project_root
    _session._PINNED_STORE = prev_pinned
    _session._ACTIVE_LIBRARY = prev_library
    if prev_session is not None:
        _gdsf.set_current_session(prev_session, prev_project_root)
    else:
        _gdsf.open_pooled_session(
            _session._store_path(), prev_project_root, replace=True
        )


@pytest.fixture(scope="session", autouse=True)
def _fresh_session_store(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """Open a fresh gdsfactory 10 store once per pytest worker.

    The project's default store is reused across runs, where stale stored
    artifacts caused false failures. A store under ``tmp_path_factory`` gives
    every run and every xdist worker a clean store without deleting the project
    cache or mutating the store at import time.

    Yields:
        Path to the fresh store file.
    """
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    store_path = tmp_path_factory.mktemp(f"gdsf-store-{worker}-") / "store.gdsf"
    if not _is_gdsfactory_10():
        yield store_path
        return
    state = _capture_store_state()
    _open_store(store_path)
    try:
        yield store_path
    finally:
        if state[0] is not None:
            _restore_store_state(state)


@pytest.fixture
def temporary_store(tmp_path: Path) -> Iterator[Path]:
    """Open a temporary v10 store and restore the previous store session."""
    if not _is_gdsfactory_10():
        yield tmp_path
        return
    state = _capture_store_state()
    _open_store(tmp_path / "store.gdsf")
    try:
        yield tmp_path
    finally:
        _restore_store_state(state)


@pytest.fixture(autouse=True)
def preserve_kcl_cells():
    """Fail a test that deletes pre-existing cells from the shared layout or store.

    On gdsfactory 9, ``gf.kcl`` is process-global; deleting cells from it silently
    invalidates cells other code still references (they are rebuilt through the
    ``@cell`` cache-purge path instead). gdsfactory 10 has no shared KLayout
    cells, so the same check guards the open store's cell definitions. Tests must
    only ever delete cells they created themselves.

    Comparison is by cell name, not index: rebuilding a cell under the same
    name is legitimate (kfactory's ``overwrite_existing`` path, used by the
    gdsfactoryplus layout pipeline) and the replacement gets a fresh cell
    index, so index-based comparison would false-positive on it.
    """
    if not hasattr(gf.kcl, "each_cell_top_down"):
        definitions = getattr(gf, "definitions", None)
        if definitions is None:
            yield
            return
        before = {name for name, kind in definitions() if kind == "cell"}
        yield
        after = {name for name, kind in definitions() if kind == "cell"}
        deleted = before - after
        assert not deleted, f"Test deleted pre-existing store cells: {sorted(deleted)}"
        return
    kcl = cast(Any, gf.kcl)
    before = {kcl[ci].name for ci in kcl.each_cell_top_down()}
    yield
    after = {kcl[ci].name for ci in kcl.each_cell_top_down()}
    deleted = before - after
    assert not deleted, f"Test deleted pre-existing KCLayout cells: {sorted(deleted)}"
