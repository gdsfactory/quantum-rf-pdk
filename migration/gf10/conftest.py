"""Shared store fixture for the gdsfactory 10 migration tests."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from pathlib import Path

import gdsfactory as gf
import pytest
from gdsfactory import _gdsf, _session


def pytest_sessionstart(
    session: pytest.Session,  # ruff: ignore[unused-function-parameter]
) -> None:
    """Pin the test session to a fresh temporary store before collection."""
    store_path = Path(tempfile.mkdtemp(prefix="qpdk-gf10-pytest-")) / "store.gdsf"
    gf.open_store(store_path)


@pytest.fixture
def temporary_store(tmp_path: Path) -> Iterator[Path]:
    """Open a temporary store and restore the previous store session."""
    prev_session = _gdsf.current_session()
    prev_store_path = _session._STORE_PATH
    prev_project_root = _session._PROJECT_ROOT
    prev_pinned = _session._PINNED_STORE
    prev_library = _session._ACTIVE_LIBRARY
    gf.open_store(tmp_path / "store.gdsf")
    try:
        yield tmp_path
    finally:
        _session._flush()
        _session._STORE_PATH = prev_store_path
        _session._PROJECT_ROOT = prev_project_root
        _session._PINNED_STORE = prev_pinned
        _session._ACTIVE_LIBRARY = prev_library
        _session._install_declared_dbu(prev_project_root)
        if prev_session is not None:
            _gdsf.set_current_session(prev_session, prev_project_root)
        else:
            _gdsf.open_pooled_session(
                _session._store_path(), prev_project_root, replace=True
            )
