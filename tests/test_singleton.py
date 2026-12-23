"""Tests for singleton classes (PATH) and the QPDK technology."""

import os
import pathlib
import subprocess
import sys
import threading

import pytest
from gdsfactory.pdk import Technology
from hypothesis import given, strategies as st

from qpdk import PDK, TECH, get_pdk
from qpdk.config import PATH, Path
from qpdk.singleton import SingletonMeta
from qpdk.tech import LAYER


def test_path_is_singleton() -> None:
    """Path instantiates to one shared object."""
    assert Path() is PATH
    assert Path() is Path()
    assert isinstance(Path, SingletonMeta)


@pytest.mark.parametrize("n_threads", [2, 8, 32])
def test_path_singleton_thread_safety(n_threads: int) -> None:
    """Concurrent Path construction returns the shared instance."""
    instances: list[Path] = []
    barrier = threading.Barrier(n_threads)

    def construct() -> None:
        """Append the shared Path from one thread."""
        barrier.wait()
        instances.append(Path())

    threads = [threading.Thread(target=construct) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(instances) == n_threads
    assert all(inst is PATH for inst in instances)


@given(n=st.integers(min_value=1, max_value=50))
def test_path_repeated_construction_returns_same_instance(n: int) -> None:
    """Repeated Path construction returns the shared instance."""
    assert all(Path() is PATH for _ in range(n))


def test_pdk_is_singleton() -> None:
    """get_pdk returns the module-level technology value."""
    assert PDK is TECH
    assert get_pdk() is PDK
    assert get_pdk() is get_pdk()
    assert isinstance(PDK, Technology)


def test_pdk_is_native_pdk_value() -> None:
    """The technology carries the QPDK identity metadata."""
    assert PDK.name == "qpdk"
    assert PDK.prefix == "qpdk"


def test_pdk_exposes_layer_map() -> None:
    """The native PDK resolves QPDK layer names to GDS layer pairs."""
    assert PDK.get_layer("M1_DRAW") == (1, 0)
    assert PDK.get_layer("M1_ETCH") == (1, 1)
    assert PDK.get_layer("WG") == (102, 0)


def test_pdk_construction_does_not_replace_shared_value() -> None:
    """Constructing another Technology leaves the shared QPDK value untouched."""
    other = Technology(layers=LAYER, name="ignored")
    assert other is not PDK
    assert get_pdk() is PDK
    assert PDK.name == "qpdk"


def test_pdk_activate_opens_store(tmp_path: pathlib.Path) -> None:
    """PDK.activate opens a usable gdsfactory store in a fresh process."""
    script = """
from pathlib import Path

from gdsfactory import _gdsf
import gdsfactory as gf
from qpdk import PDK, cells

PDK.activate()
assert _gdsf.current_session() is not None
assert Path(gf.store_path()).name == "gdsf-python-store.gdsf"
assert "straight" in cells.__dict__
"""
    env = os.environ.copy()
    env["TMPDIR"] = str(tmp_path)
    subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        check=True,
    )
