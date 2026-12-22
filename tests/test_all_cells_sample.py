"""Tests for qpdk.samples.all_cells."""

from __future__ import annotations

from types import SimpleNamespace

import gdsfactory as gf
import pytest

import qpdk
from qpdk.samples.all_cells import all_cells


def _mark_as_qpdk_cell(func):
    """Mark a test factory as a qpdk cell for sample discovery."""
    func.__module__ = "qpdk.cells.test"
    return func


def test_all_cells_does_not_treat_var_keyword_as_required(recwarn, monkeypatch) -> None:
    """Ensure variadic keyword parameters are not treated as required arguments."""

    @_mark_as_qpdk_cell
    def accepts_var_keyword(**options):
        """Return an empty component swallowing keyword arguments."""
        _ = options
        return gf.Component()

    @_mark_as_qpdk_cell
    def requires_argument(length):
        """Return an empty component requiring one argument."""
        _ = length
        return gf.Component()

    monkeypatch.setattr(
        qpdk,
        "PDK",
        SimpleNamespace(
            cells={
                "accepts_var_keyword": accepts_var_keyword,
                "requires_argument": requires_argument,
            }
        ),
    )

    _ = all_cells(spacing=201)

    warning_messages = [str(w.message) for w in recwarn]
    assert any("requires arguments ['length']" in msg for msg in warning_messages)
    assert not any("requires arguments ['options']" in msg for msg in warning_messages)


def test_all_cells_skips_unsupported_return_type(recwarn, monkeypatch) -> None:
    """Ensure unsupported return types are skipped with a warning."""

    @_mark_as_qpdk_cell
    def unsupported_cell():
        """Return a value that is not a component."""
        return "not a component"

    @_mark_as_qpdk_cell
    def valid_cell():
        """Return an empty component."""
        return gf.Component()

    monkeypatch.setattr(
        qpdk,
        "PDK",
        SimpleNamespace(
            cells={"unsupported_cell": unsupported_cell, "valid_cell": valid_cell}
        ),
    )

    _ = all_cells(spacing=202)

    warning_messages = [str(w.message) for w in recwarn]
    assert any("unsupported return type str" in msg for msg in warning_messages)


def test_all_cells_sets_unconstrained_max_size_by_default(monkeypatch) -> None:
    """Ensure all_cells uses unconstrained max_size when not provided by callers."""
    captured_pack_kwargs = {}

    @_mark_as_qpdk_cell
    def valid_cell():
        """Return an empty component for packing."""
        return gf.Component()

    def fake_pack(components, spacing, **kwargs):
        """Record the pack kwargs and return one packed component."""
        _ = components
        _ = spacing
        captured_pack_kwargs.clear()
        captured_pack_kwargs.update(kwargs)
        return [gf.Component("packed_component")]

    monkeypatch.setattr(
        qpdk,
        "PDK",
        SimpleNamespace(cells={"valid_cell_for_pack": valid_cell}),
    )
    monkeypatch.setattr("qpdk.samples.all_cells.gf.pack", fake_pack)

    _ = all_cells(spacing=203)
    assert captured_pack_kwargs["max_size"] == (None, None)

    _ = all_cells(spacing=204, max_size=(100.0, 200.0))
    assert captured_pack_kwargs["max_size"] == (100.0, 200.0)


def test_all_cells_accepts_var_positional(monkeypatch, recwarn) -> None:
    """Ensure variadic positional parameters are not treated as required arguments."""

    @_mark_as_qpdk_cell
    def accepts_var_positional(*args):
        """Assert the cell is called without arguments and return a rectangle."""
        assert args == ()
        return gf.components.rectangle(size=(2, 3))

    monkeypatch.setattr(
        qpdk, "PDK", SimpleNamespace(cells={"variadic": accepts_var_positional})
    )

    component = all_cells(spacing=205)

    assert len(component.insts) == 1
    assert not any("requires arguments" in str(w.message) for w in recwarn)


def test_all_cells_skips_failed_cells(monkeypatch) -> None:
    """Ensure cells that raise while building are skipped with a warning."""

    @_mark_as_qpdk_cell
    def broken_cell():
        """Raise a layout error for the skip path."""
        raise ValueError("broken layout")

    monkeypatch.setattr(qpdk, "PDK", SimpleNamespace(cells={"broken": broken_cell}))

    with pytest.warns(
        UserWarning, match="Failed to instantiate cell 'broken': broken layout"
    ):
        component = all_cells(spacing=206)

    assert len(component.insts) == 0


def test_all_cells_wraps_component_reference(monkeypatch, recwarn) -> None:
    """Ensure an instance returned by a cell is wrapped in a component."""
    parent = gf.Component()
    reference = parent << gf.components.rectangle(size=(2, 3))
    reference.dmove((5, 7))
    reference.rotate(90)

    @_mark_as_qpdk_cell
    def reference_cell():
        """Return the placed component reference."""
        return reference

    def capture_pack(components, **_kwargs):
        """Check the wrapped reference and return it as the packed bin."""
        assert len(components) == 1
        wrapped = components[0]
        assert len(wrapped.insts) + len(wrapped.vinsts) == 1
        assert wrapped.dbbox() == parent.dbbox()
        return [wrapped]

    monkeypatch.setattr(
        qpdk, "PDK", SimpleNamespace(cells={"reference": reference_cell})
    )
    monkeypatch.setattr("qpdk.samples.all_cells.gf.pack", capture_pack)

    component = all_cells(spacing=207)

    assert len(component.insts) == 1
    assert not any("Failed to instantiate" in str(w.message) for w in recwarn)


@pytest.mark.parametrize("bin_count", [0, 2])
def test_all_cells_handles_pack_bin_count(monkeypatch, bin_count) -> None:
    """Ensure only the first pack bin is returned and extra bins warn."""

    @_mark_as_qpdk_cell
    def valid_cell():
        """Return a rectangle component for packing."""
        return gf.components.rectangle(size=(2, 3))

    bins = [gf.Component() for _ in range(bin_count)]
    if bin_count:
        bins[0].add_rectangle((1, 0), 0, 0, 1, 1)
        bins[1].add_rectangle((2, 0), 0, 0, 2, 2)
    monkeypatch.setattr(qpdk, "PDK", SimpleNamespace(cells={"valid": valid_cell}))
    monkeypatch.setattr(
        "qpdk.samples.all_cells.gf.pack", lambda *_args, **_kwargs: bins
    )

    if bin_count:
        with pytest.warns(UserWarning, match="2 bins. Returning only the first one"):
            component = all_cells(spacing=208 + bin_count)
        assert component.area((1, 0)) == pytest.approx(1.0)
        assert component.area((2, 0)) == pytest.approx(0.0)
    else:
        component = all_cells(spacing=208)
        assert len(component.insts) == 0
