"""Tests for the sample netlist loader helpers."""

from __future__ import annotations

import gdsfactory as gf
import pytest

from qpdk.cells.waveguides import straight
from qpdk.samples._testchip_loader import (
    _apply_placement,
    _parse_mirror,
    _split_terminal,
)
from qpdk.tech import coplanar_waveguide


def _placed_ports(placement: dict[str, object]) -> dict[str, gf.Port]:
    """Return the world ports of a straight after one numeric placement."""
    child = straight(length=2.0, cross_section=coplanar_waveguide())
    component = gf.Component()
    ref = component.add_ref(child)
    _apply_placement(ref, placement)
    return {name: ref.ports[name] for name in ("o1", "o2")}


def test_apply_placement_mirrors_before_rotation() -> None:
    """Mirroring is applied before rotation, matching gdsfactory's placement order."""
    actual = _placed_ports({"rotation": 90, "mirror": True})
    child = straight(length=2.0, cross_section=coplanar_waveguide())
    expected = gf.Component()
    ref = expected.add_ref(child)
    ref.mirror_y(0.0)
    ref.rotate(90.0)
    for name, port in actual.items():
        assert port.center == pytest.approx(ref.ports[name].center)
        assert port.orientation == pytest.approx(ref.ports[name].orientation)


@pytest.mark.parametrize("mirror", [True, "true", "yes", "on", 1])
def test_parse_mirror_accepts_true_spellings(mirror: object) -> None:
    """String and numeric spellings of true reflect the instance."""
    assert _parse_mirror(mirror) is True


@pytest.mark.parametrize("mirror", [None, False, "false", "no", "off", 0, ""])
def test_parse_mirror_accepts_false_spellings(mirror: object) -> None:
    """String and numeric spellings of false leave the instance unmirrored."""
    assert _parse_mirror(mirror) is False


def test_parse_mirror_rejects_unknown_values() -> None:
    """An unsupported mirror value fails with a clear error."""
    with pytest.raises(ValueError, match="Unsupported mirror placement"):
        _parse_mirror("sometimes")


@pytest.mark.parametrize("terminal", ["a,o1-3:", "sa1<2.0>,o2"])
def test_split_terminal_rejects_ranges_and_arrays(terminal: str) -> None:
    """Unsupported range and array syntax fails with a clear message."""
    with pytest.raises(ValueError, match="range or array"):
        _split_terminal(terminal)


def test_split_terminal_trims_names() -> None:
    """A plain instance,port terminal has surrounding whitespace stripped."""
    assert _split_terminal(" a , o1 ") == ("a", "o1")
