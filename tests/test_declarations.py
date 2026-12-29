"""Factory names scoped to the QPDK technology."""

import gdsfactory as gf
import pytest

from qpdk import PDK


@pytest.mark.parametrize("kind", ["cells", "cross_sections"])
def test_qualified_lookups_do_not_enumerate_the_registry(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    factories = getattr(PDK, kind)
    names = sorted(factories)
    assert names

    def unexpected_scan(*_args: object) -> None:
        pytest.fail("A qualified lookup scanned the factory registry")

    monkeypatch.setattr(gf._gdsf, "factory_names", unexpected_scan)
    for name in names:
        assert name in factories
        assert callable(factories[name])


def test_qualified_lookup_never_falls_back_to_a_leaf() -> None:
    cells = PDK.cells
    assert cells["straight"] is not None
    for name in ("qpdk.missing.straight", gf.components.straight.cell_name):
        assert name not in cells
        with pytest.raises(KeyError):
            cells[name]


def test_qualified_lookup_respects_the_factory_kind() -> None:
    name = next(iter(PDK.cross_sections))
    assert name not in PDK.cells
    with pytest.raises(KeyError):
        PDK.cells[name]


def test_short_names_still_report_ambiguity(monkeypatch: pytest.MonkeyPatch) -> None:
    names = ["qpdk.b.straight", "qpdk.a.straight", "other.straight"]
    monkeypatch.setattr(gf._gdsf, "factory_names", lambda _kind: names)
    with pytest.raises(ValueError, match="ambiguous") as exc:
        PDK.cells["straight"]
    assert str(exc.value).endswith("qpdk.a.straight, qpdk.b.straight")
