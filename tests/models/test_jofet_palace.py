"""Admission checks for the shipped JoFET Palace extractions."""

import jax.numpy as jnp
import numpy as np
import pytest

from qpdk.models.datasets import Dataset, check_maxwell
from qpdk.models.jofet_capacitance import (
    JOFET_CHANNEL_DATASET,
    JOFET_DATASET,
    jofet_capacitances,
    jofet_gate_capacitances,
)

LAYOUTS = ("intrinsic", "access")
NOMINAL = {
    # (C_dg, C_sg, C_ds, C_geo) in F at the default channel
    "intrinsic": (
        7.826838218123e-15,
        7.830407434886e-15,
        6.087577164572e-17,
        2.623288651356e-14,
    ),
    "access": (
        7.828278419478e-15,
        7.827710435474e-15,
        6.930475678365e-17,
        2.623552703993e-14,
    ),
}


@pytest.fixture(scope="module")
def datasets() -> dict[str, Dataset]:
    return {
        "dataset": Dataset(JOFET_DATASET),
        "channel_dataset": Dataset(JOFET_CHANNEL_DATASET),
    }


@pytest.mark.parametrize("name", ["dataset", "channel_dataset"])
def test_shipped_grid_and_provenance(datasets: dict[str, Dataset], name: str) -> None:
    data = datasets[name]
    metadata = data.metadata
    assert not metadata.synthetic
    assert metadata.variants == ("layout",)
    assert metadata.reference_ground == "back_gate"
    expected = ("d", "s", "g") if name == "dataset" else ("channel", "g")
    assert metadata.terminals == expected
    convergence = metadata.provenance["validation"]["convergence"]
    assert metadata.provenance["settings"] == convergence["settings"]
    for layout in LAYOUTS:
        grid = data.grid("maxwell_capacitance", layout=layout)
        assert grid.values.shape == (1, 1, len(expected), len(expected))
        check_maxwell(grid.values)
        residual = jnp.asarray(
            data.grid("solver_relative_residual", layout=layout).values
        )
        assert bool(jnp.all((residual >= 0) & (residual <= 1e-9)))


def test_shipped_convergence_evidence(datasets: dict[str, Dataset]) -> None:
    """Recompute the mesh study from the embedded matrices."""
    convergence = datasets["dataset"].metadata.provenance["validation"]["convergence"]
    assert (
        datasets["channel_dataset"].metadata.provenance["validation"]["convergence"]
        == convergence
    )
    assert convergence["convergence_passed"]
    profiles = {
        case: {
            name: jnp.asarray(result["maxwell_capacitance_f"])
            for name, result in convergence["cases"][case]["profiles"].items()
        }
        for case in ("excluded", "channel")
    }
    for case in profiles.values():
        for matrix in case.values():
            check_maxwell(matrix)

    def reduce(profile: str) -> dict[str, float]:
        excluded, channel = profiles["excluded"][profile], profiles["channel"][profile]
        return {
            "C_dg": -float(excluded[0, 2]),
            "C_sg": -float(excluded[1, 2]),
            "C_ds": -float(excluded[0, 1]),
            "C_geo": -float(channel[0, 1]),
        }

    selected, fine = reduce("selected"), reduce("fine")
    for name, limit in convergence["relative_tolerances"].items():
        change = abs(fine[name] / selected[name] - 1)
        np.testing.assert_allclose(change, convergence["relative_changes"][name])
        assert change <= limit
    # The selected profile is the shipped dataset, solved again
    shipped = jofet_capacitances(dataset=datasets["dataset"])
    np.testing.assert_allclose(
        shipped, [selected["C_dg"], selected["C_sg"], selected["C_ds"]], rtol=1e-6
    )


@pytest.mark.parametrize("layout", LAYOUTS)
def test_shipped_nominal_values(datasets: dict[str, Dataset], layout: str) -> None:
    c_dg, c_sg, c_ds, c_geo = NOMINAL[layout]
    np.testing.assert_allclose(
        jofet_capacitances(layout=layout, dataset=datasets["dataset"]),
        [c_dg, c_sg, c_ds],
        rtol=1e-10,
    )
    ideal = jofet_gate_capacitances(
        layout=layout,
        dataset=datasets["dataset"],
        channel_dataset=datasets["channel_dataset"],
    )
    sheet = c_geo - c_dg - c_sg
    np.testing.assert_allclose(ideal, [c_dg + sheet / 2, c_sg + sheet / 2], rtol=1e-10)
    # The ideal channel adds a positive sheet share to the contact metal
    assert c_geo > c_dg + c_sg
    # Symmetric device: drain and source see the gate alike
    assert c_dg == pytest.approx(c_sg, rel=0.01)


def test_shipped_default_model() -> None:
    """The default arguments load the shipped data by name."""
    assert all(bool(jnp.isfinite(c)) for c in jofet_gate_capacitances())
    assert all(bool(jnp.isnan(c)) for c in jofet_capacitances(channel_width=30.0))
