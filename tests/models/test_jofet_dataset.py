"""JoFET capacitance lookups and gate loading on synthetic matrices."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from qpdk.models.datasets import (
    Axis,
    Dataset,
    DatasetMetadata,
    Quantity,
    QuantityKind,
    sweep,
)
from qpdk.models.datasets.generate import write
from qpdk.models.jofet_capacitance import (
    jofet_capacitances,
    jofet_gate_capacitances,
    jofet_gate_ground_capacitances,
)

GRID = {"channel_length": [0.2, 0.5], "channel_width": [10.0, 30.0]}
VARIANTS = {"layout": ["intrinsic", "access"]}
POINT = {"channel_length": 0.35, "channel_width": 20.0}
EXTRA = {"intrinsic": 0.0, "access": 1e-15}


def metadata(name: str, terminals: tuple[str, ...]) -> DatasetMetadata:
    return DatasetMetadata(
        name=name,
        synthetic=True,
        axes=tuple(Axis(name=axis, unit="um") for axis in GRID),
        variants=tuple(VARIANTS),
        quantities=(
            Quantity(
                name="maxwell_capacitance",
                kind=QuantityKind.MAXWELL_CAPACITANCE,
                unit="F",
            ),
        ),
        terminals=terminals,
    )


def excluded(channel_length: float, channel_width: float, layout: str) -> np.ndarray:
    """Multilinear in every axis, so interpolation is exact."""
    c_dg = (0.4 * channel_width - 0.5 * channel_length) * 1e-15 + EXTRA[layout]
    c_sg = c_dg + 0.1e-15
    c_ds = 0.05e-15
    c_ground = 25e-15
    return np.array([
        [c_ground + c_dg + c_ds, -c_ds, -c_dg],
        [-c_ds, c_ground + c_sg + c_ds, -c_sg],
        [-c_dg, -c_sg, c_ground + c_dg + c_sg],
    ])


def channel(channel_length: float, channel_width: float, layout: str) -> np.ndarray:
    """Adds a sheet share that grows with the channel area."""
    c_geo = (
        -excluded(channel_length, channel_width, layout)[:2, 2].sum()
        + (1.0 * channel_width + 2.0 * channel_length) * 1e-15
    )
    return np.array([[60e-15 + c_geo, -c_geo], [-c_geo, 30e-15 + c_geo]])


def build(path: Path, name: str, terminals: tuple[str, ...], matrix) -> Dataset:
    meta = metadata(name, terminals)
    return write(
        path,
        meta,
        sweep(meta, lambda **p: {"maxwell_capacitance": matrix(**p)}, GRID, VARIANTS),
    )


@pytest.fixture(scope="module")
def datasets(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Dataset]:
    """Labelled algebra fixtures, not simulated design datasets."""
    return {
        "dataset": build(
            tmp_path_factory.mktemp("jofet"), "test_jofet", ("d", "s", "g"), excluded
        ),
        "channel_dataset": build(
            tmp_path_factory.mktemp("jofet_channel"),
            "test_jofet_channel",
            ("channel", "g"),
            channel,
        ),
    }


@pytest.mark.parametrize("layout", VARIANTS["layout"])
def test_capacitances(datasets: dict[str, Dataset], layout: str) -> None:
    c = excluded(**POINT, layout=layout)
    np.testing.assert_allclose(
        jofet_capacitances(**POINT, layout=layout, dataset=datasets["dataset"]),
        [-c[0, 2], -c[1, 2], -c[0, 1]],
        rtol=1e-6,
    )


def test_capacitances_by_path(tmp_path: Path) -> None:
    build(tmp_path, "test_jofet_path", ("d", "s", "g"), excluded)
    c_dg, *_ = jofet_capacitances(**POINT, dataset=tmp_path)
    np.testing.assert_allclose(c_dg, -excluded(**POINT, layout="intrinsic")[0, 2])


def test_gate_limits(datasets: dict[str, Dataset]) -> None:
    """C_q = inf gives the ideal channel, C_q = 0 the contact metal only."""
    c_geo = -channel(**POINT, layout="intrinsic")[0, 1]
    c_dg, c_sg = -excluded(**POINT, layout="intrinsic")[:2, 2]
    c_sheet = c_geo - c_dg - c_sg
    ideal = jofet_gate_capacitances(
        **POINT,
        dataset=datasets["dataset"],
        channel_dataset=datasets["channel_dataset"],
    )
    np.testing.assert_allclose(sum(ideal), c_geo, rtol=1e-6)
    np.testing.assert_allclose(
        ideal, [c_dg + c_sheet / 2, c_sg + c_sheet / 2], rtol=1e-6
    )
    empty = jofet_gate_capacitances(
        quantum_capacitance=0.0,
        **POINT,
        dataset=datasets["dataset"],
        channel_dataset=datasets["channel_dataset"],
    )
    np.testing.assert_allclose(empty, [c_dg, c_sg], rtol=1e-6)


@pytest.mark.parametrize("layout", VARIANTS["layout"])
def test_grounded_gate_input_at_sheet_limits(
    datasets: dict[str, Dataset], layout: str
) -> None:
    empty, ideal = jax.jit(
        lambda width: jofet_gate_ground_capacitances(
            channel_length=POINT["channel_length"],
            channel_width=width,
            layout=layout,
            **datasets,
        )
    )(POINT["channel_width"])
    excluded_matrix = excluded(**POINT, layout=layout)
    channel_matrix = channel(**POINT, layout=layout)
    np.testing.assert_allclose(
        [empty, ideal], [excluded_matrix[-1].sum(), channel_matrix[-1].sum()], rtol=1e-6
    )
    for c_q, c_ground, matrix in (
        (0.0, empty, excluded_matrix),
        (jnp.inf, ideal, channel_matrix),
    ):
        c_gd, c_gs = jofet_gate_capacitances(
            quantum_capacitance=c_q, **POINT, layout=layout, **datasets
        )
        np.testing.assert_allclose(c_gd + c_gs + c_ground, matrix[-1, -1], rtol=1e-6)


def test_invalid_quantum_capacitance_is_nan(datasets: dict[str, Dataset]) -> None:
    evaluate = jax.jit(
        lambda c_q: jofet_gate_capacitances(
            quantum_capacitance=c_q,
            **POINT,
            dataset=datasets["dataset"],
            channel_dataset=datasets["channel_dataset"],
        )
    )
    c_gd, c_gs = evaluate(jnp.array([-jnp.inf, -20.7e-15, jnp.nan, 0.0, jnp.inf]))
    for values in (c_gd, c_gs):
        assert bool(jnp.all(jnp.isnan(values[:3])))
        assert bool(jnp.all(jnp.isfinite(values[3:])))


@pytest.mark.parametrize("factor", [1.0, 0.75], ids=["zero_share", "negative_share"])
def test_sheet_share_limits(
    tmp_path: Path, datasets: dict[str, Dataset], factor: float
) -> None:
    def channel_matrix(
        channel_length: float, channel_width: float, layout: str
    ) -> np.ndarray:
        matrix = excluded(channel_length, channel_width, layout)
        mutual = factor * -matrix[-1, :-1].sum()
        return np.array([[25e-15 + mutual, -mutual], [-mutual, 30e-15 + mutual]])

    data = build(tmp_path, "test_sheet_share", ("channel", "g"), channel_matrix)
    c_q = jnp.array([0.0, 10e-15, jnp.inf])
    values = jax.jit(
        lambda q: jofet_gate_capacitances(
            quantum_capacitance=q,
            **POINT,
            dataset=datasets["dataset"],
            channel_dataset=data,
        )
    )(c_q)
    if factor < 1.0:
        assert bool(jnp.all(jnp.isnan(jnp.asarray(values))))
    else:
        c_dg, c_sg = -excluded(**POINT, layout="intrinsic")[:2, 2]
        np.testing.assert_allclose(
            values, np.broadcast_to([[c_dg], [c_sg]], (2, 3)), rtol=1e-6, atol=0.0
        )


@settings(deadline=None, max_examples=25)
@given(st.floats(min_value=1e-16, max_value=1e-11))
def test_quantum_capacitance_in_series_with_sheet_only(
    datasets: dict[str, Dataset], c_q: float
) -> None:
    c_geo = -channel(**POINT, layout="intrinsic")[0, 1]
    c_dg, c_sg = -excluded(**POINT, layout="intrinsic")[:2, 2]
    c_sheet = c_geo - c_dg - c_sg
    c_gd, c_gs = jofet_gate_capacitances(
        quantum_capacitance=c_q,
        **POINT,
        dataset=datasets["dataset"],
        channel_dataset=datasets["channel_dataset"],
    )
    series = 1 / (1 / c_sheet + 1 / c_q)
    np.testing.assert_allclose(
        [c_gd, c_gs], [c_dg + series / 2, c_sg + series / 2], rtol=1e-6
    )
    assert c_dg <= float(c_gd) <= (c_dg + c_sheet / 2) * (1 + 1e-9)


def test_out_of_range_is_nan(datasets: dict[str, Dataset]) -> None:
    values = jofet_gate_capacitances(
        channel_length=1.0,
        dataset=datasets["dataset"],
        channel_dataset=datasets["channel_dataset"],
    )
    assert all(np.isnan(value) for value in values)


def test_transformations(datasets: dict[str, Dataset]) -> None:
    def c_gd(c_q: jax.Array) -> jax.Array:
        return jofet_gate_capacitances(
            quantum_capacitance=c_q,
            **POINT,
            dataset=datasets["dataset"],
            channel_dataset=datasets["channel_dataset"],
        )[0]

    c_qs = jnp.array([1e-15, 1e-14, jnp.inf])
    values = jax.jit(jax.vmap(c_gd))(c_qs)
    assert bool(jnp.all(jnp.isfinite(values)))
    assert bool(jnp.all(jnp.diff(values) > 0))
    c_sheet = (1.0 * POINT["channel_width"] + 2.0 * POINT["channel_length"]) * 1e-15
    c_q = 1e-14
    np.testing.assert_allclose(
        jax.grad(c_gd)(c_q), 0.5 * (c_sheet / (c_sheet + c_q)) ** 2, rtol=1e-6
    )
    np.testing.assert_array_equal(jax.grad(c_gd)(jnp.inf), 0.0)


def test_rejects_wrong_terminals(tmp_path: Path) -> None:
    data = build(tmp_path, "test_wrong", ("a", "b", "c"), excluded)
    with pytest.raises(ValueError, match="terminals"):
        jofet_capacitances(dataset=data)
