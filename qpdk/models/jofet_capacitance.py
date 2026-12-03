r"""Palace capacitances of the graphene JoFET.

Two electrostatic datasets from ``qpdk/models/datasets/recipes/jofet.py`` bound
how the graphene sheet takes part in gate loading:

- ``jofet_palace`` leaves the graphene out. Its Maxwell matrix over ``d``,
  ``s`` and ``g`` gives the gate-to-contact capacitances
  :math:`C_\text{dg}`, :math:`C_\text{sg}` and the contact-to-contact
  :math:`C_\text{ds}`. Their gate sum
  :math:`C_\text{metal} = C_\text{dg} + C_\text{sg}` is the lower bound on gate
  loading.
- ``jofet_channel_palace`` replaces the graphene with an ideal conductor joined
  to both contacts. The gate-to-channel capacitance is the geometric limit
  :math:`C_\text{geo}`.

A real sheet adds its quantum capacitance :math:`C_\text{q}` in series with
the sheet share :math:`C_\text{sheet} = C_\text{geo} - C_\text{metal}` only,

.. math::

    C_\text{g} = C_\text{metal}
        + \left(\frac{1}{C_\text{sheet}} + \frac{1}{C_\text{q}}\right)^{-1},

with the sheet term split equally between drain and source (Meyer). Ground is
the doped-silicon back gate. The geometric :math:`C_\text{ds}` is the contacts alone; the
junction capacitance of the channel is a separate circuit input and is not
added here.
"""

from functools import cache
from pathlib import Path

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from qpdk.models.datasets import Dataset, GridInterpolator, check_maxwell

__all__ = [
    "JOFET_CHANNEL_DATASET",
    "JOFET_DATASET",
    "jofet_capacitances",
    "jofet_gate_capacitances",
]

JOFET_DATASET = "jofet_palace"
"""Graphene-excluded dataset, terminals ``d``, ``s``, ``g``."""
JOFET_CHANNEL_DATASET = "jofet_channel_palace"
"""Ideal-channel dataset, terminals ``channel``, ``g``."""

_TERMINALS = {
    JOFET_DATASET: ("d", "s", "g"),
    JOFET_CHANNEL_DATASET: ("channel", "g"),
}


def _lookup_from(
    data: Dataset, layout: str, terminals: tuple[str, ...]
) -> GridInterpolator:
    """Check the terminals and Maxwell matrices, then build the interpolator."""
    grid = data.grid("maxwell_capacitance", allow_missing=False, layout=layout)
    if grid.terminals != terminals:
        msg = f"Expected terminals {terminals}, got {grid.terminals}"
        raise ValueError(msg)
    check_maxwell(grid.values)
    return GridInterpolator(grid)


@cache
def _cached_lookup(
    location: Path | str, layout: str, terminals: tuple[str, ...]
) -> GridInterpolator:
    """Open a dataset by name or path once per process and layout."""
    return _lookup_from(Dataset(location), layout, terminals)


def _lookup(
    dataset: Dataset | Path | str, layout: str, terminals: tuple[str, ...]
) -> GridInterpolator:
    """Load one layout variant outside numerical evaluation."""
    if isinstance(dataset, Dataset):
        return _lookup_from(dataset, layout, terminals)
    return _cached_lookup(dataset, layout, terminals)


def jofet_capacitances(
    *,
    channel_length: ArrayLike = 0.35,
    channel_width: ArrayLike = 20.0,
    layout: str = "intrinsic",
    dataset: Dataset | Path | str = JOFET_DATASET,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    r"""Return the graphene-excluded JoFET capacitances, in F.

    From the Maxwell matrix :math:`C` over drain, source and gate:
    :math:`C_\text{dg} = -C_{dg}`, :math:`C_\text{sg} = -C_{sg}` and
    :math:`C_\text{ds} = -C_{ds}`. The graphene is left out, so the gate
    terms are the contact-metal share of gate loading only; see
    :func:`jofet_gate_capacitances` for the channel.

    The stored grid holds the default :func:`~qpdk.cells.jofet` channel only;
    other dimensions return NaN. Supports JIT, vmap and grad.

    Args:
        channel_length: Source-drain gap in µm.
        channel_width: Channel width in µm.
        layout: ``"intrinsic"`` for :func:`~qpdk.cells.jofet` or ``"access"``
            for :func:`~qpdk.cells.jofet_gate_access`; static under JIT.
        dataset: Dataset or path with terminals ``d``, ``s``, ``g``.

    Returns:
        ``(C_dg, C_sg, C_ds)`` in F, each with the broadcast input shape.
    """
    with jax.ensure_compile_time_eval():
        lookup = _lookup(dataset, layout, _TERMINALS[JOFET_DATASET])
    c = lookup(channel_length=channel_length, channel_width=channel_width)
    return -c[..., 0, 2], -c[..., 1, 2], -c[..., 0, 1]


def jofet_gate_capacitances(
    *,
    quantum_capacitance: ArrayLike = jnp.inf,
    channel_length: ArrayLike = 0.35,
    channel_width: ArrayLike = 20.0,
    layout: str = "intrinsic",
    dataset: Dataset | Path | str = JOFET_DATASET,
    channel_dataset: Dataset | Path | str = JOFET_CHANNEL_DATASET,
) -> tuple[jax.Array, jax.Array]:
    r"""Return the gate loading split onto drain and source, in F.

    .. math::

        S = \left(\frac{1}{C_\text{geo} - C_\text{metal}}
            + \frac{1}{C_\text{q}}\right)^{-1},
        \qquad C_\text{gd} = C_\text{dg} + \frac{S}{2},
        \qquad C_\text{gs} = C_\text{sg} + \frac{S}{2}

    with :math:`C_\text{metal} = C_\text{dg} + C_\text{sg}` from the
    graphene-excluded dataset and :math:`C_\text{geo}` from the ideal-channel
    dataset. ``quantum_capacitance=inf`` gives the ideal-channel limit and
    ``0`` the graphene-excluded lower bound. For graphene,
    :math:`C_\text{q} = c_\text{q} L W` with the per-area
    :math:`c_\text{q} = 2 e^2 |E_\text{F}| / (\pi \hbar^2 v_\text{F}^2)`,
    the degenerate (:math:`|E_\text{F}| \gg k_\text{B} T`) limit, which
    depends on the gate bias. It ignores the residual-carrier floor of real
    sheets, so :math:`E_\text{F} \to 0` understates :math:`C_\text{q}`.

    Both limits are exact; between them the reduction is approximate. The sheet
    share :math:`C_\text{geo} - C_\text{metal}` takes :math:`C_\text{metal}`
    from a solve without the sheet, which does not screen the gate-to-contact
    field, and the series form :math:`S` neglects the sheet's own coupling to
    the back gate. For the default channel the shipped sheet share, 10.6 fF,
    is below the roughly 11 fF of a fringe-free plate under the stem: part of
    the contact fringe field that a real sheet would carry is booked to
    :math:`C_\text{metal}` instead, so for finite :math:`C_\text{q}` the
    result leans towards the metal-only bound, by an amount of order 1 fF.
    The sheet term is split equally between drain and source,
    the Meyer model of a channel in its linear regime.
    Supports JIT, vmap and grad in ``quantum_capacitance``; dimensions off
    the stored grid return NaN.

    Args:
        quantum_capacitance: Total sheet quantum capacitance :math:`C_\text{q}`
            in F.
        channel_length: Source-drain gap in µm.
        channel_width: Channel width in µm.
        layout: ``"intrinsic"`` or ``"access"``; static under JIT.
        dataset: Graphene-excluded dataset, terminals ``d``, ``s``, ``g``.
        channel_dataset: Ideal-channel dataset, terminals ``channel``, ``g``.

    Returns:
        ``(C_gd, C_gs)`` in F, each with the broadcast input shape.
    """
    c_dg, c_sg, _ = jofet_capacitances(
        channel_length=channel_length,
        channel_width=channel_width,
        layout=layout,
        dataset=dataset,
    )
    with jax.ensure_compile_time_eval():
        lookup = _lookup(channel_dataset, layout, _TERMINALS[JOFET_CHANNEL_DATASET])
    c_geo = -lookup(channel_length=channel_length, channel_width=channel_width)[
        ..., 0, 1
    ]
    c_sheet = c_geo - (c_dg + c_sg)
    c_q = jnp.asarray(quantum_capacitance, dtype=float)
    # (1/C_sheet + 1/C_q)^-1, finite at C_q = 0 and C_q = inf. The inf
    # branch is masked before the division so its gradient stays finite too.
    ideal = jnp.isinf(c_q)
    finite = jnp.where(ideal, 1.0, c_q)
    series = jnp.where(ideal, c_sheet, c_sheet * finite / (c_sheet + finite))
    return c_dg + series / 2, c_sg + series / 2
