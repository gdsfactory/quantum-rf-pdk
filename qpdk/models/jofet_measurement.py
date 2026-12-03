r"""Metrics for comparing JoFET transport and gate-pulse traces with the model.

These helpers reduce a measured or simulated trace to the few numbers that
the compact model in :mod:`qpdk.models.jofet` predicts, so that both sides of
a comparison go through the same extraction.

**Current-voltage sweeps** — On an up-sweep the junction switches to the
resistive state at the switching current :math:`I_\text{sw}`, the first
current at which :math:`|V|` exceeds a voltage criterion
:math:`V_\text{th}`. On a down-sweep it returns to the zero-voltage state at
the retrapping current :math:`I_\text{r}`, the first current at which
:math:`|V| \le V_\text{th}`. Both are linearly interpolated between the two
samples that bracket the criterion. :math:`I_\text{sw}` depends on
:math:`V_\text{th}`: for the overdamped RSJ curve of
:func:`~qpdk.models.jofet.rsj_mean_voltage` it is

.. math::

    I_\text{sw} = \sqrt{I_\text{c}^2 + (V_\text{th} / R_\text{n})^2},

so compare model and measurement at the same criterion. In an underdamped
junction (:math:`\beta_\text{c} \gtrsim 1`) :math:`I_\text{r} < I_\text{sw}`
:cite:`stewartCurrentVoltageCharacteristicsJosephson1968,McCumber1968`;
the overdamped RSJ curve has no hysteresis. Far above
:math:`I_\text{c}` the slope :math:`\mathrm{d}V / \mathrm{d}I` approaches
:math:`R_\text{n}`.

**Gate pulses** — A step of the gate voltage moves the junction between two
operating points. :func:`gate_pulse_metrics` reports the voltage step, the
10 %–90 % rise time, the settling time into a tolerance band and the
feedthrough, the largest excursion outside the band spanned by the initial
and final voltage. Times are measured from the gate edge, which must be
given on the same time axis as the trace: comparing a model with a
measurement on an assumed trigger origin would turn a timing offset into a
fake delay, so a missing edge time is an error. Rise and settling times come
from level crossings, which white noise of standard deviation
:math:`\sigma` triggers by chance. They are reported only if the levels sit
at least :math:`z \sigma` away from the voltage they are crossing from,
where :math:`z \ge 3` is chosen so that noise alone crosses with
probability below 1 % anywhere among the samples after the edge. Otherwise
they are NaN rather than a number dominated by noise.
"""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from qpdk.logger import logger
from qpdk.models.jit import jit

__all__ = [
    "GatePulseMetrics",
    "gate_pulse_metrics",
    "resistive_slope",
    "retrapping_current",
    "switching_current",
]

_MIN_NOISE_SAMPLES = 5
_TAIL_FRACTION = 0.2
_MIN_NOISE_MARGIN = 3.0
_FALSE_CROSSING_PROBABILITY = 0.01


def _first_crossing(
    current: ArrayLike, voltage: ArrayLike, threshold: ArrayLike, *, resistive: bool
) -> jax.Array:
    """Interpolated current where ``|voltage|`` first enters the target state.

    Returns:
        The current in A, or NaN if the state is never reached or the sweep
        starts in it.
    """
    i = jnp.asarray(current, dtype=float)
    v = jnp.abs(jnp.asarray(voltage, dtype=float))
    in_state = v > threshold if resistive else v <= threshold
    k = jnp.argmax(in_state)
    found = jnp.any(in_state) & (k > 0)
    k0 = jnp.maximum(k - 1, 0)
    dv = v[k] - v[k0]
    frac = jnp.clip((threshold - v[k0]) / jnp.where(dv != 0, dv, 1.0), 0.0, 1.0)
    return jnp.where(found, i[k0] + frac * (i[k] - i[k0]), jnp.nan)


@jit
def switching_current(
    current: ArrayLike, voltage: ArrayLike, threshold: ArrayLike
) -> jax.Array:
    r"""Switching current :math:`I_\text{sw}` of a current up-sweep.

    The first current, in sweep order, at which :math:`|V| > V_\text{th}`,
    interpolated linearly between the bracketing samples. Pick
    :math:`V_\text{th}` well above the voltage noise, or a noise spike
    triggers the criterion early.

    Args:
        current: Bias current in A, in sweep order with :math:`|I|` increasing.
        voltage: Junction voltage in V, same shape as ``current``.
        threshold: Voltage criterion :math:`V_\text{th}` in V.

    Returns:
        :math:`I_\text{sw}` in A with the sign of the sweep, or NaN if the
        criterion is never met or the sweep already starts resistive.
    """
    return _first_crossing(current, voltage, threshold, resistive=True)


@jit
def retrapping_current(
    current: ArrayLike, voltage: ArrayLike, threshold: ArrayLike
) -> jax.Array:
    r"""Retrapping current :math:`I_\text{r}` of a current down-sweep.

    The first current, in sweep order, at which :math:`|V| \le V_\text{th}`,
    interpolated linearly between the bracketing samples.

    Args:
        current: Bias current in A, in sweep order with :math:`|I|` decreasing.
        voltage: Junction voltage in V, same shape as ``current``.
        threshold: Voltage criterion :math:`V_\text{th}` in V.

    Returns:
        :math:`I_\text{r}` in A with the sign of the sweep, or NaN if the
        junction never retraps or the sweep already starts superconducting.
    """
    return _first_crossing(current, voltage, threshold, resistive=False)


@jit
def resistive_slope(
    current: ArrayLike,
    voltage: ArrayLike,
    current_min: ArrayLike,
    current_max: ArrayLike,
) -> jax.Array:
    r"""Least-squares slope :math:`\mathrm{d}V / \mathrm{d}I` in a current window.

    Fits a straight line to the samples with
    :math:`I_\text{min} \le I \le I_\text{max}`. Well above
    :math:`I_\text{c}` the slope of the RSJ curve approaches
    :math:`R_\text{n}`; at :math:`I = 3 I_\text{c}` it is still
    :math:`1.06\,R_\text{n}`. The window is in signed current, so a negative
    branch needs a negative window.

    Args:
        current: Bias current in A.
        voltage: Junction voltage in V, same shape as ``current``.
        current_min: Lower window edge :math:`I_\text{min}` in A.
        current_max: Upper window edge :math:`I_\text{max}` in A.

    Returns:
        Slope in Ω, or NaN if fewer than three samples, or fewer than two
        distinct currents, fall in the window.
    """
    i = jnp.asarray(current, dtype=float)
    v = jnp.asarray(voltage, dtype=float)
    w = (i >= current_min) & (i <= current_max)
    n = jnp.sum(w)
    i_mean = jnp.sum(jnp.where(w, i, 0.0)) / jnp.maximum(n, 1)
    v_mean = jnp.sum(jnp.where(w, v, 0.0)) / jnp.maximum(n, 1)
    di = jnp.where(w, i - i_mean, 0.0)
    dv = jnp.where(w, v - v_mean, 0.0)
    sxx = jnp.sum(di**2)
    slope = jnp.sum(di * dv) / jnp.where(sxx > 0, sxx, 1.0)
    distinct = jnp.sum(w & (jnp.abs(di) > 0)) >= 2
    return jnp.where((n >= 3) & distinct, slope, jnp.nan)


class GatePulseMetrics(NamedTuple):
    r"""Response of the junction voltage to one gate edge.

    All times are measured from the gate edge. Fields that cannot be resolved
    against the noise are NaN.

    Attributes:
        step: Voltage step :math:`V_\text{final} - V_\text{before}` in V.
        noise: Voltage noise :math:`\sigma` in V, as given or estimated from
            the samples before the edge.
        rise_time: 10 %–90 % rise time in s, or NaN if the step is not
            resolved: :math:`0.1\,|\Delta V| \le z \sigma` (see the module
            docstring) or :math:`|\Delta V|` at most :math:`10^{-3}` of the
            peak-to-peak voltage of the trace. A feedthrough spike in the
            direction of the step that passes 90 % at the edge gives 0.
        settling_time: Time in s after which the voltage stays within the
            tolerance band around :math:`V_\text{final}`, or NaN if the step
            is not resolved, the band half-width is at most :math:`z \sigma`,
            or the trace has not settled by its end.
        feedthrough: Largest excursion in V outside the range between
            :math:`V_\text{before}` and :math:`V_\text{final}`, for example
            a capacitive spike or overshoot. Compare it with ``noise``: an
            excursion of a few :math:`\sigma` is not significant.
    """

    step: float
    noise: float
    rise_time: float
    settling_time: float
    feedthrough: float


def _time_at_level(t: jax.Array, y: jax.Array, level: float) -> float:
    """First time at which ``y >= level``, interpolated; NaN if never."""
    above = y >= level
    if not bool(jnp.any(above)):
        return math.nan
    k = int(jnp.argmax(above))
    if k == 0:
        return float(t[0])
    frac = (level - y[k - 1]) / (y[k] - y[k - 1])
    return float(t[k - 1] + frac * (t[k] - t[k - 1]))


def gate_pulse_metrics(
    time: ArrayLike,
    voltage: ArrayLike,
    edge_time: float,
    *,
    tolerance: float = 0.02,
    noise: float | None = None,
) -> GatePulseMetrics:
    r"""Rise, settling and feedthrough of the voltage response to a gate edge.

    The trace should hold one gate edge: samples before ``edge_time`` give
    :math:`V_\text{before}` (median) and, unless ``noise`` is given, the noise
    :math:`\sigma` (standard deviation). The median of the last 20 % of the
    samples after the edge gives :math:`V_\text{final}`, so the trace must
    extend well past settling; if the two halves of that tail differ by more
    than the tolerance band, a warning is logged and ``settling_time`` is
    NaN. Rise and settling times are interpolated
    between samples. This is post-processing on concrete arrays and is not
    traceable by :func:`jax.jit`.

    Args:
        time: Sample times in s, strictly increasing, on the same time axis
            (trigger origin) as ``edge_time``.
        voltage: Junction voltage in V, same shape as ``time``.
        edge_time: Time of the gate edge in s. Required: there is no default
            trigger origin.
        tolerance: Half-width of the settling band as a fraction of
            :math:`|\Delta V|`.
        noise: Known voltage noise :math:`\sigma` in V. If None, it is
            estimated from the samples before the edge.

    Returns:
        The extracted :class:`GatePulseMetrics`.

    Raises:
        ValueError: If ``edge_time`` is missing or not finite, if it lies
            outside the trace, if ``time`` is not strictly increasing or the
            shapes differ, if ``tolerance`` or ``noise`` is invalid, or if
            ``noise`` is None and fewer than five samples precede the edge.
    """
    t = jnp.asarray(time, dtype=float)
    v = jnp.asarray(voltage, dtype=float)
    if t.ndim != 1 or t.shape != v.shape:
        raise ValueError("time and voltage must be 1-D arrays of the same length")
    if t.size < 2 or not bool(jnp.all(jnp.diff(t) > 0)):
        raise ValueError("time must be strictly increasing")
    if edge_time is None or not math.isfinite(edge_time):
        raise ValueError(
            "edge_time is required: give the gate edge on the time axis of the "
            "trace instead of assuming a trigger origin"
        )
    if not float(t[0]) < edge_time <= float(t[-1]):
        raise ValueError(
            f"edge_time {edge_time} lies outside the trace "
            f"({float(t[0])} to {float(t[-1])})"
        )
    if not 0 < tolerance < 1:
        raise ValueError(f"tolerance must be between 0 and 1, got {tolerance}")

    before = t < edge_time
    v_pre = v[before]
    t_post, v_post = t[~before] - edge_time, v[~before]
    if noise is None:
        if v_pre.size < _MIN_NOISE_SAMPLES:
            raise ValueError(
                f"cannot estimate the noise from {v_pre.size} samples before the "
                f"edge (need {_MIN_NOISE_SAMPLES}); pass noise explicitly"
            )
        noise = float(jnp.std(v_pre, ddof=1))
    elif not (math.isfinite(noise) and noise >= 0):
        raise ValueError(f"noise must be finite and non-negative, got {noise}")

    v_before = float(jnp.median(v_pre))
    n_tail = max(1, math.ceil(_TAIL_FRACTION * v_post.size))
    v_final = float(jnp.median(v_post[-n_tail:]))
    step = v_final - v_before
    low, high = min(v_before, v_final), max(v_before, v_final)
    feedthrough = max(0.0, float(jnp.max(v_post)) - high, low - float(jnp.min(v_post)))

    # Noise margin z: white noise exceeds z sigma among the post-edge samples
    # with probability below _FALSE_CROSSING_PROBABILITY.
    tail = _FALSE_CROSSING_PROBABILITY / (2 * v_post.size)
    z = max(_MIN_NOISE_MARGIN, -float(jax.scipy.special.ndtri(tail)))
    # The span floor keeps a numerically zero step on a noise-free trace
    # from counting as resolved.
    floor = max(10 * z * noise, 1e-3 * float(jnp.ptp(v)))
    rise_time = settling_time = math.nan
    if abs(step) > floor:
        y = (v_post - v_before) / step
        rise_time = _time_at_level(t_post, y, 0.9) - _time_at_level(t_post, y, 0.1)
        band = tolerance * abs(step)
        half = n_tail // 2
        drift = (
            abs(float(jnp.median(v_post[-half:]) - jnp.median(v_post[-n_tail:-half])))
            if half >= 2
            else 0.0
        )
        if drift > band:
            logger.warning(
                "The voltage still drifts by {:.3g} V across the last {} samples, "
                "more than the settling band of {:.3g} V; extend the trace past "
                "settling",
                drift,
                n_tail,
                band,
            )
        elif band > z * noise:
            error = jnp.abs(v_post - v_final)
            outside = jnp.nonzero(error > band)[0]
            if outside.size == 0:
                settling_time = 0.0
            elif int(outside[-1]) < v_post.size - 1:
                k = int(outside[-1])
                frac = (error[k] - band) / (error[k] - error[k + 1])
                settling_time = float(t_post[k] + frac * (t_post[k + 1] - t_post[k]))

    return GatePulseMetrics(
        step=step,
        noise=noise,
        rise_time=rise_time,
        settling_time=settling_time,
        feedthrough=feedthrough,
    )
