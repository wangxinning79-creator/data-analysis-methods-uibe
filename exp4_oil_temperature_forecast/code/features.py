"""Feature engineering for the transformer oil-temperature forecasting task.

All functions operate on one sample at a time.  They never use statistics from
any other sample and therefore satisfy the student-package independence rule.
"""
from __future__ import annotations

import numpy as np

SEED = 20261221
HISTORY = 168
HORIZON = 96
FIRST_FUTURE_ROW = 72  # zero-based row whose plan becomes effective at h = 1


def effective_mode(x: np.ndarray) -> np.ndarray:
    """Forward-fill the cumulative operating-mode instruction.

    Parameters
    ----------
    x : ndarray, shape (..., 168, 6)
        The fifth column (index 4) is +1, -1, or 0 (keep previous mode).

    Returns
    -------
    ndarray, shape (..., 168)
        Effective mode in {-1, +1} at every plan-effective hour.
    """
    e = x[..., 4].astype(np.float32, copy=True)
    last = np.maximum.accumulate(
        np.where(e != 0, np.arange(e.shape[-1]), -1), axis=-1
    )
    return np.take_along_axis(e, last, axis=-1)


def poly_channels(x: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Curated nonlinear channels used by the best distributed-lag ridge model.

    The list was built from residual diagnosis: load enters approximately as a
    cubic, and its slope depends on operating mode.  Cooling has little
    marginal correlation but clear interactions with load, disturbance,
    ambient temperature and auxiliary heat.
    """
    l, c, d, a = (x[..., j].astype(np.float32) for j in range(4))
    aux = x[..., 5].astype(np.float32)
    mode = effective_mode(x)
    return [
        ("load", l),
        ("cool", c),
        ("disturb", d),
        ("ambient", a),
        ("mode", mode),
        ("aux", aux),
        ("load^2", l * l),
        ("load^3", l * l * l),
        ("load*mode", l * mode),
        ("load^2*mode", l * l * mode),
        ("load*cool", l * c),
        ("load*disturb", l * d),
        ("disturb^2", d * d),
        ("load^2*cool", l * l * c),
        ("cool*aux", c * aux),
        ("cool*ambient", c * a),
        ("cool*disturb", c * d),
        ("aux^3", aux * aux * aux),
    ]


def poly_design(x: np.ndarray) -> np.ndarray:
    """Flatten the 18 curated channels into a design matrix (N, 18*168)."""
    channels = poly_channels(x)
    return np.stack([z for _, z in channels], axis=2).reshape(len(x), -1)


def raw_mode_design(x: np.ndarray) -> np.ndarray:
    """Raw continuous covariates plus forward-filled effective mode (N, 6*168)."""
    mode = effective_mode(x)
    z = np.concatenate(
        [x[..., :4], mode[..., None], x[..., 5:6]], axis=-1
    ).astype(np.float32)
    return z.reshape(len(x), -1)


def relative_lag_features(
    x: np.ndarray, h: int
) -> tuple[np.ndarray, list[str]]:
    """Features measured relative to forecast horizon h (1-based).

    Row 72+h-1 of x is the plan effective at the target hour.  Features use
    only plans up to that hour; no future-after-target variable is included.
    """
    if not 1 <= h <= HORIZON:
        raise ValueError("h must be in 1..96")
    n = len(x)
    z = np.concatenate(
        [x[..., :4], effective_mode(x)[..., None], x[..., 5:6]], axis=-1
    ).astype(np.float32)
    names6 = ["load", "cool", "disturb", "ambient", "mode", "aux"]
    ti = FIRST_FUTURE_ROW + h - 1
    lags = list(range(16)) + [18, 20, 22, 24, 28, 32, 36, 40, 48, 56, 64, 72]
    wins = [3, 6, 12, 24, 48, 72]
    cols: list[np.ndarray] = []
    names: list[str] = []
    for k in lags:
        cols.append(z[:, ti - k, :])
        names.extend(f"{n}_lag{k}" for n in names6)
    for w in wins:
        block = z[:, ti - w + 1 : ti + 1, :]
        cols.append(block.mean(axis=1))
        cols.append(block.std(axis=1))
        names.extend(f"{n}_mean{w}" for n in names6)
        names.extend(f"{n}_std{w}" for n in names6)
    # Age since the most recent mode switch and number of switches so far.
    eff = z[:, :, 4]
    age = np.zeros((n, HISTORY), dtype=np.float32)
    changes = np.zeros((n, HISTORY), dtype=np.float32)
    age[:, 0] = 0
    for t in range(1, HISTORY):
        same = eff[:, t] == eff[:, t - 1]
        age[:, t] = np.where(same, age[:, t - 1] + 1, 0)
        changes[:, t] = changes[:, t - 1] + (~same)
    cols.extend([age[:, ti : ti + 1], changes[:, ti : ti + 1], eff[:, :1]])
    names.extend(["mode_age", "mode_changes", "initial_mode"])
    return np.concatenate(cols, axis=1).astype(np.float32), names


def chronological_effective_arrays(x: np.ndarray) -> np.ndarray:
    """Return (N, 168, 6) with the raw command column replaced by effective mode."""
    z = x[..., :6].astype(np.float32, copy=True)
    z[..., 4] = effective_mode(x)
    return z
