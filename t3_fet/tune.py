"""Hyper-parameter search over the grid `config.TUNE["space"][kind]`, scored by cross-validation on the
records passed in (the training part of the caller).

method "ballet" (`config.TUNE["method"]`): Bayesian optimisation with adaptive level-set estimation
(BALLET, Zhang et al., ICML 2023), the method of the study.
    1. Evaluate the warm start and further random candidates up to `init`.
    2. Fit a Gaussian process to the scores over the encoded grid; confidence bounds mu +/- kappa sigma.
    3. Region of interest (ROI): candidates whose upper bound reaches the largest lower bound.
    4. Fit a local Gaussian process inside the ROI and evaluate the ROI candidate with the largest upper bound.
    5. Repeat 2-4 until `trials` candidates are evaluated.
method "random": `trials` candidates drawn from the grid.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np

from . import config
from .train import cv_folds, fit, graph, metrics

METHODS = ("ballet", "random")


def encode(grid: list[dict], space: dict) -> np.ndarray:
    """Candidates -> [0, 1]^d. Numeric values on a linear axis (log axis when they span >= 10x), others by position."""
    cols = []
    for key, values in space.items():
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            x = np.array([g[key] for g in grid], float)
            lo, hi = float(min(values)), float(max(values))
            if lo > 0 and hi / lo >= 10:
                x, lo, hi = np.log(x), np.log(lo), np.log(hi)
        else:
            x = np.array([values.index(g[key]) for g in grid], float)
            lo, hi = 0.0, float(len(values) - 1)
        cols.append((x - lo) / (hi - lo) if hi > lo else np.zeros(len(grid)))
    return np.column_stack(cols)


def _gp(X: np.ndarray, y: np.ndarray):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * Matern(np.full(X.shape[1], 0.5), (1e-2, 1e2), nu=2.5)
              + WhiteKernel(1e-3, (1e-6, 1e-1)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=2).fit(X, y)


def ballet(X: np.ndarray, score, trials: int, init: int, kappa: float, start: list[int] | None = None) -> list[int]:
    """BALLET over the encoded candidates X; score(i) -> objective of candidate i. Returns the order evaluated."""
    n = len(X)
    trials = min(trials, n)
    seen = list(dict.fromkeys(start or []))[:trials]
    while len(seen) < min(max(init, 1), trials):
        pick = int(np.random.permutation(n)[0])
        if pick not in seen:
            seen.append(pick)
    ys = [score(i) for i in seen]
    while len(seen) < trials:
        y = np.asarray(ys)
        glob = _gp(X[seen], y)
        mu, sd = glob.predict(X, return_std=True)
        roi = mu + kappa * sd >= (mu - kappa * sd).max()
        inside = [j for j, i in enumerate(seen) if roi[i]]
        local = _gp(X[seen][inside], y[inside]) if len(inside) >= 3 else glob
        mu_l, sd_l = local.predict(X, return_std=True)
        acq = np.where(roi, mu_l + kappa * sd_l, -np.inf)
        acq[seen] = -np.inf
        if not np.isfinite(acq).any():          # every ROI candidate evaluated: continue on the global bound
            acq = mu + kappa * sd
            acq[seen] = -np.inf
        nxt = int(np.argmax(acq))
        seen.append(nxt)
        ys.append(score(nxt))
    return seen


def search(kind: str = "dte_gnn", records: list[dict] | None = None, trials: int | None = None,
           folds: int | None = None, profile: str = "quick", task: str = "ldl", groups: str | None = None,
           method: str | None = None):
    """-> (best parameters, list of evaluated candidates with their fold scores)."""
    from . import data
    t = config.TUNE
    records = data.load_records() if records is None else records
    trials = t["trials"] if trials is None else trials
    folds = config.PROFILES[profile]["tune_folds"] if folds is None else folds
    method = t["method"] if method is None else method
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    space = t["space"][kind]
    grid = [dict(zip(space, values)) for values in itertools.product(*space.values())]
    splits = list(cv_folds(records, folds, groups, task))
    rows, objective = [], t["objective"]

    def score(i: int) -> float:
        scores = []
        for train_records, val_records in splits:
            model = fit(kind, train_records, grid[i], profile, task, groups)
            val_graphs = graph.build_all(val_records, task, model.params.get("self_loops", True))
            if not val_graphs:
                continue
            proba = model.predict_proba(val_graphs)
            scores.append(metrics([g["y"] for g in val_graphs], proba.argmax(1), proba, task)[objective])
        value = float(np.mean(scores)) if scores else 0.0
        rows.append({**grid[i], **{f"fold{j + 1}": s for j, s in enumerate(scores)},
                     f"mean_{objective}": value, "order": len(rows) + 1})
        return value

    if method == "ballet":
        warm = {k: v for k, v in t["warm_start"].items() if k in space}
        start = [i for i, g in enumerate(grid) if all(g[k] == v for k, v in warm.items())][:1]
        ballet(encode(grid, space), score, trials, t["ballet"]["init"], t["ballet"]["kappa"], start)
    else:
        for i in np.random.permutation(len(grid))[:min(trials, len(grid))]:
            score(int(i))
    rows.sort(key=lambda r: r[f"mean_{objective}"], reverse=True)
    best = {k: rows[0][k] for k in space}
    return best, rows
