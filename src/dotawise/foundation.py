"""TabPFN (a pretrained tabular foundation model) as a win-probability model and benchmark (D29).

TabPFN does no gradient training on our data: it reads a "context" of labelled rows and predicts
new rows in one forward pass. Its pretraining covers up to 10,000 context rows, while we have
~455k training rows (about 43 per match). So one context per minute: at minute m, the training
matches' rows at minute m, one per match, up to `n_context` of them. Rows of one match are never
mixed into the same context twice, and the context only ever holds training matches.

`torch` is optional (uv group "tabpfn"). Import it before lightgbm in a script that uses both:
the two ship separate OpenMP runtimes, and loading lightgbm's first crashes torch on macOS.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import polars as pl

EPS = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def logit_blend(p_a: np.ndarray, p_b: np.ndarray, w: float) -> np.ndarray:
    """w * logit(p_a) + (1 - w) * logit(p_b), back to a probability."""
    z = w * logit(p_a) + (1 - w) * logit(p_b)
    return 1 / (1 + np.exp(-z))


def choose_weight(
    y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, grid: np.ndarray | None = None
) -> float:
    """The blend weight on model a with the lowest log loss on (validation) rows."""
    grid = np.linspace(0, 1, 21) if grid is None else grid
    yy = y.astype(float)

    def loss(w: float) -> float:
        p = np.clip(logit_blend(p_a, p_b, w), EPS, 1 - EPS)
        return float(-np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p)))

    return float(min(grid, key=loss))


def default_factory(
    version: str = "v2", device: str = "auto", seed: int = 0, **overrides: Any
) -> Callable[[], Any]:
    """A TabPFN classifier maker for the given checkpoint version (v2 needs no licence login).
    `overrides` go to TabPFN, e.g. n_estimators=16."""

    def make() -> Any:
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        return TabPFNClassifier.create_default_for_version(
            ModelVersion(version), device=device, random_state=seed, **overrides
        )

    return make


class PerMinuteTabPFN:
    """One TabPFN context per game minute; a minute without its own context uses the nearest."""

    name = "tabpfn"

    def __init__(
        self,
        features: list[str],
        n_context: int = 10_000,
        minutes: list[int] | None = None,
        factory: Callable[[], Any] | None = None,
        seed: int = 0,
    ):
        self.features = features
        self.n_context = n_context
        self.minutes = minutes
        self.factory = factory or default_factory(seed=seed)
        self.seed = seed
        self.models: dict[int, Any] = {}
        self.context_size: dict[int, int] = {}

    def _x(self, df: pl.DataFrame) -> np.ndarray:
        return df.select(self.features).to_numpy().astype(np.float32)

    def fit(self, df: pl.DataFrame, y: np.ndarray) -> PerMinuteTabPFN:
        rng = np.random.default_rng(self.seed)
        mins = df["minute"].to_numpy()
        wanted = self.minutes if self.minutes is not None else sorted(set(mins.tolist()))
        for m in wanted:
            idx = np.flatnonzero(mins == m)
            if len(idx) < 2 or len(set(y[idx].tolist())) < 2:
                continue
            if len(idx) > self.n_context:
                idx = rng.choice(idx, self.n_context, replace=False)
            clf = self.factory()
            clf.fit(self._x(df[idx]), y[idx])
            self.models[int(m)] = clf
            self.context_size[int(m)] = len(idx)
        assert self.models, "no minute had enough rows"
        return self

    def nearest(self, minute: int) -> int:
        return min(self.models, key=lambda k: (abs(k - minute), k))

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        out = np.empty(df.height)
        mins = df["minute"].to_numpy()
        x = self._x(df)
        for m in sorted(set(mins.tolist())):
            rows = np.flatnonzero(mins == m)
            clf = self.models[self.nearest(int(m))]
            proba = clf.predict_proba(x[rows])
            pos = list(clf.classes_).index(1)
            out[rows] = proba[:, pos]
        return out


class PerMinuteCalibrator:
    """Platt scaling on the logit, one (a, b) per minute: p' = sigmoid(a * logit(p) + b).

    a < 1 softens over-confident predictions. Fit on validation rows only; a minute without its
    own fit uses the nearest fitted minute.
    """

    def __init__(self) -> None:
        self.params: dict[int, tuple[float, float]] = {}

    def fit(self, y: np.ndarray, p: np.ndarray, minutes: np.ndarray) -> PerMinuteCalibrator:
        import inspect

        from sklearn.linear_model import LogisticRegression

        # Near-unpenalised Platt fit. scikit-learn 1.10 added `alpha` and deprecated `C`; 1.9 (the
        # newest release for Python 3.11) only has `C`. alpha = 1 / C.
        weak = (
            {"alpha": 1e-6}
            if "alpha" in inspect.signature(LogisticRegression).parameters
            else {"C": 1e6}
        )
        for m in sorted(set(minutes.tolist())):
            rows = minutes == m
            if len(set(y[rows].tolist())) < 2:
                continue
            lr = LogisticRegression(**weak).fit(logit(p[rows]).reshape(-1, 1), y[rows])
            self.params[int(m)] = (float(lr.coef_[0, 0]), float(lr.intercept_[0]))
        return self

    def transform(self, p: np.ndarray, minutes: np.ndarray) -> np.ndarray:
        out = np.empty(len(p))
        for m in sorted(set(minutes.tolist())):
            rows = minutes == m
            k = min(self.params, key=lambda q: (abs(q - m), q))
            a, b = self.params[k]
            out[rows] = 1 / (1 + np.exp(-(a * logit(p[rows]) + b)))
        return out
