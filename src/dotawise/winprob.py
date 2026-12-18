"""Win-probability models: P(Radiant wins | state at minute t). See SPEC §6.1, DECISIONS.md.

* Splits are by match start time (train < val < test); my own games are never in any of them.
* Baseline: logistic regression on networth lead and minute (plus their interaction, so a lead
  can matter differently early vs late).
* Main: LightGBM with monotone constraints on the obviously-signed features, early stopping on
  the validation block.
* Evaluation at fixed minutes (5/10/20/30/40) -> one row per match per bucket, so bootstrap
  resampling over matches gives honest CIs.
"""

from __future__ import annotations

import inspect
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import BASE_FEATURES

BUCKETS = (5, 10, 20, 30, 40)
MONOTONE = {
    "nw_lead": 1,
    "xp_lead": 1,
    "kill_diff": 1,
    "nw_lead_rel": 1,
    "rad_towers_lost": -1,
    "dire_towers_lost": 1,
    "rad_dead": -1,
    "dire_dead": 1,
    "dead_diff": -1,
    "draft_wr": 1,
    "rad_t_lost": -1,
    "dire_t_lost": 1,
    "rad_t4_lost": -1,
    "dire_t4_lost": 1,
    "rad_rax_lost": -1,
    "dire_rax_lost": 1,
    "rad_aegis": 1,
    "dire_aegis": -1,
    "aegis_diff": 1,
    "rad_rosh": 1,
    "dire_rosh": -1,
    "rosh_diff": 1,
    "dead_nw_diff": -1,
    "rad_dead_nw": -1,
    "dire_dead_nw": 1,
    "draft_wr_t": 1,
    "cheese_diff": 1,
    "draft_syn": 1,
    # D33: longer respawns / buyback on cooldown hurt that side.
    "rad_respawn_s": -1,
    "dire_respawn_s": 1,
    "respawn_diff": -1,
    "rad_bb_cd": -1,
    "dire_bb_cd": 1,
    "bb_cd_diff": -1,
    "draft_counter": 1,
}


# --------------------------------------------------------------------------- splits


@dataclass
class Split:
    train: list[int]
    val: list[int]
    test: list[int]
    boundaries: dict[str, int] = field(default_factory=dict)


def time_split(matches: pl.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15) -> Split:
    """Chronological split of training-eligible matches (keep AND NOT is_mine)."""
    m = matches.filter(pl.col("keep") & ~pl.col("is_mine")).sort("start_time", "match_id")
    n = m.height
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    ids = m["match_id"].to_list()
    st = m["start_time"].to_list()
    tr, va, te = ids[: n - n_val - n_test], ids[n - n_val - n_test : n - n_test], ids[n - n_test :]
    b = {
        "train_end": st[len(tr) - 1] if tr else 0,
        "val_end": st[len(tr) + len(va) - 1] if va else 0,
        "test_start": st[n - n_test] if te else 0,
    }
    return Split(tr, va, te, b)


def assert_disjoint(split: Split, forbidden: set[int]) -> None:
    for name in ("train", "val", "test"):
        bad = set(getattr(split, name)) & forbidden
        if bad:
            raise AssertionError(f"{len(bad)} forbidden matches (e.g. my games) in {name}")


# --------------------------------------------------------------------------- models


def baseline_matrix(df: pl.DataFrame) -> np.ndarray:
    nw = df["nw_lead"].fill_null(0).to_numpy() / 1000.0
    mi = df["minute"].to_numpy().astype(float)
    return np.column_stack([nw, mi, nw * mi / 10.0])


class Baseline:
    name = "baseline_logreg"

    def __init__(self) -> None:
        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

    def fit(self, df: pl.DataFrame, y: np.ndarray, weight: np.ndarray | None = None) -> Baseline:
        self.model.fit(baseline_matrix(df), y, logisticregression__sample_weight=weight)
        return self

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        return self.model.predict_proba(baseline_matrix(df))[:, 1]


class LGBMWinProb:
    name = "lightgbm"

    def __init__(self, features: list[str] | None = None, params: dict[str, Any] | None = None):
        self.features = features or list(BASE_FEATURES)
        self.params = {
            "objective": "binary",
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 200,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            # D22: random split thresholds; smoother, better calibrated, -0.002 val log loss.
            "extra_trees": True,
            "verbose": -1,
            "seed": 42,
            **(params or {}),
        }
        self.params["monotone_constraints"] = [MONOTONE.get(f, 0) for f in self.features]
        self.booster: lgb.Booster | None = None
        self.draft: Any = None  # DraftStats fitted on training matches, when draft features used

    def _x(self, df: pl.DataFrame) -> np.ndarray:
        return df.select(self.features).to_numpy().astype(np.float64)

    def fit(
        self,
        df: pl.DataFrame,
        y: np.ndarray,
        val_df: pl.DataFrame | None = None,
        val_y: np.ndarray | None = None,
        num_boost_round: int = 3000,
        weight: np.ndarray | None = None,
        val_weight: np.ndarray | None = None,
    ) -> LGBMWinProb:
        dtrain = lgb.Dataset(
            self._x(df), y, weight=weight, feature_name=self.features, free_raw_data=False
        )
        valid = []
        callbacks = []
        if val_df is not None and val_y is not None and val_df.height:
            valid = [lgb.Dataset(self._x(val_df), val_y, weight=val_weight, reference=dtrain)]
            callbacks = [lgb.early_stopping(100, verbose=False)]
        self.booster = lgb.train(
            self.params,
            dtrain,
            num_boost_round=num_boost_round,
            valid_sets=valid,
            callbacks=callbacks,
        )
        return self

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        assert self.booster is not None, "model not fitted"
        return self.booster.predict(self._x(df), num_iteration=self.booster.best_iteration or None)

    def importance(self) -> dict[str, float]:
        assert self.booster is not None
        g = self.booster.feature_importance("gain")
        return dict(sorted(zip(self.features, g.tolist(), strict=True), key=lambda kv: -kv[1]))


def out_of_fold(
    df: pl.DataFrame,
    y: np.ndarray,
    val_df: pl.DataFrame,
    val_y: np.ndarray,
    features: list[str],
    n_folds: int = 5,
    seed: int = 0,
) -> np.ndarray:
    """LightGBM predictions for every row of `df` from a model that never saw that row's match
    (folds group whole matches), for stacking (D30). Each fold model early-stops on `val_df`."""
    ids = df["match_id"].unique().sort().to_numpy()
    fold_of = dict(
        zip(ids.tolist(), np.random.default_rng(seed).permutation(len(ids)) % n_folds, strict=True)
    )
    fold = np.array([fold_of[i] for i in df["match_id"].to_list()])
    out = np.empty(df.height)
    for k in range(n_folds):
        held = fold == k
        m = LGBMWinProb(features=features).fit(df.filter(~held), y[~held], val_df, val_y)
        out[held] = m.predict(df.filter(held))
    return out


# --------------------------------------------------------------------------- evaluation


def _metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    out = {"log_loss": float(log_loss(y, p, labels=[0, 1])), "brier": float(brier_score_loss(y, p))}
    out["auc"] = float(roc_auc_score(y, p)) if len(set(y.tolist())) == 2 else float("nan")
    out["ece"] = ece(y, p)
    return out


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error: bin-size-weighted |mean prediction - win rate|, 10 equal bins."""
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.sum() * abs(float(p[m].mean()) - float(y[m].mean()))
    return total / len(y)


def evaluate(
    y: np.ndarray,
    p: np.ndarray,
    minutes: np.ndarray,
    buckets: tuple[int, ...] = BUCKETS,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Metrics at each minute bucket (one row per match), with 95% bootstrap CIs."""
    rng = np.random.default_rng(seed)
    res: dict[str, dict[str, Any]] = {}
    for b in buckets:
        mask = minutes == b
        yb, pb = y[mask], p[mask]
        if len(yb) < 2:
            res[str(b)] = {"n": int(len(yb))}
            continue
        point = _metrics(yb, pb)
        boots: dict[str, list[float]] = {k: [] for k in point}
        for _ in range(n_boot):
            idx = rng.integers(0, len(yb), len(yb))
            mb = _metrics(yb[idx], pb[idx])
            for k, v in mb.items():
                boots[k].append(v)
        res[str(b)] = {"n": int(len(yb))}
        for k, v in point.items():
            arr = np.array(boots[k])
            arr = arr[~np.isnan(arr)]
            lo, hi = np.percentile(arr, [2.5, 97.5]) if len(arr) else (np.nan, np.nan)
            res[str(b)][k] = {"value": v, "ci": [float(lo), float(hi)]}
    return res


def paired_delta(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    minutes: np.ndarray,
    metric: str = "log_loss",
    buckets: tuple[int, ...] = BUCKETS,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Paired bootstrap of metric(b) - metric(a) per bucket (negative = b better for losses)."""
    rng = np.random.default_rng(seed)
    out = {}
    for bkt in buckets:
        m = minutes == bkt
        if m.sum() < 10:
            continue
        yy, aa, bb = y[m], p_a[m], p_b[m]
        d = []
        for _ in range(n_boot):
            i = rng.integers(0, len(yy), len(yy))
            d.append(_metrics(yy[i], bb[i])[metric] - _metrics(yy[i], aa[i])[metric])
        arr = np.array(d)
        out[str(bkt)] = {
            "delta": float(_metrics(yy, bb)[metric] - _metrics(yy, aa)[metric]),
            "ci": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        }
    return out


# Unpenalised fit; scikit-learn 1.10 replaced `C` with `alpha` (= 1 / C), 1.9 has only `C`.
_WEAK = (
    {"alpha": 1e-6} if "alpha" in inspect.signature(LogisticRegression).parameters else {"C": 1e6}
)


def calibration_slope(y: np.ndarray, p: np.ndarray) -> float:
    """Coefficient of logit(p) in a logistic fit of y: 1 = right confidence, below 1 =
    overconfident, above 1 = underconfident (leads convert to wins more than predicted)."""
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1)).reshape(-1, 1)
    return float(LogisticRegression(**_WEAK).fit(z, y).coef_[0, 0])


def slope_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 200, seed: int = 0) -> list[float]:
    """95% bootstrap interval of the calibration slope (rows are matches at one minute)."""
    rng = np.random.default_rng(seed)
    s = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i].tolist())) == 2:
            s.append(calibration_slope(y[i], p[i]))
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


CAL_GROUPS = ((10, 50), (50, 60), (60, 70), (70, 80), (80, 100))  # Herald..Archon, L, A, D, I
CAL_MAX_MIN = 40


class RankCalibrator:
    """Rank-aware recalibration (D46): logit' = a(rank group, minute) * logit + b.

    a is linear in the minute within each rank group (Herald..Archon, Legend, Ancient, Divine,
    Immortal), fitted by weighted logistic regression on the validation block. It is a per-row
    rescaling of the logit, so SHAP contributions in logit space scale by the same a. A missing
    rank uses the Herald..Archon group."""

    def __init__(self) -> None:
        self.coef: np.ndarray | None = None
        self.intercept = 0.0

    @staticmethod
    def _parts(rank: np.ndarray, minute: np.ndarray) -> np.ndarray:
        r = np.nan_to_num(np.asarray(rank, dtype=float), nan=30.0)
        m = np.minimum(np.asarray(minute, dtype=float), CAL_MAX_MIN) / CAL_MAX_MIN
        g = [((r >= lo) & (r < hi)).astype(float) for lo, hi in CAL_GROUPS]
        return np.column_stack([c for gi in g for c in (gi, gi * m)])

    def fit(self, p: np.ndarray, rank: np.ndarray, minute: np.ndarray, y: np.ndarray,
            weight: np.ndarray | None = None) -> RankCalibrator:  # fmt: skip
        z = _logit(p)
        x = self._parts(rank, minute) * z[:, None]
        lr = LogisticRegression(**_WEAK, max_iter=2000).fit(x, y, sample_weight=weight)
        self.coef, self.intercept = lr.coef_[0], float(lr.intercept_[0])
        return self

    def scale(self, rank: np.ndarray, minute: np.ndarray) -> np.ndarray:
        assert self.coef is not None, "fit first"
        return self._parts(rank, minute) @ self.coef

    def transform(self, p: np.ndarray, rank: np.ndarray, minute: np.ndarray) -> np.ndarray:
        z = self.scale(rank, minute) * _logit(p) + self.intercept
        return 1.0 / (1.0 + np.exp(-z))


def _logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q))


def reliability(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        if m.sum():
            rows.append(
                {
                    "bin": b,
                    "n": int(m.sum()),
                    "mean_pred": float(p[m].mean()),
                    "frac_pos": float(y[m].mean()),
                }
            )
    return rows


# --------------------------------------------------------------------------- persistence


def save(models: dict[str, Any], meta: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, m in models.items():
        with open(out_dir / f"{name}.pkl", "wb") as f:
            pickle.dump(m, f)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))


def load(out_dir: Path, name: str = "lightgbm") -> Any:
    with open(out_dir / f"{name}.pkl", "rb") as f:
        return pickle.load(f)  # noqa: S301 - our own artefact, written by save()
