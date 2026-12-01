#!/usr/bin/env python3
"""
Day 3: baselines and calibrated GBDT emulator of the MARVEL injection-recovery simulator.

Models
  constant    Training-set detection rate (reference for Brier skill).
  thesis_cut  Thesis hard cut, K > 1 m/s.
  logreg      Logistic regression on [log10(snr_analytic), log10(phase_coverage), ecc].
  logreg_gated
              Same regression plus the simulator's one-orbit rule: fitted on trials with
              phase_coverage >= 1 and predicting zero below it. This is the fair analytic
              baseline; it uses the planned baseline, which is known before observing.
  gbdt       LightGBM with post-hoc probability calibration.

Evaluation
  Five outer folds, stratified on the label and grouped by system_id, so each fold is an
  ~80/20 split and no system appears in both training and testing. Out-of-fold predictions
  are pooled, so every row is tested exactly once. Calibration folds are grouped too.

  id          Train and test on all regimes.
  ood_jitter  Train on sigma_jit <= 5 m/s; test unseen systems both inside and outside it.
  ood_period  Train on P <= 365 d; test unseen systems both inside and outside it.

Usage (from the repository root):
    python src/train.py --data data/sim_ng75.csv
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import simulate as sim

TARGET = "recovered"
GROUP = "system_id"

# Explicit allow-list: everything here is known BEFORE a periodogram is run.
# Simulator outputs (actual_baseline_days, ls_*, p_peak_days, rel_period_err,
# is_interior_peak), IDs and thesis_detectable are deliberately absent.
# m_star_msun and sigma_inst_ms are constants and carry no information.
FEATURES = [
    "mass_mearth",
    "radius_rearth",
    "sma_au",
    "ecc",
    "inc_rad",
    "omega_rad",
    "period_days",
    "k_ms",
    "v_mag",
    "t_exp_min",
    "sigma_phot_ms",
    "sigma_jit_ms",
    "sigma_tot_ms",
    "n_obs",
    "t_baseline_days",
    "snr_analytic",
    "phase_coverage",
]
LOGREG_FEATURES = ["snr_analytic", "phase_coverage", "ecc"]

# Fixed a priori (no hyperparameter search). No class re-weighting, which would distort probabilities.
GBDT_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.02,
    num_leaves=31,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_jobs=1,
    deterministic=True,
    force_col_wise=True,
    verbosity=-1,
)

# name -> (column, threshold); training uses rows with column <= threshold.
SCENARIOS = {
    "id": None,
    "ood_jitter": ("sigma_jit_ms", 5.0),
    "ood_period": ("period_days", 365.0),
}
MODELS = ["constant", "thesis_cut", "logreg", "logreg_gated", "gbdt"]
BASELINES = ["logreg", "logreg_gated"]  # each is compared with gbdt in the bootstrap


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def grouped_splits(y: np.ndarray, groups: np.ndarray, n_splits: int, seed: int) -> List[Tuple]:
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(splitter.split(np.zeros(len(y)), y, groups))
    for train_idx, test_idx in splits:
        assert not set(groups[train_idx]) & set(groups[test_idx]), "system leaked across folds"
    return splits


def _log_transform(x: np.ndarray) -> np.ndarray:
    """log10 of snr_analytic and phase_coverage; eccentricity unchanged."""
    out = np.array(x, dtype=float)
    out[:, :2] = np.log10(np.clip(out[:, :2], 1e-12, None))
    return out


def fit_logreg(train: pd.DataFrame):
    model = make_pipeline(
        FunctionTransformer(_log_transform),
        StandardScaler(),
        LogisticRegression(C=1e6, max_iter=5000),  # effectively unregularised
    )
    return model.fit(train[LOGREG_FEATURES], train[TARGET])


def predict_gated_logreg(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Logistic regression that knows a detection requires at least one observed orbit."""
    model = fit_logreg(train[train["phase_coverage"] >= 1.0])
    eligible = (test["phase_coverage"] >= 1.0).to_numpy()
    pred = np.zeros(len(test))
    pred[eligible] = model.predict_proba(test.loc[eligible, LOGREG_FEATURES])[:, 1]
    return pred


def _calibrated_gbdt(train: pd.DataFrame, method: str, seed: int):
    y = train[TARGET].to_numpy()
    cv = grouped_splits(y, train[GROUP].to_numpy(), 5, seed)
    model = CalibratedClassifierCV(LGBMClassifier(random_state=seed, **GBDT_PARAMS), method=method, cv=cv)
    return model.fit(train[FEATURES], y)


def fit_gbdt(train: pd.DataFrame, seed: int):
    """Choose sigmoid vs. isotonic by grouped CV log-loss on the training data only, then refit."""
    y = train[TARGET].to_numpy()
    scores = {}
    for method in ("sigmoid", "isotonic"):
        oof = np.zeros(len(train))
        for fit_idx, val_idx in grouped_splits(y, train[GROUP].to_numpy(), 3, seed + 1):
            model = _calibrated_gbdt(train.iloc[fit_idx], method, seed)
            oof[val_idx] = model.predict_proba(train.iloc[val_idx][FEATURES])[:, 1]
        scores[method] = log_loss(y, np.clip(oof, 1e-6, 1 - 1e-6))
    best = min(scores, key=scores.get)
    return _calibrated_gbdt(train, best, seed), best


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Equal-width-bin ECE."""
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return float(
        sum(abs(y[bins == b].mean() - p[bins == b].mean()) * (bins == b).mean() for b in np.unique(bins))
    )


def compute_metrics(y: np.ndarray, p: np.ndarray, p_const: np.ndarray) -> Dict[str, float]:
    hard = (p >= 0.5).astype(int)
    brier = brier_score_loss(y, p)
    active = p >= 0.05
    active_n = int(active.sum())
    active_mean_p = float(p[active].mean()) if active_n > 0 else None
    active_mean_y = float(y[active].mean()) if active_n > 0 else None
    active_bias = float(active_mean_p - active_mean_y) if active_n > 0 else None
    return {
        "accuracy": float(accuracy_score(y, hard)),
        "balanced_accuracy": float(balanced_accuracy_score(y, hard)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier),
        "brier_skill": float(1.0 - brier / brier_score_loss(y, p_const)),
        # The thesis cut emits hard 0/1 labels, so its log-loss is not meaningful.
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
        "ece": expected_calibration_error(y, p),
        "active_n": active_n,
        "active_mean_p": active_mean_p,
        "active_mean_y": active_mean_y,
        "active_bias": active_bias,
        "predicted_yield_pct": float(100.0 * p.mean()),
    }


def cluster_bootstrap(
    y: np.ndarray, preds: Dict[str, np.ndarray], groups: np.ndarray, n_boot: int, seed: int
) -> Dict[str, Dict[str, List[float]]]:
    """95% intervals from resampling whole systems; includes paired gbdt - baseline differences."""
    rng = np.random.default_rng(seed)
    unique, inverse = np.unique(groups, return_inverse=True)
    funcs = {"roc_auc": roc_auc_score, "pr_auc": average_precision_score, "brier": brier_score_loss}
    scored = BASELINES + ["gbdt"]
    names = scored + [f"gbdt_minus_{b}" for b in BASELINES]
    draws = {(m, k): [] for m in names for k in funcs}
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
        weights = counts[inverse]
        keep = weights > 0
        if len(np.unique(y[keep])) < 2:
            continue
        for name, func in funcs.items():
            vals = {m: func(y[keep], preds[m][keep], sample_weight=weights[keep]) for m in scored}
            for b in BASELINES:
                vals[f"gbdt_minus_{b}"] = vals["gbdt"] - vals[b]
            for m, v in vals.items():
                draws[(m, name)].append(v)
    out: Dict[str, Dict[str, List[float]]] = {}
    for (m, name), v in draws.items():
        out.setdefault(m, {})[name] = [float(q) for q in np.percentile(v, [2.5, 97.5])]
    return out


# ---------------------------------------------------------------------------
# Cross-fitting
# ---------------------------------------------------------------------------
def run_scenario(df: pd.DataFrame, name: str, folds: List[Tuple], seed: int):
    rule = SCENARIOS[name]
    in_regime = np.ones(len(df), bool) if rule is None else (df[rule[0]] <= rule[1]).to_numpy()
    preds = {m: np.full(len(df), np.nan) for m in MODELS}
    info, first_model = [], None

    for k, (train_idx, test_idx) in enumerate(folds):
        train = df.iloc[train_idx[in_regime[train_idx]]]
        test = df.iloc[test_idx]

        preds["constant"][test_idx] = train[TARGET].mean()
        preds["thesis_cut"][test_idx] = test["thesis_detectable"]
        preds["logreg"][test_idx] = fit_logreg(train).predict_proba(test[LOGREG_FEATURES])[:, 1]
        preds["logreg_gated"][test_idx] = predict_gated_logreg(train, test)
        gbdt, method = fit_gbdt(train, seed)
        preds["gbdt"][test_idx] = gbdt.predict_proba(test[FEATURES])[:, 1]

        info.append(
            {"fold": k, "n_train": len(train), "n_train_pos": int(train[TARGET].sum()), "calibration": method}
        )
        if k == 0:
            first_model = gbdt
        print(f"  [{name}] fold {k + 1}/{len(folds)}: train n={len(train):,} "
              f"pos={int(train[TARGET].sum())} calibration={method}")

    subsets = {"all": in_regime} if rule is None else {"in_regime": in_regime, "ood": ~in_regime}
    return preds, subsets, info, first_model


def evaluate_subset(df, preds, mask, n_boot, seed) -> Dict:
    y = df[TARGET].to_numpy()[mask]
    sub = {m: preds[m][mask] for m in MODELS}
    snow = df["is_snowline"].to_numpy()[mask] == 1
    result = {
        "n": int(mask.sum()),
        "n_pos": int(y.sum()),
        "simulated_yield_pct": float(100.0 * y.mean()),
        "models": {m: compute_metrics(y, sub[m], sub["constant"]) for m in MODELS},
        "ci95": cluster_bootstrap(y, sub, df[GROUP].to_numpy()[mask], n_boot, seed),
        # Too few positives to score discrimination; report expected yields only.
        "snowline": {
            "n": int(snow.sum()),
            "n_pos": int(y[snow].sum()),
            "simulated_yield_pct": float(100.0 * y[snow].mean()) if snow.any() else None,
            "predicted_yield_pct": {m: float(100.0 * sub[m][snow].mean()) for m in MODELS} if snow.any() else None,
        },
    }
    return result


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------
def benchmark_speed(df: pd.DataFrame, model, n_rows: int, seed: int) -> Dict:
    """Simulator vs. emulator on the same rows, both in one process on one thread."""
    sample = df.sample(min(n_rows, len(df)), random_state=seed)
    records = sample.to_dict(orient="records")

    t0 = time.perf_counter()
    for i, rec in enumerate(records):
        sim.run_single_injection_recovery(rec, seed + i)
    sim_s = time.perf_counter() - t0

    def emulate(frame: pd.DataFrame) -> np.ndarray:
        # Include the analytic feature construction the emulator needs for a new trial.
        x = frame.copy()
        x["period_days"] = sim.orbital_period_days(x["sma_au"], x["mass_mearth"])
        x["k_ms"] = sim.rv_semi_amplitude_ms(x["mass_mearth"], x["sma_au"], x["ecc"], x["inc_rad"])
        x["sigma_phot_ms"] = sim.marvel_photon_noise_ms(x["v_mag"], x["t_exp_min"])
        x["sigma_tot_ms"] = np.sqrt(
            x["sigma_phot_ms"] ** 2 + sim.MARVEL_SIGMA_INST_MS**2 + x["sigma_jit_ms"] ** 2
        )
        x["snr_analytic"] = x["k_ms"] * np.sqrt(x["n_obs"]) / x["sigma_tot_ms"]
        x["phase_coverage"] = x["t_baseline_days"] / x["period_days"]
        return model.predict_proba(x[FEATURES])[:, 1]

    def median_time(frame: pd.DataFrame, repeats: int) -> float:
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            emulate(frame)
            times.append(time.perf_counter() - start)
        return float(np.median(times))

    emulate(sample.iloc[:10])  # warm-up
    batch_s = median_time(sample, 7)
    single_s = median_time(sample.iloc[:1], 30)
    n = len(sample)
    return {
        "n_rows": n,
        "threads": 1,
        "simulator_ms_per_trial": 1000.0 * sim_s / n,
        "emulator_batch_ms_per_trial": 1000.0 * batch_s / n,
        "speedup_batch": sim_s / batch_s,
        "emulator_single_row_ms": 1000.0 * single_s,
        "speedup_single_row": (sim_s / n) / single_s,
        "machine": platform.processor(),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the MARVEL RV detectability emulator")
    parser.add_argument("--data", default="data/sim_ng75.csv")
    parser.add_argument("--out-dir", default="models")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-boot", type=int, default=500, help="System-level bootstrap resamples.")
    parser.add_argument("--timing-rows", type=int, default=2000)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    missing = set(FEATURES + [TARGET, GROUP, "thesis_detectable", "is_snowline"]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns {sorted(missing)}; regenerate it with src/simulate.py")

    y = df[TARGET].to_numpy()
    folds = grouped_splits(y, df[GROUP].to_numpy(), 5, args.seed)
    fold_id = np.empty(len(df), int)
    for k, (_, test_idx) in enumerate(folds):
        fold_id[test_idx] = k

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loaded {len(df):,} trials, {int(y.sum())} detections, {df[GROUP].nunique()} systems")

    predictions = df[[GROUP, "planet_id", TARGET]].copy()
    predictions["fold"] = fold_id
    results = {
        "data": Path(args.data).name,
        "seed": args.seed,
        "n_trials": len(df),
        "n_detections": int(y.sum()),
        "n_systems": int(df[GROUP].nunique()),
        "features": FEATURES,
        "gbdt_params": GBDT_PARAMS,
        "scenarios": {},
    }
    saved_model = None

    for name in SCENARIOS:
        preds, subsets, info, first_model = run_scenario(df, name, folds, args.seed)
        for m in MODELS:
            predictions[f"{name}__{m}"] = preds[m]
        results["scenarios"][name] = {
            "folds": info,
            "subsets": {s: evaluate_subset(df, preds, mask, args.n_boot, args.seed) for s, mask in subsets.items()},
        }
        if name == "id":
            saved_model = first_model

    # Fold-0 ID model: trained on ~80% of systems; rows with fold == 0 are its untouched test set.
    joblib.dump(
        {"model": saved_model, "features": FEATURES, "test_fold": 0, "seed": args.seed},
        out_dir / "emulator.joblib",
    )
    print("Timing simulator vs. emulator on one thread...")
    results["timing"] = benchmark_speed(df, saved_model, args.timing_rows, args.seed)

    predictions.to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    for name, scenario in results["scenarios"].items():
        for sub, r in scenario["subsets"].items():
            print(f"\n{name} / {sub}: n={r['n']:,} positives={r['n_pos']} (rate {r['simulated_yield_pct']:.2f}%)")
            table = pd.DataFrame(r["models"]).T[
                [
                    "accuracy",
                    "balanced_accuracy",
                    "roc_auc",
                    "pr_auc",
                    "brier",
                    "brier_skill",
                    "ece",
                    "active_bias",
                    "predicted_yield_pct",
                ]
            ]
            print(table.to_string(float_format=lambda v: f"{v:.4f}"))
            for b in BASELINES:
                diff = r["ci95"][f"gbdt_minus_{b}"]
                print(f"  gbdt - {b} 95% CI: "
                      + ", ".join(f"{k} [{lo:+.4f}, {hi:+.4f}]" for k, (lo, hi) in diff.items()))
            s = r["snowline"]
            if s["n"]:
                yields = ", ".join(f"{m} {v:.3f}%" for m, v in s["predicted_yield_pct"].items())
                print(f"  snowline n={s['n']} positives={s['n_pos']} simulated {s['simulated_yield_pct']:.3f}% | {yields}")

    t = results["timing"]
    print(f"\nTiming (1 thread, {t['n_rows']} rows): simulator {t['simulator_ms_per_trial']:.2f} ms/trial, "
          f"emulator {t['emulator_batch_ms_per_trial']:.4f} ms/trial -> {t['speedup_batch']:.0f}x batch, "
          f"{t['speedup_single_row']:.1f}x single-row")
    print(f"Saved -> {out_dir}/metrics.json, predictions.csv, emulator.joblib")


if __name__ == "__main__":
    main()
