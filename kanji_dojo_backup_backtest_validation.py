#!/usr/bin/env python3
"""Progress-reporting LOO validation: shared vs tenure-dependent reset hazard.

This runner addresses the long quiet period during grid fitting in
kanji_dojo_backup_backtest.py. It reuses that module for ZIP discovery and
point-in-time window construction, but fits a deliberately small, predeclared
grid and prints progress before/after every fold and during optimizer calls.

The grid winner is a development result, not an untouched final test. An
ordinary backup window collected later should be kept as the final holdout.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize as scipy_minimize, minimize_scalar
from scipy.special import expit

import kanji_dojo_backup_backtest as bt

DEFAULT_THRESHOLDS = [1.0, 1.5]
DEFAULT_DECAYS = [0.5, 1.0]


def predict_expected(frame, alpha, beta, threshold, decay):
    """Vectorized expected counts under repeated daily ratio-decay events."""
    if frame.empty:
        return np.array([], dtype=float)
    ratio = frame["ratio"].to_numpy(float)
    ages = frame["established_age"].to_numpy(float)
    horizons = frame["horizon"].to_numpy(float)
    tenure = frame["tenure_above"].to_numpy(float)
    intercept = frame["curve_intercept"].to_numpy(float)
    slope = frame["curve_slope"].to_numpy(float)
    max_days = int(np.ceil(horizons.max()))
    day = np.arange(max_days, dtype=float)
    widths = np.maximum(0.0, np.minimum(1.0, horizons[:, None] - day[None, :]))
    workload_age = np.maximum(1.0, ages[:, None] + day[None, :])
    base_rate = np.maximum(intercept[:, None] + slope[:, None] * np.log(workload_age), 0.0)

    eligible_card = (ratio > 1.0) & (ratio >= threshold)
    p_card = expit(alpha + beta * np.log1p(np.maximum(tenure, 0.0)))
    p_card = np.where(eligible_card & (decay > 0.0), p_card, 0.0)
    state = np.zeros((len(frame), max_days + 1), dtype=float)
    state[:, 0] = 1.0
    excess_factor = (1.0 - decay) ** np.arange(max_days + 1, dtype=float)
    prediction = np.zeros(len(frame), dtype=float)

    for day_index in range(max_days):
        ratio_states = 1.0 + (ratio[:, None] - 1.0) * excess_factor[None, :]
        expected_ratio = np.sum(state * ratio_states, axis=1)
        prediction += widths[:, day_index] * base_rate[:, day_index] * expected_ratio

        can_reset = (
            (ratio_states > 1.0)
            & (ratio_states >= threshold)
            & (widths[:, day_index, None] > 0.0)
        )
        daily_p = np.where(can_reset, p_card[:, None], 0.0)
        next_state = state * (1.0 - daily_p)
        next_state[:, 1:] += state[:, :-1] * daily_p[:, :-1]
        state = next_state
    return prediction


def fit_tenure(training, threshold, decay, progress_label):
    eligible = (training.ratio > 1.0) & (training.ratio >= threshold)
    if not eligible.any() or decay <= 0:
        return -20.0, 0.0, float("nan"), int(eligible.sum()), False
    actual = training.actual.to_numpy(float)
    calls = 0
    started = time.monotonic()
    last_print = started

    def objective(parameters):
        nonlocal calls, last_print
        alpha, beta = map(float, parameters)
        mean = np.maximum(predict_expected(training, alpha, beta, threshold, decay), 1e-12)
        value = -float(np.sum(actual * np.log(mean) - mean))
        calls += 1
        now = time.monotonic()
        if calls == 1 or calls % 10 == 0 or now - last_print >= 20:
            print(
                f"      {progress_label}: optimizer eval {calls}, "
                f"{now-started:.0f}s elapsed, objective={value:.3f}",
                flush=True,
            )
            last_print = now
        return value

    result = scipy_minimize(
        objective, np.array([-2.0, 0.0]), method="L-BFGS-B",
        bounds=[(-20.0, 10.0), (-8.0, 8.0)],
        options={"maxiter": 200, "ftol": 1e-8},
    )
    candidates = [
        (np.array([-20.0, 0.0]), objective(np.array([-20.0, 0.0]))),
        (np.array([10.0, 0.0]), objective(np.array([10.0, 0.0]))),
        (result.x, float(result.fun)),
    ]
    best, negative_ll = min(candidates, key=lambda pair: pair[1])
    print(
        f"      {progress_label}: done in {time.monotonic()-started:.1f}s; "
        f"evaluations={calls}; optimizer_success={result.success}",
        flush=True,
    )
    return float(best[0]), float(best[1]), -float(negative_ll), int(eligible.sum()), bool(result.success)


def fit_shared(training, threshold, decay, progress_label):
    eligible = (training.ratio > 1.0) & (training.ratio >= threshold)
    if not eligible.any() or decay <= 0:
        return 0.0, float("nan"), int(eligible.sum())
    actual = training.actual.to_numpy(float)
    calls = 0
    started = time.monotonic()
    last_print = started

    def objective(p):
        nonlocal calls, last_print
        p = float(p)
        alpha = np.log(p / (1.0 - p)) if 0 < p < 1 else (-20.0 if p == 0 else 10.0)
        mean = np.maximum(predict_expected(training, alpha, 0.0, threshold, decay), 1e-12)
        value = -float(np.sum(actual * np.log(mean) - mean))
        calls += 1
        now = time.monotonic()
        if calls == 1 or calls % 5 == 0 or now - last_print >= 20:
            print(
                f"      {progress_label}: optimizer eval {calls}, "
                f"{now-started:.0f}s elapsed, objective={value:.3f}",
                flush=True,
            )
            last_print = now
        return value

    fit = minimize_scalar(
        objective, bounds=(1e-8, 1.0 - 1e-8), method="bounded",
        options={"xatol": 1e-5, "maxiter": 80},
    )
    candidates = [(0.0, objective(0.0)), (1.0, objective(1.0)), (float(fit.x), float(fit.fun))]
    probability, loss = min(candidates, key=lambda item: item[1])
    alpha = np.log(probability / (1.0 - probability)) if 0 < probability < 1 else (-20.0 if probability == 0 else 10.0)
    print(
        f"      {progress_label}: done in {time.monotonic()-started:.1f}s; "
        f"evaluations={calls}; scalar_optimizer_success={fit.success}",
        flush=True,
    )
    return float(alpha), -float(loss), int(eligible.sum())


def metrics(prediction, actual):
    residual = np.asarray(prediction) - np.asarray(actual)
    return {
        "predicted": float(np.sum(prediction)),
        "bias": float(np.sum(residual)),
        "abs_sum": float(np.abs(residual).sum()),
        "mae": float(np.mean(np.abs(residual))),
        "poisson": float(np.sum(actual * np.log(np.maximum(prediction, 1e-12)) - prediction)),
    }


def run_fold(combined, holdout, threshold, decay, fold_number, fold_total):
    train = combined.loc[combined.window != holdout].copy()
    test = combined.loc[combined.window == holdout].copy()
    tenure_column = bt.tenure_column(threshold)
    train["tenure_above"] = train[tenure_column]
    test["tenure_above"] = test[tenure_column]
    label = f"grid fold {fold_number}/{fold_total} [{holdout}, min_ratio={threshold:g}, decay={decay:g}]"
    print(
        f"\n  START {label}: train_rows={len(train)}, test_rows={len(test)}, "
        f"eligible_train={int(((train.ratio > 1.0) & (train.ratio >= threshold)).sum())}",
        flush=True,
    )
    started = time.monotonic()
    alpha, beta, train_ll, n_eligible, converged = fit_tenure(
        train, threshold, decay, label + " tenure"
    )
    tenure_prediction = predict_expected(test, alpha, beta, threshold, decay)
    shared_alpha, shared_ll, shared_n = fit_shared(
        train, threshold, decay, label + " shared"
    )
    shared_prediction = predict_expected(test, shared_alpha, 0.0, threshold, decay)
    actual = test.actual.to_numpy(float)
    tenure_metrics = metrics(tenure_prediction, actual)
    shared_metrics = metrics(shared_prediction, actual)
    print(
        f"  DONE {label} in {time.monotonic()-started:.1f}s: "
        f"tenure alpha={alpha:.3f}, beta={beta:.3f}, success={converged}; "
        f"tenure MAE={tenure_metrics['mae']:.4f}; "
        f"shared p={float(1/(1+np.exp(-shared_alpha))):.4f}, "
        f"MAE={shared_metrics['mae']:.4f}",
        flush=True,
    )
    return {
        "test": test, "actual": actual,
        "tenure_prediction": tenure_prediction,
        "shared_prediction": shared_prediction,
        "tenure": tenure_metrics, "shared": shared_metrics,
        "alpha": alpha, "beta": beta, "shared_alpha": shared_alpha,
        "train_ll": train_ll, "shared_train_ll": shared_ll,
        "eligible_train": n_eligible, "shared_eligible_train": shared_n,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-dir", type=__import__("pathlib").Path, default=bt.BACKUP_DIR)
    parser.add_argument("--list-only", action="store_true")
    parser.add_argument("--min-reset-ratios", default=",".join(map(str, DEFAULT_THRESHOLDS)))
    parser.add_argument("--reset-decays", default=",".join(map(str, DEFAULT_DECAYS)))
    parser.add_argument("--select-by", choices=("mae", "poisson"), default="mae")
    args = parser.parse_args()
    try:
        thresholds = sorted({float(x) for x in args.min_reset_ratios.split(",")})
        decays = sorted({float(x) for x in args.reset_decays.split(",")})
    except ValueError:
        parser.error("grid values must be comma-separated numbers")
    if not thresholds or any(x < 1.0 for x in thresholds):
        parser.error("all minimum reset ratios must be >= 1.0")
    if not decays or any(not 0.0 < x <= 1.0 for x in decays):
        parser.error("all reset decays must be in (0, 1]")

    backups = bt.discover_backups(args.backup_dir, bt.START_AT)
    if not backups:
        raise SystemExit("No matching backups found")
    bt.print_manifest(backups)
    windows = bt.selected_longest_windows(backups)
    print("\nClean windows:", flush=True)
    for start, end in windows:
        print(f"  {start.label} -> {end.label}", flush=True)
    if args.list_only:
        return

    records = []
    print(f"\nLoading and preparing {len(windows)} windows...", flush=True)
    for index, (start, end) in enumerate(windows, 1):
        print(f"  Preparing window {index}/{len(windows)}: {start.label} -> {end.label}", flush=True)
        begin = time.monotonic()
        result = bt.evaluate_window(start, end)
        if result:
            records.append(result)
        print(f"  Prepared window {index}/{len(windows)} in {time.monotonic()-begin:.1f}s", flush=True)
    if len(records) < 2:
        raise SystemExit("LOO validation requires at least two valid windows")

    combined = pd.concat([r["estimates"] for r in records], ignore_index=True)
    windows_to_score = combined.window.drop_duplicates().tolist()
    print("\nReference models across all windows (not LOO-selected):", flush=True)
    bt.print_metric("Fixed ratio p=0", combined.predicted_curve.to_numpy(float), combined.actual.to_numpy(float))
    bt.print_metric("Prior 30-day baseline", combined.predicted_recent_rate.to_numpy(float), combined.actual.to_numpy(float))

    configs = [(threshold, decay) for threshold in thresholds for decay in decays]
    total_fits = len(configs) * len(windows_to_score)
    print(
        f"\nLOO grid starting: {len(configs)} configurations x "
        f"{len(windows_to_score)} held-out windows = {total_fits} folds. "
        "Progress will print at every fold and periodically during MLE.",
        flush=True,
    )
    grid_rows = []
    all_folds = {}
    fold_number = 0
    for threshold, decay in configs:
        folds = []
        for holdout in windows_to_score:
            fold_number += 1
            folds.append(run_fold(
                combined, holdout, threshold, decay, fold_number, total_fits
            ))
        all_folds[(threshold, decay)] = folds
        for model in ("tenure", "shared"):
            model_metrics = [f[model] for f in folds]
            total_abs = sum(m["abs_sum"] for m in model_metrics)
            total_count = sum(len(f["actual"]) for f in folds)
            grid_rows.append({
                "model": model,
                "min_ratio": threshold,
                "decay": decay,
                "pooled_mae": total_abs / total_count,
                "mean_fold_mae": float(np.mean([m["mae"] for m in model_metrics])),
                "pooled_bias": sum(m["bias"] for m in model_metrics),
                "heldout_poisson": sum(m["poisson"] for m in model_metrics),
            })
        print(
            f"Completed configuration min_ratio={threshold:g}, decay={decay:g} "
            f"({fold_number}/{total_fits} folds)", flush=True
        )

    grid = pd.DataFrame(grid_rows)
    ascending = args.select_by == "mae"
    key = "pooled_mae" if ascending else "heldout_poisson"
    grid = grid.sort_values(key, ascending=ascending).reset_index(drop=True)
    print(f"\nLOO grid comparison (ranked by {args.select_by}; development selection only):", flush=True)
    print(grid.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)
    best = grid.iloc[0]
    best_key = (float(best.min_ratio), float(best.decay))
    best_model = str(best.model)
    print(f"\nSelected development model: {best_model}, min_ratio={best_key[0]:g}, decay={best_key[1]:g}", flush=True)

    folds = all_folds[best_key]
    rows = []
    for window, fold in zip(windows_to_score, folds):
        selected = fold[f"{best_model}_prediction"]
        actual = fold["actual"]
        selected_metrics = metrics(selected, actual)
        rows.append({
            "window": window,
            "actual": actual.sum(),
            "predicted": selected_metrics["predicted"],
            "bias": selected_metrics["bias"],
            "MAE/card": selected_metrics["mae"],
            "Poisson": selected_metrics["poisson"],
            "tenure_alpha": fold["alpha"],
            "tenure_beta": fold["beta"],
            "shared_p": float(1/(1+np.exp(-fold["shared_alpha"]))),
        })
    print("\nSelected model LOO fold summary:", flush=True)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    print(
        "\nCaveat: choosing the grid winner and reporting its LOO score on these "
        "same windows is still optimistic. Treat this as model development; "
        "freeze the parameters/model and evaluate a future ordinary-backup "
        "window as an untouched prospective holdout.", flush=True
    )


if __name__ == "__main__":
    main()
