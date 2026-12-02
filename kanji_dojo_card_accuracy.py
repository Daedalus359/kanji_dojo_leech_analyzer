#!/usr/bin/env python3
"""Evaluate individual-card forecast accuracy on clean Kanji Dojo backup windows.

Uses the longest ordinary-backup window in each uninterrupted segment, just as
the companion LOO runner does. The model comparison is card-level: MAE, median
absolute error, RMSE, within-one-review rate, and paired wins against baselines.
Collection-wide totals are used only to report signed aggregate bias (systematic
over/underprediction), not to select a model.

The shared reset probability is fit on all other windows for each held-out
window. Individual card-window predictions can optionally be written to CSV.
Overlapping cards across windows are repeated observations, not independent
cards; the output keeps window identity explicit.
"""
from __future__ import annotations

import argparse
import sqlite3
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import kanji_dojo_backup_backtest as bt
import kanji_dojo_backup_backtest_validation as validation


def score(prediction: np.ndarray, actual: np.ndarray) -> dict:
    residual = np.asarray(prediction, dtype=float) - np.asarray(actual, dtype=float)
    absolute = np.abs(residual)
    return {
        "n": len(residual),
        "mae": float(np.mean(absolute)),
        "median_ae": float(np.median(absolute)),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "within_1": float(np.mean(absolute <= 1.0)),
        "within_2": float(np.mean(absolute <= 2.0)),
        "signed_bias": float(residual.sum()),
        "predicted_total": float(np.sum(prediction)),
        "actual_total": float(np.sum(actual)),
    }


def print_card_level_metrics(label: str, frame: pd.DataFrame, column: str) -> dict:
    stats = score(frame[column].to_numpy(float), frame["actual"].to_numpy(float))
    print(
        f"  {label}: n={stats['n']}, MAE={stats['mae']:.4f}, "
        f"medianAE={stats['median_ae']:.4f}, RMSE={stats['rmse']:.4f}, "
        f"within1={stats['within_1']:.1%}, within2={stats['within_2']:.1%}"
    )
    print(
        f"    Aggregate signed bias only: {stats['signed_bias']:+.1f} reviews "
        f"(predicted={stats['predicted_total']:.1f}, actual={stats['actual_total']:.0f})"
    )
    return stats


def paired_comparison(frame: pd.DataFrame, candidate: str, baseline: str) -> dict:
    cand_error = np.abs(frame[candidate].to_numpy(float) - frame["actual"].to_numpy(float))
    base_error = np.abs(frame[baseline].to_numpy(float) - frame["actual"].to_numpy(float))
    difference = cand_error - base_error
    return {
        "candidate_better": float(np.mean(difference < -1e-12)),
        "tie": float(np.mean(np.abs(difference) <= 1e-12)),
        "baseline_better": float(np.mean(difference > 1e-12)),
        "mean_mae_change": float(np.mean(difference)),
        "median_mae_change": float(np.median(difference)),
    }


def print_error_groups(frame: pd.DataFrame, prediction_col: str) -> None:
    """Show individual forecast error quantiles and diagnostic strata."""
    absolute = np.abs(frame[prediction_col].to_numpy(float) - frame["actual"].to_numpy(float))
    print(
        "  Individual absolute-error quantiles: "
        + ", ".join(
            f"p{int(q)}={np.quantile(absolute, q / 100):.3f}"
            for q in (50, 75, 90, 95, 99)
        )
    )

    work = frame.copy()
    work["predicted_bin"] = pd.cut(
        work[prediction_col],
        bins=[-np.inf, 0.25, 0.5, 1.0, 2.0, 5.0, np.inf],
        labels=["<=0.25", "0.25-0.5", "0.5-1", "1-2", "2-5", ">5"],
    )
    print("  Individual-card accuracy by predicted-count band:")
    for band, group in work.groupby("predicted_bin", observed=False):
        if group.empty:
            continue
        residual = group[prediction_col].to_numpy(float) - group["actual"].to_numpy(float)
        print(
            f"    {str(band):>8}: n={len(group):4d}, "
            f"MAE={np.mean(np.abs(residual)):.3f}, "
            f"medianAE={np.median(np.abs(residual)):.3f}, "
            f"zero_actual={np.mean(group['actual'].to_numpy(float) == 0):.1%}"
        )

    age = pd.cut(
        work["established_age"], [14, 30, 60, 90, 120, np.inf],
        labels=["14-29d", "30-59d", "60-89d", "90-119d", "120d+"],
        right=False,
    )
    print("  Individual-card accuracy by established-age band:")
    for band, indices in age.groupby(age, observed=False).groups.items():
        group = work.loc[indices]
        if group.empty:
            continue
        residual = group[prediction_col].to_numpy(float) - group["actual"].to_numpy(float)
        print(
            f"    {str(band):>8}: n={len(group):4d}, "
            f"MAE={np.mean(np.abs(residual)):.3f}, "
            f"medianAE={np.median(np.abs(residual)):.3f}, "
            f"zero_actual={np.mean(group['actual'].to_numpy(float) == 0):.1%}"
        )


def card_summary(frame: pd.DataFrame, prediction_columns: list[str]) -> pd.DataFrame:
    """Aggregate repeated window observations per vocabulary card for inspection."""
    rows = []
    for key, group in frame.groupby("key", sort=False):
        row = {
            "key": key,
            "word": group["word"].iloc[0],
            "windows_observed": len(group),
            "actual_reviews_total": float(group["actual"].sum()),
        }
        for column in prediction_columns:
            errors = group[column].to_numpy(float) - group["actual"].to_numpy(float)
            row[f"{column}_total"] = float(group[column].sum())
            row[f"{column}_mae"] = float(np.mean(np.abs(errors)))
            row[f"{column}_signed_error"] = float(errors.sum())
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-dir", type=Path, default=bt.BACKUP_DIR)
    parser.add_argument("--output-csv", type=Path, default=Path("card_window_predictions.csv"))
    parser.add_argument("--card-summary-csv", type=Path, default=Path("card_accuracy_summary.csv"))
    parser.add_argument("--min-reset-ratio", type=float, default=1.0)
    parser.add_argument("--reset-decay", type=float, default=1.0)
    args = parser.parse_args()
    if args.min_reset_ratio < 1:
        parser.error("--min-reset-ratio must be >= 1.0")
    if not 0 < args.reset_decay <= 1:
        parser.error("--reset-decay must be in (0, 1]")

    backups = bt.discover_backups(args.backup_dir, bt.START_AT)
    windows = bt.selected_longest_windows(backups)
    if not windows:
        raise SystemExit("No clean windows found")
    bt.print_manifest(backups)
    print(f"\nPreparing {len(windows)} clean windows...", flush=True)

    records = []
    for index, (start, end) in enumerate(windows, 1):
        print(f"  Preparing {index}/{len(windows)}: {start.label} -> {end.label}", flush=True)
        started = time.monotonic()
        try:
            record = bt.evaluate_window(start, end)
        except (OSError, sqlite3.Error, zipfile.BadZipFile, ValueError, np.linalg.LinAlgError) as exc:
            print(f"  Skipped window: {exc}", flush=True)
            continue
        if record:
            records.append(record)
        print(f"  Prepared in {time.monotonic()-started:.1f}s", flush=True)
    if len(records) < 2:
        raise SystemExit("Need at least two valid windows for LOO shared-reset estimates")

    combined = pd.concat([record["estimates"] for record in records], ignore_index=True)
    windows_to_score = combined["window"].drop_duplicates().tolist()
    combined["predicted_shared_loo"] = np.nan
    fold_rows = []

    print("\nLOO fitting and individual-card scoring:", flush=True)
    for fold_no, holdout in enumerate(windows_to_score, 1):
        train = combined.loc[combined["window"] != holdout].copy()
        test_indices = combined.index[combined["window"] == holdout]
        test = combined.loc[test_indices].copy()
        train["tenure_above"] = 0.0  # beta=0 for the shared-probability model
        test["tenure_above"] = 0.0
        label = f"fold {fold_no}/{len(windows_to_score)} ({holdout})"
        print(f"  Fitting {label}: train={len(train)}, test={len(test)}", flush=True)
        fit_started = time.monotonic()
        alpha, train_ll, eligible_n = validation.fit_shared(
            train, args.min_reset_ratio, args.reset_decay, label
        )
        p = float(1.0 / (1.0 + np.exp(-alpha)))
        prediction = validation.predict_expected(
            test, alpha, 0.0, args.min_reset_ratio, args.reset_decay
        )
        combined.loc[test_indices, "predicted_shared_loo"] = prediction
        test["predicted_shared_loo"] = prediction
        test["predicted_p0"] = test["predicted_curve"]
        actual = test["actual"].to_numpy(float)
        shared_stats = score(prediction, actual)
        p0_stats = score(test["predicted_p0"].to_numpy(float), actual)
        base_stats = score(test["predicted_recent_rate"].to_numpy(float), actual)
        fold_rows.append({
            "window": holdout,
            "n_cards": len(test),
            "shared_p": p,
            "shared_mae": shared_stats["mae"],
            "p0_mae": p0_stats["mae"],
            "baseline_mae": base_stats["mae"],
            "shared_aggregate_bias": shared_stats["signed_bias"],
            "actual_total": shared_stats["actual_total"],
            "training_eligible_card_windows": eligible_n,
            "fit_seconds": time.monotonic() - fit_started,
        })
        print(
            f"  {label} complete in {time.monotonic()-fit_started:.1f}s: "
            f"shared p={p:.4f}, card MAE={shared_stats['mae']:.4f}, "
            f"p0 MAE={p0_stats['mae']:.4f}, baseline MAE={base_stats['mae']:.4f}; "
            f"aggregate signed bias={shared_stats['signed_bias']:+.1f}",
            flush=True,
        )

    scored = combined.dropna(subset=["predicted_shared_loo"]).copy()
    scored["predicted_p0"] = scored["predicted_curve"]
    scored["predicted_baseline"] = scored["predicted_recent_rate"]
    model_columns = ["predicted_shared_loo", "predicted_p0", "predicted_baseline"]

    print("\nIndividual card-window accuracy (primary metrics):")
    all_stats = {}
    for label, column in [
        ("LOO shared reset", "predicted_shared_loo"),
        ("Fixed ratio p=0", "predicted_p0"),
        ("Prior 30-day rate", "predicted_baseline"),
    ]:
        all_stats[label] = print_card_level_metrics(label, scored, column)

    print("\nPaired individual-card error comparison (lower absolute error wins):")
    for label, column in [("Fixed ratio p=0", "predicted_p0"), ("Prior 30-day rate", "predicted_baseline")]:
        comparison = paired_comparison(scored, "predicted_shared_loo", column)
        print(
            f"  LOO shared reset vs {label}: shared better={comparison['candidate_better']:.1%}, "
            f"tie={comparison['tie']:.1%}, baseline better={comparison['baseline_better']:.1%}, "
            f"mean absolute-error change={comparison['mean_mae_change']:+.4f}"
        )

    print("\nIndividual error distribution and diagnostic strata (shared-reset model):")
    print_error_groups(scored, "predicted_shared_loo")

    print("\nPer-window individual-card accuracy:")
    for window, group in scored.groupby("window", sort=False):
        print(f"  {window}:")
        for label, column in [("shared", "predicted_shared_loo"), ("p0", "predicted_p0"), ("baseline", "predicted_baseline")]:
            stats = score(group[column].to_numpy(float), group["actual"].to_numpy(float))
            print(f"    {label}: n={stats['n']}, MAE={stats['mae']:.4f}, medianAE={stats['median_ae']:.4f}, RMSE={stats['rmse']:.4f}, within1={stats['within_1']:.1%}")
        shared_bias = score(group["predicted_shared_loo"].to_numpy(float), group["actual"].to_numpy(float))["signed_bias"]
        print(f"    Aggregate signed bias diagnostic only: {shared_bias:+.1f} reviews")

    print("\nLOO fold summary:")
    print(pd.DataFrame(fold_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    scored.to_csv(args.output_csv, index=False)
    by_card = card_summary(scored, model_columns)
    by_card.to_csv(args.card_summary_csv, index=False)
    print(f"\nWrote individual card-window observations to {args.output_csv}")
    print(f"Wrote per-card across-window summary to {args.card_summary_csv}")
    print(
        "\nInterpretation: primary evaluation is per-card prediction error. "
        "Aggregate predicted-versus-actual totals are reported only as signed "
        "bias diagnostics, not as the model-selection target. Windows can share "
        "cards and therefore are not independent; individual rows in the CSV "
        "are card-window observations."
    )


if __name__ == "__main__":
    main()
