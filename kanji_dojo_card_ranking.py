#!/usr/bin/env python3
"""Chronological top-k card ranking validation.

This script freezes no model parameters in advance: it compares the fixed-ratio,
prior 30-day, shared-reset, and zero-review models on strictly chronological
held-out clean windows. It answers the operational question:

  If cards are ranked by predicted future review count, do the cards that rank
  worst consistently account for unusually large observed review counts?

Aggregate workload accuracy is reported only as a diagnostic. The primary
output is ranking quality and candidate stability for individual card windows.

It assumes removal is decided by review count and that ten new cards are added
per day, once the optional collection-size simulation is enabled.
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

NEW_CARDS_PER_DAY = 10.0
TOP_K_VALUES = [10, 25, 50, 100]


def review_count_mae(prediction: np.ndarray, actual: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(prediction) - np.asarray(actual))))


def ranking_metrics(frame: pd.DataFrame, prediction_col: str, top_k: int) -> dict:
    """Rank cards and summarize how much observed review count is captured."""
    k = min(int(top_k), len(frame))
    ranked = frame.sort_values(prediction_col, ascending=False)
    selected = ranked.iloc[:k]
    selected_actual = float(selected["actual"].sum())
    total_actual = float(frame["actual"].sum())
    return {
        "top_k": k,
        "mean_predicted": float(selected[prediction_col].mean()),
        "mean_actual": float(selected["actual"].mean()),
        "actual_total_top_k": selected_actual,
        "captured_fraction": selected_actual / total_actual if total_actual else float("nan"),
        "actual_per_card": selected_actual / k,
    }


def precision_recall(frame: pd.DataFrame, prediction_col: str, top_k: int) -> dict:
    """Compare top-k ranking to cards above the median observed review count."""
    k = min(int(top_k), len(frame))
    actual = frame["actual"].to_numpy(float)
    threshold = float(np.quantile(actual, 0.90))
    relevant = actual >= threshold
    predicted_top = set(frame.nlargest(k, prediction_col).index)
    relevant_indices = set(frame.index[relevant])
    overlap = len(predicted_top & relevant_indices)
    precision = overlap / k if k else float("nan")
    recall = overlap / len(relevant_indices) if relevant_indices else float("nan")
    return {
        "relevant_threshold_p90": threshold,
        "relevant_count": len(relevant_indices),
        "precision_at_k": precision,
        "recall_at_k": recall,
        "overlap": overlap,
    }


def prepare_zero_prediction(frame: pd.DataFrame) -> np.ndarray:
    return np.zeros(len(frame), dtype=float)


def fit_shared_for_training(training: pd.DataFrame, threshold: float, decay: float):
    training = training.copy()
    training["tenure_above"] = 0.0
    alpha, ll, eligible = validation.fit_shared(
        training, threshold, decay, "chronological shared-reset fit"
    )
    return alpha, ll, eligible


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-dir", type=Path, default=bt.BACKUP_DIR)
    parser.add_argument("--min-reset-ratio", type=float, default=1.0)
    parser.add_argument("--reset-decay", type=float, default=1.0)
    parser.add_argument("--top-k", default="10,25,50,100")
    parser.add_argument("--output-csv", type=Path, default=Path("chronological_card_rankings.csv"))
    parser.add_argument("--card-stability-csv", type=Path, default=Path("card_rank_stability.csv"))
    args = parser.parse_args()
    if args.min_reset_ratio < 1:
        parser.error("--min-reset-ratio must be >= 1.0")
    if not 0 < args.reset_decay <= 1:
        parser.error("--reset-decay must be in (0, 1]")
    try:
        top_values = sorted({int(value) for value in args.top_k.split(",") if value.strip()})
    except ValueError:
        parser.error("--top-k must contain comma-separated integers")
    if not top_values or any(value <= 0 for value in top_values):
        parser.error("--top-k values must be positive")

    backups = bt.discover_backups(args.backup_dir, bt.START_AT)
    bt.print_manifest(backups)
    windows = bt.selected_longest_windows(backups)
    if len(windows) < 3:
        raise SystemExit("Need at least three chronological clean windows")

    records = []
    print("\nPreparing chronological windows:", flush=True)
    for index, (start, end) in enumerate(windows, 1):
        print(f"  {index}/{len(windows)}: {start.label} -> {end.label}", flush=True)
        started = time.monotonic()
        try:
            record = bt.evaluate_window(start, end)
        except (OSError, sqlite3.Error, zipfile.BadZipFile, ValueError, np.linalg.LinAlgError) as exc:
            print(f"  Skipped: {exc}", flush=True)
            continue
        if record:
            record["start_order"] = index
            records.append(record)
        print(f"  Prepared in {time.monotonic()-started:.1f}s", flush=True)

    if len(records) < 3:
        raise SystemExit("Need at least three valid chronological windows")
    records.sort(key=lambda record: record["start"])

    prediction_frames = []
    fold_summary = []
    all_card_stability = []

    print("\nChronological validation (fit earlier windows, predict later window):", flush=True)
    for held_index in range(1, len(records)):
        training_records = records[:held_index]
        test_record = records[held_index]
        train = pd.concat([record["estimates"] for record in training_records], ignore_index=True)
        test = test_record["estimates"].copy()
        held_label = test["window"].iloc[0]
        print(f"\n  Held out: {held_label}; training={held_index} earlier window(s), test_cards={len(test)}", flush=True)

        train["tenure_above"] = 0.0
        test["tenure_above"] = 0.0
        alpha, training_ll, eligible_n = fit_shared_for_training(
            train, args.min_reset_ratio, args.reset_decay
        )
        shared_p = float(1.0 / (1.0 + np.exp(-alpha)))
        test["predicted_shared"] = validation.predict_expected(
            test, alpha, 0.0, args.min_reset_ratio, args.reset_decay
        )
        test["predicted_p0"] = test["predicted_curve"]
        test["predicted_baseline"] = test["predicted_recent_rate"]
        test["predicted_zero"] = prepare_zero_prediction(test)

        models = [
            "predicted_shared",
            "predicted_p0",
            "predicted_baseline",
            "predicted_zero",
        ]
        print(f"  Shared-reset fit p={shared_p:.4f}; training eligible card-windows={eligible_n}; training score={training_ll:.2f}", flush=True)
        print("  Per-window card accuracy:")
        model_maes = {}
        for model in models:
            mae = review_count_mae(test[model].to_numpy(float), test["actual"].to_numpy(float))
            model_maes[model] = mae
            print(f"    {model}: MAE/card={mae:.4f}")

        print("  Aggregate bias (diagnostic only):")
        for model in models:
            bias = float(test[model].sum() - test["actual"].sum())
            print(f"    {model}: {bias:+.1f}")

        print("  Top-k review workload capture:")
        for k in top_values:
            metrics = []
            for model in models:
                rank = ranking_metrics(test, model, k)
                capture = rank["captured_fraction"]
                metrics.append(f"{model.replace('predicted_', '')}={capture:.1%}")
            print(f"    k={k}: " + "; ".join(metrics))

            pr_rows = []
            for model in models:
                pr = precision_recall(test, model, k)
                pr_rows.append(
                    f"{model.replace('predicted_', '')}: P@k={pr['precision_at_k']:.1%}, R@k={pr['recall_at_k']:.1%}"
                )
            print(f"      p90 actual-review threshold: " + "; ".join(pr_rows))

        fold_summary.append({
            "window": held_label,
            "n_cards": len(test),
            "shared_p": shared_p,
            **{f"mae_{model}": value for model, value in model_maes.items()},
            "aggregate_bias_shared": float(test["predicted_shared"].sum() - test["actual"].sum()),
        })
        prediction_frames.append(test)

        for k in top_values:
            ranked = test.sort_values("predicted_shared", ascending=False).head(k)
            for rank_no, row in enumerate(ranked.itertuples(index=False), 1):
                all_card_stability.append({
                    "window": held_label,
                    "top_k": k,
                    "rank": rank_no,
                    "key": str(row.key),
                    "word": str(row.word),
                    "predicted_shared": float(row.predicted_shared),
                    "actual": int(row.actual),
                    "ratio": float(row.ratio),
                    "established_age": float(row.established_age),
                })

    if not prediction_frames:
        raise SystemExit("No chronological folds completed")
    combined = pd.concat(prediction_frames, ignore_index=True)

    print("\nPooled chronological card-ranking performance:")
    models = ["predicted_shared", "predicted_p0", "predicted_baseline", "predicted_zero"]
    for model in models:
        mae = review_count_mae(combined[model].to_numpy(float), combined["actual"].to_numpy(float))
        bias = float(combined[model].sum() - combined["actual"].sum())
        print(f"  {model}: MAE/card={mae:.4f}; aggregate signed bias={bias:+.1f}")

    print("  Pooled top-k actual-review capture:")
    for k in top_values:
        for model in models:
            ranking = ranking_metrics(combined, model, k)
            print(f"    {model}, k={k}: captured {ranking['captured_fraction']:.1%} of actual reviews in top-k")

    print("\nCard stability: how often cards enter the shared-model top-k across folds:")
    stability = pd.DataFrame(all_card_stability)
    stability_summary = []
    if not stability.empty:
        for k in top_values:
            subset = stability.loc[stability["top_k"] == k]
            appearances = subset.groupby(["key", "word"], dropna=False).agg(
                appearances=("window", "nunique"),
                mean_rank=("rank", "mean"),
                mean_predicted=("predicted_shared", "mean"),
                mean_actual=("actual", "mean"),
            ).reset_index()
            appearances["top_k"] = k
            stability_summary.append(appearances.sort_values(["appearances", "mean_rank"], ascending=[False, True]))
            print(f"  k={k}: {len(appearances)} distinct cards appeared; "
                  f"top recurrent card={appearances.iloc[0]['word'] if len(appearances) else 'none'} "
                  f"({int(appearances.iloc[0]['appearances']) if len(appearances) else 0}/{len(records)-1} folds)")

    fold_table = pd.DataFrame(fold_summary)
    print("\nFold summary:")
    print(fold_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    combined.to_csv(args.output_csv, index=False)
    if stability_summary:
        pd.concat(stability_summary, ignore_index=True).to_csv(args.card_stability_csv, index=False)
        print(f"\nWrote {args.card_stability_csv}")
    print(f"Wrote individual chronological card-window observations to {args.output_csv}")

    print(
        "\nOperational interpretation: ranking quality is the primary result. "
        "A card is a stronger removal candidate when it enters the top-k across "
        "multiple chronological folds and captures more observed reviews under "
        "the held-out ranking. Aggregate bias is only a systematic-bias diagnostic. "
        "The 10-new-cards-per-day assumption is not yet embedded in this ranking "
        "analysis; it is needed only when converting removals into the time-to-2000 "
        "collection-size trajectory."
    )


if __name__ == "__main__":
    main()
