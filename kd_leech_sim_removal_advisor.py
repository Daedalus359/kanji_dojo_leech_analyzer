#!/usr/bin/env python3
"""Simulate removing high-workload vocab-writing SRS cards from a Kanji Dojo collection.

Requires kanji_dojo_loader.py in the same directory.
"""
from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd

from kanji_dojo_loader import PracticeType, load_kanji_dojo

log = logging.getLogger("kanji_dojo_removal")

PRACTICE = PracticeType.VOCAB_WRITING.name  # "VOCAB_WRITING"
WINDOW_DAYS = 30.0
MIN_ESTABLISHED_DAYS = 14.0
BUCKET_DAYS = 7.0
MIN_BUCKET_N = 5            # ignore age buckets with fewer observations than this
TARGET_SIZE = 2000
NEW_CARDS_PER_DAY = 10
REMOVAL_PERCENTILES = [55, 60, 65, 70, 75, 80, 85, 90, 95, 99]
SUCCESS_GRADES = {"GOOD", "EASY"}  # Grade 3 and 4
MAX_SIM_DAYS = 50_000
EPOCH = pd.Timestamp(0, tz="UTC")
EMPTY = np.array([], dtype=float)


# ----- time helpers -----

def to_days(s: pd.Series) -> pd.Series:
    """Timezone-aware datetimes -> float days since Unix epoch (UTC)."""
    return (s.dt.tz_convert("UTC") - EPOCH).dt.total_seconds() / 86400.0


# ----- workload estimation -----

def window_count(times: np.ndarray, t: float) -> int:
    """Number of reviews in the (t - WINDOW_DAYS, t] window. times must be sorted."""
    lo = np.searchsorted(times, t - WINDOW_DAYS, side="right")
    hi = np.searchsorted(times, t, side="right")
    return int(hi - lo)


def workload_at(times: np.ndarray, t: float, current_interval: float | None = None) -> float:
    """
    Estimated workload (reviews/day) for one card at time t. NaN if not estimable.

    Rule 1: >= 2 reviews in the past 30 days -> avg interval = 30 / n, workload = n / 30.
    Rule 2: otherwise average the last two intervals and invert.
            For the live estimate (t = now) the current scheduled interval is known
            and is used as the most recent interval. For historical snapshots it is
            not stored, so the two most recent realized gaps are used.
    """
    n = window_count(times, t)
    if n >= 2:
        return n / WINDOW_DAYS

    past = times[times <= t]
    gaps = np.diff(past)
    if current_interval is not None:
        if len(gaps) < 1:
            return np.nan
        intervals = [current_interval, gaps[-1]]
    else:
        if len(gaps) < 2:
            return np.nan
        intervals = [gaps[-1], gaps[-2]]

    avg = float(np.mean(intervals))
    return 1.0 / avg if avg > 0 else np.nan


# ----- curve fitting -----

def fit_log(ages: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    """Least-squares fit of value = a + b * ln(age). Returns (a, b)."""
    b, a = np.polyfit(np.log(ages), values, 1)
    return float(a), float(b)


def eval_log(params: tuple[float, float], ages: np.ndarray | float) -> np.ndarray:
    """Evaluate a + b*ln(age). Ages are clipped to >= 1 day to keep ln() defined."""
    a, b = params
    x = np.clip(np.asarray(ages, dtype=float), 1.0, None)
    return np.maximum(a + b * np.log(x), 0.0)


# ----- per-card analysis -----

def analyze_cards(
    keys: Sequence,
    all_times: dict,
    succ_times: dict,
    intervals: dict,
    now: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      cards   : one row per active card (key, established_age, workload_now, analyzed)
      buckets : one row per (card, 1-week bucket center) historical workload observation
    """
    card_rows, bucket_rows = [], []

    for key in keys:
        times = all_times.get(key, EMPTY)
        succ = succ_times.get(key, EMPTY)

        # established_age is measured from the second successful rating.
        has_two_successes = len(succ) >= 2
        t2 = succ[1] if has_two_successes else None
        age = (now - t2) if has_two_successes else 0.0
        analyzed = has_two_successes and age >= MIN_ESTABLISHED_DAYS

        w_now = np.nan
        if analyzed:
            ci = intervals.get(key)
            ci = None if ci is None or pd.isna(ci) else float(ci)
            w_now = workload_at(times, now, current_interval=ci)

            # Bucket centers 17.5, 24.5, ... (buckets start at 14 days).
            # Each bucket the card has reached contributes one historical estimate
            # taken at the bucket center.
            k = int(MIN_ESTABLISHED_DAYS // BUCKET_DAYS)
            while True:
                center = BUCKET_DAYS * k + BUCKET_DAYS / 2
                if center > age:
                    break
                if center >= MIN_ESTABLISHED_DAYS:
                    w = workload_at(times, t2 + center)
                    if np.isfinite(w):
                        bucket_rows.append((center, w))
                k += 1

        card_rows.append((key, age, w_now, analyzed))

    cards = pd.DataFrame(
        card_rows, columns=["key", "established_age", "workload_now", "analyzed"]
    )
    buckets = pd.DataFrame(bucket_rows, columns=["center", "workload"])
    return cards, buckets


# ----- simulation -----

def simulate(cards: pd.DataFrame, median_params: tuple[float, float],
             remove_mask: np.ndarray) -> dict:
    """
    Start from the current collection (minus removed cards), then add
    NEW_CARDS_PER_DAY per day until TARGET_SIZE active cards is reached.

    Each kept card's workload = ratio * median(age), where ratio is fixed at its
    pre-removal value. New cards follow the median exactly (ratio = 1).
    """
    kept = cards.loc[~remove_mask]
    ages = kept["established_age"].to_numpy(float)
    ratios = kept["ratio"].to_numpy(float)

    total_reviews = 0.0
    day = 0
    while len(ages) < TARGET_SIZE:
        if day >= MAX_SIM_DAYS:
            raise RuntimeError("Simulation did not reach target size; check fitted curves.")
        total_reviews += float((ratios * eval_log(median_params, ages)).sum())
        ages = np.concatenate([ages + 1.0, np.zeros(NEW_CARDS_PER_DAY)])
        ratios = np.concatenate([ratios, np.ones(NEW_CARDS_PER_DAY)])
        day += 1

    final_daily = float((ratios * eval_log(median_params, ages)).sum())
    return {
        "removed": int(remove_mask.sum()),
        "start_active": int(len(kept)),
        "days_to_target": day,
        "total_reviews": round(total_reviews, 1),
        "avg_daily_workload_at_target": round(final_daily, 3),
    }










# ----- curve summaries and simulations -----

def summarize_age_buckets(
    buckets: pd.DataFrame,
) -> tuple[pd.DataFrame, tuple[float, float], dict[int, tuple[float, float]]]:
    """Summarize workload by age bucket and fit median and percentile log curves."""
    if buckets.empty:
        raise ValueError("No historical workload observations were available.")

    rows = []
    for center, group in buckets.groupby("center", sort=True):
        values = group["workload"].dropna().to_numpy(float)
        if len(values) < MIN_BUCKET_N:
            continue
        row = {
            "center": float(center),
            "n": len(values),
            "median": float(np.median(values)),
        }
        for percentile in REMOVAL_PERCENTILES:
            row[f"p{percentile}"] = float(np.percentile(values, percentile))
        rows.append(row)

    summary = pd.DataFrame(rows)
    if len(summary) < 2:
        raise ValueError(
            "Fewer than two age buckets have enough observations to fit curves. "
            "Lower MIN_BUCKET_N or collect more review history."
        )

    median_params = fit_log(
        summary["center"].to_numpy(float),
        summary["median"].to_numpy(float),
    )
    percentile_params = {
        percentile: fit_log(
            summary["center"].to_numpy(float),
            summary[f"p{percentile}"].to_numpy(float),
        )
        for percentile in REMOVAL_PERCENTILES
    }
    return summary, median_params, percentile_params


def _curve_value(params: tuple[float, float], age: float) -> float:
    return float(eval_log(params, age))


def _workload_ratio(workload: float, median_at_age: float) -> float:
    """Return a finite workload/median ratio, with a neutral fallback if undefined."""
    if (
        not np.isfinite(workload)
        or not np.isfinite(median_at_age)
        or median_at_age <= 0
    ):
        return 1.0
    return float(workload / median_at_age)


def _print_curve(
    label: str,
    params: tuple[float, float],
) -> None:
    a, b = params
    print(f"  {label}: max({a:.6g} + {b:.6g} * ln(age_days), 0)")


# ----- main -----

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    data = load_kanji_dojo(prompt=True)
    if data is None:
        return

    now = (pd.Timestamp.now(tz="UTC") - EPOCH).total_seconds() / 86400.0
    user = data.user_db

    # Limit the analysis to cards currently present for vocab writing.
    active = user.fsrs_card_table
    active = active.loc[active["practice_type"] == PRACTICE].copy()
    if active.empty:
        print("No vocab-writing cards were found.")
        return

    history = user.review_history_table
    history = history.loc[history["practice_type"] == PRACTICE].copy()

    # Convert timestamps to UTC days since epoch and sort each card's reviews.
    history["_day"] = to_days(history["timestamp"])
    history = history.sort_values(["key", "_day"])
    all_times = {
        key: group["_day"].to_numpy(float)
        for key, group in history.groupby("key", sort=False)
    }

    successful = history.loc[history["grade"].isin(SUCCESS_GRADES)]
    succ_times = {
        key: group["_day"].to_numpy(float)
        for key, group in successful.groupby("key", sort=False)
    }

    # The current scheduled interval is stored in milliseconds by the loader.
    intervals = {}
    for row in active[["key", "interval"]].itertuples(index=False):
        interval = row.interval
        if pd.notna(interval):
            intervals[row.key] = float(interval.total_seconds() / 86400.0)

    keys = active["key"].tolist()
    cards, buckets = analyze_cards(
        keys=keys,
        all_times=all_times,
        succ_times=succ_times,
        intervals=intervals,
        now=now,
    )

    analyzed = cards["analyzed"].to_numpy(bool)
    print(f"Active vocab-writing cards: {len(cards)}")
    print(f"Cards meeting analysis criteria: {int(analyzed.sum())}")
    print(
        f"Cards not meeting analysis criteria: {int((~analyzed).sum())} "
        "(kept at median workload in simulations)"
    )

    if not analyzed.any():
        print("No cards have two successful ratings and an established age of at least 14 days.")
        return

    if buckets.empty:
        print("No historical bucket workload estimates were available.")
        return

    bucket_summary, median_params, percentile_params = summarize_age_buckets(buckets)

    print("\nFitted workload curves (workload in reviews/day; age in days):")
    _print_curve("Median", median_params)
    for percentile in REMOVAL_PERCENTILES:
        _print_curve(f"{percentile}th percentile", percentile_params[percentile])

    print("\nAge-bucket observations used for fitting:")
    print(
        bucket_summary.rename(
            columns={
                "center": "age_days",
                "n": "cards",
                "median": "median_workload",
                **{
                    f"p{p}": f"p{p}_workload"
                    for p in REMOVAL_PERCENTILES
                },
            }
        ).to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    # Give every currently active card an age and a workload ratio for simulation.
    # An unanalysed card has no usable measured ratio, so it follows the median
    # (ratio 1). Cards with a valid estimate use their measured current workload.
    cards["ratio"] = 1.0
    for index in cards.index[analyzed]:
        age = float(cards.at[index, "established_age"])
        current_workload = float(cards.at[index, "workload_now"])
        median_workload = _curve_value(median_params, age)
        cards.at[index, "ratio"] = _workload_ratio(
            current_workload,
            median_workload,
        )

    # Report the no-removal scenario first.
    no_removal = np.zeros(len(cards), dtype=bool)
    results = [
        {
            "scenario": "No removal",
            **simulate(cards, median_params, no_removal),
        }
    ]

    # Remove only eligible cards whose current estimate exceeds the fitted
    # percentile curve at that card's established age.
    analyzed_positions = np.flatnonzero(analyzed)
    analyzed_cards = cards.iloc[analyzed_positions]

    for percentile in REMOVAL_PERCENTILES:
        params = percentile_params[percentile]
        thresholds = np.array(
            [
                _curve_value(params, float(age))
                for age in analyzed_cards["established_age"]
            ],
            dtype=float,
        )
        workloads = analyzed_cards["workload_now"].to_numpy(float)
        remove_analyzed = np.isfinite(workloads) & (workloads > thresholds)

        remove_mask = np.zeros(len(cards), dtype=bool)
        remove_mask[analyzed_positions] = remove_analyzed

        results.append(
            {
                "scenario": f"Remove above p{percentile}",
                **simulate(cards, median_params, remove_mask),
            }
        )

    result_table = pd.DataFrame(results).rename(
        columns={
            "removed": "cards_removed",
            "start_active": "starting_cards_kept",
            "days_to_target": "days_to_2000",
            "total_reviews": "total_modeled_reviews",
            "avg_daily_workload_at_target": "daily_workload_at_target",
        }
    )

    print("\nSimulation comparison:")
    print(
        result_table.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )
    print(
        "\nSimulation note: cards without an estimable current workload are "
        "kept and assumed to follow the median curve (ratio 1). "
        "Daily workload and cumulative reviews are model estimates."
    )


if __name__ == "__main__":
    main()