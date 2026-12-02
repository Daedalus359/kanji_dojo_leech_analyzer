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

# Bootstrap uncertainty: use 0 to disable; 100 is a reasonable starting point.
BOOTSTRAP_REPLICATES = 100
BOOTSTRAP_SEED = 359

# Retrospective forecast test: predict this many days from a historical cutoff.
BACKTEST_HORIZON_DAYS = 30

# Remove eligible cards whose projected cumulative reviews in the no-removal
# simulation exceed these thresholds.
MAX_ALLOWABLE_REVIEWS = [10, 25, 50, 100, 200]

# Set to None to skip creating the optional workload-by-day plot.
WORKLOAD_PLOT_PATH = "kd_leech_sim_workload.png"

BACKTEST_HORIZON_DAYS = 30
# Cutoff is this many days before now. With a 30-day horizon these windows
# are contiguous and non-overlapping.
BACKTEST_CUTOFFS_DAYS_AGO = [30, 60, 90, 120]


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
                        bucket_rows.append((key, center, w))
                k += 1

        card_rows.append((key, age, w_now, analyzed))

    cards = pd.DataFrame(
        card_rows, columns=["key", "established_age", "workload_now", "analyzed"]
    )
    buckets = pd.DataFrame(bucket_rows, columns=["key", "center", "workload"])
    return cards, buckets



def summarize_age_buckets(
    buckets: pd.DataFrame,
) -> tuple[pd.DataFrame, tuple[float, float], dict[int, tuple[float, float]]]:
    """Summarize observed workloads by age and fit log curves."""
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


def curve_value(params: tuple[float, float], age: float) -> float:
    return float(eval_log(params, age))


def set_card_ratios(
    cards: pd.DataFrame,
    median_params: tuple[float, float],
) -> pd.DataFrame:
    """Set each card's fixed workload-to-median ratio for a simulation."""
    result = cards.copy()
    result["ratio"] = 1.0

    for idx, row in result.loc[result["analyzed"]].iterrows():
        age = float(row["established_age"])
        workload = float(row["workload_now"])
        median = curve_value(median_params, age)
        if np.isfinite(workload) and np.isfinite(median) and median > 0:
            result.at[idx, "ratio"] = workload / median

    return result


def simulate(
    cards: pd.DataFrame,
    median_params: tuple[float, float],
    remove_mask: np.ndarray,
) -> dict:
    """
    Simulate daily review workload until the collection reaches TARGET_SIZE.

    The return value includes projected cumulative reviews for each starting
    card, used to form removal thresholds from the no-removal scenario.
    """
    remove_mask = np.asarray(remove_mask, dtype=bool)
    if len(remove_mask) != len(cards):
        raise ValueError("remove_mask must have one value per card.")

    n_original = len(cards)
    kept_positions = np.flatnonzero(~remove_mask)

    ages = cards.iloc[kept_positions]["established_age"].to_numpy(float)
    ratios = cards.iloc[kept_positions]["ratio"].to_numpy(float)
    origins = kept_positions.copy()

    total_reviews = 0.0
    per_card_reviews = np.zeros(n_original, dtype=float)
    daily_workloads: list[float] = []
    day = 0

    while len(ages) < TARGET_SIZE:
        if day >= MAX_SIM_DAYS:
            raise RuntimeError(
                "Simulation did not reach target size; check fitted curves."
            )

        daily_rates = ratios * eval_log(median_params, ages)
        daily_workloads.append(float(daily_rates.sum()))
        total_reviews += float(daily_rates.sum())

        starting_cards = origins >= 0
        if starting_cards.any():
            per_card_reviews += np.bincount(
                origins[starting_cards],
                weights=daily_rates[starting_cards],
                minlength=n_original,
            )

        ages = ages + 1.0
        new_count = min(NEW_CARDS_PER_DAY, TARGET_SIZE - len(ages))
        if new_count:
            ages = np.concatenate([ages, np.zeros(new_count, dtype=float)])
            ratios = np.concatenate([ratios, np.ones(new_count, dtype=float)])
            origins = np.concatenate(
                [origins, np.full(new_count, -1, dtype=int)]
            )
        day += 1

    final_daily = float((ratios * eval_log(median_params, ages)).sum())

    return {
        "removed": int(remove_mask.sum()),
        "start_active": int(len(kept_positions)),
        "days_to_target": day,
        "total_reviews": total_reviews,
        "average_daily_workload": total_reviews / day if day else 0.0,
        "daily_workload_at_target": final_daily,
        "daily_series": daily_workloads,
        "per_card_reviews": per_card_reviews,
    }


def build_scenarios(
    cards: pd.DataFrame,
    median_params: tuple[float, float],
    percentile_params: dict[int, tuple[float, float]],
) -> tuple[list[tuple[str, np.ndarray]], dict]:
    """Build percentile and review-count strategies using the baseline run."""
    no_removal = np.zeros(len(cards), dtype=bool)
    baseline = simulate(cards, median_params, no_removal)

    scenarios: list[tuple[str, np.ndarray]] = [("No removal", no_removal)]
    eligible_positions = np.flatnonzero(cards["analyzed"].to_numpy(bool))
    eligible = cards.iloc[eligible_positions]

    for percentile, params in percentile_params.items():
        thresholds = np.array(
            [
                curve_value(params, float(age))
                for age in eligible["established_age"]
            ]
        )
        workloads = eligible["workload_now"].to_numpy(float)
        remove_eligible = np.isfinite(workloads) & (workloads > thresholds)

        mask = np.zeros(len(cards), dtype=bool)
        mask[eligible_positions] = remove_eligible
        scenarios.append((f"Remove above p{percentile}", mask))

    # Scores are projected cumulative reviews per original card through the
    # no-removal simulation's target-reaching date.
    baseline_scores = baseline["per_card_reviews"]
    eligible_scores = baseline_scores[eligible_positions]

    for threshold in MAX_ALLOWABLE_REVIEWS:
        mask = np.zeros(len(cards), dtype=bool)
        mask[eligible_positions] = eligible_scores > threshold
        scenarios.append((f"Max reviews {threshold:g}", mask))

    return scenarios, baseline


def run_scenarios(
    cards: pd.DataFrame,
    median_params: tuple[float, float],
    percentile_params: dict[int, tuple[float, float]],
) -> tuple[pd.DataFrame, dict[str, list[float]]]:
    scenarios, _ = build_scenarios(cards, median_params, percentile_params)
    rows = []
    daily_series = {}

    for name, mask in scenarios:
        result = simulate(cards, median_params, mask)
        daily_series[name] = result["daily_series"]
        rows.append(
            {
                "scenario": name,
                "cards_removed": result["removed"],
                "starting_cards_kept": result["start_active"],
                "days_to_2000": result["days_to_target"],
                "total_modeled_reviews": result["total_reviews"],
                "average_daily_workload": result["average_daily_workload"],
                "daily_workload_at_target": result["daily_workload_at_target"],
            }
        )

    return pd.DataFrame(rows), daily_series


def pareto_optimal_rows(results: pd.DataFrame) -> pd.DataFrame:
    """Keep rows not strictly dominated across all four lower-is-better metrics."""
    metrics = [
        "days_to_2000",
        "total_modeled_reviews",
        "average_daily_workload",
        "daily_workload_at_target",
    ]
    values = results[metrics].to_numpy(float)
    keep = []

    for i, row in enumerate(values):
        dominated = any(
            np.all(other <= row) and np.any(other < row)
            for j, other in enumerate(values)
            if i != j
        )
        keep.append(not dominated)

    return results.loc[keep].sort_values("days_to_2000").reset_index(drop=True)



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


def _time_maps(
    history: pd.DataFrame,
) -> tuple[dict, dict]:
    all_times = {
        key: group["_day"].to_numpy(float)
        for key, group in history.groupby("key", sort=False)
    }
    success = history.loc[history["grade"].isin(SUCCESS_GRADES)]
    success_times = {
        key: group["_day"].to_numpy(float)
        for key, group in success.groupby("key", sort=False)
    }
    return all_times, success_times

def filter_cards_due_too_far_in_past(
    active_cards: pd.DataFrame,
    all_review_history: pd.DataFrame,
) -> tuple[pd.DataFrame, float, int]:
    """
    Exclude cards whose scheduled due date is at least seven days before
    the latest review recorded for any card.
    """
    if all_review_history.empty:
        raise ValueError(
            "Cannot filter stale cards: review history contains no reviews."
        )

    latest_review_day = float(
        to_days(all_review_history["timestamp"]).max()
    )
    due_days = (
        to_days(active_cards["last_review"])
        + active_cards["interval"].dt.total_seconds() / 86400.0
    )
    stale = due_days <= latest_review_day - 7.0

    return active_cards.loc[~stale].copy(), latest_review_day, int(stale.sum())

def run_backtest(history: pd.DataFrame, active_keys: list, now: float) -> None:
    horizon = BACKTEST_HORIZON_DAYS
    all_cutoff_results = []

    for days_ago in BACKTEST_CUTOFFS_DAYS_AGO:
        cutoff = now - float(days_ago)
        end = cutoff + horizon
        past = history.loc[history["_day"] <= cutoff].copy()
        all_times, success_times = _time_maps(past)

        historical_cards, buckets = analyze_cards(
            keys=active_keys,
            all_times=all_times,
            succ_times=success_times,
            intervals={},  # Historical scheduled intervals are not stored.
            now=cutoff,
        )
        eligible = historical_cards.loc[historical_cards["analyzed"]].copy()

        print(f"\nBacktest cutoff {days_ago} days ago, horizon {horizon} days:")
        if eligible.empty:
            print("  Skipped: no eligible cards at this historical cutoff.")
            continue

        try:
            _, median_params, _ = summarize_age_buckets(buckets)
        except (ValueError, np.linalg.LinAlgError) as exc:
            print(f"  Skipped: insufficient historical bucket data ({exc})")
            continue

        # Estimate each eligible card's workload ratio using only data available
        # on or before the cutoff.
        eligible["median_at_cutoff"] = eligible["established_age"].map(
            lambda age: curve_value(median_params, float(age))
        )
        eligible["ratio"] = 1.0
        usable_workload = (
            eligible["workload_now"].notna()
            & eligible["median_at_cutoff"].gt(0)
        )
        eligible.loc[usable_workload, "ratio"] = (
            eligible.loc[usable_workload, "workload_now"]
            / eligible.loc[usable_workload, "median_at_cutoff"]
        )

        # Forecast each card's reviews over the horizon using its fixed
        # workload-to-median ratio and increasing established age.
        predicted_by_card = []
        for row in eligible.itertuples(index=False):
            age = float(row.established_age)
            ratio = float(row.ratio)
            predicted = sum(
                ratio * curve_value(median_params, age + day)
                for day in range(horizon)
            )
            predicted_by_card.append(predicted)
        eligible["predicted_reviews"] = predicted_by_card

        # Actual reviews for the same cohort during the forecast period.
        actual_window = history.loc[
            (history["_day"] > cutoff) & (history["_day"] <= end)
        ]
        actual_by_key = actual_window.groupby("key").size()
        eligible["actual_reviews"] = (
            eligible["key"].map(actual_by_key).fillna(0).astype(int)
        )
        eligible["error"] = (
            eligible["predicted_reviews"] - eligible["actual_reviews"]
        )

        predicted_total = float(eligible["predicted_reviews"].sum())
        actual_total = int(eligible["actual_reviews"].sum())
        error_total = predicted_total - actual_total
        pct_error = (
            100.0 * error_total / actual_total
            if actual_total > 0
            else np.nan
        )

        print(f"  Eligible current cards represented: {len(eligible)}")
        print(f"  Cards with usable current workload: {int(usable_workload.sum())}")
        print(
            f"  Cards using neutral ratio 1.0: "
            f"{int((~usable_workload).sum())}"
        )
        print(f"  Predicted reviews: {predicted_total:.1f}")
        print(f"  Actual reviews:    {actual_total}")
        print(f"  Prediction error:  {error_total:+.1f} ({pct_error:+.1f}%)")

        # Age-stratified error helps reveal whether the fitted age curve is
        # systematically miscalibrated for younger or older established cards.
        age_bins = [14, 30, 60, 90, 120, np.inf]
        age_labels = ["14–29d", "30–59d", "60–89d", "90–119d", "120d+"]
        eligible["age_group"] = pd.cut(
            eligible["established_age"],
            bins=age_bins,
            labels=age_labels,
            right=False,
        )

        def print_group_diagnostics(
            frame: pd.DataFrame,
            group_col: str,
            heading: str,
        ) -> None:
            print(f"  {heading}:")
            grouped = frame.groupby(group_col, observed=False)
            printed = False
            for label, group in grouped:
                if group.empty:
                    continue
                printed = True
                predicted = float(group["predicted_reviews"].sum())
                actual = int(group["actual_reviews"].sum())
                error = predicted - actual
                pct = 100.0 * error / actual if actual else np.nan
                print(
                    f"    {str(label):>10}: cards={len(group):4d}, "
                    f"predicted={predicted:8.1f}, actual={actual:6d}, "
                    f"error={error:+8.1f} ({pct:+.1f}%)"
                )
            if not printed:
                print("    No groups to report.")

        print_group_diagnostics(
            eligible,
            "age_group",
            "By established age at cutoff",
        )

        # Group by current estimated workload. This can expose whether the
        # fixed card-specific ratio particularly overpredicts high-rate cards.
        eligible["workload_group"] = "unavailable"
        valid_workload = eligible["workload_now"].notna()
        if valid_workload.any():
            ranks = eligible.loc[valid_workload, "workload_now"].rank(
                method="first"
            )
            eligible.loc[valid_workload, "workload_group"] = pd.qcut(
                ranks,
                q=min(4, int(valid_workload.sum())),
                labels=False,
                duplicates="drop",
            ).map(lambda value: f"Q{int(value) + 1}")
        print_group_diagnostics(
            eligible,
            "workload_group",
            "By current workload estimate",
        )

        # Card-level diagnostics show whether error is widespread or dominated
        # by a small number of cards.
        overpredicted = eligible.sort_values("error", ascending=False).head(5)
        underpredicted = eligible.sort_values("error", ascending=True).head(5)

        def print_top_cards(frame: pd.DataFrame, heading: str) -> None:
            print(f"  {heading}:")
            if frame.empty:
                print("    None")
                return
            for row in frame.itertuples(index=False):
                print(
                    f"    key={row.key!r}, age={row.established_age:.1f}d, "
                    f"workload={row.workload_now!r}, "
                    f"predicted={row.predicted_reviews:.1f}, "
                    f"actual={row.actual_reviews}, error={row.error:+.1f}"
                )

        print_top_cards(overpredicted, "Largest card-level overpredictions")
        print_top_cards(underpredicted, "Largest card-level underpredictions")

        all_cutoff_results.append(
            {
                "cutoff_days_ago": days_ago,
                "eligible_cards": len(eligible),
                "predicted_reviews": predicted_total,
                "actual_reviews": actual_total,
                "error": error_total,
                "error_percent": pct_error,
            }
        )

    if all_cutoff_results:
        print("\nBacktest summary across cutoffs:")
        summary = pd.DataFrame(all_cutoff_results)
        print(
            summary.to_string(
                index=False,
                float_format=lambda value: f"{value:.1f}",
            )
        )
        print(
            "\nCaveat: each backtest conditions on cards still active now, "
            "excludes cards introduced after its cutoff, and cannot recover "
            "historical scheduled intervals. The windows are non-overlapping "
            "only when cutoff spacing is at least the horizon."
        )


def run_bootstrap(
    cards: pd.DataFrame,
    buckets: pd.DataFrame,
    point_results: pd.DataFrame,
    point_summary: pd.DataFrame,
) -> None:
    if BOOTSTRAP_REPLICATES <= 0 or buckets.empty:
        return

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    keys = buckets["key"].drop_duplicates().to_numpy()
    if len(keys) < 2:
        print("\nBootstrap skipped: fewer than two cards contributed bucket data.")
        return

    metric_columns = [
        "cards_removed",
        "days_to_2000",
        "total_modeled_reviews",
        "average_daily_workload",
        "daily_workload_at_target",
    ]
    samples: dict[str, list[dict]] = {
        name: [] for name in point_results["scenario"]
    }
    curve_samples: dict[float, list[dict]] = {
        float(age): [] for age in point_summary["center"]
    }
    successful_replicates = 0

    for _ in range(BOOTSTRAP_REPLICATES):
        draw = rng.choice(keys, size=len(keys), replace=True)
        sampled = buckets.merge(
            pd.DataFrame({"key": draw}),
            on="key",
            how="inner",
        )

        try:
            summary, median_params, percentile_params = summarize_age_buckets(
                sampled
            )
            replica_cards = set_card_ratios(cards, median_params)
            replica_results, _ = run_scenarios(
                replica_cards,
                median_params,
                percentile_params,
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue

        successful_replicates += 1
        for row in replica_results.to_dict("records"):
            name = row["scenario"]
            samples[name].append(
                {column: row[column] for column in metric_columns}
            )

        by_center = summary.set_index("center")
        for age in curve_samples:
            if age in by_center.index:
                curve_samples[age].append(
                    {
                        "median": curve_value(median_params, age),
                        **{
                            f"p{p}": curve_value(params, age)
                            for p, params in percentile_params.items()
                        },
                    }
                )

    if successful_replicates < max(20, BOOTSTRAP_REPLICATES // 2):
        print(
            f"\nBootstrap warning: only {successful_replicates}/"
            f"{BOOTSTRAP_REPLICATES} replicates succeeded."
        )
    else:
        print(
            f"\nBootstrap intervals (95% percentile interval; "
            f"{successful_replicates} successful replicates):"
        )

    print("  Simulation metrics:")
    for row in point_results.to_dict("records"):
        name = row["scenario"]
        draws = samples[name]
        if not draws:
            continue
        print(f"  {name}:")
        for column in metric_columns:
            values = np.array([item[column] for item in draws], dtype=float)
            low, high = np.percentile(values, [2.5, 97.5])
            print(f"    {column}: {low:.2f}–{high:.2f}")

    print("  Fitted curves at observed age-bucket centers:")
    for age, draws in curve_samples.items():
        if not draws:
            continue
        print(f"    age {age:g} days:")
        for column in draws[0]:
            values = np.array([item[column] for item in draws], dtype=float)
            low, high = np.percentile(values, [2.5, 97.5])
            print(f"      {column}: {low:.4f}–{high:.4f}")


def save_workload_plot(daily_series: dict[str, list[float]]) -> None:
    if WORKLOAD_PLOT_PATH is None:
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nPlot skipped: install matplotlib to create the workload plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    for name, values in daily_series.items():
        if values:
            ax.plot(np.arange(1, len(values) + 1), values, label=name)

    ax.set(
        xlabel="Simulation day",
        ylabel="Modeled reviews per day",
        title="Modeled workload during collection growth",
    )
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(WORKLOAD_PLOT_PATH, dpi=150)
    plt.close(fig)
    print(f"\nWorkload plot saved to {WORKLOAD_PLOT_PATH}")


# ----- main -----

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    data = load_kanji_dojo(prompt=True)
    if data is None:
        return

    now = (pd.Timestamp.now(tz="UTC") - EPOCH).total_seconds() / 86400.0

    # Keep the full history for the global latest-review reference, then use
    # vocab-writing history for this analysis and its backtests.
    all_history = data.user_db.review_history_table
    active = data.user_db.fsrs_card_table
    active = active.loc[active["practice_type"] == PRACTICE].copy()

    if active.empty:
        print("No vocab-writing cards were found.")
        return

    active_before_filter = len(active)
    active, latest_review_day, stale_count = filter_cards_due_too_far_in_past(
        active,
        all_history,
    )
    reference_time = pd.to_datetime(
        latest_review_day * 86400.0,
        unit="s",
        utc=True,
    ).tz_convert(active["last_review"].dt.tz)

    print(
        f"Filtered out {stale_count} vocab-writing cards whose scheduled due "
        f"date was at least 7 days before the latest review of any card "
        f"({reference_time})."
    )
    print(
        f"Vocab-writing cards remaining: {len(active)} "
        f"(before filter: {active_before_filter})"
    )

    if active.empty:
        print("No vocab-writing cards remain after stale-card filtering.")
        return

    history = all_history.loc[
        all_history["practice_type"] == PRACTICE
    ].copy()
    history["_day"] = to_days(history["timestamp"])
    history = history.sort_values(["key", "_day"])

    all_times, success_times = _time_maps(history)
    intervals = {
        row.key: float(row.interval.total_seconds() / 86400.0)
        for row in active[["key", "interval"]].itertuples(index=False)
        if pd.notna(row.interval)
    }

    cards, buckets = analyze_cards(
        keys=active["key"].tolist(),
        all_times=all_times,
        succ_times=success_times,
        intervals=intervals,
        now=now,
    )

    eligible_count = int(cards["analyzed"].sum())
    print(f"Active vocab-writing cards: {len(cards)}")
    print(f"Cards meeting analysis criteria: {eligible_count}")
    print(
        f"Cards not meeting analysis criteria: {len(cards) - eligible_count} "
        "(kept at median workload in simulations)"
    )

    if not eligible_count:
        print("No cards meet the analysis criteria.")
        return

    try:
        summary, median_params, percentile_params = summarize_age_buckets(buckets)
    except ValueError as exc:
        print(f"Cannot fit workload curves: {exc}")
        return

    cards = set_card_ratios(cards, median_params)

    print("\nRetrospective backtest:")
    run_backtest(history, active["key"].tolist(), now)

    print("\nFitted workload curves (workload in reviews/day; age in days):")
    a, b = median_params
    print(f"  Median: max({a:.6g} + {b:.6g} * ln(age_days), 0)")
    for percentile, (a, b) in percentile_params.items():
        print(
            f"  {percentile}th percentile: "
            f"max({a:.6g} + {b:.6g} * ln(age_days), 0)"
        )

    results, daily_series = run_scenarios(cards, median_params, percentile_params)

    print("\nSimulation comparison:")
    print(
        results.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )

    pareto = pareto_optimal_rows(results)
    print(
        "\nPareto-optimal scenarios "
        "(lower is better for days, total reviews, average daily workload, "
        "and endpoint workload):"
    )
    print(
        pareto.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )

    print(
        "\nReview-count removal thresholds are based on each eligible card's "
        "projected cumulative reviews during the no-removal simulation."
    )
    print(
        "Unanalyzed cards are retained with workload ratio 1.0. Simulation "
        "totals are expected-value estimates and may be fractional."
    )

    run_bootstrap(cards, buckets, results, summary)
    save_workload_plot(daily_series)


if __name__ == "__main__":
    main()