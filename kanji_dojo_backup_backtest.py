#!/usr/bin/env python3
"""Point-in-time review prediction backtests using Kanji Dojo ZIP backups.

Ordinary backups are grouped into uninterrupted segments separated by
special-action backup filenames. The longest clean window in each segment is
backtested. A daily stochastic ratio-decay model is evaluated leave-one-window-
out (LOO), with a small grid over reset eligibility threshold and decay size.

The reset probability is card-specific and uses tenure above the ratio
threshold at experiment start:

    p_i = logistic(alpha + beta * log1p(tenure_days_i))

This bounded, interpretable function allows reset propensity to rise or fall
with tenure; alpha and beta are fitted by Poisson maximum likelihood using
training windows only. A reset removes `reset_decay` of the ratio's remaining
excess above 1.0. The model's expected review count integrates over the
resulting daily reset process.

Reads ZIP databases read-only via temporary files; source archives are unchanged.
"""
from __future__ import annotations

import argparse
import re
import sqlite3
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from tzlocal import get_localzone

from kanji_dojo_loader import BACKUP_DIR

PRACTICE_TYPE = 12
SUCCESS_GRADES = {3, 4}
START_AT = datetime(2026, 10, 23, 14, 14)
WINDOW_DAYS = 30.0
MIN_ESTABLISHED_DAYS = 14.0
BUCKET_DAYS = 7.0
MIN_BUCKET_N = 5
STALE_DUE_DAYS = 7.0
TOP_CARD_COUNT = 10
MIN_RESET_RATIOS = [1.0, 1.25, 1.5, 2.0]
RESET_DECAYS = [0.25, 0.5, 0.75, 1.0]
FILENAME_RE = re.compile(
    r"^kanji-dojo-backup-(\d{4})-(\d{1,2})-(\d{1,2})-(\d{1,2})-(\d{1,2})(.*)\.zip$"
)
MS_PER_DAY = 86_400_000.0


@dataclass(frozen=True)
class Backup:
    path: Path
    timestamp: datetime  # local naive; filename times share the same timezone
    special: bool
    suffix: str

    @property
    def label(self) -> str:
        return self.path.name


@dataclass
class Snapshot:
    backup: Backup
    cards: pd.DataFrame
    reviews: pd.DataFrame
    entries: pd.DataFrame
    schema_version: int


def discover_backups(directory: Path, start_at: datetime) -> list[Backup]:
    found = []
    for path in directory.glob("kanji-dojo-backup-*.zip"):
        match = FILENAME_RE.match(path.name)
        if not match:
            print(f"Warning: ignoring unrecognized backup filename: {path.name}")
            continue
        year, month, day, hour, minute = map(int, match.groups()[:5])
        suffix = match.group(6)
        timestamp = datetime(year, month, day, hour, minute)
        if timestamp >= start_at:
            found.append(Backup(path, timestamp, bool(suffix), suffix))
    return sorted(found, key=lambda item: (item.timestamp, item.path.name))


def selected_longest_windows(backups: list[Backup]) -> list[tuple[Backup, Backup]]:
    """Return the longest clean ordinary-backup interval in each segment."""
    ordinary = [item for item in backups if not item.special]
    specials = [item for item in backups if item.special]
    segments: dict[int, list[Backup]] = {}
    for backup in ordinary:
        segment = sum(item.timestamp <= backup.timestamp for item in specials)
        segments.setdefault(segment, []).append(backup)
    windows = []
    for candidates in segments.values():
        candidates.sort(key=lambda item: item.timestamp)
        if len(candidates) >= 2:
            windows.append((candidates[0], candidates[-1]))
    return sorted(windows, key=lambda pair: pair[0].timestamp)


def _database_member(archive: zipfile.ZipFile) -> str:
    members = [
        name for name in archive.namelist()
        if Path(name).name == "database.sqlite" and not name.endswith("/")
    ]
    if len(members) != 1:
        raise ValueError(f"Expected exactly one database.sqlite in ZIP, found {len(members)}")
    return members[0]


def load_snapshot(backup: Backup) -> Snapshot:
    """Read required tables from ZIP, extracting the DB to a temporary directory."""
    with zipfile.ZipFile(backup.path) as archive:
        member = _database_member(archive)
        with tempfile.TemporaryDirectory(prefix="kd_backup_bt_") as tmp:
            db_path = Path(tmp) / "database.sqlite"
            db_path.write_bytes(archive.read(member))
            uri = db_path.resolve().as_uri() + "?mode=ro"
            with sqlite3.connect(uri, uri=True) as conn:
                version = int(conn.execute("PRAGMA user_version").fetchone()[0])
                tables = {
                    row[0] for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    )
                }
                missing = {"fsrs_card", "review_history"} - tables
                if missing:
                    raise ValueError(f"{backup.label}: missing tables {sorted(missing)}")
                cards = pd.read_sql_query("SELECT * FROM fsrs_card", conn)
                reviews = pd.read_sql_query("SELECT * FROM review_history", conn)
                entries = (
                    pd.read_sql_query("SELECT * FROM vocab_deck_entry", conn)
                    if "vocab_deck_entry" in tables else pd.DataFrame()
                )

    if not {"key", "practice_type", "last_review", "interval"}.issubset(cards.columns):
        raise ValueError(f"{backup.label}: fsrs_card missing required columns")
    if not {"key", "practice_type", "timestamp", "grade"}.issubset(reviews.columns):
        raise ValueError(f"{backup.label}: review_history missing required columns")
    cards["key"] = cards["key"].astype(str)
    reviews["key"] = reviews["key"].astype(str)
    cards["practice_type"] = pd.to_numeric(cards["practice_type"], errors="coerce")
    reviews["practice_type"] = pd.to_numeric(reviews["practice_type"], errors="coerce")
    reviews["grade"] = pd.to_numeric(reviews["grade"], errors="coerce")
    cards["last_review_day"] = pd.to_numeric(cards["last_review"], errors="coerce") / MS_PER_DAY
    cards["interval_days"] = pd.to_numeric(cards["interval"], errors="coerce") / MS_PER_DAY
    reviews["day"] = pd.to_numeric(reviews["timestamp"], errors="coerce") / MS_PER_DAY
    reviews = reviews.dropna(subset=["day", "practice_type", "grade"])
    if not entries.empty and "id" in entries:
        entries["id"] = entries["id"].astype(str)
    return Snapshot(backup, cards, reviews, entries, version)


def timestamp_day(timestamp: datetime) -> float:
    return pd.Timestamp(timestamp).tz_localize(get_localzone()).tz_convert("UTC").timestamp() / 86400.0


def eligible_start_cards(snapshot: Snapshot) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    all_reviews = snapshot.reviews
    if all_reviews.empty:
        return snapshot.cards.iloc[0:0].copy(), all_reviews.iloc[0:0].copy(), 0
    latest_any_review = float(all_reviews["day"].max())
    cards = snapshot.cards.loc[snapshot.cards["practice_type"] == PRACTICE_TYPE].copy()
    due_day = cards["last_review_day"] + cards["interval_days"]
    stale = due_day <= latest_any_review - STALE_DUE_DAYS
    stale_count = int(stale.fillna(False).sum())
    cards = cards.loc[~stale.fillna(False)].copy()
    reviews = all_reviews.loc[all_reviews["practice_type"] == PRACTICE_TYPE].copy()
    return cards, reviews, stale_count


def workload_at(times: np.ndarray, now: float, current_interval: float) -> float:
    lo = np.searchsorted(times, now - WINDOW_DAYS, side="right")
    hi = np.searchsorted(times, now, side="right")
    recent_count = int(hi - lo)
    if recent_count >= 2:
        return recent_count / WINDOW_DAYS
    gaps = np.diff(times[times <= now])
    if not np.isfinite(current_interval) or current_interval < 0 or len(gaps) < 1:
        return float("nan")
    mean_interval = float(np.mean([current_interval, gaps[-1]]))
    return 1.0 / mean_interval if mean_interval > 0 else float("nan")


def historical_workload_at(times: np.ndarray, at_day: float) -> float:
    """Point-in-time historical rate using two realized intervals when sparse."""
    recent_count = int(
        np.searchsorted(times, at_day, side="right")
        - np.searchsorted(times, at_day - WINDOW_DAYS, side="right")
    )
    if recent_count >= 2:
        return recent_count / WINDOW_DAYS
    past = times[times <= at_day]
    gaps = np.diff(past)
    if len(gaps) < 2:
        return float("nan")
    mean_interval = float(np.mean(gaps[-2:]))
    return 1.0 / mean_interval if mean_interval > 0 else float("nan")


def tenure_above_threshold(
    times: np.ndarray,
    second_success_day: float,
    cutoff_day: float,
    params: tuple[float, float],
    ratio: float,
    threshold: float,
) -> float:
    """Consecutive prior days with historical estimated ratio >= threshold."""
    if ratio <= 1.0 or ratio < threshold:
        return 0.0
    max_days = max(0, int(np.floor(cutoff_day - second_success_day)))
    tenure = 0
    for days_before in range(1, max_days + 1):
        point = cutoff_day - days_before
        age = point - second_success_day
        observed_rate = historical_workload_at(times, point)
        expected = eval_log(params, age)
        if not np.isfinite(observed_rate) or expected <= 0:
            break
        if observed_rate / expected >= threshold:
            tenure += 1
        else:
            break
    return float(tenure)


def fit_log(ages: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    slope, intercept = np.polyfit(np.log(ages), values, 1)
    return float(intercept), float(slope)


def eval_log(params: tuple[float, float], age: float) -> float:
    return max(params[0] + params[1] * np.log(max(float(age), 1.0)), 0.0)


def word_forms(entries: pd.DataFrame) -> dict[str, str]:
    """Format vocab deck-entry id as kanji[kana]."""
    if entries.empty or "id" not in entries:
        return {}
    result = {}
    for row in entries.itertuples(index=False):
        key = str(row.id)
        kanji = getattr(row, "kanji_reading", "")
        kana = getattr(row, "kana_reading", "")
        kanji = "" if pd.isna(kanji) else str(kanji).strip()
        kana = "" if pd.isna(kana) else str(kana).strip()
        result[key] = f"{kanji}[{kana}]" if kanji and kana else (kanji or kana or f"key={key}")
    return result


def make_point_in_time_model(
    cards: pd.DataFrame, reviews: pd.DataFrame, cutoff_day: float
) -> tuple[pd.DataFrame, tuple[float, float], int]:
    histories = {
        key: group.sort_values("day")["day"].to_numpy(float)
        for key, group in reviews.groupby("key", sort=False)
    }
    successes = reviews.loc[reviews["grade"].isin(SUCCESS_GRADES)]
    successful_times = {
        key: group.sort_values("day")["day"].to_numpy(float)
        for key, group in successes.groupby("key", sort=False)
    }
    rows: list[dict] = []
    buckets: list[tuple[float, float]] = []
    for card in cards.itertuples(index=False):
        key = str(card.key)
        times = histories.get(key, np.array([], dtype=float))
        good = successful_times.get(key, np.array([], dtype=float))
        if len(good) < 2:
            continue
        second_success = float(good[1])
        age = cutoff_day - second_success
        if age < MIN_ESTABLISHED_DAYS:
            continue
        workload = workload_at(times, cutoff_day, float(card.interval_days))
        rows.append({
            "key": key, "established_age": age, "workload": workload,
            "second_success_day": second_success,
        })

        k = int(MIN_ESTABLISHED_DAYS // BUCKET_DAYS)
        while True:
            center = BUCKET_DAYS * k + BUCKET_DAYS / 2.0
            if center > age:
                break
            bucket_day = second_success + center
            previous = times[times <= bucket_day]
            gaps = np.diff(previous)
            if len(gaps) >= 2:
                count = int(
                    np.searchsorted(previous, bucket_day, side="right")
                    - np.searchsorted(previous, bucket_day - WINDOW_DAYS, side="right")
                )
                rate = count / WINDOW_DAYS if count >= 2 else 1.0 / float(np.mean(gaps[-2:]))
                if np.isfinite(rate):
                    buckets.append((center, rate))
            k += 1

    estimates = pd.DataFrame(rows)
    if estimates.empty:
        raise ValueError("No cards meet successful-review and established-age criteria")
    bucket_df = pd.DataFrame(buckets, columns=["center", "workload"])
    summary = []
    for center, group in bucket_df.groupby("center", sort=True):
        values = group["workload"].dropna().to_numpy(float)
        if len(values) >= MIN_BUCKET_N:
            summary.append((float(center), float(np.median(values))))
    if len(summary) < 2:
        raise ValueError("Need two age buckets with enough observations to fit the curve")
    centers, medians = np.asarray(summary, dtype=float).T
    params = fit_log(centers, medians)
    expected = np.array([eval_log(params, age) for age in estimates["established_age"]])
    estimates["ratio"] = 1.0
    usable = estimates["workload"].notna() & (expected > 0)
    estimates.loc[usable, "ratio"] = estimates.loc[usable, "workload"] / expected[usable]
    return estimates, params, int((~usable).sum())


def daily_base_rates(params: tuple[float, float], age: float, horizon: float) -> tuple[np.ndarray, np.ndarray]:
    n_days = int(np.ceil(horizon))
    widths = np.minimum(1.0, horizon - np.arange(n_days, dtype=float))
    widths = widths[widths > 0]
    ages = age + np.arange(len(widths), dtype=float)
    rates = np.array([eval_log(params, day_age) for day_age in ages])
    return rates, widths


def expected_reset_prediction(
    params: tuple[float, float], age: float, horizon: float, ratio: float,
    tenure: float, probability: float, min_reset_ratio: float, reset_decay: float,
) -> float:
    """Expected reviews under a per-card daily decay probability.

    Probability is supplied by the fitted tenure curve. At each day's end, an
    eligible card may lose `reset_decay` times its remaining ratio excess over 1.
    Eligibility is re-evaluated after each event.
    """
    rates, widths = daily_base_rates(params, age, horizon)
    if ratio <= 1.0 or reset_decay <= 0.0 or probability <= 0.0:
        return float(ratio * np.dot(rates, widths))

    # State is the number of decay events so far; rows hold its probability mass.
    state = np.array([1.0])
    expected = 0.0
    for day_index, (rate, width) in enumerate(zip(rates, widths)):
        state_ratios = 1.0 + (ratio - 1.0) * (1.0 - reset_decay) ** np.arange(len(state))
        expected += float(width * rate * np.dot(state, state_ratios))

        next_state = np.zeros(len(state) + 1, dtype=float)
        for count, mass in enumerate(state):
            current_ratio = float(state_ratios[count])
            eligible = current_ratio > 1.0 and current_ratio >= min_reset_ratio
            p = probability if eligible else 0.0
            next_state[count] += mass * (1.0 - p)
            if p:
                next_state[count + 1] += mass * p
        state = next_state
    return expected


def predict_frame(
    frame: pd.DataFrame, alpha: float, beta: float,
    min_reset_ratio: float, reset_decay: float,
) -> np.ndarray:
    predictions = []
    for row in frame.itertuples(index=False):
        ratio = float(row.ratio)
        tenure = float(getattr(row, "tenure_above", 0.0))
        eligible = ratio > 1.0 and ratio >= min_reset_ratio
        probability = float(expit(alpha + beta * np.log1p(tenure))) if eligible else 0.0
        prediction = expected_reset_prediction(
            (float(row.curve_intercept), float(row.curve_slope)),
            float(row.established_age), float(row.horizon), ratio, tenure,
            probability, min_reset_ratio, reset_decay,
        )
        predictions.append(prediction)
    return np.asarray(predictions, dtype=float)


def fit_tenure_probability(
    training: pd.DataFrame, min_reset_ratio: float, reset_decay: float,
) -> tuple[float, float, float, int]:
    """Poisson MLE for logistic daily reset probability over training rows."""
    eligible = (training["ratio"] > 1.0) & (training["ratio"] >= min_reset_ratio)
    count = int(eligible.sum())
    if count == 0 or reset_decay <= 0:
        return -20.0, 0.0, float("nan"), count

    def objective(parameters: np.ndarray) -> float:
        alpha, beta = map(float, parameters)
        means = predict_frame(training, alpha, beta, min_reset_ratio, reset_decay)
        actual = training["actual"].to_numpy(float)
        means = np.maximum(means, 1e-12)
        return -float(np.sum(actual * np.log(means) - means))

    fit = minimize(
        objective, np.array([-2.0, 0.0]), method="L-BFGS-B",
        bounds=[(-20.0, 10.0), (-8.0, 8.0)],
        options={"maxiter": 200, "ftol": 1e-9},
    )
    candidates = [
        (np.array([-20.0, 0.0]), objective(np.array([-20.0, 0.0]))),
        (np.array([10.0, 0.0]), objective(np.array([10.0, 0.0]))),
        (fit.x, float(fit.fun)),
    ]
    best, negative_ll = min(candidates, key=lambda item: item[1])
    return float(best[0]), float(best[1]), -float(negative_ll), count


def evaluate_window(start: Backup, end: Backup) -> dict | None:
    start_data, end_data = load_snapshot(start), load_snapshot(end)
    start_cards, start_reviews, stale_count = eligible_start_cards(start_data)
    start_keys = set(start_cards["key"].astype(str))
    end_keys = set(end_data.cards.loc[
        end_data.cards["practice_type"] == PRACTICE_TYPE, "key"
    ].astype(str))
    disappeared = start_keys - end_keys
    observed = start_keys & end_keys
    start_day, end_day = timestamp_day(start.timestamp), timestamp_day(end.timestamp)
    horizon = end_day - start_day
    if horizon <= 0:
        return None

    print(f"\nExperiment: {start.label} -> {end.label}")
    print(f"  Elapsed: {horizon:.2f} days; schemas: {start_data.schema_version} -> {end_data.schema_version}")
    print(f"  Start vocab-writing cards: {int((start_data.cards['practice_type'] == PRACTICE_TYPE).sum())}")
    print(f"  Excluded by point-in-time stale-due filter: {stale_count}")
    print(f"  Start cohort eligible for workload analysis: {len(start_keys)}")
    print(f"  Start-cohort cards absent from end snapshot (censored): {len(disappeared)}")
    if not start_keys or not observed:
        print("  Skipped: no usable start cohort or no observable end cohort.")
        return None

    estimates, params, neutral_count = make_point_in_time_model(start_cards, start_reviews, start_day)
    estimates = estimates.loc[estimates["key"].isin(observed)].copy()
    if estimates.empty:
        print("  Skipped: no analyzable cards remain observable at end.")
        return None
    actual_window = end_data.reviews.loc[
        (end_data.reviews["day"] > start_day)
        & (end_data.reviews["day"] <= end_day)
        & (end_data.reviews["practice_type"] == PRACTICE_TYPE)
        & end_data.reviews["key"].isin(observed)
    ]
    actual_counts = actual_window.groupby("key").size()
    estimates["actual"] = estimates["key"].map(actual_counts).fillna(0).astype(int)
    estimates["predicted_curve"] = np.array([
        float(row.ratio) * float(np.dot(*daily_base_rates(params, float(row.established_age), horizon)))
        for row in estimates.itertuples(index=False)
    ])
    prior = start_reviews.loc[
        (start_reviews["day"] > start_day - WINDOW_DAYS)
        & (start_reviews["day"] <= start_day)
    ].groupby("key").size()
    estimates["predicted_recent_rate"] = estimates["key"].map(prior).fillna(0) * horizon / WINDOW_DAYS
    estimates["window"] = f"{start.timestamp:%Y-%m-%d}..{end.timestamp:%Y-%m-%d}"
    estimates["horizon"] = horizon
    estimates["curve_intercept"] = params[0]
    estimates["curve_slope"] = params[1]

    histories = {
        key: group.sort_values("day")["day"].to_numpy(float)
        for key, group in start_reviews.groupby("key", sort=False)
    }
    for threshold in MIN_RESET_RATIOS:
        tenure_col = tenure_column(threshold)
        estimates[tenure_col] = [
            tenure_above_threshold(
                histories.get(str(row.key), np.array([], dtype=float)),
                float(row.second_success_day), start_day, params,
                float(row.ratio), threshold,
            )
            for row in estimates.itertuples(index=False)
        ]

    print(f"  Analyzable observable cards: {len(estimates)}; neutral ratio cards: {neutral_count}")
    print(f"  Actual reviews: {int(estimates['actual'].sum())}; zero-review cards: {int((estimates['actual'] == 0).sum())}")
    for label, predictions in [
        ("Fixed-ratio p=0", estimates["predicted_curve"].to_numpy(float)),
        ("Prior 30-day rate baseline", estimates["predicted_recent_rate"].to_numpy(float)),
    ]:
        print_metric(label, predictions, estimates["actual"].to_numpy(float))

    estimates["age_group"] = pd.cut(
        estimates["established_age"], [14, 30, 60, 90, 120, np.inf],
        labels=["14-29d", "30-59d", "60-89d", "90-119d", "120d+"], right=False,
    )
    print("  Age-group diagnostics (fixed-ratio model):")
    for label, group in estimates.groupby("age_group", observed=False):
        if len(group):
            error = group["predicted_curve"] - group["actual"]
            print(f"    {str(label):>8}: n={len(group):4d}, pred={group['predicted_curve'].sum():8.1f}, actual={group['actual'].sum():6d}, MAE/card={error.abs().mean():.3f}, zero={int((group['actual']==0).sum())}")

    words = word_forms(start_data.entries)
    estimates["word"] = estimates["key"].map(words).fillna(
        estimates["key"].map(lambda key: f"key={key}")
    )
    return {
        "start": start.timestamp, "end": end.timestamp, "days": horizon,
        "cohort": len(start_keys), "censored": len(disappeared),
        "observable_analyzed": len(estimates), "estimates": estimates,
    }


def tenure_column(threshold: float) -> str:
    return f"tenure_{threshold:g}"


def print_metric(label: str, predictions: np.ndarray, actual: np.ndarray) -> dict:
    bias = float(predictions.sum() - actual.sum())
    mae = float(np.mean(np.abs(predictions - actual)))
    rmse = float(np.sqrt(np.mean((predictions - actual) ** 2)))
    pct = 100.0 * bias / actual.sum() if actual.sum() else float("nan")
    print(f"  {label}: predicted={predictions.sum():.1f}, actual={actual.sum():.0f}, bias={bias:+.1f} ({pct:+.1f}%), MAE/card={mae:.3f}, RMSE/card={rmse:.3f}")
    return {"predicted": float(predictions.sum()), "bias": bias, "mae": mae, "rmse": rmse}


def print_card_diagnostics(frame: pd.DataFrame, prediction_col: str, heading: str) -> None:
    detail = frame.assign(error=frame[prediction_col] - frame["actual"])
    for title, group in [
        ("largest overpredictions", detail.sort_values("error", ascending=False).head(TOP_CARD_COUNT)),
        ("largest underpredictions", detail.sort_values("error", ascending=True).head(TOP_CARD_COUNT)),
    ]:
        print(f"  {heading} — {title}:")
        for row in group.itertuples(index=False):
            print(f"    {row.word}: predicted={getattr(row, prediction_col):.2f}, actual={row.actual}, error={row.error:+.2f}, ratio={row.ratio:.2f}, age={row.established_age:.1f}d")


def fit_and_score_fold(
    combined: pd.DataFrame, holdout: str, threshold: float, decay: float,
) -> dict:
    train = combined.loc[combined["window"] != holdout].copy()
    test = combined.loc[combined["window"] == holdout].copy()
    train["tenure_above"] = train[tenure_column(threshold)]
    test["tenure_above"] = test[tenure_column(threshold)]
    alpha, beta, train_ll, eligible_n = fit_tenure_probability(train, threshold, decay)
    prediction = predict_frame(test, alpha, beta, threshold, decay)
    actual = test["actual"].to_numpy(float)
    residual = prediction - actual
    heldout_ll = float(np.sum(actual * np.log(np.maximum(prediction, 1e-12)) - prediction))
    return {
        "test": test, "prediction": prediction, "actual": actual,
        "alpha": alpha, "beta": beta, "train_ll": train_ll,
        "heldout_ll": heldout_ll, "eligible_train": eligible_n,
        "abs_error_sum": float(np.abs(residual).sum()),
        "mae": float(np.mean(np.abs(residual))),
        "bias": float(residual.sum()), "predicted": float(prediction.sum()),
    }


def print_manifest(backups: Iterable[Backup]) -> None:
    print("Backups in analysis range:")
    for backup in backups:
        kind = "SPECIAL (splits windows)" if backup.special else "ordinary"
        print(f"  {backup.timestamp:%Y-%m-%d %H:%M}  {kind:24} {backup.label}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-dir", type=Path, default=BACKUP_DIR)
    parser.add_argument("--list-only", action="store_true")
    parser.add_argument(
        "--min-reset-ratios", default=",".join(map(str, MIN_RESET_RATIOS)),
        help="comma-separated grid; every value must be >= 1.0 (default: 1,1.25,1.5,2)",
    )
    parser.add_argument(
        "--reset-decays", default=",".join(map(str, RESET_DECAYS)),
        help="comma-separated grid of excess fractions removed per event, in (0,1]",
    )
    parser.add_argument(
        "--select-by", choices=("mae", "poisson"), default="mae",
        help="select grid configuration using pooled held-out MAE or Poisson log score",
    )
    args = parser.parse_args()
    try:
        thresholds = sorted({float(x) for x in args.min_reset_ratios.split(",")})
        decays = sorted({float(x) for x in args.reset_decays.split(",")})
    except ValueError:
        parser.error("grid arguments must be comma-separated numbers")
    if not thresholds or any(value < 1.0 for value in thresholds):
        parser.error("every --min-reset-ratios value must be at least 1.0")
    if not decays or any(not 0.0 < value <= 1.0 for value in decays):
        parser.error("every --reset-decays value must be in (0, 1]")
    if not args.backup_dir.is_dir():
        raise SystemExit(f"Backup directory does not exist: {args.backup_dir}")

    backups = discover_backups(args.backup_dir, START_AT)
    if not backups:
        raise SystemExit(f"No recognized backups at or after {START_AT:%Y-%m-%d %H:%M}")
    print_manifest(backups)
    windows = selected_longest_windows(backups)
    print("\nLongest clean experiment window per uninterrupted segment:")
    for start, end in windows:
        days = (end.timestamp - start.timestamp).total_seconds() / 86400
        print(f"  {start.timestamp:%Y-%m-%d %H:%M} -> {end.timestamp:%Y-%m-%d %H:%M} ({days:.2f} days)")
    if args.list_only:
        return

    records = []
    for start, end in windows:
        try:
            result = evaluate_window(start, end)
        except (OSError, sqlite3.Error, zipfile.BadZipFile, ValueError, np.linalg.LinAlgError) as exc:
            print(f"\nFailed window {start.label} -> {end.label}: {exc}")
            continue
        if result:
            records.append(result)
    if len(records) < 2:
        raise SystemExit("LOO validation needs at least two valid experiment windows.")

    combined = pd.concat([record["estimates"] for record in records], ignore_index=True)
    windows_to_score = combined["window"].drop_duplicates().tolist()
    actual_all = combined["actual"].to_numpy(float)
    p0_all = combined["predicted_curve"].to_numpy(float)
    baseline_all = combined["predicted_recent_rate"].to_numpy(float)
    print("\nReference models across all windows (not LOO-selected):")
    print_metric("Fixed ratio p=0", p0_all, actual_all)
    print_metric("Prior 30-day baseline", baseline_all, actual_all)

    grid_rows = []
    fold_cache: dict[tuple[float, float], list[dict]] = {}
    for threshold in thresholds:
        for decay in decays:
            folds = []
            for holdout in windows_to_score:
                try:
                    fold = fit_and_score_fold(combined, holdout, threshold, decay)
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    print(f"Warning: grid fold failed for threshold={threshold:g}, decay={decay:g}, window={holdout}: {exc}")
                    continue
                folds.append(fold)
            if len(folds) != len(windows_to_score):
                continue
            total_abs = sum(fold["abs_error_sum"] for fold in folds)
            total_n = sum(len(fold["actual"]) for fold in folds)
            total_ll = sum(fold["heldout_ll"] for fold in folds)
            total_actual = sum(float(fold["actual"].sum()) for fold in folds)
            total_pred = sum(fold["predicted"] for fold in folds)
            grid_rows.append({
                "min_ratio": threshold, "decay": decay,
                "pooled_mae": total_abs / total_n,
                "pooled_poisson_ll": total_ll,
                "pooled_bias": total_pred - total_actual,
                "mean_fold_mae": float(np.mean([fold["mae"] for fold in folds])),
            })
            fold_cache[(threshold, decay)] = folds

    if not grid_rows:
        raise SystemExit("No grid configurations completed all LOO folds.")
    grid = pd.DataFrame(grid_rows)
    order = "pooled_mae" if args.select_by == "mae" else "pooled_poisson_ll"
    grid = grid.sort_values(order, ascending=(args.select_by == "mae")).reset_index(drop=True)
    print(f"\nLOO parameter grid (selected by {args.select_by}; lower MAE / higher Poisson score is better):")
    print(grid.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    best = grid.iloc[0]
    best_threshold, best_decay = float(best["min_ratio"]), float(best["decay"])
    print(f"\nSelected configuration: min_reset_ratio={best_threshold:g}, reset_decay={best_decay:g}")

    selected_folds = fold_cache[(best_threshold, best_decay)]
    print("\nSelected configuration: leave-one-window-out fold details")
    summary_rows = []
    pooled_test_parts = []
    for holdout, fold in zip(windows_to_score, selected_folds):
        test = fold["test"].copy()
        test["predicted_loo"] = fold["prediction"]
        pooled_test_parts.append(test)
        print(f"\n  Held out: {holdout}; training records={sum(len(f['actual']) for i, f in enumerate(selected_folds) if i != windows_to_score.index(holdout))}; eligible training card-windows={fold['eligible_train']}")
        tenure = test[tenure_column(best_threshold)]
        eligible_test = (test["ratio"] > 1.0) & (test["ratio"] >= best_threshold)
        fitted_p = expit(fold["alpha"] + fold["beta"] * np.log1p(tenure.to_numpy(float)))
        print(f"  Fitted tenure curve: p=logistic({fold['alpha']:.4f} + {fold['beta']:.4f}*ln(1+tenure_days)); eligible={int(eligible_test.sum())}; p range among eligible={fitted_p[eligible_test.to_numpy()].min():.4f}..{fitted_p[eligible_test.to_numpy()].max():.4f}" if eligible_test.any() else f"  Fitted tenure curve: alpha={fold['alpha']:.4f}, beta={fold['beta']:.4f}; no held-out cards eligible")
        print(f"  Training Poisson log score={fold['train_ll']:.2f}; held-out Poisson log score={fold['heldout_ll']:.2f}")
        reset_metrics = print_metric("LOO tenure-decay", fold["prediction"], fold["actual"])
        p0_metrics = print_metric("Fixed ratio p=0", test["predicted_curve"].to_numpy(float), fold["actual"])
        base_metrics = print_metric("Prior 30-day baseline", test["predicted_recent_rate"].to_numpy(float), fold["actual"])
        print_card_diagnostics(test.assign(predicted_loo=fold["prediction"]), "predicted_loo", "LOO tenure-decay")
        summary_rows.append({
            "window": holdout, "alpha": fold["alpha"], "beta": fold["beta"],
            "actual": float(fold["actual"].sum()),
            "loo_pred": reset_metrics["predicted"], "loo_bias": reset_metrics["bias"], "loo_mae": reset_metrics["mae"],
            "p0_pred": p0_metrics["predicted"], "p0_bias": p0_metrics["bias"], "p0_mae": p0_metrics["mae"],
            "base_pred": base_metrics["predicted"], "base_bias": base_metrics["bias"], "base_mae": base_metrics["mae"],
            "heldout_poisson_ll": fold["heldout_ll"],
        })

    summary = pd.DataFrame(summary_rows)
    print("\nLOO summary for selected grid configuration:")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    pooled_test = pd.concat(pooled_test_parts, ignore_index=True)
    print("\nPooled held-out metrics:")
    print_metric("LOO tenure-decay", pooled_test["predicted_loo"].to_numpy(float), pooled_test["actual"].to_numpy(float))
    print_metric("Fixed ratio p=0", pooled_test["predicted_curve"].to_numpy(float), pooled_test["actual"].to_numpy(float))
    print_metric("Prior 30-day baseline", pooled_test["predicted_recent_rate"].to_numpy(float), pooled_test["actual"].to_numpy(float))
    print(f"  Sum held-out Poisson log score: {summary['heldout_poisson_ll'].sum():.3f}")
    print(
        "\nModel caveats: the grid winner is selected using the same set of LOO "
        "folds whose pooled performance is reported, so that selected score is "
        "still optimistic. Treat it as model selection, not a final untouched "
        "test. Tenure is estimated from daily historical workload/curve ratios "
        "using realized intervals, while the start ratio uses the current "
        "scheduled interval when available. Reviews are modeled with a Poisson "
        "likelihood, an approximation; tenure and ratio estimates are noisy."
    )


if __name__ == "__main__":
    main()
