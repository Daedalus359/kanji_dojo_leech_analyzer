#!/usr/bin/env python3
"""Point-in-time review prediction backtests using Kanji Dojo ZIP backups.

Ordinary backups are grouped into uninterrupted segments separated by backups
whose filenames include a special-action suffix. For each segment, the longest
ordinary-backup window is evaluated. A daily ratio-decay probability is fitted
by leave-one-window-out validation.

The ratio-decay model has two configurable parameters:
  --min-reset-ratio: current ratio must be at least this value (and > 1) to
                     remain eligible for a daily decay event.
  --reset-decay: fraction of the remaining ratio excess above 1 removed by
                 each event. For example, 0.25 changes 2.0 to 1.75.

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
from scipy.optimize import minimize_scalar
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
DEFAULT_MIN_RESET_RATIO = 1.0
DEFAULT_RESET_DECAY = 0.5
FILENAME_RE = re.compile(
    r"^kanji-dojo-backup-(\d{4})-(\d{1,2})-(\d{1,2})-(\d{1,2})-(\d{1,2})(.*)\.zip$"
)
MS_PER_DAY = 86_400_000.0


@dataclass(frozen=True)
class Backup:
    path: Path
    timestamp: datetime  # local naive; all filename times share the same timezone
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
    """Read the user DB from the archive, extracting it only to a temp directory."""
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
    n_recent = int(hi - lo)
    if n_recent >= 2:
        return n_recent / WINDOW_DAYS
    gaps = np.diff(times[times <= now])
    if not np.isfinite(current_interval) or current_interval < 0 or len(gaps) < 1:
        return float("nan")
    avg = float(np.mean([current_interval, gaps[-1]]))
    return 1.0 / avg if avg > 0 else float("nan")


def fit_log(ages: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    slope, intercept = np.polyfit(np.log(ages), values, 1)
    return float(intercept), float(slope)


def eval_log(params: tuple[float, float], age: float) -> float:
    return max(params[0] + params[1] * np.log(max(float(age), 1.0)), 0.0)


def word_forms(entries: pd.DataFrame) -> dict[str, str]:
    """Format vocab deck-entry id as kanji[kana], with missing-value fallbacks."""
    if entries.empty or "id" not in entries:
        return {}
    result = {}
    for row in entries.itertuples(index=False):
        key = str(row.id)
        kanji = str(getattr(row, "kanji_reading", "") or "").strip()
        kana = str(getattr(row, "kana_reading", "") or "").strip()
        kanji = "" if kanji.lower() in {"nan", "none", "<na>"} else kanji
        kana = "" if kana.lower() in {"nan", "none", "<na>"} else kana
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
        age = cutoff_day - float(good[1])
        if age < MIN_ESTABLISHED_DAYS:
            continue
        workload = workload_at(times, cutoff_day, float(card.interval_days))
        rows.append({"key": key, "established_age": age, "workload": workload})

        k = int(MIN_ESTABLISHED_DAYS // BUCKET_DAYS)
        while True:
            center = BUCKET_DAYS * k + BUCKET_DAYS / 2.0
            if center > age:
                break
            bucket_day = float(good[1]) + center
            previous = times[times <= bucket_day]
            gaps = np.diff(previous)
            if len(gaps) >= 2:
                count = np.searchsorted(previous, bucket_day, side="right") - np.searchsorted(
                    previous, bucket_day - WINDOW_DAYS, side="right"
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
        vals = group["workload"].dropna().to_numpy(float)
        if len(vals) >= MIN_BUCKET_N:
            summary.append((float(center), float(np.median(vals))))
    if len(summary) < 2:
        raise ValueError("Need two age buckets with enough observations to fit the curve")
    centers, medians = np.asarray(summary, dtype=float).T
    params = fit_log(centers, medians)
    expected = np.array([eval_log(params, age) for age in estimates["established_age"]])
    estimates["ratio"] = 1.0
    usable = estimates["workload"].notna() & (expected > 0)
    estimates.loc[usable, "ratio"] = estimates.loc[usable, "workload"] / expected[usable]
    return estimates, params, int((~usable).sum())


def integrated_baseline(
    params: tuple[float, float], age: float, horizon: float
) -> tuple[np.ndarray, np.ndarray]:
    n = int(np.ceil(horizon))
    widths = np.minimum(1.0, horizon - np.arange(n, dtype=float))
    widths = widths[widths > 0]
    ages = age + np.arange(len(widths), dtype=float)
    rates = np.array([eval_log(params, value) for value in ages])
    return rates, widths


def expected_reset_prediction(
    params: tuple[float, float],
    age: float,
    horizon: float,
    ratio: float,
    probability: float,
    min_reset_ratio: float,
    reset_decay: float,
) -> float:
    """Expected review count under eligible daily stochastic ratio decay.

    A reset event transforms ratio r to 1 + (r - 1) * (1 - reset_decay).
    It may happen after each forecast day's workload. Events stop when the
    current ratio is <= 1 or below min_reset_ratio.
    """
    rates, widths = integrated_baseline(params, age, horizon)
    if ratio <= 1.0 or reset_decay <= 0.0:
        return float(ratio * np.dot(rates, widths))

    # Distribution over number of successful decay events before each day.
    state_prob = {0: 1.0}
    expected_reviews = 0.0
    for day_index, (rate, width) in enumerate(zip(rates, widths)):
        expected_ratio = 0.0
        for resets, mass in state_prob.items():
            current_ratio = 1.0 + (ratio - 1.0) * ((1.0 - reset_decay) ** resets)
            expected_ratio += mass * current_ratio
        expected_reviews += float(width * rate * expected_ratio)

        # A reset following today's workload changes subsequent days.
        next_prob: dict[int, float] = {}
        for resets, mass in state_prob.items():
            current_ratio = 1.0 + (ratio - 1.0) * ((1.0 - reset_decay) ** resets)
            eligible = current_ratio > 1.0 and current_ratio >= min_reset_ratio
            reset_chance = probability if eligible else 0.0
            next_prob[resets] = next_prob.get(resets, 0.0) + mass * (1.0 - reset_chance)
            if reset_chance:
                next_prob[resets + 1] = next_prob.get(resets + 1, 0.0) + mass * reset_chance
        state_prob = next_prob
    return expected_reviews


def predict_frame(
    frame: pd.DataFrame,
    probability: float,
    min_reset_ratio: float,
    reset_decay: float,
) -> np.ndarray:
    return np.array([
        expected_reset_prediction(
            (float(row.curve_intercept), float(row.curve_slope)),
            float(row.established_age), float(row.horizon), float(row.ratio),
            probability, min_reset_ratio, reset_decay,
        )
        for row in frame.itertuples(index=False)
    ])


def fit_reset_probability(
    training: pd.DataFrame,
    min_reset_ratio: float,
    reset_decay: float,
) -> tuple[float, float, int]:
    """Poisson maximum-likelihood fit of p on training windows only."""
    if training.empty or reset_decay <= 0:
        return 0.0, float("nan"), 0
    eligible_n = int(((training["ratio"] > 1.0) & (training["ratio"] >= min_reset_ratio)).sum())
    if eligible_n == 0:
        return 0.0, float("nan"), 0

    def log_likelihood(probability: float) -> float:
        means = predict_frame(training, probability, min_reset_ratio, reset_decay)
        actual = training["actual"].to_numpy(float)
        means = np.maximum(means, 1e-12)
        return float(np.sum(actual * np.log(means) - means))

    fitted = minimize_scalar(
        lambda p: -log_likelihood(float(p)),
        bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-8},
    )
    candidates = [(0.0, log_likelihood(0.0)), (1.0, log_likelihood(1.0)),
                  (float(fitted.x), log_likelihood(float(fitted.x)))]
    probability, ll = max(candidates, key=lambda item: item[1])
    return probability, ll, eligible_n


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
    actual = actual_window.groupby("key").size()
    estimates["actual"] = estimates["key"].map(actual).fillna(0).astype(int)
    estimates["predicted_curve"] = predict_frame(estimates.assign(
        curve_intercept=params[0], curve_slope=params[1], horizon=horizon
    ), 0.0, 1.0, 0.0)
    prior = start_reviews.loc[
        (start_reviews["day"] > start_day - WINDOW_DAYS)
        & (start_reviews["day"] <= start_day)
    ].groupby("key").size()
    estimates["predicted_recent_rate"] = estimates["key"].map(prior).fillna(0) * horizon / WINDOW_DAYS
    print(f"  Analyzable observable cards: {len(estimates)}; neutral ratio cards: {neutral_count}")
    print(f"  Actual reviews: {int(estimates['actual'].sum())}; zero-review cards: {int((estimates['actual'] == 0).sum())}")
    for label, col in [("Age-curve ratio model (p=0)", "predicted_curve"),
                       ("Prior 30-day rate baseline", "predicted_recent_rate")]:
        pred, obs = estimates[col].to_numpy(float), estimates["actual"].to_numpy(float)
        bias = pred.sum() - obs.sum()
        pct = 100.0 * bias / obs.sum() if obs.sum() else float("nan")
        print(f"  {label}: predicted={pred.sum():.1f}, actual={obs.sum():.0f}, bias={bias:+.1f} ({pct:+.1f}%), MAE/card={np.mean(np.abs(pred-obs)):.3f}, RMSE/card={np.sqrt(np.mean((pred-obs)**2)):.3f}")

    estimates["age_group"] = pd.cut(
        estimates["established_age"], [14, 30, 60, 90, 120, np.inf],
        labels=["14-29d", "30-59d", "60-89d", "90-119d", "120d+"], right=False,
    )
    print("  Age-group diagnostics (p=0 model):")
    for label, group in estimates.groupby("age_group", observed=False):
        if len(group):
            error = group["predicted_curve"] - group["actual"]
            print(f"    {str(label):>8}: n={len(group):4d}, pred={group['predicted_curve'].sum():8.1f}, actual={group['actual'].sum():6d}, MAE/card={error.abs().mean():.3f}, zero={int((group['actual']==0).sum())}")

    words = word_forms(start_data.entries)
    estimates["word"] = estimates["key"].map(words).fillna(estimates["key"].map(lambda key: f"key={key}"))
    estimates["window"] = f"{start.timestamp:%Y-%m-%d}..{end.timestamp:%Y-%m-%d}"
    estimates["horizon"] = horizon
    estimates["curve_intercept"] = params[0]
    estimates["curve_slope"] = params[1]
    return {"start": start.timestamp, "end": end.timestamp, "days": horizon,
            "cohort": len(start_keys), "censored": len(disappeared),
            "observable_analyzed": len(estimates), "estimates": estimates}


def print_card_diagnostics(frame: pd.DataFrame, prediction_col: str, heading: str) -> None:
    detail = frame.assign(error=frame[prediction_col] - frame["actual"])
    for label, group in [
        ("largest overpredictions", detail.sort_values("error", ascending=False).head(TOP_CARD_COUNT)),
        ("largest underpredictions", detail.sort_values("error", ascending=True).head(TOP_CARD_COUNT)),
    ]:
        print(f"  {heading} — {label}:")
        for row in group.itertuples(index=False):
            print(f"    {row.word}: predicted={getattr(row, prediction_col):.2f}, actual={row.actual}, error={row.error:+.2f}, ratio={row.ratio:.2f}, age={row.established_age:.1f}d")


def print_metrics(label: str, predictions: np.ndarray, actual: np.ndarray) -> dict:
    bias = float(predictions.sum() - actual.sum())
    mae = float(np.mean(np.abs(predictions - actual)))
    rmse = float(np.sqrt(np.mean((predictions - actual) ** 2)))
    pct = 100.0 * bias / actual.sum() if actual.sum() else float("nan")
    print(f"  {label}: predicted={predictions.sum():.1f}, actual={actual.sum():.0f}, bias={bias:+.1f} ({pct:+.1f}%), MAE/card={mae:.3f}, RMSE/card={rmse:.3f}")
    return {"predicted": float(predictions.sum()), "bias": bias, "mae": mae, "rmse": rmse}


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
        "--min-reset-ratio", type=float, default=DEFAULT_MIN_RESET_RATIO,
        help="ratio must be >= this threshold and >1 to be reset-eligible (default: 1.0)",
    )
    parser.add_argument(
        "--reset-decay", type=float, default=DEFAULT_RESET_DECAY,
        help="fraction of remaining ratio excess removed per reset event, 0..1 (default: 0.5)",
    )
    args = parser.parse_args()
    if args.min_reset_ratio < 1.0:
        parser.error("--min-reset-ratio must be at least 1.0")
    if not 0.0 <= args.reset_decay <= 1.0:
        parser.error("--reset-decay must be between 0 and 1 inclusive")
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

    print("\nRatio-decay configuration:")
    print(f"  Minimum eligible current ratio: {args.min_reset_ratio:g} (must also be > 1)")
    print(f"  Fraction of remaining ratio excess removed per event: {args.reset_decay:g}")

    records = []
    for start, end in windows:
        try:
            result = evaluate_window(start, end)
        except (OSError, sqlite3.Error, zipfile.BadZipFile, ValueError, np.linalg.LinAlgError) as exc:
            print(f"\nFailed window {start.label} -> {end.label}: {exc}")
            continue
        if result:
            records.append(result)
    if not records:
        print("No valid experiments to score.")
        return

    combined = pd.concat([record["estimates"] for record in records], ignore_index=True)
    window_names = combined["window"].drop_duplicates().tolist()
    if len(window_names) < 2:
        print("\nLeave-one-window-out validation needs at least two valid windows; skipped.")
        return

    print("\nLeave-one-window-out validation:")
    print("For each fold, p is fitted by Poisson maximum likelihood on all other windows only.")
    fold_rows = []
    for holdout in window_names:
        train = combined.loc[combined["window"] != holdout]
        test = combined.loc[combined["window"] == holdout].copy()
        probability, log_likelihood, eligible_training = fit_reset_probability(
            train, args.min_reset_ratio, args.reset_decay
        )
        reset_prediction = predict_frame(
            test, probability, args.min_reset_ratio, args.reset_decay
        )
        actual = test["actual"].to_numpy(float)
        print(f"\n  Held-out window: {holdout}")
        print(f"  Training records: {len(train)}; reset-eligible training card-windows: {eligible_training}")
        print(f"  Training MLE daily probability p: {probability:.6f}; training log-likelihood: {log_likelihood:.3f}")
        p0 = print_metrics("Fixed-ratio p=0", test["predicted_curve"].to_numpy(float), actual)
        reset = print_metrics("LOO reset-adjusted", reset_prediction, actual)
        baseline = print_metrics("Prior 30-day baseline", test["predicted_recent_rate"].to_numpy(float), actual)
        test["predicted_loo_reset"] = reset_prediction
        print_card_diagnostics(test, "predicted_curve", "Fixed-ratio p=0")
        print_card_diagnostics(test, "predicted_loo_reset", "LOO reset-adjusted")
        fold_rows.append({
            "window": holdout, "p_train": probability,
            "actual": float(actual.sum()),
            "p0_pred": p0["predicted"], "p0_bias": p0["bias"], "p0_mae": p0["mae"],
            "loo_pred": reset["predicted"], "loo_bias": reset["bias"], "loo_mae": reset["mae"],
            "base_pred": baseline["predicted"], "base_bias": baseline["bias"], "base_mae": baseline["mae"],
        })

    print("\nLOO summary:")
    summary = pd.DataFrame(fold_rows)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\nPooled held-out performance (concatenated window/card predictions):")
    for label, col in [("Fixed-ratio p=0", "p0"), ("LOO reset-adjusted", "loo"), ("Prior 30-day baseline", "base")]:
        actual_total = float(summary["actual"].sum())
        pred_total = float(summary[f"{col}_pred"].sum())
        bias = float(summary[f"{col}_bias"].sum())
        # Pooled MAE is weighted by the number of card observations, recovered below.
        print(f"  {label}: predicted={pred_total:.1f}, actual={actual_total:.0f}, bias={bias:+.1f} ({100*bias/actual_total:+.1f}%)")
    print("  Fold-average MAE/card:")
    print(f"    p=0: {summary['p0_mae'].mean():.3f}; LOO reset: {summary['loo_mae'].mean():.3f}; baseline: {summary['base_mae'].mean():.3f}")

    print(
        "\nModel semantics: after each forecast day's workload, an eligible ratio "
        "has probability p of an event. The event multiplies its excess above 1 "
        "by (1 - reset_decay); an event is no longer possible after the ratio "
        "falls below --min-reset-ratio. Expected predictions integrate over this "
        "daily state process. Each held-out prediction uses p fitted without that "
        "window. These are still few, possibly overlapping-in-time segments and "
        "the Poisson likelihood is an approximation to the mixed count process."
    )


if __name__ == "__main__":
    main()
