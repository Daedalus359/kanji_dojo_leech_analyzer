#!/usr/bin/env python3
"""Point-in-time review prediction backtests using Kanji Dojo ZIP backups.

Only ordinary timestamped backups are used as experiment endpoints. Any ZIP
whose filename has a suffix after its timestamp marks a special-action backup;
windows spanning such a backup are not tested. The script starts no earlier
than 2026-10-23 14:14 (the local timezone used in backup filenames).

Requires pandas, numpy, and tzlocal. Reads ZIP databases into temporary files;
source backups are never modified.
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

FILENAME_RE = re.compile(
    r"^kanji-dojo-backup-(\d{4})-(\d{1,2})-(\d{1,2})-(\d{1,2})-(\d{1,2})(.*)\.zip$"
)
MS_PER_DAY = 86_400_000.0


@dataclass(frozen=True)
class Backup:
    path: Path
    timestamp: datetime  # local, naive; filename timezone is shared by all backups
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
        if timestamp < start_at:
            continue
        found.append(Backup(path, timestamp, bool(suffix), suffix))
    return sorted(found, key=lambda item: (item.timestamp, item.path.name))


def selected_longest_windows(backups: list[Backup]) -> list[tuple[Backup, Backup]]:
    """Return the longest clean ordinary-backup window in each clean segment."""
    ordinary = [backup for backup in backups if not backup.special]
    special = [backup for backup in backups if backup.special]
    segments: dict[int, list[Backup]] = {}
    for backup in ordinary:
        # A special-action snapshot divides experiments on either side of it.
        segment_id = sum(item.timestamp <= backup.timestamp for item in special)
        segments.setdefault(segment_id, []).append(backup)

    windows = []
    for candidates in segments.values():
        candidates.sort(key=lambda item: item.timestamp)
        if len(candidates) >= 2:
            # Earliest and latest ordinary snapshot maximize elapsed duration
            # without crossing a filename-marked intervention.
            windows.append((candidates[0], candidates[-1]))
    return sorted(windows, key=lambda pair: pair[0].timestamp)


def _database_member(archive: zipfile.ZipFile) -> str:
    candidates = [
        name for name in archive.namelist()
        if Path(name).name == "database.sqlite" and not name.endswith("/")
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one database.sqlite in ZIP, found {len(candidates)}"
        )
    return candidates[0]


def load_snapshot(backup: Backup) -> Snapshot:
    """Read the user database from a ZIP, extracting only its DB to temp storage."""
    with zipfile.ZipFile(backup.path) as archive:
        member = _database_member(archive)
        with tempfile.TemporaryDirectory(prefix="kd_backup_bt_") as tmp:
            db_path = Path(tmp) / "database.sqlite"
            db_path.write_bytes(archive.read(member))
            uri = db_path.resolve().as_uri() + "?mode=ro"
            with sqlite3.connect(uri, uri=True) as conn:
                version = int(conn.execute("PRAGMA user_version").fetchone()[0])
                tables = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    )
                }
                required = {"fsrs_card", "review_history"}
                missing = required - tables
                if missing:
                    raise ValueError(
                        f"{backup.path.name}: missing tables {sorted(missing)}"
                    )
                cards = pd.read_sql_query("SELECT * FROM fsrs_card", conn)
                reviews = pd.read_sql_query("SELECT * FROM review_history", conn)

    required_card_cols = {
        "key", "practice_type", "last_review", "interval"
    }
    required_review_cols = {"key", "practice_type", "timestamp", "grade"}
    if not required_card_cols.issubset(cards.columns):
        raise ValueError(f"{backup.path.name}: fsrs_card schema is missing columns")
    if not required_review_cols.issubset(reviews.columns):
        raise ValueError(f"{backup.path.name}: review_history schema is missing columns")

    cards["key"] = cards["key"].astype(str)
    reviews["key"] = reviews["key"].astype(str)
    cards["practice_type"] = pd.to_numeric(cards["practice_type"], errors="coerce")
    reviews["practice_type"] = pd.to_numeric(reviews["practice_type"], errors="coerce")
    reviews["grade"] = pd.to_numeric(reviews["grade"], errors="coerce")
    cards["last_review_day"] = pd.to_numeric(
        cards["last_review"], errors="coerce"
    ) / MS_PER_DAY
    cards["interval_days"] = pd.to_numeric(
        cards["interval"], errors="coerce"
    ) / MS_PER_DAY
    reviews["day"] = pd.to_numeric(reviews["timestamp"], errors="coerce") / MS_PER_DAY
    reviews = reviews.dropna(subset=["day", "practice_type", "grade"])
    return Snapshot(backup, cards, reviews, version)


def timestamp_day(timestamp: datetime) -> float:
    local = pd.Timestamp(timestamp).tz_localize(get_localzone())
    return local.tz_convert("UTC").timestamp() / 86400.0


def eligible_start_cards(snapshot: Snapshot) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Apply the point-in-time stale-due filter and return type-12 review history."""
    all_reviews = snapshot.reviews
    if all_reviews.empty:
        return snapshot.cards.iloc[0:0].copy(), all_reviews.iloc[0:0].copy(), 0

    latest_any_review = float(all_reviews["day"].max())
    cards = snapshot.cards.loc[
        snapshot.cards["practice_type"] == PRACTICE_TYPE
    ].copy()
    due_day = cards["last_review_day"] + cards["interval_days"]
    stale = due_day <= latest_any_review - STALE_DUE_DAYS
    stale_count = int(stale.fillna(False).sum())
    cards = cards.loc[~stale.fillna(False)].copy()

    reviews = all_reviews.loc[
        all_reviews["practice_type"] == PRACTICE_TYPE
    ].copy()
    return cards, reviews, stale_count


def workload_at(times: np.ndarray, now: float, current_interval: float) -> float:
    """Match the live estimator: 30-day rate, else current and last gap."""
    lo = np.searchsorted(times, now - WINDOW_DAYS, side="right")
    hi = np.searchsorted(times, now, side="right")
    n_recent = int(hi - lo)
    if n_recent >= 2:
        return n_recent / WINDOW_DAYS

    past = times[times <= now]
    gaps = np.diff(past)
    if not np.isfinite(current_interval) or current_interval < 0 or len(gaps) < 1:
        return float("nan")
    average_interval = float(np.mean([current_interval, gaps[-1]]))
    return 1.0 / average_interval if average_interval > 0 else float("nan")


def fit_log(ages: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    slope, intercept = np.polyfit(np.log(ages), values, 1)
    return float(intercept), float(slope)


def eval_log(params: tuple[float, float], age: float) -> float:
    return max(params[0] + params[1] * np.log(max(float(age), 1.0)), 0.0)


def make_point_in_time_model(
    cards: pd.DataFrame,
    reviews: pd.DataFrame,
    cutoff_day: float,
) -> tuple[pd.DataFrame, tuple[float, float], int]:
    """Build eligible card estimates and fit median workload vs established age."""
    histories = {
        key: group.sort_values("day")["day"].to_numpy(float)
        for key, group in reviews.groupby("key", sort=False)
    }
    successes = reviews.loc[reviews["grade"].isin(SUCCESS_GRADES)]
    success_times = {
        key: group.sort_values("day")["day"].to_numpy(float)
        for key, group in successes.groupby("key", sort=False)
    }

    rows = []
    bucket_observations: list[tuple[str, float, float]] = []
    for card in cards.itertuples(index=False):
        key = str(card.key)
        times = histories.get(key, np.array([], dtype=float))
        good = success_times.get(key, np.array([], dtype=float))
        if len(good) < 2:
            continue
        age = cutoff_day - float(good[1])
        if age < MIN_ESTABLISHED_DAYS:
            continue

        rate = workload_at(times, cutoff_day, float(card.interval_days))
        rows.append(
            {
                "key": key,
                "established_age": age,
                "workload": rate,
                "interval_days": float(card.interval_days),
            }
        )

        bucket_index = int(MIN_ESTABLISHED_DAYS // BUCKET_DAYS)
        while True:
            center = BUCKET_DAYS * bucket_index + BUCKET_DAYS / 2.0
            if center > age:
                break
            bucket_day = float(good[1]) + center
            previous = times[times <= bucket_day]
            gaps = np.diff(previous)
            if len(gaps) >= 2:
                n = np.searchsorted(previous, bucket_day, side="right") - np.searchsorted(
                    previous, bucket_day - WINDOW_DAYS, side="right"
                )
                if n >= 2:
                    bucket_rate = n / WINDOW_DAYS
                else:
                    interval_average = float(np.mean(gaps[-2:]))
                    bucket_rate = 1.0 / interval_average if interval_average > 0 else np.nan
                if np.isfinite(bucket_rate):
                    bucket_observations.append((key, center, bucket_rate))
            bucket_index += 1

    estimates = pd.DataFrame(rows)
    if estimates.empty:
        raise ValueError("No cards meet the successful-review and age criteria.")
    estimates["workload"] = pd.to_numeric(estimates["workload"], errors="coerce")

    bucket_frame = pd.DataFrame(
        bucket_observations, columns=["key", "center", "workload"]
    )
    bucket_rows = []
    for center, group in bucket_frame.groupby("center", sort=True):
        values = group["workload"].dropna().to_numpy(float)
        if len(values) >= MIN_BUCKET_N:
            bucket_rows.append((float(center), len(values), float(np.median(values))))
    bucket_summary = pd.DataFrame(
        bucket_rows, columns=["center", "n", "median"]
    )
    if len(bucket_summary) < 2:
        raise ValueError(
            "Need at least two established-age buckets with five or more cards "
            "to fit the median workload curve."
        )

    params = fit_log(
        bucket_summary["center"].to_numpy(float),
        bucket_summary["median"].to_numpy(float),
    )
    medians = np.array(
        [eval_log(params, age) for age in estimates["established_age"]]
    )
    estimates["ratio"] = 1.0
    usable = estimates["workload"].notna() & (medians > 0)
    estimates.loc[usable, "ratio"] = estimates.loc[usable, "workload"] / medians[usable]
    return estimates, params, int((~usable).sum())


def forecast_curve(estimates: pd.DataFrame, params: tuple[float, float], horizon: float) -> np.ndarray:
    predictions = []
    for row in estimates.itertuples(index=False):
        age = float(row.established_age)
        ratio = float(row.ratio)
        elapsed = 0.0
        total = 0.0
        while elapsed < horizon:
            step = min(1.0, horizon - elapsed)
            total += step * ratio * eval_log(params, age + elapsed)
            elapsed += step
        predictions.append(total)
    return np.asarray(predictions, dtype=float)


def contiguous_experiments(backups: list[Backup]) -> list[tuple[Backup, Backup]]:
    """Longest start/end pair per uninterrupted ordinary-backup segment."""
    return selected_longest_windows(backups)


def evaluate_window(start: Backup, end: Backup) -> dict | None:
    start_data = load_snapshot(start)
    end_data = load_snapshot(end)
    start_cards, start_reviews, stale_count = eligible_start_cards(start_data)
    start_keys = set(start_cards["key"].astype(str))

    end_cards = end_data.cards.loc[
        end_data.cards["practice_type"] == PRACTICE_TYPE, "key"
    ].astype(str)
    end_keys = set(end_cards)
    disappeared = start_keys - end_keys
    observed_keys = start_keys & end_keys

    start_day = timestamp_day(start.timestamp)
    end_day = timestamp_day(end.timestamp)
    horizon = end_day - start_day
    if horizon <= 0:
        return None

    print(f"\nExperiment: {start.label} -> {end.label}")
    print(f"  Elapsed: {horizon:.2f} days; schemas: {start_data.schema_version} -> {end_data.schema_version}")
    print(f"  Start vocab-writing cards: {int((start_data.cards['practice_type'] == PRACTICE_TYPE).sum())}")
    print(f"  Excluded by point-in-time stale-due filter: {stale_count}")
    print(f"  Start cohort eligible for workload analysis: {len(start_keys)}")
    print(f"  Start-cohort cards absent from end snapshot (censored): {len(disappeared)}")

    if not start_keys:
        print("  Skipped: no eligible start-cohort cards.")
        return None
    if not observed_keys:
        print("  Skipped: none of the start cohort remains observable at the end.")
        return None

    try:
        estimates, params, neutral_count = make_point_in_time_model(
            start_cards, start_reviews, start_day
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        print(f"  Skipped: cannot fit point-in-time model ({exc})")
        return None

    estimates = estimates.loc[estimates["key"].isin(observed_keys)].copy()
    if estimates.empty:
        print("  Skipped: no eligible analyzable cards remain observable at end.")
        return None

    actual_window = end_data.reviews.loc[
        (end_data.reviews["day"] > start_day)
        & (end_data.reviews["day"] <= end_day)
        & (end_data.reviews["practice_type"] == PRACTICE_TYPE)
        & (end_data.reviews["key"].isin(observed_keys))
    ]
    actual_by_key = actual_window.groupby("key").size()
    estimates["actual"] = estimates["key"].map(actual_by_key).fillna(0).astype(int)
    estimates["predicted_curve"] = forecast_curve(estimates, params, horizon)

    # Simple benchmark: repeat the count in the 30 days before snapshot start.
    prior_counts = start_reviews.loc[
        (start_reviews["day"] > start_day - WINDOW_DAYS)
        & (start_reviews["day"] <= start_day)
    ].groupby("key").size()
    estimates["predicted_recent_rate"] = (
        estimates["key"].map(prior_counts).fillna(0).astype(float)
        * horizon / WINDOW_DAYS
    )

    print(f"  Analyzable observable cards: {len(estimates)}")
    print(f"  Cards assigned neutral ratio 1.0 at start: {neutral_count}")
    print(f"  Actual reviews (observable cohort): {int(estimates['actual'].sum())}")
    print(
        f"  Zero-review cards: {int((estimates['actual'] == 0).sum())} "
        f"({(estimates['actual'] == 0).mean():.1%})"
    )
    print(f"  Fitted median curve: max({params[0]:.6g} + {params[1]:.6g} * ln(age_days), 0)")

    metrics = []
    for label, column in [
        ("Age-curve ratio model", "predicted_curve"),
        ("Prior 30-day rate baseline", "predicted_recent_rate"),
    ]:
        predicted = estimates[column].to_numpy(float)
        actual = estimates["actual"].to_numpy(float)
        residual = predicted - actual
        total_pred = float(predicted.sum())
        total_actual = float(actual.sum())
        bias = total_pred - total_actual
        metrics.append(
            {
                "method": label,
                "predicted": total_pred,
                "actual": total_actual,
                "bias": bias,
                "mae_per_card": float(np.mean(np.abs(residual))),
                "rmse_per_card": float(np.sqrt(np.mean(residual**2))),
                "zero_actual_fraction": float(np.mean(actual == 0)),
            }
        )
        pct = 100.0 * bias / total_actual if total_actual else float("nan")
        print(
            f"  {label}: predicted={total_pred:.1f}, actual={total_actual:.0f}, "
            f"bias={bias:+.1f} ({pct:+.1f}%), "
            f"MAE/card={np.mean(np.abs(residual)):.3f}, "
            f"RMSE/card={np.sqrt(np.mean(residual**2)):.3f}"
        )

    # Stratified diagnostic for the curve model, retaining zero-review cards.
    age_bins = [14, 30, 60, 90, 120, np.inf]
    age_names = ["14-29d", "30-59d", "60-89d", "90-119d", "120d+"]
    estimates["age_group"] = pd.cut(
        estimates["established_age"], bins=age_bins, labels=age_names, right=False
    )
    print("  Age-group diagnostics (curve model):")
    for age_group, group in estimates.groupby("age_group", observed=False):
        if group.empty:
            continue
        error = group["predicted_curve"] - group["actual"]
        print(
            f"    {str(age_group):>8}: n={len(group):4d}, "
            f"pred={group['predicted_curve'].sum():8.1f}, "
            f"actual={group['actual'].sum():6d}, "
            f"MAE/card={error.abs().mean():.3f}, "
            f"zero={int((group['actual'] == 0).sum())}"
        )

    return {
        "start": start.timestamp,
        "end": end.timestamp,
        "days": horizon,
        "cohort": len(start_keys),
        "censored": len(disappeared),
        "observable_analyzed": len(estimates),
        "curve": metrics[0],
        "baseline": metrics[1],
    }


def print_manifest(backups: Iterable[Backup]) -> None:
    print("Backups in analysis range:")
    for backup in backups:
        kind = "SPECIAL (excluded endpoint; splits windows)" if backup.special else "ordinary"
        print(f"  {backup.timestamp:%Y-%m-%d %H:%M}  {kind:42} {backup.path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-dir", type=Path, default=BACKUP_DIR)
    parser.add_argument("--list-only", action="store_true", help="list recognized backups and windows")
    args = parser.parse_args()

    if not args.backup_dir.is_dir():
        raise SystemExit(f"Backup directory does not exist: {args.backup_dir}")
    backups = discover_backups(args.backup_dir, START_AT)
    if not backups:
        raise SystemExit(f"No recognized backups at or after {START_AT:%Y-%m-%d %H:%M}")

    print_manifest(backups)
    windows = contiguous_experiments(backups)
    print("\nLongest clean experiment window per uninterrupted segment:")
    for start, end in windows:
        print(
            f"  {start.timestamp:%Y-%m-%d %H:%M} -> {end.timestamp:%Y-%m-%d %H:%M} "
            f"({(end.timestamp - start.timestamp).total_seconds() / 86400:.2f} days)"
        )
    if args.list_only:
        return
    if not windows:
        raise SystemExit("No clean segments have two ordinary backups to form a window.")

    results = []
    for start, end in windows:
        try:
            result = evaluate_window(start, end)
        except (OSError, sqlite3.Error, zipfile.BadZipFile, ValueError) as exc:
            print(f"\nFailed window {start.label} -> {end.label}: {exc}")
            continue
        if result is not None:
            results.append(result)

    if results:
        print("\nSummary (one longest clean window per segment):")
        rows = []
        for result in results:
            rows.append(
                {
                    "start": result["start"].strftime("%Y-%m-%d %H:%M"),
                    "end": result["end"].strftime("%Y-%m-%d %H:%M"),
                    "days": result["days"],
                    "cohort": result["cohort"],
                    "censored": result["censored"],
                    "observable": result["observable_analyzed"],
                    "curve_pred": result["curve"]["predicted"],
                    "actual": result["curve"]["actual"],
                    "curve_bias": result["curve"]["bias"],
                    "curve_MAE/card": result["curve"]["mae_per_card"],
                    "baseline_pred": result["baseline"]["predicted"],
                    "baseline_bias": result["baseline"]["bias"],
                    "baseline_MAE/card": result["baseline"]["mae_per_card"],
                }
            )
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print(
        "\nInterpretation notes: cohorts are defined from the start snapshot and "
        "the due-date filter uses only that snapshot. Start-cohort cards absent "
        "from the end snapshot are reported as censored and excluded from the "
        "scored cohort. Predictions are scored only for cards meeting the "
        "two-success/14-day rule at start. The recent-rate baseline is included "
        "to check whether the fitted curve improves on a simple predictor. "
        "Special-action ZIPs split windows and are never endpoints."
    )


if __name__ == "__main__":
    main()
