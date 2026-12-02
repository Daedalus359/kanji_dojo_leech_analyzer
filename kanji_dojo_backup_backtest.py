#!/usr/bin/env python3
"""Point-in-time review prediction backtests using Kanji Dojo ZIP backups.

Ordinary backups are grouped into uninterrupted segments separated by backups
whose filenames include a special-action suffix. For each segment, the longest
ordinary-backup window is evaluated. A shared daily ratio-reset probability is
then fit by Poisson maximum likelihood across all eligible card/window records.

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
FILENAME_RE = re.compile(
    r"^kanji-dojo-backup-(\d{4})-(\d{1,2})-(\d{1,2})-(\d{1,2})-(\d{1,2})(.*)\.zip$"
)
MS_PER_DAY = 86_400_000.0


@dataclass(frozen=True)
class Backup:
    path: Path
    timestamp: datetime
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
        raise ValueError(f"{backup.label}: fsrs_card schema is missing required columns")
    if not {"key", "practice_type", "timestamp", "grade"}.issubset(reviews.columns):
        raise ValueError(f"{backup.label}: review_history schema is missing required columns")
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
    """Format vocab deck-entry id as kanji[kana], with sensible missing fallbacks."""
    if entries.empty or "id" not in entries:
        return {}
    kanji_col = "kanji_reading" if "kanji_reading" in entries else None
    kana_col = "kana_reading" if "kana_reading" in entries else None
    result = {}
    for row in entries.itertuples(index=False):
        key = str(getattr(row, "id"))
        kanji = str(getattr(row, kanji_col)) if kanji_col else ""
        kana = str(getattr(row, kana_col)) if kana_col else ""
        kanji = "" if kanji.lower() in {"nan", "none", "<na>"} else kanji.strip()
        kana = "" if kana.lower() in {"nan", "none", "<na>"} else kana.strip()
        if kanji and kana:
            label = f"{kanji}[{kana}]"
        else:
            label = kanji or kana or f"key={key}"
        result[key] = label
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
    rows = []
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
            day = float(good[1]) + center
            previous = times[times <= day]
            gaps = np.diff(previous)
            if len(gaps) >= 2:
                count = np.searchsorted(previous, day, side="right") - np.searchsorted(
                    previous, day - WINDOW_DAYS, side="right"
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


def integrated_baseline(params: tuple[float, float], age: float, horizon: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Return base workload integral, daily ages and day-segment widths."""
    n = int(np.ceil(horizon))
    widths = np.minimum(1.0, horizon - np.arange(n, dtype=float))
    widths = widths[widths > 0]
    ages = age + np.arange(len(widths), dtype=float)
    rates = np.array([eval_log(params, value) for value in ages])
    return float(np.dot(widths, rates)), ages, widths


def reset_model_components(
    estimates: pd.DataFrame, params: tuple[float, float], horizon: float
) -> pd.DataFrame:
    """Calculate Poisson rate components under a shared daily reset hazard p."""
    rows = []
    for row in estimates.itertuples(index=False):
        base, ages, widths = integrated_baseline(params, float(row.established_age), horizon)
        ratio = float(row.ratio)
        if ratio > 1.0:
            # Excess ratio survives d daily transitions with probability (1-p)^d.
            days = np.arange(len(widths), dtype=float)
            excess = (ratio - 1.0) * np.array(
                [np.sum(widths * np.array([eval_log(params, a) for a in ages]) * (1.0))]
            )[0] if False else 0.0
            base_rates = np.array([eval_log(params, a) for a in ages])
            excess_weights = (ratio - 1.0) * widths * base_rates
            # Index 0 is the first forecast day: reset has not occurred before it.
            rows.append({"base": base, "ratio": ratio, "weights": excess_weights, "actual": int(row.actual)})
        else:
            rows.append({"base": base * ratio, "ratio": ratio, "weights": np.array([], dtype=float), "actual": int(row.actual)})
    return pd.DataFrame(rows)


def mle_reset_probability(components: pd.DataFrame) -> tuple[float, int, float]:
    """MLE of shared per-day reset probability using independent Poisson totals."""
    if components.empty or not any(len(w) for w in components["weights"]):
        return 0.0, 0, float("nan")

    def log_likelihood(p: float) -> float:
        survival = 1.0 - p
        total = 0.0
        for row in components.itertuples(index=False):
            weights = row.weights
            mean = float(row.base)
            if len(weights):
                mean += float(np.dot(weights, survival ** np.arange(len(weights))))
            mean = max(mean, 1e-12)
            y = int(row.actual)
            total += y * np.log(mean) - mean
        return total

    fit = minimize_scalar(
        lambda p: -log_likelihood(float(p)),
        bounds=(0.0, 1.0),
        method="bounded",
        options={"xatol": 1e-10},
    )
    candidates = [(0.0, log_likelihood(0.0)), (1.0, log_likelihood(1.0)),
                  (float(fit.x), log_likelihood(float(fit.x)))]
    probability, ll = max(candidates, key=lambda item: item[1])
    n_above = int(sum(len(w) > 0 for w in components["weights"]))
    return probability, n_above, ll


def reset_adjusted_predictions(
    estimates: pd.DataFrame, params: tuple[float, float], horizon: float, probability: float
) -> np.ndarray:
    predictions = []
    for row in estimates.itertuples(index=False):
        base, ages, widths = integrated_baseline(params, float(row.established_age), horizon)
        ratio = float(row.ratio)
        if ratio > 1.0:
            rates = np.array([eval_log(params, age) for age in ages])
            survival = (1.0 - probability) ** np.arange(len(widths), dtype=float)
            mean = base + (ratio - 1.0) * float(np.dot(widths * rates, survival))
        else:
            mean = ratio * base
        predictions.append(mean)
    return np.asarray(predictions, dtype=float)


def format_word_forms(entries: pd.DataFrame) -> dict[str, str]:
    return word_forms(entries)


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
    estimates["predicted_curve"] = reset_adjusted_predictions(estimates, params, horizon, 0.0)
    prior = start_reviews.loc[
        (start_reviews["day"] > start_day - WINDOW_DAYS)
        & (start_reviews["day"] <= start_day)
    ].groupby("key").size()
    estimates["predicted_recent_rate"] = estimates["key"].map(prior).fillna(0) * horizon / WINDOW_DAYS
    print(f"  Analyzable observable cards: {len(estimates)}; neutral ratio cards: {neutral_count}")
    print(f"  Actual reviews: {int(estimates['actual'].sum())}; zero-review cards: {int((estimates['actual'] == 0).sum())}")

    for name, col in [("Age-curve ratio model (p=0)", "predicted_curve"),
                      ("Prior 30-day rate baseline", "predicted_recent_rate")]:
        pred, obs = estimates[col].to_numpy(float), estimates["actual"].to_numpy(float)
        bias = pred.sum() - obs.sum()
        pct = 100.0 * bias / obs.sum() if obs.sum() else float("nan")
        print(f"  {name}: predicted={pred.sum():.1f}, actual={obs.sum():.0f}, bias={bias:+.1f} ({pct:+.1f}%), MAE/card={np.mean(np.abs(pred-obs)):.3f}, RMSE/card={np.sqrt(np.mean((pred-obs)**2)):.3f}")

    estimates["age_group"] = pd.cut(
        estimates["established_age"], [14, 30, 60, 90, 120, np.inf],
        labels=["14-29d", "30-59d", "60-89d", "90-119d", "120d+"], right=False,
    )
    print("  Age-group diagnostics (p=0 model):")
    for label, group in estimates.groupby("age_group", observed=False):
        if len(group):
            error = group["predicted_curve"] - group["actual"]
            print(f"    {str(label):>8}: n={len(group):4d}, pred={group['predicted_curve'].sum():8.1f}, actual={group['actual'].sum():6d}, MAE/card={error.abs().mean():.3f}, zero={int((group['actual']==0).sum())}")

    words = format_word_forms(start_data.entries)
    estimates["word"] = estimates["key"].map(words).fillna(estimates["key"].map(lambda k: f"key={k}"))
    estimates["window"] = f"{start.timestamp:%Y-%m-%d}..{end.timestamp:%Y-%m-%d}"
    estimates["base_day"] = start_day
    estimates["horizon"] = horizon
    estimates["curve_intercept"] = params[0]
    estimates["curve_slope"] = params[1]
    return {
        "start": start.timestamp, "end": end.timestamp, "days": horizon,
        "cohort": len(start_keys), "censored": len(disappeared),
        "observable_analyzed": len(estimates), "estimates": estimates,
    }


def print_card_diagnostics(frame: pd.DataFrame, prediction_col: str, heading: str) -> None:
    residual = frame[prediction_col] - frame["actual"]
    detail = frame.assign(error=residual)
    over = detail.sort_values("error", ascending=False).head(TOP_CARD_COUNT)
    under = detail.sort_values("error", ascending=True).head(TOP_CARD_COUNT)
    print(f"  {heading} — largest overpredictions:")
    for row in over.itertuples(index=False):
        print(f"    {row.word}: predicted={getattr(row, prediction_col):.2f}, actual={row.actual}, error={row.error:+.2f}, ratio={row.ratio:.2f}, age={row.established_age:.1f}d")
    print(f"  {heading} — largest underpredictions:")
    for row in under.itertuples(index=False):
        print(f"    {row.word}: predicted={getattr(row, prediction_col):.2f}, actual={row.actual}, error={row.error:+.2f}, ratio={row.ratio:.2f}, age={row.established_age:.1f}d")


def print_manifest(backups: Iterable[Backup]) -> None:
    print("Backups in analysis range:")
    for backup in backups:
        kind = "SPECIAL (splits windows)" if backup.special else "ordinary"
        print(f"  {backup.timestamp:%Y-%m-%d %H:%M}  {kind:24} {backup.label}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-dir", type=Path, default=BACKUP_DIR)
    parser.add_argument("--list-only", action="store_true")
    args = parser.parse_args()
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
    if not records:
        print("No valid experiments to score.")
        return

    combined = pd.concat([r["estimates"] for r in records], ignore_index=True)
    components_rows = []
    for row in combined.itertuples(index=False):
        params = (float(row.curve_intercept), float(row.curve_slope))
        base, ages, widths = integrated_baseline(params, float(row.established_age), float(row.horizon))
        rates = np.array([eval_log(params, age) for age in ages])
        ratio = float(row.ratio)
        if ratio > 1.0:
            weights = (ratio - 1.0) * widths * rates
            base_component = base
        else:
            weights = np.array([], dtype=float)
            base_component = ratio * base
        components_rows.append({"base": base_component, "weights": weights, "actual": int(row.actual)})
    probability, n_above, ll = mle_reset_probability(pd.DataFrame(components_rows))
    print("\nShared daily ratio-reset model:")
    print(f"  Estimated daily reset probability p: {probability:.6f}")
    print(f"  Cards with ratio > 1 included across windows: {n_above}")
    print(f"  Poisson log-likelihood at MLE: {ll:.3f}")
    if probability > 0:
        print(f"  Implied median time to reset: {np.log(0.5) / np.log1p(-probability):.1f} days")
    else:
        print("  Implied median time to reset: infinite (MLE at p=0)")

    combined["predicted_reset"] = reset_adjusted_predictions(
        combined,
        # Fit parameters vary by experiment; evaluate per group to preserve point-in-time models.
        (0.0, 0.0), 0.0, probability,
    ) if False else np.nan
    for label, group in combined.groupby("window", sort=False):
        idx = group.index
        params = (float(group["curve_intercept"].iloc[0]), float(group["curve_slope"].iloc[0]))
        combined.loc[idx, "predicted_reset"] = reset_adjusted_predictions(
            group, params, float(group["horizon"].iloc[0]), probability
        )

    print("\nPer-window comparison after shared p MLE:")
    summary_rows = []
    for label, group in combined.groupby("window", sort=False):
        pred0 = group["predicted_curve"].to_numpy(float)
        predp = group["predicted_reset"].to_numpy(float)
        actual = group["actual"].to_numpy(float)
        pred_base = group["predicted_recent_rate"].to_numpy(float)
        def metric(pred: np.ndarray) -> tuple[float, float, float]:
            return float(pred.sum()), float(pred.sum() - actual.sum()), float(np.mean(np.abs(pred - actual)))
        p0, b0, m0 = metric(pred0)
        pp, bp, mp = metric(predp)
        pb, bb, mb = metric(pred_base)
        print(f"  {label}: actual={actual.sum():.0f}; p=0 pred={p0:.1f}, bias={b0:+.1f}, MAE/card={m0:.3f}; reset pred={pp:.1f}, bias={bp:+.1f}, MAE/card={mp:.3f}; baseline pred={pb:.1f}, bias={bb:+.1f}, MAE/card={mb:.3f}")
        summary_rows.append({"window": label, "actual": actual.sum(), "p0_pred": p0, "p0_bias": b0, "p0_mae": m0, "reset_pred": pp, "reset_bias": bp, "reset_mae": mp, "baseline_pred": pb, "baseline_bias": bb, "baseline_mae": mb})
        print_card_diagnostics(group, "predicted_curve", "p=0")
        print_card_diagnostics(group, "predicted_reset", "reset-adjusted")

    summary = pd.DataFrame(summary_rows)
    if len(summary):
        print("\nSummary table:")
        print(summary.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(
        "\nReset-model assumption: a card whose ratio exceeds 1 has a shared, "
        "independent daily probability p of permanently reverting to ratio 1; "
        "ratios at or below 1 remain unchanged. The fitted p is pooled over "
        "these experiment windows, so the adjusted results are in-sample. "
        "Interpret cautiously: the reset event is a phenomenological model, "
        "not evidence that individual card ratios literally change that way."
    )


if __name__ == "__main__":
    main()
