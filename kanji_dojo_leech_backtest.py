#!/usr/bin/env python3
"""
Rolling-origin backtest of decay-weighted 90th-percentile review-gap estimates
for Kanji Dojo vocab writing cards (practice_type 12), with curve fits to
per-age quantiles of estimates and observed current intervals.
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from kanji_dojo_loader import load_kanji_dojo

PRACTICE_TYPE = 12
ESTIMATE_PERCENTILE = 0.90   # candidate estimate: weighted 90th percentile of gaps
FIT_QUANTILE = 0.05          # configurable quantile used for curve fitting (e.g. 0.05)
FIT_MIN_AGE_DAYS = 21         # minimum age plotted and used for curve fitting
DECAY = 0.90                 # weight = DECAY ** (reviews ago - 1); most recent gap = 1.0
PASS_MIN_GRADE = 2           # grades 1-4; 1 = Again (fail), 2-4 = successful
MIN_PRIOR_GAPS = 3           # minimum successful gaps required before an estimate is made
MIN_GAP_DAYS = 1.0           # minimum interval (days) counted as a data point
HALF_DAY_DAYS = 0.5          # intervals over 12h are treated as exactly one day
TIMESTAMP_TO_MS = 1          # multiplier to convert timestamps to ms (1 if ms, 1000 if seconds)
MS_PER_DAY = 86_400_000
MIN_BIN_COUNT = 10           # minimum backtest points at an age required for curve fitting
PLOT_PATH = "leech_backtest_q10.png"
Y_LINTHRESH = 1.0            # symlog: linear within +/-1 day, logarithmic beyond


def weighted_percentile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Percentile with midpoint-style cumulative weights, so single values are handled cleanly."""
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, cw, v))


def load_reviews(data) -> pd.DataFrame:
    rh = data.user["review_history"]
    rh = rh[rh["practice_type"] == PRACTICE_TYPE].copy()

    valid_ids = set(data.user["vocab_deck_entry"]["id"].astype(str))
    rh["key"] = rh["key"].astype(str)
    unmatched = set(rh["key"]) - valid_ids
    if unmatched:
        print(f"Warning: {len(unmatched)} review keys do not match vocab_deck_entry.id; ignored.")
    rh = rh[rh["key"].isin(valid_ids)]

    rh["timestamp"] = rh["timestamp"].astype(float) * TIMESTAMP_TO_MS
    return rh.sort_values(["key", "timestamp"]).reset_index(drop=True)


def qualifying_reviews(grades: np.ndarray) -> np.ndarray:
    """
    Mask of reviews that count as successful for interval estimation.
    Grade 3 or 4 always qualifies. Grade 2 qualifies only if no grade 1 occurred
    since the most recent grade >= 3 (or since the first review if there is none).
    """
    qual = np.zeros(len(grades), dtype=bool)
    last_good = -1  # index of most recent grade >= 3
    for i, g in enumerate(grades):
        if g >= 3:
            qual[i] = True
            last_good = i
        elif g == 2:
            qual[i] = not np.any(grades[last_good + 1:i] == 1)
    return qual


def normalize_interval_days(raw_days: float) -> float:
    """Treat every interval strictly over 12h as exactly one day; retain longer intervals."""
    if not np.isfinite(raw_days):
        return float(raw_days)
    if raw_days > HALF_DAY_DAYS:
        return max(1.0, float(raw_days))
    return float(raw_days)


def backtest_card(
    ts_ms: np.ndarray,
    grades: np.ndarray,
    card_key: str = "<unknown>",
) -> list[tuple[int, float, float]]:
    """
    Origins are qualifying successful reviews T. Data are intervals from a
    qualifying review A to the card's next review B, kept when at least
    MIN_GAP_DAYS. For origin T, only intervals with B < T are used.
    Returns (age_days, estimate_days, next_interval_days) triples, where age
    is elapsed time since the second qualifying review, rounded to the nearest day.
    The interval distribution value is the normalized interval immediately
    following T, included only when T is graded 3 or 4 and a later review exists.
    """
    qual = qualifying_reviews(grades)
    q_idx = np.flatnonzero(qual)
    if len(q_idx) < 2:
        return []
    s_start = int(q_idx[1])

    raw_gaps = np.diff(ts_ms) / MS_PER_DAY
    gaps = np.array([normalize_interval_days(gap) for gap in raw_gaps], dtype=float)

    interval_ok = qual[:-1] & (gaps >= MIN_GAP_DAYS)
    ends = np.flatnonzero(interval_ok) + 1
    vals_all = gaps[ends - 1]

    out = []
    for T in q_idx[1:]:
        next_interval = np.nan
        if grades[T] in (3, 4) and T < len(gaps):
            raw_next_interval = float(raw_gaps[T])
            if not np.isfinite(raw_next_interval):
                raise ValueError(
                    f"Grade {grades[T]} review has a non-finite following interval: "
                    f"card key={card_key}, review index={T}, "
                    f"interval={raw_next_interval!r} days."
                )
            next_interval = normalize_interval_days(raw_next_interval)
            if next_interval < MIN_GAP_DAYS:
                raise ValueError(
                    f"Grade {grades[T]} review has an invalid following interval: "
                    f"card key={card_key}, review index={T}, "
                    f"raw interval={raw_next_interval:.6g} days, "
                    f"normalized interval={next_interval:.6g} days; expected at least "
                    f"{MIN_GAP_DAYS:g} day. Check timestamps and interval semantics."
                )

        mask = ends < T
        if mask.sum() < MIN_PRIOR_GAPS:
            continue
        ends_t = ends[mask]
        weights = DECAY ** (T - ends_t - 1)
        est = weighted_percentile(vals_all[mask], weights, ESTIMATE_PERCENTILE)
        age_days = int(np.floor((ts_ms[T] - ts_ms[s_start]) / MS_PER_DAY + 0.5))
        out.append((age_days, est, next_interval))
    return out


def run_backtest(reviews: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in reviews.groupby("key", sort=False):
        triples = backtest_card(
            g["timestamp"].to_numpy(dtype=float),
            g["grade"].to_numpy(dtype=int),
            card_key=str(key),
        )
        rows.extend(
            (key, age_days, estimate, interval)
            for age_days, estimate, interval in triples
        )
    return pd.DataFrame(rows, columns=["key", "age_days", "estimate", "interval"])


def age_quantiles(df: pd.DataFrame, q: float, value_col: str) -> pd.DataFrame:
    """Calculate a quantile for each exact rounded age, excluding missing values."""
    values = df.dropna(subset=[value_col])
    g = values.groupby("age_days")[value_col]
    return g.agg(
        q=lambda series: series.quantile(q),
        count="size",
    ).reset_index()


MODELS = {
    "power": (
        lambda x, a, b, c: a * np.power(x + 1.0, b) + c,
        [1.0, 0.5, 0.0],
    ),
    "logarithmic": (
        lambda x, a, b: a + b * np.log(x + 1.0),
        [0.0, 1.0],
    ),
    "saturating_exp": (
        lambda x, a, b, c: c - a * np.exp(-b * x),
        [1.0, 0.05, 0.0],
    ),
    "hyperbolic": (
        lambda x, a, b, c: c + a * x / (b + x),
        [1.0, 10.0, 0.0],
    ),
    "log_then_linear": (
        lambda x, a, b, c, d: (
            a + b * np.log(np.minimum(x, c) + 1.0) + d * np.maximum(x - c, 0.0)
        ),
        [1.0, 0.1, 30.0, 0.01],
    ),
}


def fit_models(points: pd.DataFrame) -> dict[str, dict]:
    x = points["age_days"].to_numpy(dtype=float)
    y = points["q"].to_numpy(dtype=float)
    sigma = 1.0 / np.sqrt(points["count"].to_numpy(dtype=float))
    results = {}
    for name, (func, p0) in MODELS.items():
        try:
            if name == "log_then_linear":
                lower = [-np.inf, -np.inf, float(x.min()), -np.inf]
                upper = [np.inf, np.inf, float(x.max()), np.inf]
                params, cov = curve_fit(
                    func, x, y, p0=p0, sigma=sigma,
                    bounds=(lower, upper), maxfev=20_000,
                )
            else:
                params, cov = curve_fit(
                    func, x, y, p0=p0, sigma=sigma, maxfev=20_000
                )
        except (RuntimeError, ValueError) as exc:
            results[name] = {"error": str(exc)}
            continue
        yhat = func(x, *params)
        resid = y - yhat
        ss_res = float(np.sum(resid ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        rmse = float(np.sqrt(np.mean(resid ** 2)))
        m = len(y)
        k = len(params)
        aic = m * np.log(ss_res / m) + 2 * k if ss_res > 0 else float("-inf")
        results[name] = {
            "func": func,
            "params": params,
            "stderr": np.sqrt(np.diag(cov)),
            "r2": r2,
            "rmse_days": rmse,
            "aic": aic,
        }
    return results


def eligible_fit_points(quantiles: pd.DataFrame) -> pd.DataFrame:
    return quantiles[
        (quantiles["age_days"] >= FIT_MIN_AGE_DAYS)
        & (quantiles["count"] >= MIN_BIN_COUNT)
    ].reset_index(drop=True)


def report_fit_section(title: str, fits_by_quantile: dict[float, dict[str, dict]]) -> None:
    print(f"\n{title}")
    for q, fits in fits_by_quantile.items():
        print(f"\nFit quality for per-age {q:.0%} quantile:")
        if "_insufficient" in fits:
            print(f"Too few qualifying ages to fit curves ({fits['_insufficient']} points; need at least 4).")
            continue

        print("Model fit quality (RMSE in days; lower AIC is better):")
        print(f"{'model':<20}{'R2':>8}{'RMSE_days':>12}{'AIC':>10}  parameters (±stderr)")
        for name, result in fits.items():
            if "error" in result:
                print(f"{name:<20} fit failed: {result['error']}")
                continue
            params = ", ".join(
                f"{value:.4g}±{stderr:.2g}"
                for value, stderr in zip(result["params"], result["stderr"])
            )
            print(
                f"{name:<20}{result['r2']:>8.3f}"
                f"{result['rmse_days']:>12.3f}{result['aic']:>10.2f}  {params}"
            )

        valid = {
            name: result for name, result in fits.items()
            if "error" not in result
        }
        if valid:
            best = min(valid, key=lambda name: valid[name]["aic"])
            print(f"Best fit by AIC: {best}")
        else:
            print("No model fit succeeded.")


def report(
    estimate_fits: dict[float, dict[str, dict]],
    interval_fits: dict[float, dict[str, dict]],
) -> None:
    report_fit_section("ESTIMATED GAP DISTRIBUTION", estimate_fits)
    report_fit_section("OBSERVED CURRENT-INTERVAL DISTRIBUTION (GRADE 3 OR 4)", interval_fits)


def add_striped_curve(ax, xs: np.ndarray, ys: np.ndarray, color: str, label: str) -> None:
    """Draw a curve with line segments alternating red and the quantile color."""
    points = np.column_stack((xs, ys))
    segments = np.stack((points[:-1], points[1:]), axis=1)
    colors = ["red" if i % 2 == 0 else color for i in range(len(segments))]
    ax.add_collection(LineCollection(segments, colors=colors, linewidths=2.5, zorder=4))
    ax.plot([], [], color="red", lw=2.5, linestyle="--", label=label)


def add_estimate_fit_curve(
    ax,
    xs: np.ndarray,
    ys: np.ndarray,
    fit_points: pd.DataFrame,
    color: str,
    label: str,
) -> None:
    """Draw supported fitted sections solid and low-count extrapolation striped/dashed."""
    points = np.column_stack((xs, ys))
    segments = np.stack((points[:-1], points[1:]), axis=1)
    supported_ages = set(fit_points["age_days"].astype(int))
    stripe_index_by_age: dict[int, int] = {}
    colors = []

    for segment in segments:
        midpoint_age = int(np.floor(segment[:, 0].mean() + 0.5))
        if midpoint_age in supported_ages:
            colors.append(color)
        else:
            stripe_index = stripe_index_by_age.get(midpoint_age, 0)
            stripe_index_by_age[midpoint_age] = stripe_index + 1
            colors.append(color if stripe_index % 2 == 0 else (0, 0, 0, 0))

    ax.add_collection(LineCollection(segments, colors=colors, linewidths=2.5, zorder=4))
    # Dashed legend proxy represents unsupported/low-count age ranges.
    ax.plot([], [], color=color, lw=2.5, linestyle="--", label=label)


def plot(
    df: pd.DataFrame,
    estimate_quantiles: dict[float, pd.DataFrame],
    interval_quantiles: dict[float, pd.DataFrame],
    estimate_fits: dict[float, dict[str, dict]],
    interval_fits: dict[float, dict[str, dict]],
) -> None:
    df = df[df["age_days"] >= FIT_MIN_AGE_DAYS]
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.scatter(
        df["age_days"], df["estimate"], s=4, alpha=0.16, color="grey",
        label="Backtest estimates (all cards, all T)",
    )

    palette = plt.get_cmap("tab10")
    for index, q in enumerate(estimate_quantiles):
        if q == FIT_QUANTILE:
            color = "black"
        elif q == 0.50:
            color = "yellow"
        elif q == 0.90:
            color = "green"
        else:
            color = palette(index % 10)

        eq = estimate_quantiles[q]
        eq = eq[eq["age_days"] >= FIT_MIN_AGE_DAYS]
        ax.scatter(
            eq["age_days"], eq["q"],
            s=np.clip(eq["count"], 10, 300) / 2,
            color=color, edgecolor="black", linewidth=0.5, zorder=5,
            label=f"Estimate per-age {q:.0%} quantile",
        )

        valid = {
            name: result for name, result in estimate_fits.get(q, {}).items()
            if "error" not in result
        }
        fit_points = eligible_fit_points(eq)
        if valid and not fit_points.empty:
            best_name = min(valid, key=lambda name: valid[name]["aic"])
            best = valid[best_name]
            # Extend the fitted formula through the oldest observed backtest age.
            xs = np.linspace(
                float(fit_points["age_days"].min()),
                float(df["age_days"].max()),
                800,
            )
            ys = best["func"](xs, *best["params"])
            add_estimate_fit_curve(
                ax, xs, ys, fit_points, color,
                f"Best estimate fit to {q:.0%}: {best_name} "
                "(dashed = low-count extrapolation)",
            )

        iq = interval_quantiles[q]
        iq = iq[iq["age_days"] >= FIT_MIN_AGE_DAYS]
        valid_interval = {
            name: result for name, result in interval_fits.get(q, {}).items()
            if "error" not in result
        }
        interval_fit_points = eligible_fit_points(iq)
        if valid_interval and not interval_fit_points.empty:
            best_name = min(valid_interval, key=lambda name: valid_interval[name]["aic"])
            best = valid_interval[best_name]
            xs = np.linspace(
                float(interval_fit_points["age_days"].min()),
                float(interval_fit_points["age_days"].max()),
                400,
            )
            ys = best["func"](xs, *best["params"])
            add_striped_curve(
                ax, xs, ys, color,
                f"Best interval fit to {q:.0%}: {best_name} (red/{q:.0%} color)",
            )

    ax.set_xlim(left=FIT_MIN_AGE_DAYS)
    tick_max = int(np.ceil(df["age_days"].max() / 21.0) * 21)
    ax.xaxis.set_major_locator(
        FixedLocator(np.arange(FIT_MIN_AGE_DAYS, tick_max + 1, 21))
    )
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{int(value)} days")
    )
    ax.set_yscale("symlog", linthresh=Y_LINTHRESH, linscale=1.0)
    ax.set_ylim(bottom=1)
    y_ticks = [1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100, 150, 300, 500]
    ax.yaxis.set_major_locator(FixedLocator(y_ticks))
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: "1 day" if value == 1 else f"{value:g} days")
    )
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Days since second successful review")
    ax.set_ylabel("Estimated gap / observed interval (days, symlog scale)")
    ax.set_title(
        f"Decay-weighted {ESTIMATE_PERCENTILE:.0%} gap estimate, "
        f"decay={DECAY}, practice type {PRACTICE_TYPE}"
    )
    ax.legend(
        fontsize=8,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        borderaxespad=0,
        frameon=True,
    )
    fig.subplots_adjust(right=0.68)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    print(f"\nPlot saved to {PLOT_PATH}")
    plt.show()


def fit_all_quantiles(quantiles_by_level: dict[float, pd.DataFrame]) -> dict[float, dict[str, dict]]:
    fits_by_quantile = {}
    for q, quantiles in quantiles_by_level.items():
        fit_points = eligible_fit_points(quantiles)
        if len(fit_points) < 4:
            fits_by_quantile[q] = {"_insufficient": len(fit_points)}
        else:
            fits_by_quantile[q] = fit_models(fit_points)
    return fits_by_quantile


def main() -> None:
    data = load_kanji_dojo(prompt=True)
    if data is None:
        sys.exit(0)

    reviews = load_reviews(data)
    print(f"Cards: {reviews['key'].nunique()}  Reviews: {len(reviews)}")

    bt = run_backtest(reviews)
    if bt.empty:
        print("No backtest points generated; check MIN_PRIOR_GAPS and the review data.")
        sys.exit(1)
    print(f"Backtest points: {len(bt)}")

    quantile_levels = list(dict.fromkeys([FIT_QUANTILE, 0.50, 0.90]))
    estimate_quantiles = {q: age_quantiles(bt, q, "estimate") for q in quantile_levels}
    interval_quantiles = {q: age_quantiles(bt, q, "interval") for q in quantile_levels}
    estimate_fits = fit_all_quantiles(estimate_quantiles)
    interval_fits = fit_all_quantiles(interval_quantiles)

    if not any("_insufficient" not in fits for fits in estimate_fits.values()):
        print("Too few ages with sufficient counts to fit any estimate quantile.")
        sys.exit(1)

    report(estimate_fits, interval_fits)
    plot(bt, estimate_quantiles, interval_quantiles, estimate_fits, interval_fits)


if __name__ == "__main__":
    main()
