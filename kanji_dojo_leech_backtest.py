#!/usr/bin/env python3
"""
Rolling-origin backtest of decay-weighted review-gap estimates for Kanji Dojo
vocabulary writing cards, with per-age quantile fits for estimates and observed
intervals following grade-3/4 reviews.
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
ESTIMATE_PERCENTILE = 0.90
DECAY = 0.90
PASS_MIN_GRADE = 2
MIN_PRIOR_GAPS = 3
MIN_GAP_DAYS = 1.0
HALF_DAY_DAYS = 0.5
TIMESTAMP_TO_MS = 1
MS_PER_DAY = 86_400_000
FIT_MIN_AGE_DAYS = 21
MIN_TAIL_POINTS = 10       # each quantile tail must have at least this many expected observations
MIN_INTERVAL_POINTS = 10   # minimum observed intervals per age for interval fitting
MIN_FIT_AGES = 4           # distinct ages required to fit a curve
SWEEP_QUANTILE_START = 0.02
SWEEP_QUANTILE_STOP = 0.98
SWEEP_QUANTILE_STEP = 0.02
SWEEP_COLOR_LOW = "black"
SWEEP_COLOR_HIGH = "green"
PLOT_PATH = "leech_backtest_q10.png"
SWEEP_PLOT_PATH = "leech_backtest_quantile_sweep.png"
Y_LINTHRESH = 1.0

# Quantiles shown in the detailed plot and their point/curve colors. The first
# configured quantile is the primary estimate quantile. Add or remove entries
# here to change the detailed plot; no lower-level plotting code needs editing.
ESTIMATE_QUANTILE_CONFIG = {
    0.05: {"color": "black"},
    0.50: {"color": "gold"},
    0.90: {"color": "green"},
}
PRIMARY_ESTIMATE_QUANTILE = next(iter(ESTIMATE_QUANTILE_CONFIG))


def weighted_percentile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Percentile with midpoint-style cumulative weights."""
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
    """Mask successful reviews; grade 2 qualifies absent a since-last-3/4 lapse."""
    qual = np.zeros(len(grades), dtype=bool)
    last_good = -1
    for i, grade in enumerate(grades):
        if grade >= 3:
            qual[i] = True
            last_good = i
        elif grade == 2:
            qual[i] = not np.any(grades[last_good + 1:i] == 1)
    return qual


def normalize_interval_days(raw_days: float) -> float:
    """Treat every interval strictly over 12 hours as at least exactly one day."""
    if not np.isfinite(raw_days):
        return float(raw_days)
    if raw_days > HALF_DAY_DAYS:
        return max(MIN_GAP_DAYS, float(raw_days))
    return float(raw_days)


def backtest_card(
    ts_ms: np.ndarray,
    grades: np.ndarray,
    card_key: str = "<unknown>",
) -> list[tuple[int, float, float]]:
    """Return (age_days, estimated_gap_days, following_interval_days) rows."""
    qual = qualifying_reviews(grades)
    q_idx = np.flatnonzero(qual)
    if len(q_idx) < 2:
        return []
    second_success = int(q_idx[1])

    raw_gaps = np.diff(ts_ms) / MS_PER_DAY
    gaps = np.array([normalize_interval_days(gap) for gap in raw_gaps], dtype=float)

    # Preserve the estimate's interval eligibility: successful starting review
    # and interval at least MIN_GAP_DAYS.
    interval_ok = qual[:-1] & (gaps >= MIN_GAP_DAYS)
    ends = np.flatnonzero(interval_ok) + 1
    interval_values = gaps[ends - 1]

    rows = []
    for origin in q_idx[1:]:
        following_interval = np.nan
        if grades[origin] in (3, 4) and origin < len(raw_gaps):
            raw_next = float(raw_gaps[origin])
            if not np.isfinite(raw_next):
                raise ValueError(
                    f"Grade {grades[origin]} review has a non-finite following interval: "
                    f"card key={card_key}, review index={origin}, interval={raw_next!r} days."
                )
            following_interval = normalize_interval_days(raw_next)
            if following_interval < MIN_GAP_DAYS:
                raise ValueError(
                    f"Grade {grades[origin]} review has an invalid following interval: "
                    f"card key={card_key}, review index={origin}, raw interval={raw_next:.6g} days; "
                    f"expected at least {MIN_GAP_DAYS:g} day after normalization."
                )

        prior_mask = ends < origin
        if prior_mask.sum() < MIN_PRIOR_GAPS:
            continue
        prior_ends = ends[prior_mask]
        weights = DECAY ** (origin - prior_ends - 1)
        estimate = weighted_percentile(
            interval_values[prior_mask], weights, ESTIMATE_PERCENTILE
        )
        age_days = int(np.floor((ts_ms[origin] - ts_ms[second_success]) / MS_PER_DAY + 0.5))
        rows.append((age_days, estimate, following_interval))
    return rows


def run_backtest(reviews: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, group in reviews.groupby("key", sort=False):
        triples = backtest_card(
            group["timestamp"].to_numpy(dtype=float),
            group["grade"].to_numpy(dtype=int),
            card_key=str(key),
        )
        rows.extend((key, age, estimate, interval) for age, estimate, interval in triples)
    return pd.DataFrame(rows, columns=["key", "age_days", "estimate", "interval"])


def age_quantiles(df: pd.DataFrame, q: float, value_col: str) -> pd.DataFrame:
    """Compute exact rounded-age quantiles and expected counts in either tail."""
    values = df.dropna(subset=[value_col])
    grouped = values.groupby("age_days")[value_col]
    out = grouped.agg(
        q=lambda series: series.quantile(q),
        count="size",
    ).reset_index()
    out["below_count"] = np.floor(out["count"] * q).astype(int)
    out["above_count"] = np.floor(out["count"] * (1.0 - q)).astype(int)
    return out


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


def eligible_estimate_points(quantiles: pd.DataFrame) -> pd.DataFrame:
    """Fit ages with at least MIN_TAIL_POINTS expected observations in both tails."""
    return quantiles[
        (quantiles["age_days"] >= FIT_MIN_AGE_DAYS)
        & (quantiles["below_count"] >= MIN_TAIL_POINTS)
        & (quantiles["above_count"] >= MIN_TAIL_POINTS)
    ].reset_index(drop=True)


def eligible_interval_points(quantiles: pd.DataFrame) -> pd.DataFrame:
    return quantiles[
        (quantiles["age_days"] >= FIT_MIN_AGE_DAYS)
        & (quantiles["count"] >= MIN_INTERVAL_POINTS)
    ].reset_index(drop=True)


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
                params, covariance = curve_fit(
                    func, x, y, p0=p0, sigma=sigma, bounds=(lower, upper), maxfev=20_000
                )
            else:
                params, covariance = curve_fit(
                    func, x, y, p0=p0, sigma=sigma, maxfev=20_000
                )
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            results[name] = {"error": str(exc)}
            continue

        residual = y - func(x, *params)
        ss_res = float(np.sum(residual ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        rmse = float(np.sqrt(np.mean(residual ** 2)))
        n, k = len(y), len(params)
        aic = n * np.log(ss_res / n) + 2 * k if ss_res > 0 else float("-inf")
        results[name] = {
            "func": func,
            "params": params,
            "stderr": np.sqrt(np.diag(covariance)),
            "r2": r2,
            "rmse_days": rmse,
            "aic": aic,
        }
    return results


def fit_quantile_series(
    quantiles: dict[float, pd.DataFrame],
    eligibility_fn,
) -> tuple[dict[float, pd.DataFrame], dict[float, dict[str, dict]]]:
    points_by_q = {}
    fits_by_q = {}
    for q, series in quantiles.items():
        points = eligibility_fn(series)
        points_by_q[q] = points
        fits_by_q[q] = fit_models(points) if len(points) >= MIN_FIT_AGES else {}
    return points_by_q, fits_by_q


def best_model(fits: dict[str, dict]) -> tuple[str, dict] | None:
    valid = {
        name: result for name, result in fits.items()
        if "error" not in result and np.isfinite(result["aic"])
    }
    if not valid:
        return None
    name = min(valid, key=lambda model: valid[model]["aic"])
    return name, valid[name]


def print_best_fit_summary(
    title: str,
    points_by_q: dict[float, pd.DataFrame],
    fits_by_q: dict[float, dict[str, dict]],
) -> None:
    print(f"\n{title}")
    for q, fits in fits_by_q.items():
        points = points_by_q[q]
        if len(points) < MIN_FIT_AGES:
            print(
                f"{q:.0%}: insufficient ages for fitting "
                f"({len(points)} qualifying; need {MIN_FIT_AGES})."
            )
            continue
        best = best_model(fits)
        if best is None:
            print(f"{q:.0%}: no model fit succeeded.")
            continue
        name, result = best
        params = ", ".join(
            f"{value:.4g}±{stderr:.2g}"
            for value, stderr in zip(result["params"], result["stderr"])
        )
        print(
            f"{q:.0%}: {name} | R²={result['r2']:.3f} | "
            f"RMSE={result['rmse_days']:.3f} days | AIC={result['aic']:.2f} | "
            f"{len(points)} ages | params: {params}"
        )


def quantile_color(q: float) -> tuple[float, float, float, float]:
    """Interpolate configured low/high sweep colors across quantile probability."""
    low = np.array(plt.matplotlib.colors.to_rgba(SWEEP_COLOR_LOW))
    high = np.array(plt.matplotlib.colors.to_rgba(SWEEP_COLOR_HIGH))
    span = SWEEP_QUANTILE_STOP - SWEEP_QUANTILE_START
    t = (q - SWEEP_QUANTILE_START) / span if span > 0 else 0.0
    return tuple(low + np.clip(t, 0.0, 1.0) * (high - low))


def add_supported_striped_curve(
    ax,
    xs: np.ndarray,
    ys: np.ndarray,
    supported_ages: set[int],
    color,
    label: str | None = None,
    show_unsupported: bool = True,
) -> None:
    """Draw solid supported spans and color/transparent stripes where unsupported."""
    points = np.column_stack((xs, ys))
    segments = np.stack((points[:-1], points[1:]), axis=1)
    colors = []
    stripe_by_age: dict[int, int] = {}
    for segment in segments:
        age = int(np.floor(segment[:, 0].mean() + 0.5))
        if age in supported_ages:
            colors.append(color)
        elif show_unsupported:
            stripe_index = stripe_by_age.get(age, 0)
            stripe_by_age[age] = stripe_index + 1
            colors.append(color if stripe_index % 2 == 0 else (0, 0, 0, 0))
        else:
            colors.append((0, 0, 0, 0))
    ax.add_collection(LineCollection(segments, colors=colors, linewidths=2.5, zorder=4))
    if label:
        ax.plot([], [], color=color, lw=2.5, label=label)


def plot_detailed(
    bt: pd.DataFrame,
    estimate_quantiles: dict[float, pd.DataFrame],
    interval_quantiles: dict[float, pd.DataFrame],
    estimate_points: dict[float, pd.DataFrame],
    interval_points: dict[float, pd.DataFrame],
    estimate_fits: dict[float, dict[str, dict]],
    interval_fits: dict[float, dict[str, dict]],
) -> None:
    data = bt[bt["age_days"] >= FIT_MIN_AGE_DAYS]
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.scatter(
        data["age_days"], data["estimate"], s=4, alpha=0.16, color="grey",
        label="Backtest estimates (all cards, all origins)",
    )

    for q, config in ESTIMATE_QUANTILE_CONFIG.items():
        color = config["color"]
        eq = estimate_quantiles[q]
        eq = eq[eq["age_days"] >= FIT_MIN_AGE_DAYS]
        ax.scatter(
            eq["age_days"], eq["q"], s=np.clip(eq["count"], 10, 300) / 2,
            color=color, edgecolor="black", linewidth=0.5, zorder=5,
            label=f"Estimate per-age {q:.0%} quantile",
        )

        best = best_model(estimate_fits[q])
        points = estimate_points[q]
        if best and not points.empty:
            name, result = best
            xs = np.linspace(float(points["age_days"].min()), float(data["age_days"].max()), 800)
            ys = result["func"](xs, *result["params"])
            add_supported_striped_curve(
                ax, xs, ys, set(points["age_days"].astype(int)), color,
                label=f"Best estimate fit to {q:.0%}: {name} "
                      "(striped/transparent = insufficient data)",
            )

        interval_best = best_model(interval_fits[q])
        interval_fit_points = interval_points[q]
        if interval_best and not interval_fit_points.empty:
            name, result = interval_best
            xs = np.linspace(
                float(interval_fit_points["age_days"].min()),
                float(interval_fit_points["age_days"].max()), 400,
            )
            ys = result["func"](xs, *result["params"])
            add_supported_striped_curve(
                ax, xs, ys, set(interval_fit_points["age_days"].astype(int)), color,
                label=f"Best grade-3/4 interval fit to {q:.0%}: {name} (striped red/{q:.0%})",
            )

    ax.set_xlim(left=FIT_MIN_AGE_DAYS)
    max_age = float(data["age_days"].max())
    tick_max = int(np.ceil(max_age / 21.0) * 21)
    ax.xaxis.set_major_locator(FixedLocator(np.arange(FIT_MIN_AGE_DAYS, tick_max + 1, 21)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value)} days"))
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
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True)
    fig.subplots_adjust(right=0.68)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    print(f"\nPlot saved to {PLOT_PATH}")
    plt.show()


def consecutive_family_summary(families: dict[float, str | None]) -> None:
    """Compress runs of more than two adjacent 2%-quantile fits by family."""
    ordered = sorted(families, reverse=True)
    runs: list[list[float]] = []
    for q in ordered:
        if not runs:
            runs.append([q])
            continue
        previous = runs[-1][-1]
        same_family = families[q] is not None and families[q] == families[previous]
        adjacent = np.isclose(previous - q, SWEEP_QUANTILE_STEP)
        if same_family and adjacent:
            runs[-1].append(q)
        else:
            runs.append([q])

    for run in runs:
        family = families[run[0]]
        if family is None:
            print(f"{run[0]:.0%}: insufficient data or no successful fit")
        elif len(run) > 2:
            print(f"{run[0]:.0%} - {run[-1]:.0%}: {family}")
        else:
            for q in run:
                print(f"{q:.0%}: {families[q]}")


def plot_quantile_sweep(
    quantiles: dict[float, pd.DataFrame],
    points_by_q: dict[float, pd.DataFrame],
    fits_by_q: dict[float, dict[str, dict]],
) -> None:
    fig, ax = plt.subplots(figsize=(12, 7))
    families: dict[float, str | None] = {}
    plotted = 0

    for q in quantiles:
        points = points_by_q[q]
        best = best_model(fits_by_q[q])
        if len(points) < MIN_FIT_AGES or best is None:
            families[q] = None
            continue
        name, result = best
        families[q] = name
        ages = points["age_days"].astype(int).to_numpy()
        # Dense sampling, then retain only segments whose age has adequate tails.
        xs_all = np.linspace(float(ages.min()), float(ages.max()), max(400, int(ages.max() - ages.min()) * 8))
        ys_all = result["func"](xs_all, *result["params"])
        add_supported_striped_curve(
            ax, xs_all, ys_all, set(ages), quantile_color(q),
            show_unsupported=False,
        )
        plotted += 1

    ax.set_xlim(left=FIT_MIN_AGE_DAYS)
    available_ages = [
        int(age)
        for points in points_by_q.values()
        for age in points["age_days"].tolist()
    ]
    if available_ages:
        tick_max = int(np.ceil(max(available_ages) / 21.0) * 21)
        ax.set_xlim(FIT_MIN_AGE_DAYS, max(tick_max, FIT_MIN_AGE_DAYS + 1))
        ax.xaxis.set_major_locator(
            FixedLocator(np.arange(FIT_MIN_AGE_DAYS, tick_max + 1, 21))
        )
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value)} days"))
    ax.set_yscale("symlog", linthresh=Y_LINTHRESH, linscale=1.0)
    ax.set_ylim(bottom=1)
    y_ticks = [1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100, 150, 300, 500]
    ax.yaxis.set_major_locator(FixedLocator(y_ticks))
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: "1 day" if value == 1 else f"{value:g} days")
    )
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Days since second successful review")
    ax.set_ylabel("Best-fit estimated gap (days, symlog scale)")
    ax.set_title("Best-fit estimate curve by quantile (supported age ranges only)")
    ax.grid(alpha=0.3, which="both")
    sm = plt.cm.ScalarMappable(
        cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list(
            "quantile_black_green", [SWEEP_COLOR_LOW, SWEEP_COLOR_HIGH]
        ),
        norm=plt.matplotlib.colors.Normalize(
            vmin=SWEEP_QUANTILE_START, vmax=SWEEP_QUANTILE_STOP
        ),
    )
    sm.set_array([])
    fig.colorbar(sm, ax=ax, label="Estimate quantile")
    fig.tight_layout()
    fig.savefig(SWEEP_PLOT_PATH, dpi=150)
    print(f"\nQuantile-sweep plot saved to {SWEEP_PLOT_PATH} ({plotted} curves)")
    print("Best-fitting curve family by quantile (descending):")
    consecutive_family_summary(families)
    plt.show()


def main() -> None:
    data = load_kanji_dojo(prompt=True)
    if data is None:
        sys.exit(0)

    reviews = load_reviews(data)
    print(f"Cards: {reviews['key'].nunique()}  Reviews: {len(reviews)}")
    bt = run_backtest(reviews)
    if bt.empty:
        print("No backtest points generated; check MIN_PRIOR_GAPS and review data.")
        sys.exit(1)
    print(f"Backtest points: {len(bt)}")
    print("Curve families compared by AIC:")
    print("  " + ", ".join(MODELS))
    print(
        f"Estimate fit ages require at least {MIN_TAIL_POINTS} expected observations "
        "on both sides of the quantile; interval fits require "
        f"{MIN_INTERVAL_POINTS} observations per age."
    )

    estimate_levels = list(ESTIMATE_QUANTILE_CONFIG)
    estimate_quantiles = {
        q: age_quantiles(bt, q, "estimate") for q in estimate_levels
    }
    interval_quantiles = {
        q: age_quantiles(bt, q, "interval") for q in estimate_levels
    }
    estimate_points, estimate_fits = fit_quantile_series(
        estimate_quantiles, eligible_estimate_points
    )
    interval_points, interval_fits = fit_quantile_series(
        interval_quantiles, eligible_interval_points
    )
    print_best_fit_summary("ESTIMATED GAP DISTRIBUTION — BEST FITS", estimate_points, estimate_fits)
    print_best_fit_summary(
        "OBSERVED CURRENT-INTERVAL DISTRIBUTION (GRADE 3 OR 4) — BEST FITS",
        interval_points,
        interval_fits,
    )

    sweep_levels = np.round(
        np.arange(
            SWEEP_QUANTILE_START,
            SWEEP_QUANTILE_STOP + SWEEP_QUANTILE_STEP / 2,
            SWEEP_QUANTILE_STEP,
        ),
        10,
    )
    sweep_quantiles = {
        float(q): age_quantiles(bt, float(q), "estimate") for q in sweep_levels
    }
    sweep_points, sweep_fits = fit_quantile_series(
        sweep_quantiles, eligible_estimate_points
    )

    plot_detailed(
        bt,
        estimate_quantiles,
        interval_quantiles,
        estimate_points,
        interval_points,
        estimate_fits,
        interval_fits,
    )
    plot_quantile_sweep(sweep_quantiles, sweep_points, sweep_fits)


if __name__ == "__main__":
    main()
