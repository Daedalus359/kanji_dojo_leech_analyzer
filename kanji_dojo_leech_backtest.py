#!/usr/bin/env python3
"""Rolling-origin backtest of review-gap estimates for Kanji Dojo writing cards."""
from __future__ import annotations

import sys

import matplotlib.colors as mcolors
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
MIN_PRIOR_GAPS = 3
MIN_GAP_DAYS = 1.0
HALF_DAY_DAYS = 0.5
TIMESTAMP_TO_MS = 1
MS_PER_DAY = 86_400_000
FIT_MIN_AGE_DAYS = 21
MIN_TAIL_POINTS = 3       # required expected observations below AND above each estimate quantile
MIN_INTERVAL_POINTS = 10  # grade-3/4 observed interval observations at an age
MIN_FIT_AGES = 4           # distinct qualifying ages required for curve fitting
SWEEP_QUANTILE_START = 0.02
SWEEP_QUANTILE_STOP = 0.98
SWEEP_QUANTILE_STEP = 0.02
SWEEP_COLOR_LOW = "black"
SWEEP_COLOR_HIGH = "green"
PLOT_PATH = "leech_backtest_q10.png"
SWEEP_PLOT_PATH = "leech_backtest_quantile_sweep.png"  # retained as a config alias; output is now a subplot
Y_LINTHRESH = 1.0

# Quantiles and colors used in the detailed (left) subplot. The first entry is
# the primary estimate quantile. Adjust this mapping to configure those series.
ESTIMATE_QUANTILE_CONFIG = {
    0.10: {"color": "black"},
    0.50: {"color": "gold"},
    0.90: {"color": "green"},
}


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
    """Treat every interval strictly over 12h as at least exactly one day."""
    if not np.isfinite(raw_days):
        return float(raw_days)
    if raw_days > HALF_DAY_DAYS:
        return max(MIN_GAP_DAYS, float(raw_days))
    return float(raw_days)


def backtest_card(
    ts_ms: np.ndarray, grades: np.ndarray, card_key: str = "<unknown>"
) -> list[tuple[int, float, float]]:
    """Return (age_days, estimated_gap_days, next_interval_days) rows."""
    qual = qualifying_reviews(grades)
    q_idx = np.flatnonzero(qual)
    if len(q_idx) < 2:
        return []
    second_success = int(q_idx[1])

    raw_gaps = np.diff(ts_ms) / MS_PER_DAY
    gaps = np.array([normalize_interval_days(g) for g in raw_gaps], dtype=float)
    eligible_intervals = qual[:-1] & (gaps >= MIN_GAP_DAYS)
    ends = np.flatnonzero(eligible_intervals) + 1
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
        estimate = weighted_percentile(interval_values[prior_mask], weights, ESTIMATE_PERCENTILE)
        age = int(np.floor((ts_ms[origin] - ts_ms[second_success]) / MS_PER_DAY + 0.5))
        rows.append((age, estimate, following_interval))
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
    out = grouped.agg(q=lambda series: series.quantile(q), count="size").reset_index()
    out["below_count"] = np.floor(out["count"] * q).astype(int)
    out["above_count"] = np.floor(out["count"] * (1.0 - q)).astype(int)
    return out


MODELS = {
    "power": (lambda x, a, b, c: a * np.power(x + 1.0, b) + c, [1.0, 0.5, 0.0]),
    "logarithmic": (lambda x, a, b: a + b * np.log(x + 1.0), [0.0, 1.0]),
    "saturating_exp": (lambda x, a, b, c: c - a * np.exp(-b * x), [1.0, 0.05, 0.0]),
    "hyperbolic": (lambda x, a, b, c: c + a * x / (b + x), [1.0, 10.0, 0.0]),
    "log_then_linear": (
        lambda x, a, b, c, d: a + b * np.log(np.minimum(x, c) + 1.0) + d * np.maximum(x - c, 0.0),
        [1.0, 0.1, 30.0, 0.01],
    ),
}


def eligible_estimate_points(quantiles: pd.DataFrame) -> pd.DataFrame:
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
    for name, (func, initial) in MODELS.items():
        try:
            if name == "log_then_linear":
                lower = [-np.inf, -np.inf, float(x.min()), -np.inf]
                upper = [np.inf, np.inf, float(x.max()), np.inf]
                params, covariance = curve_fit(
                    func, x, y, p0=initial, sigma=sigma,
                    bounds=(lower, upper), maxfev=20_000,
                )
            else:
                params, covariance = curve_fit(
                    func, x, y, p0=initial, sigma=sigma, maxfev=20_000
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


def fit_quantile_series(quantiles: dict[float, pd.DataFrame], eligibility_fn):
    points_by_q, fits_by_q = {}, {}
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


def fit_diagnostics(series: pd.DataFrame, points: pd.DataFrame, q: float, interval: bool) -> str:
    at_age = series[series["age_days"] >= FIT_MIN_AGE_DAYS]
    if at_age.empty:
        return f"no per-age quantile data at ages >= {FIT_MIN_AGE_DAYS}"
    max_count = int(at_age["count"].max())
    max_count_ages = at_age.loc[at_age["count"] == max_count, "age_days"].astype(int).tolist()
    if interval:
        required = MIN_INTERVAL_POINTS
        criterion = f"at least {required} grade-3/4 intervals per age"
    else:
        required = max(
            int(np.ceil(MIN_TAIL_POINTS / q)),
            int(np.ceil(MIN_TAIL_POINTS / (1.0 - q))),
        )
        criterion = (
            f"at least {MIN_TAIL_POINTS} expected observations in each tail "
            f"(about {required} total observations at q={q:.0%})"
        )
    if len(points) >= MIN_FIT_AGES:
        age_range = f"{int(points['age_days'].min())}–{int(points['age_days'].max())} days"
        return f"{len(points)} qualifying ages ({age_range}); criterion: {criterion}"
    return (
        f"only {len(points)} qualifying ages (need {MIN_FIT_AGES}); criterion: {criterion}; "
        f"ages >= {FIT_MIN_AGE_DAYS}: {len(at_age)}, max count={max_count} at age(s) "
        f"{', '.join(map(str, max_count_ages))} days"
    )


def print_best_fit_summary(title, quantiles, points_by_q, fits_by_q, interval=False):
    print(f"\n{title}")
    for q, fits in fits_by_q.items():
        points = points_by_q[q]
        best = best_model(fits)
        diagnostic = fit_diagnostics(quantiles[q], points, q, interval)
        if best is None:
            if len(points) >= MIN_FIT_AGES:
                failed = "; ".join(
                    f"{name}: {result.get('error', 'invalid fit statistics')}"
                    for name, result in fits.items()
                ) or "no model fits attempted"
                print(f"{q:.0%}: no successful model fit. {diagnostic}. Failures: {failed}")
            else:
                print(f"{q:.0%}: insufficient data. {diagnostic}.")
            continue
        name, result = best
        params = ", ".join(
            f"{value:.4g}±{stderr:.2g}"
            for value, stderr in zip(result["params"], result["stderr"])
        )
        print(
            f"{q:.0%}: {name} | R²={result['r2']:.3f} | "
            f"RMSE={result['rmse_days']:.3f} days | AIC={result['aic']:.2f} | "
            f"{diagnostic} | params: {params}"
        )


def quantile_color(q: float):
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "quantile_black_green", [SWEEP_COLOR_LOW, SWEEP_COLOR_HIGH]
    )
    return cmap(np.clip((q - SWEEP_QUANTILE_START) / (SWEEP_QUANTILE_STOP - SWEEP_QUANTILE_START), 0, 1))


def add_supported_striped_curve(ax, xs, ys, supported_ages, color, label=None):
    """Supported daily age spans are solid; unsupported spans stripe color/transparent."""
    points = np.column_stack((xs, ys))
    segments = np.stack((points[:-1], points[1:]), axis=1)
    stripe_by_age = {}
    colors = []
    for segment in segments:
        age = int(np.floor(segment[:, 0].mean() + 0.5))
        if age in supported_ages:
            colors.append(color)
        else:
            stripe = stripe_by_age.get(age, 0)
            stripe_by_age[age] = stripe + 1
            colors.append(color if stripe % 2 == 0 else (0, 0, 0, 0))
    ax.add_collection(LineCollection(segments, colors=colors, linewidths=2.2, zorder=4))
    if label:
        ax.plot([], [], color=color, lw=2.2, label=label)


def add_only_supported_curve(ax, points, result, color, label=None):
    """Plot only connected age spans that satisfy the quantile support rule."""
    ages = sorted(set(points["age_days"].astype(int)))
    if not ages:
        return
    runs = [[ages[0]]]
    for age in ages[1:]:
        if age == runs[-1][-1] + 1:
            runs[-1].append(age)
        else:
            runs.append([age])
    first_label = label
    for run in runs:
        xs = np.asarray(run, dtype=float)
        ys = result["func"](xs, *result["params"])
        ax.plot(xs, ys, color=color, lw=1.5, label=first_label)
        first_label = None


def configure_axes(ax, xlim, ylim):
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    tick_max = int(np.ceil(xlim[1] / 21.0) * 21)
    ax.xaxis.set_major_locator(FixedLocator(np.arange(FIT_MIN_AGE_DAYS, tick_max + 1, 21)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value)} days"))
    ax.set_yscale("symlog", linthresh=Y_LINTHRESH, linscale=1.0)
    ax.yaxis.set_major_locator(FixedLocator([1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100, 150, 300, 500]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: "1 day" if value == 1 else f"{value:g} days"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(alpha=0.3, which="both")


def consecutive_family_summary(families: dict[float, str | None]) -> None:
    ordered = sorted(families, reverse=True)
    runs = []
    for q in ordered:
        if not runs:
            runs.append([q])
            continue
        prev = runs[-1][-1]
        if families[q] is not None and families[q] == families[prev] and np.isclose(prev - q, SWEEP_QUANTILE_STEP):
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


def plot_combined(
    bt, estimate_quantiles, interval_quantiles,
    estimate_points, interval_points, estimate_fits, interval_fits,
    sweep_points, sweep_fits,
):
    data = bt[bt["age_days"] >= FIT_MIN_AGE_DAYS]
    max_age = float(data["age_days"].max())
    xlim = (FIT_MIN_AGE_DAYS, max(max_age, FIT_MIN_AGE_DAYS + 1))
    fig, (ax_detail, ax_sweep) = plt.subplots(
        1, 2, figsize=(18, 8), sharex=True, sharey=True,
        gridspec_kw={"width_ratios": [1.3, 1.0]},
    )

    ax_detail.scatter(
        data["age_days"], data["estimate"], s=4, alpha=0.16, color="grey",
        label="Backtest estimates (all cards, all origins)",
    )
    for q, config in ESTIMATE_QUANTILE_CONFIG.items():
        color = config["color"]
        eq = estimate_quantiles[q]
        eq = eq[eq["age_days"] >= FIT_MIN_AGE_DAYS]
        ax_detail.scatter(
            eq["age_days"], eq["q"], s=np.clip(eq["count"], 10, 300) / 2,
            color=color, edgecolor="black", linewidth=0.5, zorder=5,
            label=f"Estimate per-age {q:.0%} quantile",
        )
        best = best_model(estimate_fits[q])
        points = estimate_points[q]
        if best and not points.empty:
            name, result = best
            xs = np.linspace(float(points["age_days"].min()), max_age, 1000)
            ys = result["func"](xs, *result["params"])
            add_supported_striped_curve(
                ax_detail, xs, ys, set(points["age_days"].astype(int)), color,
                label=f"Best estimate fit to {q:.0%}: {name} "
                      "(striped/transparent = insufficient data)",
            )

        ibest = best_model(interval_fits[q])
        ipoints = interval_points[q]
        if ibest and not ipoints.empty:
            name, result = ibest
            add_only_supported_curve(
                ax_detail, ipoints, result, color,
                label=f"Best grade-3/4 interval fit to {q:.0%}: {name}",
            )

    ax_detail.set_title("Estimates and grade-3/4 observed intervals")
    ax_detail.set_xlabel("Days since second successful review")
    ax_detail.set_ylabel("Estimated gap / observed interval (days)")
    ax_detail.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0, 1), frameon=True)

    families = {}
    sweep_lines = 0
    for q, points in sweep_points.items():
        best = best_model(sweep_fits[q])
        if len(points) < MIN_FIT_AGES or best is None:
            families[q] = None
            continue
        name, result = best
        families[q] = name
        add_only_supported_curve(
            ax_sweep, points, result, quantile_color(q),
        )
        sweep_lines += 1
    ax_sweep.set_title("Best estimate fit by quantile (supported ages only)")
    ax_sweep.set_xlabel("Days since second successful review")
    sm = plt.cm.ScalarMappable(
        cmap=mcolors.LinearSegmentedColormap.from_list(
            "quantile_black_green", [SWEEP_COLOR_LOW, SWEEP_COLOR_HIGH]
        ),
        norm=mcolors.Normalize(vmin=SWEEP_QUANTILE_START, vmax=SWEEP_QUANTILE_STOP),
    )
    sm.set_array([])
    fig.colorbar(sm, ax=ax_sweep, label="Estimate quantile")

    # Establish one common y range based on finite plotted values, then apply
    # exactly the same x/y limits to both shared-axis subplots.
    candidates = [data["estimate"].to_numpy(dtype=float)]
    for collection_ax in (ax_detail, ax_sweep):
        for line in collection_ax.lines:
            y = np.asarray(line.get_ydata(), dtype=float)
            if y.size:
                candidates.append(y[np.isfinite(y)])
    finite = np.concatenate([v[np.isfinite(v)] for v in candidates if np.size(v)])
    finite = finite[finite >= 1.0]
    upper = max(2.0, float(np.max(finite)) * 1.08) if finite.size else 100.0
    ylim = (1.0, upper)
    configure_axes(ax_detail, xlim, ylim)
    configure_axes(ax_sweep, xlim, ylim)
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    print(f"\nCombined plot saved to {PLOT_PATH}")
    print(f"Quantile sweep is in the right subplot ({sweep_lines} fitted quantiles).")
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
        f"Estimate quantiles require at least {MIN_TAIL_POINTS} expected observations "
        "below and above each quantile at an age; observed intervals require "
        f"{MIN_INTERVAL_POINTS} observations per age. At least {MIN_FIT_AGES} "
        "qualifying ages are needed for a fit."
    )

    levels = list(ESTIMATE_QUANTILE_CONFIG)
    estimate_quantiles = {q: age_quantiles(bt, q, "estimate") for q in levels}
    interval_quantiles = {q: age_quantiles(bt, q, "interval") for q in levels}
    estimate_points, estimate_fits = fit_quantile_series(estimate_quantiles, eligible_estimate_points)
    interval_points, interval_fits = fit_quantile_series(interval_quantiles, eligible_interval_points)
    print_best_fit_summary(
        "ESTIMATED GAP DISTRIBUTION — BEST FITS", estimate_quantiles,
        estimate_points, estimate_fits,
    )
    print_best_fit_summary(
        "OBSERVED CURRENT-INTERVAL DISTRIBUTION (GRADE 3 OR 4) — BEST FITS",
        interval_quantiles, interval_points, interval_fits, interval=True,
    )

    sweep_levels = np.round(
        np.arange(SWEEP_QUANTILE_START, SWEEP_QUANTILE_STOP + SWEEP_QUANTILE_STEP / 2, SWEEP_QUANTILE_STEP),
        10,
    )
    sweep_quantiles = {float(q): age_quantiles(bt, float(q), "estimate") for q in sweep_levels}
    sweep_points, sweep_fits = fit_quantile_series(sweep_quantiles, eligible_estimate_points)

    # Report supported age ranges, best families, fit stats, parameters, and
    # diagnostic detail for every sweep quantile (including inadequate ones).
    print("\nQUANTILE-SWEEP FITS AND SUPPORT DIAGNOSTICS")
    sweep_families = {}
    for q, fits in sweep_fits.items():
        points = sweep_points[q]
        best = best_model(fits)
        diagnostic = fit_diagnostics(sweep_quantiles[q], points, q, interval=False)
        if best is None:
            sweep_families[q] = None
            if len(points) >= MIN_FIT_AGES:
                failures = "; ".join(
                    f"{model}: {result.get('error', 'invalid fit statistics')}"
                    for model, result in fits.items()
                ) or "no models attempted"
                print(f"{q:.0%}: no successful fit | {diagnostic} | {failures}")
            else:
                print(f"{q:.0%}: no fit | {diagnostic}")
            continue
        name, result = best
        sweep_families[q] = name
        params = ", ".join(
            f"{value:.4g}±{stderr:.2g}"
            for value, stderr in zip(result["params"], result["stderr"])
        )
        print(
            f"{q:.0%}: {name} | R²={result['r2']:.3f} | "
            f"RMSE={result['rmse_days']:.3f} days | AIC={result['aic']:.2f} | "
            f"{diagnostic} | params: {params}"
        )
    print("\nBest-fitting curve family by quantile (descending):")
    consecutive_family_summary(sweep_families)

    # The sweep family summary is reported above; plot both views in one figure.
    plot_combined(
        bt, estimate_quantiles, interval_quantiles,
        estimate_points, interval_points, estimate_fits, interval_fits,
        sweep_points, sweep_fits,
    )


if __name__ == "__main__":
    main()
