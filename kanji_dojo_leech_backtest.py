#!/usr/bin/env python3
"""
Rolling-origin backtest of decay-weighted 90th-percentile review-gap estimates
for Kanji Dojo vocab writing cards (practice_type 12), with curve fits to the
10th percentile of those estimates versus number of prior reviews.
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from kanji_dojo_loader import load_kanji_dojo

PRACTICE_TYPE = 12
ESTIMATE_PERCENTILE = 0.90   # candidate estimate: weighted 90th percentile of gaps
FIT_QUANTILE = 0.10          # quantile of estimates to characterize vs review count
DECAY = 0.90                 # weight = DECAY ** (reviews ago - 1); most recent gap = 1.0
PASS_MIN_GRADE = 2           # grades 1-4; 1 = Again (fail), 2-4 = successful
MIN_PRIOR_GAPS = 3           # minimum successful gaps required before an estimate is made
MIN_GAP_DAYS = 1.0           # minimum interval (days) counted as a data point
TIMESTAMP_TO_MS = 1          # multiplier to convert timestamps to ms (1 if ms, 1000 if seconds)
MS_PER_DAY = 86_400_000
N_BINS = 30                  # log-spaced bins over review count
MIN_BIN_COUNT = 20           # minimum backtest points per bin for quantile/fit
COHORT_N = 2               # balanced-cohort check: cards observed at every n up to this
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


def backtest_card(ts_ms: np.ndarray, grades: np.ndarray) -> list[tuple[int, float]]:
    """
    Origins are qualifying successful reviews T. Data are intervals from a
    qualifying review A to the card's next review B, kept when at least
    MIN_GAP_DAYS. For origin T, only intervals with B < T are used.
    Returns (n, estimate_days) pairs, where n counts reviews since the
    second qualifying review (n = 0 there).
    """
    qual = qualifying_reviews(grades)
    q_idx = np.flatnonzero(qual)
    if len(q_idx) < 2:
        return []
    s_start = int(q_idx[1])

    gaps = np.diff(ts_ms) / MS_PER_DAY        # gaps[a] = time from review a to review a+1
    interval_ok = qual[:-1] & (gaps >= MIN_GAP_DAYS)
    ends = np.flatnonzero(interval_ok) + 1    # B index of each kept interval
    vals_all = gaps[ends - 1]

    out = []
    for T in q_idx[1:]:
        mask = ends < T
        if mask.sum() < MIN_PRIOR_GAPS:
            continue
        ends_t = ends[mask]
        weights = DECAY ** (T - ends_t - 1)   # reviews ago: review T-1 -> weight 1.0
        est = weighted_percentile(vals_all[mask], weights, ESTIMATE_PERCENTILE)
        out.append((int(T) - s_start, est))
    return out


def run_backtest(reviews: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in reviews.groupby("key", sort=False):
        pairs = backtest_card(
            g["timestamp"].to_numpy(dtype=float),
            g["grade"].to_numpy(dtype=int),
        )
        rows.extend((key, n, est) for n, est in pairs)
    return pd.DataFrame(rows, columns=["key", "n", "estimate"])


def binned_quantiles(df: pd.DataFrame, q: float) -> pd.DataFrame:
    hi = float(df["n"].max()) + 1.0
    edges = np.unique(np.concatenate([[-0.5], np.geomspace(1.0, hi, N_BINS)]))
    bins = np.digitize(df["n"].to_numpy(), edges) - 1
    tmp = df.assign(bin=bins)
    g = tmp.groupby("bin")
    out = pd.DataFrame({
        "n": g["n"].median(),
        "q": g["estimate"].quantile(q),
        "count": g.size(),
    })
    return out[out["count"] >= MIN_BIN_COUNT].reset_index(drop=True)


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
}


def fit_models(binned: pd.DataFrame) -> dict[str, dict]:
    x = binned["n"].to_numpy(dtype=float)
    y = binned["q"].to_numpy(dtype=float)
    sigma = 1.0 / np.sqrt(binned["count"].to_numpy(dtype=float))
    results = {}
    for name, (func, p0) in MODELS.items():
        try:
            params, cov = curve_fit(func, x, y, p0=p0, sigma=sigma, maxfev=20_000)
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


def report(binned: pd.DataFrame, fits: dict[str, dict]) -> None:
    print(f"\nBinned {FIT_QUANTILE:.0%}-quantile points used for fitting: {len(binned)}")
    print("\nModel fit quality (on binned points; RMSE in days; lower AIC is better):")
    print(f"{'model':<16}{'R2':>8}{'RMSE_days':>12}{'AIC':>10}  parameters (±stderr)")
    for name, r in fits.items():
        if "error" in r:
            print(f"{name:<16} fit failed: {r['error']}")
            continue
        params = ", ".join(
            f"{p:.4g}±{s:.2g}" for p, s in zip(r["params"], r["stderr"])
        )
        print(f"{name:<16}{r['r2']:>8.3f}{r['rmse_days']:>12.3f}{r['aic']:>10.2f}  {params}")

    valid = {k: v for k, v in fits.items() if "error" not in v}
    if valid:
        best = min(valid, key=lambda k: valid[k]["aic"])
        print(f"\nLowest AIC: {best}")


def plot(df: pd.DataFrame, binned: pd.DataFrame, fits: dict[str, dict]) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(df["n"], df["estimate"], s=4, alpha=0.08, color="grey",
               label="Backtest estimates (all cards, all T)")
    ax.scatter(binned["n"], binned["q"], s=np.clip(binned["count"], 10, 300) / 2,
               color="black", zorder=5, label=f"Binned {FIT_QUANTILE:.0%} quantile")
    for q, color in ((0.50, "yellow"), (0.90, "green")):
        bq = binned_quantiles(df, q)
        ax.scatter(bq["n"], bq["q"], s=np.clip(bq["count"], 10, 300) / 2,
                   color=color, edgecolor="black", linewidth=0.5, zorder=5,
                   label=f"Binned {q:.0%} quantile")

    xs = np.linspace(binned["n"].min(), binned["n"].max(), 400)
    for name, r in fits.items():
        if "error" in r:
            continue
        ax.plot(xs, r["func"](xs, *r["params"]), lw=2,
                label=f"{name} (R²={r['r2']:.3f})")

    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_yscale("symlog", linthresh=Y_LINTHRESH, linscale=1.0)
    ax.yaxis.set_major_locator(FixedLocator([0.1, 1, 2, 3, 4, 5] + list(range(10, 500, 5))))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "1 day" if v == 1 else f"{v:g} days"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Reviews since second successful review (n)")
    ax.set_ylabel("Estimated gap (days, symlog scale)")
    ax.set_title(
        f"Decay-weighted {ESTIMATE_PERCENTILE:.0%} gap estimate, "
        f"decay={DECAY}, practice type {PRACTICE_TYPE}"
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    print(f"\nPlot saved to {PLOT_PATH}")
    plt.show()


def cohort_analysis(bt: pd.DataFrame) -> None:
    """
    Balanced-panel check: keep only cards with an estimate at every n in
    0..COHORT_N, so the same cards contribute to every bin and composition
    cannot produce a trend. Reports within-card slopes and plots trajectories.
    """
    max_n = bt.groupby("key")["n"].max()
    keys = max_n[max_n >= COHORT_N].index
    c = bt[bt["key"].isin(keys) & (bt["n"] <= COHORT_N)]
    per_card = c.groupby("key")["n"].nunique()
    full = per_card[per_card == COHORT_N + 1].index
    c = c[c["key"].isin(full)]
    n_cards = c["key"].nunique()
    if n_cards < 10:
        print(f"Only {n_cards} cards have a complete panel to n={COHORT_N}; skipping cohort check.")
        return

    wide = c.pivot(index="key", columns="n", values="estimate")
    ns = wide.columns.to_numpy(dtype=float)
    slopes = np.array([np.polyfit(ns, row, 1)[0] for row in wide.to_numpy()])
    print(f"\nBalanced cohort: {n_cards} cards with estimates at every n = 0..{COHORT_N}")
    print(f"Within-card slope (days per review): median {np.median(slopes):+.3f}, "
          f"share of cards increasing {np.mean(slopes > 0):.1%}")

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(ns, wide.to_numpy().T, color="grey", alpha=0.15, lw=0.8)
    for q, color in ((0.10, "black"), (0.50, "gold"), (0.90, "green")):
        ax.plot(ns, wide.quantile(q).to_numpy(), marker="o", color=color, lw=2,
                label=f"Cohort {q:.0%} quantile")
    ax.set_yscale("symlog", linthresh=Y_LINTHRESH, linscale=1.0)
    ax.yaxis.set_major_locator(FixedLocator([0.1, 1, 2, 3, 4, 5] + list(range(10, 500, 5))))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "1 day" if v == 1 else f"{v:g} days"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Reviews since second successful review (n)")
    ax.set_ylabel("Estimated gap (days, symlog scale)")
    ax.set_title(f"Balanced cohort ({n_cards} cards), n = 0..{COHORT_N}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path = PLOT_PATH.replace(".png", "_cohort.png")
    fig.savefig(out_path, dpi=150)
    print(f"Cohort plot saved to {out_path}")
    plt.show()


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

    binned = binned_quantiles(bt, FIT_QUANTILE)
    if len(binned) < 4:
        print("Too few bins with sufficient counts to fit curves.")
        sys.exit(1)

    fits = fit_models(binned)
    report(binned, fits)
    plot(bt, binned, fits)
    cohort_analysis(bt)


if __name__ == "__main__":
    main()