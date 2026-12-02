#!/usr/bin/env python3
"""Run the backup backtest with periodic progress during LOO fitting.

This wrapper leaves kanji_dojo_backup_backtest.py unchanged and forwards its
command-line options. It reports each parameter/fold fit and optimizer progress
while the Poisson maximum-likelihood objective is being evaluated.

Example:
  python3 kanji_dojo_backup_backtest_progress.py --select-by mae
"""
from __future__ import annotations

import time

from scipy.optimize import minimize as scipy_minimize

import kanji_dojo_backup_backtest as backtest


def progress_minimize(fun, *args, **kwargs):
    """Wrap SciPy's objective to periodically report MLE fitting progress."""
    started = time.monotonic()
    evaluations = 0
    last_report = started

    def monitored_fun(parameters, *fun_args):
        nonlocal evaluations, last_report
        value = fun(parameters, *fun_args)
        evaluations += 1
        now = time.monotonic()
        if evaluations == 1 or evaluations % 10 == 0 or now - last_report >= 15:
            elapsed = now - started
            print(
                f"      MLE optimizer: {evaluations} objective evaluations, "
                f"elapsed {elapsed:.0f}s, negative log-likelihood {value:.3f}",
                flush=True,
            )
            last_report = now
        return value

    result = scipy_minimize(monitored_fun, *args, **kwargs)
    elapsed = time.monotonic() - started
    print(
        f"      MLE fit finished: {evaluations} objective evaluations in "
        f"{elapsed:.1f}s; success={result.success}; {result.message}",
        flush=True,
    )
    return result


def progress_fit_and_score_fold(combined, holdout, threshold, decay):
    print(
        f"  Starting fold {holdout}: min_reset_ratio={threshold:g}, "
        f"reset_decay={decay:g}",
        flush=True,
    )
    started = time.monotonic()
    result = original_fit_and_score_fold(combined, holdout, threshold, decay)
    print(
        f"  Finished fold {holdout} in {time.monotonic() - started:.1f}s; "
        f"training p parameters alpha={result['alpha']:.4f}, "
        f"beta={result['beta']:.4f}",
        flush=True,
    )
    return result


# The backtest functions resolve these names from their module globals.
backtest.minimize = progress_minimize
original_fit_and_score_fold = backtest.fit_and_score_fold
backtest.fit_and_score_fold = progress_fit_and_score_fold


if __name__ == "__main__":
    backtest.main()
