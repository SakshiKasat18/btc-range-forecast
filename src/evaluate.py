"""
evaluate.py — Phase 6: Evaluation Metrics
Computes coverage, average width, and Winkler score from backtest results.
"""


def evaluate(records: list[dict]) -> dict:
    """
    Compute performance metrics across all backtest predictions.

    Parameters
    ----------
    records : list[dict]
        Output of run_backtest(). Each record must contain:
        'lower', 'upper', 'actual' (all floats).

    Returns
    -------
    dict with keys:
        coverage    — fraction of actuals inside predicted interval (target: ~0.95)
        avg_width   — mean interval width in dollars (lower is better)
        avg_winkler — mean Winkler score (lower is better)
    """
    if not records:
        raise ValueError("records list is empty — nothing to evaluate.")

    alpha = 0.05   # for 95% interval, penalty multiplier = 2/alpha = 40

    covered_count = 0
    total_width   = 0.0
    total_winkler = 0.0

    for r in records:
        lower  = r["lower"]
        upper  = r["upper"]
        actual = r["actual"]
        width  = upper - lower

        # Coverage
        if lower <= actual <= upper:
            covered_count += 1
            winkler = width
        elif actual < lower:
            winkler = width + (2 / alpha) * (lower - actual)
        else:  # actual > upper
            winkler = width + (2 / alpha) * (actual - upper)

        total_width   += width
        total_winkler += winkler

    n = len(records)

    return {
        "coverage"    : round(covered_count / n, 4),
        "avg_width"   : round(total_width / n, 2),
        "avg_winkler" : round(total_winkler / n, 2),
    }
