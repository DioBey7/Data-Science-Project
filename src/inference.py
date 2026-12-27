"""Confidence intervals and the six-step hypothesis test used by both parts."""
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from scipy import stats

ALPHA = 0.05
LEVELS = (0.90, 0.95, 0.99)


def mean_ci(values, level):
    """Large-sample confidence interval for a mean."""
    half = stats.norm.ppf((1 + level) / 2) * values.std(ddof=1) / np.sqrt(len(values))
    mean = values.mean()
    return {"n": len(values), "level": level, "mean": mean,
            "lower": mean - half, "upper": mean + half, "half width": half}


def proportion_ci(flags, level):
    """Large-sample confidence interval for the share of True values."""
    share = flags.mean()
    half = stats.norm.ppf((1 + level) / 2) * np.sqrt(share * (1 - share) / len(flags))
    return {"n": len(flags), "level": level, "proportion": share,
            "lower": share - half, "upper": share + half, "half width": half}


def decide(statistic, dist, tail, alpha=ALPHA):
    """Return the lower and upper critical values, the p-value and whether H0 is rejected."""
    if tail == "right":
        low, high, p = -np.inf, dist.ppf(1 - alpha), dist.sf(statistic)
    elif tail == "left":
        low, high, p = dist.ppf(alpha), np.inf, dist.cdf(statistic)
    elif tail == "two-sided":
        low, high = dist.ppf([alpha / 2, 1 - alpha / 2])
        p = 2 * min(dist.cdf(statistic), dist.sf(statistic))
    else:
        raise ValueError(f"Unknown tail: {tail}")
    return low, high, p, bool(statistic < low or statistic > high)


def format_p(p):
    return "< 0.0001" if p < 1e-4 else f"= {p:.4f}"


class TestReport:
    """Run tests, show their six steps and collect the results in one table."""

    def __init__(self):
        self.records = []

    def run(self, name, h0, h1, tail, statistic, dist, symbol, n, df, assumptions,
            if_rejected, if_not, role="confirmatory, on the test set", alpha=ALPHA):
        """Run one test and return its p-value and whether H0 is rejected."""
        low, high, p, reject = decide(statistic, dist, tail, alpha)
        limits = [(low, "<"), (high, ">")]
        rule = " or ".join(f"{symbol} {sign} {limit:.3f}" for limit, sign in limits if np.isfinite(limit))
        decision = "Reject H0" if reject else "Fail to reject H0"
        risk = "Type I error (rejecting a true H0)" if reject else "Type II error (missing a real difference)"
        display(Markdown(f"""**{name}**, {role}

1. **Hypotheses:** H0: {h0}; H1: {h1} ({tail})
2. **Sample and assumptions:** n = {n}. {assumptions}
3. **Significance level:** α = {alpha}
4. **Decision rule:** reject H0 if {rule}, which is the same as p < {alpha}
5. **Result:** {symbol} = {statistic:.3f}, p {format_p(p)}
6. **Conclusion: {decision}.** {if_rejected if reject else if_not} The possible mistake here is a {risk}."""))
        self.records.append({
            "test": name, "role": role, "H0": h0, "H1": h1, "tail": tail, "n": n, "df": df,
            "alpha": alpha, "statistic_type": symbol, "statistic": statistic, "critical_low": low,
            "critical_high": high, "p_value": p, "decision": decision,
        })
        return p, reject

    def save(self, path):
        """Write all results to a CSV file and return them as a frame."""
        table = pd.DataFrame(self.records)
        path.parent.mkdir(exist_ok=True)
        table.to_csv(path, index=False)
        return table
