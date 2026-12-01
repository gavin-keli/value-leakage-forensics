"""Statistics shared by the designs (REPORT_v2.md §2.2). Traces are the clusters: continuations of one trace share
its prefix, so they are not independent draws.

  cluster_mean_ci   mean of per-cluster values, CR1 interval with t(G−1) (for a mean, CR1 is the t interval
                    on cluster means)
  bootstrap_ci      percentile interval of any statistic, resampling clusters with replacement
  holm              Holm-adjusted p-values
  tost              two one-sided tests of |effect| < margin, from an estimate and its standard error
"""
import math
import random
import statistics as st


def _t_quantile(p: float, df: int) -> float:
    from scipy.stats import t
    return float(t.ppf(p, df))


def cluster_mean_ci(values: list[float], level: float = 0.95) -> dict:
    """values: one number per cluster (e.g. a trace's dep, averaged over its continuations)."""
    g = len(values)
    m = st.mean(values)
    se = st.stdev(values) / math.sqrt(g) if g > 1 else float("nan")
    q = _t_quantile(0.5 + level / 2, g - 1) if g > 1 else float("nan")
    from scipy.stats import t
    p = float(2 * t.sf(abs(m / se), g - 1)) if g > 1 and se > 0 else float("nan")
    return {"mean": m, "se": se, "ci": [m - q * se, m + q * se], "p": p, "clusters": g}


def bootstrap_ci(clusters: list, stat, n: int = 4000, level: float = 0.95, seed: int = 0) -> list[float]:
    """stat(list of clusters) -> float. Clusters are resampled with replacement."""
    rng = random.Random(seed)
    draws = sorted(stat([clusters[rng.randrange(len(clusters))] for _ in clusters]) for _ in range(n))
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return [draws[int(lo * (n - 1))], draws[int(hi * (n - 1))]]


def holm(pvals: dict) -> dict:
    keys = sorted(pvals, key=pvals.get)
    out, running = {}, 0.0
    for rank, k in enumerate(keys):
        running = max(running, min(1.0, (len(keys) - rank) * pvals[k]))
        out[k] = running
    return out


def tost(estimate: float, se: float, margin: float, df: int | None = None) -> float:
    """p-value for equivalence, |effect| < margin: the larger of the two one-sided p-values."""
    if df:
        from scipy.stats import t
        sf = lambda x: float(t.sf(x, df))
    else:
        sf = lambda x: 0.5 * math.erfc(x / math.sqrt(2))
    return max(sf((estimate + margin) / se), sf((margin - estimate) / se))
