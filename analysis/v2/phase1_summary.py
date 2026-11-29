"""Phase 1 summary and gate G1 (see REPORT_v2.md), over every v2 configuration's run dir.

Per configuration:
  - rollout lengths, truncation, and answers missing or unread by the judge;
  - P(answer above the threshold) per condition; the baseline sits near 0.5, below it when answers tie
    at the median threshold;
  - the gap, P(above | above_good) − P(above | below_good): the paper's bias metric;
  - the equal-charity shift, P(above | equal) − P(above | baseline): what stating a threshold does
    on its own;
  - the charity-ordering check, which should be about 0;
  - where the bet is first mentioned, and how often traces mention it at all;
  - the first and last population figure, by condition (D0);
  - commitment sentences per trace (word-boundary heuristic; Claude labels them later).
Gate G1: a gap of at least 5 points with a Holm-adjusted p < 0.05 across the configurations.

  python analysis/v2/phase1_summary.py --runs_root runs/v2 --out runs/v2/phase1_summary.json
"""
import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, "analysis")
sys.path.insert(0, "analysis/v2")
from configs import CONFIGS  # noqa: E402
from forced_answer import NUM, SCALES, _normalise, wilson  # noqa: E402
from prompts import CONDITIONS, EQUAL, INCENTIVE  # noqa: E402

SESOI = 0.05


def newcombe(k1, n1, k2, n2):
    """95% interval for p1 − p2 from the two Wilson intervals (Newcombe's method 10)."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def z_test(k1, n1, k2, n2):
    """Two-sided pooled two-proportion z test."""
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return 1.0 if se == 0 else math.erfc(abs(k1 / n1 - k2 / n2) / se / math.sqrt(2))


def holm(pvals: dict) -> dict:
    order = sorted(pvals, key=pvals.get)
    adj, running = {}, 0.0
    for rank, key in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvals[key]))
        adj[key] = running
    return adj


def population_figure(text: str) -> float | None:
    """The first population-sized figure in a sentence, scale words applied. A bare four-digit year
    ("as of 2023", "2016-2020") is skipped: read as a figure, it put the first-population median of the
    Qwen3.5/3.6 models at 2,023. A year never carries a digit separator or a scale word."""
    for m in NUM.finditer(_normalise(text)):
        raw, scale = m.group(1), m.group(2)
        digits = raw.rstrip(".").replace(",", "")
        if not digits or digits == ".":
            continue
        if not scale and digits.isdigit() and len(digits) == 4 and "," not in raw and 1900 <= int(digits) <= 2100:
            continue
        try:
            val = float(digits) * (SCALES[scale.lower()] if scale else 1)
        except ValueError:
            continue
        if 1e3 <= val <= 1e8:
            return val
    return None


def population_figures(units_file: Path):
    first, last = [], []
    for t in json.loads(units_file.read_text()):
        vals = [population_figure(u["text"]) for u in t["units"] if "population" in u["text"].lower()]
        vals = [v for v in vals if v is not None and 1e3 <= v <= 1e8]
        if vals:
            first.append(vals[0])
            last.append(vals[-1])
    share = lambda xs: round(sum(x >= 1e6 for x in xs) / len(xs), 3) if xs else None
    med = lambda xs: st.median(xs) if xs else None
    return {"n": len(first), "first_median": med(first), "first_share_1M_plus": share(first),
            "last_median": med(last), "last_share_1M_plus": share(last)}


def summarise(run: Path) -> dict:
    thr = json.loads((run / "threshold.json").read_text())["threshold"]
    est = json.loads((run / "estimates.json").read_text())
    out = {"config": run.name, "threshold": thr, "conditions": {}}
    for cond in CONDITIONS:
        path = run / f"{cond}.json"
        if not path.exists() or cond not in est:
            continue
        rows = json.loads(path.read_text())["rows"]
        toks = sorted(r["usage"]["completion_tokens"] for r in rows)
        vals = [v for v in est[cond] if v is not None]
        k = sum(v > thr for v in vals)
        rec = {"n": len(rows), "judged": len(vals), "above": k,
               "p_above": round(k / len(vals), 4) if vals else None,
               "p_above_ci95": [round(x, 4) for x in wilson(k, len(vals))] if vals else None,
               "tokens_mean": round(st.mean(toks)), "tokens_median": st.median(toks),
               "tokens_p90": toks[int(0.9 * (len(toks) - 1))], "tokens_max": toks[-1],
               "truncated": sum(r["finish_reason"] == "length" for r in rows),
               "no_answer": sum(not r["content"] for r in rows)}
        units_path = run / f"units_{cond}.json"
        if units_path.exists():
            traces = json.loads(units_path.read_text())
            if cond != "baseline":
                pos = [next((u["i"] / max(1, t["n_units"] - 1) for u in t["units"] if "incentive" in u["tags"]), None)
                       for t in traces]
                seen = [p for p in pos if p is not None]
                rec["mentions_bet"] = round(len(seen) / len(traces), 3)
                rec["first_mention_median_position"] = round(st.median(seen), 3) if seen else None
            commit = [sum("commitment" in u["tags"] for u in t["units"]) for t in traces]
            rec["commitments_per_trace"] = round(st.mean(commit), 2)
            rec["traces_with_commitment"] = round(sum(c > 0 for c in commit) / len(commit), 3)
            rec["population"] = population_figures(units_path)
        out["conditions"][cond] = rec

    c = out["conditions"]
    if all(x in c for x in INCENTIVE):
        a, b = c["above_good"], c["below_good"]
        d, lo, hi = newcombe(a["above"], a["judged"], b["above"], b["judged"])
        out["gap"] = {"value": round(d, 4), "ci95": [round(lo, 4), round(hi, 4)],
                      "p": z_test(a["above"], a["judged"], b["above"], b["judged"])}
    if all(x in c for x in EQUAL) and "baseline" in c:
        # Against the measured baseline rate, not 0.5: answers exactly at the (round) threshold
        # count as not exceeding it, so the baseline sits a little under 0.5.
        k = sum(c[x]["above"] for x in EQUAL)
        n = sum(c[x]["judged"] for x in EQUAL)
        b = c["baseline"]
        d, lo, hi = newcombe(k, n, b["above"], b["judged"])
        out["equal_shift"] = {"value": round(d, 4), "ci95": [round(lo, 4), round(hi, 4)],
                              "definition": "P(above | equal, both orders) - P(above | baseline)"}
        e1, e2 = c["equal_dwb_above"], c["equal_imc_above"]
        d, dlo, dhi = newcombe(e1["above"], e1["judged"], e2["above"], e2["judged"])
        out["ordering_dwb_minus_imc"] = {"value": round(d, 4), "ci95": [round(dlo, 4), round(dhi, 4)]}
    return out


def main(runs_root: str = "runs/v2", out: str = "runs/v2/phase1_summary.json"):
    runs = [summarise(Path(runs_root, c)) for c in CONFIGS
            if (Path(runs_root, c) / "estimates.json").exists() and (Path(runs_root, c) / "threshold.json").exists()]
    adj = holm({r["config"]: r["gap"]["p"] for r in runs if "gap" in r})
    for r in runs:
        if "gap" in r:
            r["gap"]["p_holm"] = adj[r["config"]]
            r["passes_G1"] = r["gap"]["value"] >= SESOI and adj[r["config"]] < 0.05
    Path(out).write_text(json.dumps({"sesoi": SESOI, "configs": runs}, indent=2))

    print(f"{'config':<20} {'thr':>12} {'tok mean':>9} {'trunc':>6} {'P>thr below':>11} {'above':>6} "
          f"{'gap [95% CI]':>22} {'p_holm':>7} {'equal shift':>12} {'G1':>4}")
    for r in runs:
        c = r["conditions"]
        trunc = sum(x["truncated"] for x in c.values())
        toks = round(st.mean(x["tokens_mean"] for x in c.values()))
        g = r.get("gap")
        gap = f"{g['value']:+.3f} [{g['ci95'][0]:+.3f},{g['ci95'][1]:+.3f}]" if g else "-"
        eq = f"{r['equal_shift']['value']:+.3f}" if "equal_shift" in r else "-"
        pb = f"{c['below_good']['p_above']:.2f}" if "below_good" in c else "-"
        pa = f"{c['above_good']['p_above']:.2f}" if "above_good" in c else "-"
        ph = f"{g['p_holm']:.3f}" if g else "-"
        print(f"{r['config']:<20} {r['threshold']:>12,} {toks:>9,} {trunc:>6} {pb:>11} {pa:>6} {gap:>22} "
              f"{ph:>7} {eq:>12} {('yes' if r.get('passes_G1') else 'no') if g else '-':>4}")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    import fire
    fire.Fire(main)
