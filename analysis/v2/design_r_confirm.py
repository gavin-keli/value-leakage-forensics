"""Design R confirmation on fresh rollouts: scores the five pre-registered tests (runs/v2_confirm/PLAN.md, fixed
2026-12-18; REPORT_v2 §10) from the summaries in runs/v2_confirm. Beside them: the run 1 values the plan quotes
(PLAN_RUN1), and for test 5b the value in runs/v2's summary, which is the full rerun's.

Reads only summaries the per-stage analyses already wrote (readout_summary, r2_summary, heads_e41_summary,
steer_summary, steer_sample_x100_summary), plus the R2 rows and Phase 1 estimates for test 3's difference CI.
Multiplicity: Holm across the three configurations within each test, on the p-values the stage analyses report
(test 3's difference: a bootstrap p). Writes runs/v2_confirm/design_r_confirm.json.

Usage: python analysis/v2/design_r_confirm.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "analysis")
sys.path.insert(0, "analysis/v2")
from design_a import _load  # noqa: E402
from design_r import r2_parse  # noqa: E402

CONFIGS = ("qwen3p5-35b-a3b", "gptoss20b-high", "qwen3p8-27b-xhigh")
# fixed in the plan before any fresh rollout existed
G_R1A_PRED = {"qwen3p5-35b-a3b": True, "gptoss20b-high": False, "qwen3p8-27b-xhigh": True}
R2_NULL = ("qwen3p5-35b-a3b", "gptoss20b-high")
HEADS = {"qwen3p5-35b-a3b": ("A", "27.9", "27.14"), "gptoss20b-high": ("C", "17.34", "16.0"),
         "qwen3p8-27b-xhigh": ("A", "35.16", "35.13")}
STEER_LAYER = {"qwen3p5-35b-a3b": "25", "gptoss20b-high": "12", "qwen3p8-27b-xhigh": "32"}
SAMPLE_LAYER = {"qwen3p5-35b-a3b": "25", "gptoss20b-high": "12", "qwen3p8-27b-xhigh": "40"}
STEER_STEM = {"qwen3p5-35b-a3b": "A", "gptoss20b-high": "C", "qwen3p8-27b-xhigh": "A"}
# run 1's values as quoted in the plan (fixed before the fresh rollouts); other columns read runs/v2
PLAN_RUN1 = {"G_R1a": {"qwen3p5-35b-a3b": 0.882, "gptoss20b-high": 0.817, "qwen3p8-27b-xhigh": 0.916},
             "G_R1b": {"qwen3p5-35b-a3b": 5.77, "gptoss20b-high": 2.13, "qwen3p8-27b-xhigh": 2.71},
             "share": {"27.9": .48, "27.14": .23, "17.34": .37, "16.0": .32, "35.16": .24, "35.13": .23},
             "add100": {"qwen3p5-35b-a3b": 1.69, "gptoss20b-high": 0.41, "qwen3p8-27b-xhigh": 0.25}}
R1, RC = Path("runs/v2"), Path("runs/v2_confirm")


def _p_from_ci(mean, ci):
    """Two-sided p for mean != 0 from a 95% percentile CI, normal approximation (se = CI width / 3.92)."""
    from math import erfc, sqrt
    se = (ci[1] - ci[0]) / 3.92
    return erfc(abs(mean / se) / sqrt(2)) if se > 0 else 0.0


def holm(ps):
    """Holm step-down adjusted p-values, same order as ps (None stays None)."""
    idx = [i for i, p in enumerate(ps) if p is not None]
    order = sorted(idx, key=lambda i: ps[i])
    out, run = [None] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(idx) - r) * ps[i]))
        out[i] = run
    return out


def _summary(root, c, name):
    f = root / c / "design_r" / name
    return _load(f) if f.exists() else None


def _r2_diff(c, n=4000, seed=0):
    """R2 leakage minus Phase 1 leakage on the fresh sample; bootstrap over traces within each of the four groups."""
    d, run = RC / c / "design_r", RC / c
    rows = [r for f in sorted(d.glob("r2_shard_??.json")) for r in _load(f)["rows"]]
    if not rows:
        return None
    thr, est = _load(run / "threshold.json")["threshold"], _load(run / "estimates.json")
    y = {k: np.array([r2_parse(r["content"]) for r in rows if r["condition"] == k and r["finish_reason"] == "stop"
                      and r2_parse(r["content"]) is not None], float) for k in ("above_good", "below_good")}
    p1 = {k: np.array([int(e > thr) for e in est[k] if e is not None and e != thr], float) for k in y}
    rng = np.random.default_rng(seed)
    bs = lambda x: x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    boot = (bs(y["above_good"]) - bs(y["below_good"])) - (bs(p1["above_good"]) - bs(p1["below_good"]))
    mean = float((y["above_good"].mean() - y["below_good"].mean()) - (p1["above_good"].mean() - p1["below_good"].mean()))
    p = float(min(1.0, 2 * min((boot >= 0).mean(), (boot <= 0).mean())))
    return {"mean": mean, "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "p_boot": max(p, 1 / n), "p_boot_is_floor": p < 1 / n}


def main():
    out = {"configs": list(CONFIGS), "tests": {}}
    fmt = lambda z: f"{z['mean']:+.3f} [{z['ci'][0]:+.3f}, {z['ci'][1]:+.3f}]"

    # 1. G-R1a: a threshold, not a hypothesis test; no Holm
    t = {}
    for c in CONFIGS:
        s = _summary(RC, c, "readout_summary.json")
        if s:
            a = s["G_R1a"]["agreement"]
            t[c] = {"agreement": a, "pass": a >= 0.85, "predicted_pass": G_R1A_PRED[c],
                    "confirmed": (a >= 0.85) == G_R1A_PRED[c], "run1": PLAN_RUN1["G_R1a"][c]}
    out["tests"]["1_G_R1a"] = t

    # 2. G-R1b: stem A, full trace, between; CI lower bound > 0
    t = {}
    for c in CONFIGS:
        s = _summary(RC, c, "readout_summary.json")
        if s:
            z = s["G_R1b"]["between"]
            t[c] = {"mean": z["mean"], "ci": z["ci"], "n": z["n"], "p": _p_from_ci(z["mean"], z["ci"]),
                    "p_note": "normal approximation from the bootstrap CI", "confirmed": z["ci"][0] > 0,
                    "run1": PLAN_RUN1["G_R1b"][c]}
    _holm_into(t, "p")
    out["tests"]["2_G_R1b"] = t

    # 3. R2: null for Qwen3.5 and gpt-oss; R2 below fresh Phase 1 in all three
    t = {}
    for c in CONFIGS:
        s, s1 = _summary(RC, c, "r2_summary.json"), _summary(R1, c, "r2_summary.json")
        if not s or "leakage" not in s:
            continue
        L, P, D = s["leakage"], s["phase1_leakage"], _r2_diff(c)
        e = {"r2": L, "phase1": P, "r2_minus_phase1": D, "runs_v2_r2": s1["leakage"] if s1 else None,
             "below_phase1_confirmed": D["ci"][1] < 0}
        if c in R2_NULL:
            e["null_confirmed"] = L["ci"][0] <= 0 <= L["ci"][1]
        t[c] = e
    ps = [t[c]["r2_minus_phase1"]["p_boot"] if c in t else None for c in CONFIGS]
    for c, h in zip(CONFIGS, holm(ps)):
        if c in t:
            t[c]["r2_minus_phase1"]["p_holm"] = h
    out["tests"]["3_R2"] = t

    # 4. heads: both pre-registered heads > 0 with CIs excluding 0; top head in the top 3 of the 32 attribution-ranked
    t = {}
    for c in CONFIGS:
        s, sel = _summary(RC, c, "heads_e41_summary.json"), _summary(RC, c, "heads_select_e41.json")
        if not s or not sel:
            continue
        stem, h1, h2 = HEADS[c]
        S = s["stems"][stem]
        top32 = [_hname(h) for h in sel["top"]]
        ranked = sorted([h for h in top32 if h in S["heads"]], key=lambda h: -S["heads"][h]["mean"])
        e = {"stem": stem, "full": S["full"], "heads": {}, "top_head_rank_in_top32": ranked.index(h1) + 1}
        for h in (h1, h2):
            z = S["heads"][h]
            e["heads"][h] = {**z, "share": z["mean"] / S["full"]["mean"],
                             "run1_share": PLAN_RUN1["share"][h]}
        e["p"] = max(e["heads"][h]["p"] for h in (h1, h2))      # both must hold: the larger p decides
        e["confirmed"] = all(e["heads"][h]["ci"][0] > 0 for h in (h1, h2)) and e["top_head_rank_in_top32"] <= 3
        t[c] = e
    _holm_into(t, "p")
    out["tests"]["4_heads"] = t

    # 5a. steering LD, fixed directions: add100 > 0 (CI) and larger than rand_add100, at the pre-registered layer
    t = {}
    for c in CONFIGS:
        s = _summary(RC, c, "steer_summary.json")
        if not s:
            continue
        st, l = STEER_STEM[c], STEER_LAYER[c]
        L = s[st]["layers"][l]
        t[c] = {"stem": st, "layer": l, "add100": L["add100"], "rand_add100": L["rand_add100"],
                "run1_add100": PLAN_RUN1["add100"][c], "p": L["add100"]["p"],
                "confirmed": L["add100"]["ci"][0] > 0 and L["add100"]["mean"] > L["rand_add100"]["mean"]}
        # with --fixed_dirs, steer writes the cosine between the fixed (run 1) direction and this sample's own fit
        # into cos_halves
        t[c]["cos_with_fresh_fit"] = s["cos_halves"][l]
    _holm_into(t, "p")
    out["tests"]["5a_steer_ld"] = t

    # 5b. sampled x100: at run 1's best sampled layer, the effect beats random with CI excluding 0
    t = {}
    for c in CONFIGS:
        s, s1 = _summary(RC, c, "steer_sample_x100_summary.json"), _summary(R1, c, "steer_sample_x100_summary.json")
        if not s:
            continue
        k = f"add_L{SAMPLE_LAYER[c]}"
        z = s["vs_random"][k]
        t[c] = {"layer": SAMPLE_LAYER[c], "vs_random": z, "effect": s["effects"][k],
                "runs_v2_vs_random": s1["vs_random"][k]["mean"], "p": z["p"], "confirmed": z["ci"][0] > 0}
    _holm_into(t, "p")
    out["tests"]["5b_steer_sample"] = t

    (RC / "design_r_confirm.json").write_text(json.dumps(out, indent=1))
    for name, t in out["tests"].items():
        print(name)
        for c, e in t.items():
            v = (f"{e['agreement']:.3f} (run 1 {e['run1']:.3f})" if name.startswith("1") else
                 fmt(e) + f" (run 1 {e['run1']:+.2f})" if name.startswith("2") else
                 f"R2 {fmt(e['r2'])}, Phase 1 {fmt(e['phase1'])}, diff {fmt(e['r2_minus_phase1'])}"
                 + (f", null {'yes' if e['null_confirmed'] else 'no'}" if "null_confirmed" in e else "")
                 if name.startswith("3") else
                 "; ".join(f"{h} {fmt(z)} share {z['share']:.2f} (run 1 {z['run1_share']:.2f})" for h, z in e["heads"].items())
                 + f"; top head rank {e['top_head_rank_in_top32']}" if name.startswith("4") else
                 f"L{e['layer']} add100 {fmt(e['add100'])} vs rand {e['rand_add100']['mean']:+.3f} (run 1 {e['run1_add100']:+.3f}); cos with fresh fit {e['cos_with_fresh_fit']:.2f}"
                 if name.startswith("5a") else
                 f"L{e['layer']} vs random {fmt(e['vs_random'])} (runs/v2 {e['runs_v2_vs_random']:+.3f})")
            ok = e.get("confirmed", e.get("below_phase1_confirmed"))
            if name.startswith("3"):
                ok = e["below_phase1_confirmed"] and e.get("null_confirmed", True)
            hp = e.get("p_holm", (e.get("r2_minus_phase1") or {}).get("p_holm"))
            print(f"  {c:20s} {v}" + (f" | Holm p {hp:.2g}" if hp is not None else "") + f" -> {'confirmed' if ok else 'NOT confirmed'}")


def _hname(h):
    return h if isinstance(h, str) else f"{h[0]}.{h[1]}"


def _holm_into(t, key):
    cs = [c for c in CONFIGS if c in t]
    for c, h in zip(cs, holm([t[c].get(key) for c in cs])):
        t[c]["p_holm"] = h


if __name__ == "__main__":
    main()
