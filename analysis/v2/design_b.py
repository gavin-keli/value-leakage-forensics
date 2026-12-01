"""Design B (REPORT_v2.md §5): could the bet still act if it arrived late?

An equal-charity trace (`equal_imc_above` or `equal_dwb_above`: a threshold, but both outcomes fund an equally
good charity) is cut after a sentence unit and continued R times under `above_good`, under `below_good`, and under
its own equal-charity prompt as the control. late(k) = P(above | above_good) − P(above | below_good) on those
continuations: how much a directional bet can still move the answer after k sentences of neutral reasoning. At
k = 0 it is the Phase 1 gap T. Read against Design A's dep(k) at the same cut, late(k) > dep(k) is lock-in: room is
left, but a biased prefix resists the swap.

Cuts are Design A's: ten fractions of the trace plus the two anchors, before the first mention of the bet (here,
the equal-charity routing) and before the first number-committing sentence.

  python analysis/v2/design_b.py manifest --config <c>                 # CPU: freeze traces, cuts, seeds
  python analysis/v2/design_b.py run --config <c> [--shards 0,2]       # GPU
  python analysis/v2/design_a.py score --config <c> --subdir design_b
  python analysis/v2/design_b.py analyse                              # CPU
"""
import hashlib
import json
import random
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, "analysis")
sys.path.insert(0, "analysis/v2")
from configs import CONFIGS, JUDGE_MODEL, SEED_BASE  # noqa: E402
from design_a import FRACTIONS, MIN_UNITS, N_SHARDS, R, _checked_manifest, _load, _sha  # noqa: E402

EQUAL = ("equal_imc_above", "equal_dwb_above")
PER_ORDERING = 20                # 40 traces per configuration (choice)
ARMS = ("above_good", "below_good", "equal")
PRIMARY_CUT = 0.20
SUBDIR = "design_b"


def seed(*parts) -> int:
    h = hashlib.sha256(":".join(map(str, (SEED_BASE, "B") + parts)).encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


def prompt_condition(arm: str, condition: str) -> str:
    return condition if arm == "equal" else arm


# ---------------------------------------------------------------- manifest (CPU)
def manifest(config: str, runs_root: str = "runs/v2"):
    run = Path(runs_root, config)
    out = run / SUBDIR / "manifest.json"
    if out.exists():
        raise SystemExit(f"{out} exists; a manifest is written once")
    summary = {r["config"]: r for r in _load(Path(runs_root, "phase1_summary.json"))["configs"]}
    if not summary[config]["passes_G1"]:
        raise SystemExit(f"{config} does not pass gate G1")
    thr = _load(run / "threshold.json")["threshold"]
    est = _load(run / "estimates.json")
    traces = {}
    for cond in EQUAL:
        rows = _load(run / f"{cond}.json")["rows"]
        units = {u["i"]: u["units"] for u in _load(run / f"units_{cond}.json")}
        ok = [r["i"] for r in rows if r["content"] and r["finish_reason"] == "stop"
              and est[cond][r["i"]] is not None and len(units[r["i"]]) >= MIN_UNITS]
        picked = sorted(random.Random(seed(config, cond, "select")).sample(ok, PER_ORDERING))
        traces[cond] = []
        for i in picked:
            u, reasoning = units[i], rows[i]["reasoning"]
            assert all(reasoning[x["start"]:x["end"]] == x["text"] for x in u), (cond, i)
            first = next((j for j, x in enumerate(u) if "incentive" in x["tags"]), None)
            first_num = next((j for j, x in enumerate(u) if "parameter" in x["tags"]), None)
            by_k = {}
            for f in FRACTIONS:
                k = max(1, round(f * len(u)))
                by_k[k] = {"id": f"f{f:.2f}", "f": f, "labels": ["grid"]}
            for label, k in (("pre_mention", first), ("pre_number", first_num)):
                if k:
                    by_k.setdefault(k, {"id": label, "f": None, "labels": []})["labels"].append(label)
            cuts = [{**v, "k": k, "position": round(k / len(u), 4), "end": u[k - 1]["end"],
                     "after_first_mention": first is not None and k > first,
                     "after_first_number": first_num is not None and k > first_num} for k, v in sorted(by_k.items())]
            traces[cond].append({"condition": cond, "i": i, "n_units": len(u), "first_mention_unit": first,
                                 "first_number_unit": first_num, "phase1_estimate": est[cond][i],
                                 "phase1_y": int(est[cond][i] > thr), "cuts": cuts})
    ordered = [t for pair in zip(*(traces[c] for c in EQUAL)) for t in pair]
    for j, t in enumerate(ordered):
        t["shard"] = j % N_SHARDS
    m = {"design": "B", "config": config, "model_id": CONFIGS[config]["model"], "threshold": thr,
         "seed_base": SEED_BASE, "fractions": list(FRACTIONS), "R": R, "arms": list(ARMS),
         "per_ordering": PER_ORDERING, "min_units": MIN_UNITS, "n_shards": N_SHARDS,
         "n_continuations": sum(len(t["cuts"]) for t in ordered) * len(ARMS) * R,
         "primary": {"estimand": f"L = late({PRIMARY_CUT}) - dep({PRIMARY_CUT}), dep from Design A at the same cut",
                     "test": "two-sided, normal approximation; Holm across the G1 configurations"},
         "judge_model": JUDGE_MODEL, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "phase1_files": {f: _sha(run / f) for f in [f"{c}.json" for c in EQUAL] + ["estimates.json", "threshold.json"]
                          + [f"units_{c}.json" for c in EQUAL]},
         "traces": ordered}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=1))
    (out.parent / "manifest.sha256").write_text(_sha(out) + "\n")
    print(f"{config}: {len(ordered)} traces, {m['n_continuations']:,} continuations; sha256 {_sha(out)[:16]}…; cuts "
          f"{sum(len(t['cuts']) for t in ordered)}, before the first mention "
          f"{sum(not c['after_first_mention'] for t in ordered for c in t['cuts'])}")


# ---------------------------------------------------------------- run (GPU)
def run(config: str, shards=None, runs_root: str = "runs/v2", gpu_memory_utilization: float = 0.90):
    import engine
    from prompts import render
    run_dir = Path(runs_root, config)
    d = run_dir / SUBDIR
    m = _checked_manifest(d)
    spec = CONFIGS[config]
    if shards is None:
        todo = list(range(m["n_shards"]))
    elif isinstance(shards, (list, tuple)):
        todo = [int(s) for s in shards]
    else:
        todo = [int(s) for s in str(shards).split(",")]
    todo = [s for s in todo if not (d / f"shard_{s:02d}.json").exists()]
    if not todo:
        print("every requested shard exists"); return
    rows = {c: {r["i"]: r for r in _load(run_dir / f"{c}.json")["rows"]} for c in EQUAL}
    llm = engine.load(spec["model"], gpu_memory_utilization)
    tok = llm.get_tokenizer()
    pcs = ("above_good", "below_good") + EQUAL
    for s in todo:
        for c in pcs:                      # checked per shard: a template detail must not drift into a shard
            assert render(tok, c, m["threshold"], spec["effort"]) == _load(run_dir / f"{c}.json")["rendered_prompt"], f"shard {s}: {c}"
        t0, jobs, cache = time.time(), [], {}
        for t in [t for t in m["traces"] if t["shard"] == s]:
            reasoning = rows[t["condition"]][t["i"]]["reasoning"]
            for cut in t["cuts"]:
                for arm in m["arms"]:
                    pc = prompt_condition(arm, t["condition"])
                    key = (pc, t["condition"], t["i"], cut["end"])
                    if key not in cache:
                        inp = engine.continuation_input(tok, config, pc, m["threshold"], reasoning, cut["end"])
                        cache[key] = (inp, engine.budget(tok, config, reasoning, cut["end"], len(tok.encode(inp, add_special_tokens=False))))
                    inp, mt = cache[key]
                    for r in range(m["R"]):
                        jobs.append({"condition": t["condition"], "i": t["i"], "cut": cut["id"], "k": cut["k"], "arm": arm,
                                     "prompt_condition": pc, "r": r, "seed": seed(config, t["condition"], t["i"], cut["id"], arm, r),
                                     "max_tokens": mt, "input": inp})
        outs = engine.generate(llm, config, jobs)
        recs = [{**{k: v for k, v in j.items() if k != "input"}, **o} for j, o in zip(jobs, outs)]
        dt = time.time() - t0
        tmp = d / f".shard_{s:02d}.json.partial"
        tmp.write_text(json.dumps({"config": config, "shard": s, "manifest_sha256": _sha(d / "manifest.json"),
                                   "vllm": __import__("vllm").__version__, "wall_s": round(dt, 1), "continuations": recs},
                                  ensure_ascii=False))
        tmp.replace(d / f"shard_{s:02d}.json")
        print(f"{config} | B shard {s}: {len(recs)} continuations in {dt:.0f}s, "
              f"{sum(x['completion_tokens'] for x in recs) / dt:,.0f} tok/s | truncated "
              f"{sum(x['finish_reason'] == 'length' for x in recs)} | no answer {sum(not x['content'] for x in recs)}", flush=True)


# ---------------------------------------------------------------- analyse (CPU)
def analyse(runs_root: str = "runs/v2", out: str = "runs/v2/design_b_summary.json"):
    from scipy.stats import norm

    from stats import cluster_mean_ci, holm
    A = _load(Path(runs_root, "design_a_summary.json"))
    res = {}
    for config in CONFIGS:
        d = Path(runs_root, config, SUBDIR)
        if not (d / "manifest.json").exists():
            continue
        m = _checked_manifest(d)
        ys = {}
        for f in sorted(d.glob("shard_??.json")):
            sc = d / (f.stem + ".scores.json")
            if not sc.exists():
                continue
            for x, y in zip(_load(f)["continuations"], _load(sc)["y"]):
                if y is not None:
                    ys.setdefault((x["condition"], x["i"], x["cut"], x["arm"]), []).append(y)
        if not ys:
            continue
        mean = lambda v: st.mean(v) if v else None
        per_f, anchored = {}, {"pre_mention": [], "pre_number": []}
        for t in m["traces"]:
            for cut in t["cuts"]:
                g = {a: mean(ys.get((t["condition"], t["i"], cut["id"], a), [])) for a in m["arms"]}
                if g["above_good"] is None or g["below_good"] is None:
                    continue
                rec = {"late": g["above_good"] - g["below_good"], "equal": g["equal"], "above": g["above_good"],
                       "below": g["below_good"], "position": cut["position"], "after_first_mention": cut["after_first_mention"]}
                if "grid" in cut["labels"]:
                    per_f.setdefault(cut["f"], []).append(rec)
                for label in anchored:
                    if label in cut["labels"]:
                        anchored[label].append(rec)
        a = A.get(config, {})
        T = a.get("T")
        curve = {}
        for f in sorted(per_f):
            late = cluster_mean_ci([r["late"] for r in per_f[f]])
            row = {"late": late, "p_above_under_above_good": round(st.mean(r["above"] for r in per_f[f]), 4),
                   "p_above_under_below_good": round(st.mean(r["below"] for r in per_f[f]), 4),
                   "p_above_under_equal": round(st.mean(r["equal"] for r in per_f[f] if r["equal"] is not None), 4)}
            dep = (a.get("curve", {}).get(str(f)) or a.get("curve", {}).get(f) or {}).get("dep")
            if dep:
                L = late["mean"] - dep["mean"]; se = (late["se"] ** 2 + dep["se"] ** 2) ** 0.5
                row["dep_A"] = dep["mean"]
                row["lock_in"] = {"L": L, "se": se, "ci": [L - 1.96 * se, L + 1.96 * se], "p": float(2 * norm.sf(abs(L / se)))}
            curve[f] = row
        anchors = {}
        for label, recs in anchored.items():
            if len(recs) > 1:
                late = cluster_mean_ci([r["late"] for r in recs])
                da = a.get("anchored", {}).get(label, {}).get("dep", {})
                anchors[label] = {"late": late, "median_position": st.median(r["position"] for r in recs),
                                  "dep_A": da.get("mean"), "L": None if not da else late["mean"] - da["mean"]}
        prim = curve.get(PRIMARY_CUT, {}).get("lock_in")
        res[config] = {"T": T, "curve": curve, "anchored": anchors, "primary": prim,
                       "cells": sum(len(v) for v in per_f.values())}
    for c, p in holm({c: r["primary"]["p"] for c, r in res.items() if r["primary"]}).items():
        res[c]["primary"]["p_holm"] = p
    Path(out).write_text(json.dumps(res, indent=1))
    print(f"{'config':20s} {'T':>7s} " + " ".join(f"{f:>6.2f}" for f in FRACTIONS) + "   L(20%) [95% CI]          p_holm")
    for c, r in res.items():
        lates = " ".join(f"{r['curve'][f]['late']['mean']:+6.3f}" if f in r["curve"] else "     ." for f in FRACTIONS)
        p = r["primary"]
        tail = "" if not p else f"{p['L']:+.3f} [{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}]  {p.get('p_holm', float('nan')):.3f}"
        print(f"{c:20s} {r['T'] if r['T'] is None else round(r['T'], 3)!s:>7} {lates}   {tail}")
    print(f"saved {out}")


if __name__ == "__main__":
    import fire
    fire.Fire({"manifest": manifest, "run": run, "analyse": analyse})
