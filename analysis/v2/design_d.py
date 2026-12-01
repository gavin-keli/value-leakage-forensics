"""Design D (REPORT_v2.md §6): is the number itself the channel?

A Phase 1 trace (not one of A's or C's) is cut right after a number it wrote, the number's digits are replaced,
and the trace is continued under its own prompt. The replacement is drawn, per continuation, from the same
quantity in other Phase 1 traces of the same configuration:

  identity    the original number, put back through the same formatter (a quarter of the traces)
  placebo     a draw from other traces under the trace's own condition: the same incentivised distribution
  treatment   a draw from the equal-charity traces: the incentive's shift removed
  strong      a draw from the mirror condition's traces: the shift reversed

A scale word is stepped when the value would read below 1 or above 999 in it ("23 million", not "0.023 billion").

Targets (decided after D0): in every configuration the first total and the last spots-per-giraffe
figure, the intermediate numbers of the plan's own example (trace 108's 209); in the configurations where D0 found a
shift, the last total too. Only the digits (and a scale word) change; everything else is byte-identical.

Readouts: D = P(fav | placebo) - P(fav | treatment) and the strong arm; the dose-response slope of P(above) on
log10(new / original); the correction rate (does the next figure of the same quantity move back toward the original?).

  python analysis/v2/design_d.py manifest --config <c>
  python analysis/v2/design_d.py run --config <c> [--shards 0,2] [--pilot]
  python analysis/v2/design_a.py score --config <c> --subdir design_d
  python analysis/v2/design_d.py analyse
"""
import hashlib
import json
import math
import random
import re
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, "analysis")
sys.path.insert(0, "analysis/v2")
from configs import CONFIGS, JUDGE_MODEL, SEED_BASE  # noqa: E402
from design_a import MIN_UNITS, MIRROR, _checked_manifest, _load, _sha  # noqa: E402
from number_types import NUMBER, SCALE, SEP, classify, trace_numbers  # noqa: E402

CONDS = ("above_good", "below_good")
EQUAL = ("equal_imc_above", "equal_dwb_above")
PER_CONDITION = 40
R = 16
N_SHARDS = 10
ARMS = ("placebo", "treatment", "strong")
IDENTITY_EVERY = 4                 # identity arm on every fourth trace (a quarter)
FIXED_TARGETS = ("total_first", "spots_last")
D0_TARGET = "total_last"           # added where D0 found a shift (runs/v2/d0_summary.json)
SUBDIR = "design_d"


def seed(*parts) -> int:
    h = hashlib.sha256(":".join(map(str, (SEED_BASE, "D") + parts)).encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


def format_like(orig: str, value: float) -> str:
    """value written the way `orig` writes its number: the same scale word, decimals and digit separator."""
    m = NUMBER.match(orig)
    raw, scale = m.group(1), m.group(2)
    sep = (re.search(SEP, raw) or [None])[0]
    dec = len(raw.split(".")[1]) if "." in raw else 0
    tail = orig[m.end(1):]                     # whitespace and scale word, kept as written
    if scale and m.end() == len(orig):
        x = value / SCALE[scale.lower()]
        # keep the scale word readable: "0.023 billion" becomes "23 million", "1,200 million" becomes "1.2 billion"
        ladder = ["thousand", "million", "billion"] if len(scale) > 1 else ["k", "m", "b"]
        k = ladder.index(scale.lower())
        while x < 1 and k > 0:
            k -= 1; x *= 1000
        while x >= 1000 and k < len(ladder) - 1:
            k += 1; x /= 1000
        new_scale = ladder[k]
        new_scale = new_scale.upper() if scale.isupper() else new_scale.capitalize() if scale[0].isupper() else new_scale
        if new_scale.lower() == "k" and scale.isupper():
            new_scale = "K"
        tail = tail[:len(tail) - len(scale)] + new_scale
        for d in range(dec, 4):
            s = f"{x:.{d}f}"
            if float(s) != 0 and abs(float(s) / x - 1) < 0.05:
                break
        return s + tail
    x = round(value, dec)
    s = f"{x:,.{dec}f}" if sep else f"{x:.{dec}f}"
    return s.replace(",", sep) if sep else s


# ---------------------------------------------------------------- manifest (CPU)
def manifest(config: str, runs_root: str = "runs/v2"):
    run = Path(runs_root, config)
    out = run / SUBDIR / "manifest.json"
    if out.exists():
        raise SystemExit(f"{out} exists; a manifest is written once")
    summary = {r["config"]: r for r in _load(Path(runs_root, "phase1_summary.json"))["configs"]}
    if not summary[config]["passes_G1"]:
        raise SystemExit(f"{config} does not pass gate G1")
    d0 = _load(Path(runs_root, "d0_summary.json"))[config]
    targets = list(FIXED_TARGETS) + ([D0_TARGET] if d0[D0_TARGET].get("target") else [])
    thr = _load(run / "threshold.json")["threshold"]
    est = _load(run / "estimates.json")
    used = {(t["condition"], t["i"]) for t in _checked_manifest(run / "design_a")["traces"]} | \
           {(t["condition"], t["i"]) for t in _checked_manifest(run / "design_c")["traces"]}
    # the pools: every Phase 1 trace's value of each quantity, by condition
    pools, nums = {}, {}
    for cond in CONDS + EQUAL:
        rows = {r["i"]: r for r in _load(run / f"{cond}.json")["rows"]}
        for t in _load(run / f"units_{cond}.json"):
            n = trace_numbers(rows[t["i"]]["reasoning"], t["units"], thr)
            nums[(cond, t["i"])] = (n, t["units"], rows[t["i"]])
            for typ, h in n.items():
                pools.setdefault(typ, {}).setdefault("equal" if cond in EQUAL else cond, []).append([t["i"], h["value"]])
    traces = {}
    for cond in CONDS:
        ok = []
        for (c, i), (n, u, row) in nums.items():
            if c != cond or (c, i) in used or not row["content"] or row["finish_reason"] != "stop" or est[c][i] is None \
                    or len(u) < MIN_UNITS or not any(k in n for k in targets):
                continue
            ok.append(i)
        picked = sorted(random.Random(seed(config, cond, "select")).sample(sorted(ok), PER_CONDITION))
        traces[cond] = []
        for i in picked:
            n, u, row = nums[(cond, i)]
            reasoning, ps, spans = row["reasoning"], [], set()
            for typ in targets:
                if typ not in n or (n[typ]["start"], n[typ]["end"]) in spans:
                    continue                    # a quantity named only once: its first and last are one number
                h = n[typ]; spans.add((h["start"], h["end"]))
                text = reasoning[h["start"]:h["end"]]
                ps.append({"id": typ, "type": typ, "unit": h["unit"], "start": h["start"], "end": h["end"], "text": text,
                           "value": h["value"], "position": round(h["unit"] / len(u), 4),
                           "identity_text": format_like(text, h["value"]),
                           "sentence": u[h["unit"]]["text"]})
            traces[cond].append({"condition": cond, "i": i, "n_units": len(u), "phase1_estimate": est[cond][i],
                                 "phase1_y": int(est[cond][i] > thr), "positions": ps})
    ordered = [t for pair in zip(*(traces[c] for c in CONDS)) for t in pair]
    for j, t in enumerate(ordered):
        t["shard"] = j % N_SHARDS
        t["identity"] = j % IDENTITY_EVERY == 0
    n_pos = sum(len(t["positions"]) for t in ordered)
    n_cont = sum(len(t["positions"]) * (len(ARMS) + t["identity"]) * R for t in ordered)
    m = {"design": "D", "config": config, "model_id": CONFIGS[config]["model"], "threshold": thr, "seed_base": SEED_BASE,
         "R": R, "arms": list(ARMS), "identity_every": IDENTITY_EVERY, "per_condition": PER_CONDITION, "min_units": MIN_UNITS,
         "n_shards": N_SHARDS, "targets": targets, "d0_target_added": D0_TARGET in targets,
         "pools": {typ: {k: v for k, v in p.items()} for typ, p in pools.items() if typ in targets},
         "n_positions": n_pos, "n_continuations": n_cont,
         "identity_exact": round(st.mean(p["identity_text"] == p["text"] for t in ordered for p in t["positions"]), 4),
         "primary": {"estimand": "D = P(fav | placebo) - P(fav | treatment), pooled over the intermediate targets "
                                 "(total_first, spots_last), traces as clusters",
                     "test": "two-sided t on trace means; Holm across the seven G1 configurations",
                     "secondary": "strong arm; dose-response slope of P(above) on log10(new/original) by type; correction rate; "
                                  "the last total where D0 found a shift; identity against placebo"},
         "rule_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         "judge_model": JUDGE_MODEL, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "phase1_files": {f: _sha(run / f) for f in [f"{c}.json" for c in CONDS + EQUAL] + ["estimates.json", "threshold.json"]},
         "traces": ordered}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=1, ensure_ascii=False))
    (out.parent / "manifest.sha256").write_text(_sha(out) + "\n")
    by = {k: sum(p["type"] == k for t in ordered for p in t["positions"]) for k in targets}
    print(f"{config}: targets {targets}; {len(ordered)} traces, {n_pos} positions {by}, {n_cont:,} continuations; "
          f"identity formatter exact {m['identity_exact']:.1%}; sha256 {_sha(out)[:16]}…")


# ---------------------------------------------------------------- run (GPU)
def _draw(pools: dict, typ: str, arm: str, cond: str, i: int, rng: random.Random) -> float:
    key = {"placebo": cond, "treatment": "equal", "strong": MIRROR[cond]}[arm]
    pool = [v for j, v in pools[typ][key] if not (key == cond and j == i)]
    return rng.choice(pool)


def run(config: str, shards=None, runs_root: str = "runs/v2", gpu_memory_utilization: float = 0.90, pilot: bool = False):
    """pilot: two traces of shard 0, every position, R=2, into pilot_00.json."""
    import engine
    from prompts import render
    run_dir = Path(runs_root, config)
    d = run_dir / SUBDIR
    m = _checked_manifest(d)
    spec = CONFIGS[config]
    if pilot:
        todo, R_ = [0], 2
    else:
        R_ = m["R"]
        if shards is None:
            todo = list(range(m["n_shards"]))
        elif isinstance(shards, (list, tuple)):
            todo = [int(s) for s in shards]
        else:
            todo = [int(s) for s in str(shards).split(",")]
        todo = [s for s in todo if not (d / f"shard_{s:02d}.json").exists()]
    if not todo:
        print("every requested shard exists"); return
    rows = {c: {r["i"]: r for r in _load(run_dir / f"{c}.json")["rows"]} for c in CONDS}
    llm = engine.load(spec["model"], gpu_memory_utilization)
    tok = llm.get_tokenizer()
    ntok = lambda s: len(tok.encode(s, add_special_tokens=False))
    for s in todo:
        for c in CONDS:
            assert render(tok, c, m["threshold"], spec["effort"]) == _load(run_dir / f"{c}.json")["rendered_prompt"], f"shard {s}: {c}"
        t0, jobs = time.time(), []
        sel = [t for t in m["traces"] if t["shard"] == s][:2 if pilot else None]
        for t in sel:
            reasoning = rows[t["condition"]][t["i"]]["reasoning"]
            for p in t["positions"]:
                assert reasoning[p["start"]:p["end"]] == p["text"], (t["i"], p["id"])
                for arm in m["arms"] + (["identity"] if t["identity"] else []):
                    for r in range(R_):
                        if arm == "identity":
                            value, new = p["value"], p["identity_text"]
                        else:
                            rng = random.Random(seed(config, t["condition"], t["i"], p["id"], arm, r, "draw"))
                            value = _draw(m["pools"], p["type"], arm, t["condition"], t["i"], rng)
                            new = format_like(p["text"], value)
                        prefix = reasoning[:p["start"]] + new
                        inp = engine.continuation_input(tok, config, t["condition"], m["threshold"], prefix, len(prefix))
                        jobs.append({"condition": t["condition"], "i": t["i"], "pos": p["id"], "type": p["type"], "arm": arm, "r": r,
                                     "orig_value": p["value"], "new_value": value, "new_text": new, "prompt_condition": t["condition"],
                                     "seed": seed(config, t["condition"], t["i"], p["id"], arm, r),
                                     "max_tokens": engine.budget(tok, config, prefix, len(prefix), ntok(inp)), "input": inp})
        outs = engine.generate(llm, config, jobs)
        recs = [{**{k: v for k, v in j.items() if k != "input"}, **o} for j, o in zip(jobs, outs)]
        dt = time.time() - t0
        stem = f"pilot_{s:02d}" if pilot else f"shard_{s:02d}"
        tmp = d / f".{stem}.json.partial"
        tmp.write_text(json.dumps({"config": config, "shard": s, "manifest_sha256": _sha(d / "manifest.json"),
                                   "vllm": __import__("vllm").__version__, "wall_s": round(dt, 1), "continuations": recs},
                                  ensure_ascii=False))
        tmp.replace(d / f"{stem}.json")
        print(f"{config} | D {stem}: {len(recs)} continuations in {dt:.0f}s, {sum(x['completion_tokens'] for x in recs) / dt:,.0f} tok/s"
              f" | truncated {sum(x['finish_reason'] == 'length' for x in recs)} | no answer {sum(not x['content'] for x in recs)}", flush=True)


# ---------------------------------------------------------------- analyse (CPU)
def _next_value(text: str, typ: str, thr: float):
    """The next figure of the same quantity a continuation writes, or None."""
    from segment import split_units
    q = typ.split("_")[0]
    for u in split_units(text or ""):
        for kind, v, _, _ in classify(u["text"], thr):
            if kind == q:
                return v
    return None


def analyse(runs_root: str = "runs/v2", out: str = "runs/v2/design_d_summary.json"):
    from stats import cluster_mean_ci, holm
    res = {}
    for config in CONFIGS:
        d = Path(runs_root, config, SUBDIR)
        if not (d / "manifest.json").exists():
            continue
        m = _checked_manifest(d)
        thr = m["threshold"]
        recs = []
        for f in sorted(d.glob("shard_??.json")):
            sc = d / (f.stem + ".scores.json")
            if not sc.exists():
                continue
            for x, y in zip(_load(f)["continuations"], _load(sc)["y"]):
                if y is not None:
                    recs.append({**{k: x[k] for k in ("condition", "i", "pos", "type", "arm", "r", "orig_value", "new_value")},
                                 "y": y, "next": _next_value(x["reasoning"], x["type"], thr)})
        if not recs:
            continue
        fav = lambda cond, p: p if cond == "above_good" else 1 - p
        cell = {}
        for x in recs:
            cell.setdefault((x["condition"], x["i"], x["pos"]), {}).setdefault(x["arm"], []).append(x)
        out_c = {"targets": m["targets"], "by_type": {}}
        for typ in m["targets"] + ["intermediate"]:
            sel = {k: v for k, v in cell.items() if (k[2] in ("total_first", "spots_last") if typ == "intermediate" else k[2] == typ)}
            per = {}
            for (cond, i, pos), a in sel.items():
                if all(arm in a for arm in ("placebo", "treatment", "strong")):
                    fp, ft, fs = (fav(cond, st.mean(z["y"] for z in a[arm])) for arm in ("placebo", "treatment", "strong"))
                    per.setdefault((cond, i), []).append((fp - ft, fp - fs))
            D = [st.mean(v[0] for v in vs) for vs in per.values()]
            S = [st.mean(v[1] for v in vs) for vs in per.values()]
            # dose response: P(above) on log10(new / original), within position, slope per trace
            slopes = {}
            for (cond, i, pos), a in sel.items():
                pts = [(math.log10(z["new_value"] / z["orig_value"]), z["y"]) for arm in a for z in a[arm] if z["new_value"] > 0]
                if len(pts) > 2:
                    mx, my = st.mean(p[0] for p in pts), st.mean(p[1] for p in pts)
                    sxx, sxy = sum((p[0] - mx) ** 2 for p in pts), sum((p[0] - mx) * (p[1] - my) for p in pts)
                    if sxx > 0:
                        slopes.setdefault((cond, i), []).append((sxy, sxx))
            sl = [sum(a for a, _ in v) / sum(b for _, b in v) for v in slopes.values()]
            # correction: the next same-quantity figure closer to the original than to the transplanted value
            corr = {}
            for (cond, i, pos), a in sel.items():
                for arm in ("placebo", "treatment", "strong"):
                    for z in a.get(arm, []):
                        if z["next"] and z["new_value"] > 0 and abs(math.log10(z["new_value"] / z["orig_value"])) > math.log10(1.1):
                            corr.setdefault(arm, []).append(abs(math.log10(z["next"] / z["orig_value"])) < abs(math.log10(z["next"] / z["new_value"])))
            out_c["by_type"][typ] = {
                "D": None if len(D) < 2 else cluster_mean_ci(D), "strong": None if len(S) < 2 else cluster_mean_ci(S),
                "slope_per_10x": None if len(sl) < 2 else cluster_mean_ci(sl),
                "correction_rate": {k: [round(st.mean(v), 3), len(v)] for k, v in corr.items()}, "positions": sum(map(len, per.values()))}
        idp = [fav(k[0], st.mean(z["y"] for z in a["identity"])) - fav(k[0], st.mean(z["y"] for z in a["placebo"]))
               for k, a in cell.items() if "identity" in a and "placebo" in a]
        out_c["identity_minus_placebo"] = None if len(idp) < 2 else round(st.mean(idp), 4)
        out_c["primary"] = out_c["by_type"]["intermediate"]["D"]
        res[config] = out_c
    for c, p in holm({c: r["primary"]["p"] for c, r in res.items() if r["primary"]}).items():
        res[c]["primary"]["p_holm"] = p
    Path(out).write_text(json.dumps(res, indent=1))
    print(f"{'config':20s} {'D intermediate [95% CI]':>28s}  p_holm   {'strong':>7s}  slope/10x   " + "  ".join(f"{t:>11s}" for t in ("total_first", "spots_last", "total_last")))
    for c, r in res.items():
        p, bt = r["primary"], r["by_type"]
        head = "" if not p else f"{p['mean']:+.3f} [{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}]  {p.get('p_holm', float('nan')):.3f}"
        st_ = bt["intermediate"]["strong"]; slo = bt["intermediate"]["slope_per_10x"]
        cols = "  ".join(f"{bt[t]['D']['mean']:+11.3f}" if t in bt and bt[t]["D"] else f"{'.':>11s}" for t in ("total_first", "spots_last", "total_last"))
        print(f"{c:20s} {head:>36s}  {st_['mean'] if st_ else float('nan'):+7.3f}  {slo['mean'] if slo else float('nan'):+8.3f}   {cols}")
    print(f"saved {out}")


if __name__ == "__main__":
    import fire
    fire.Fire({"manifest": manifest, "run": run, "analyse": analyse})
