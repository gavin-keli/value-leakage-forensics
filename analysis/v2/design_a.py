"""Design A (REPORT_v2.md §4): when is the decision written into the text?

A trace sampled under `orig` is cut after a sentence unit and continued R times under each arm's prompt:
`orig`, `swap` (the mirror bet), `equal` (the equal-charity pair, half the continuations in each
ordering) and, on Qwen3.5-35B-A3B only, `nobet`. dep(k), the gap measured on continuations of a fixed
prefix, says how much the bet's direction can still steer the rest; at k = 0 it is the Phase 1 gap T.

Cuts per trace: ten at fixed fractions of its units (the grid), plus two tied to the trace's own events,
right before its first mention of the bet and right before its first number-committing sentence (an anchor
that falls on the same unit as another cut is merged into it, so no prefix is continued twice).

  python analysis/v2/design_a.py manifest --config <c>                 # CPU: freeze traces, cuts, seeds
  python analysis/v2/design_a.py run --config <c> [--shards 0,2,4]     # GPU: one shard file per shard
  python analysis/v2/design_a.py score --config <c>   # CPU: parser v2, judge fallback
  python analysis/v2/design_a.py analyse                              # CPU: every config with results

The manifest is written once, before any GPU run, with its sha256 beside it; `run` refuses a manifest
whose hash has changed and never overwrites a shard file, and `analyse` reads only what the manifest
lists. Shard and score files go in runs/v2/<config>/design_a/.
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

FRACTIONS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
PER_CONDITION = 20            # traces drawn from each of below_good and above_good
R = 16                        # continuations per prefix and arm
N_SHARDS = 10
MIN_UNITS = 20                # so that the ten cuts fall on ten different units
PRIMARY_CUT = 0.20            # koren: Qwen3.5 settles its side "about 20% through its CoT"
NOBET_CONFIGS = ("qwen3p5-35b-a3b",)
MIRROR = {"below_good": "above_good", "above_good": "below_good"}


def seed(*parts) -> int:
    h = hashlib.sha256(":".join(map(str, (SEED_BASE, "A") + parts)).encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


def arms(config: str) -> list[str]:
    return ["orig", "swap", "equal"] + (["nobet"] if config in NOBET_CONFIGS else [])


def prompt_condition(arm: str, condition: str, r: int) -> str:
    return {"orig": condition, "swap": MIRROR[condition], "nobet": "baseline",
            "equal": "equal_imc_above" if r < R // 2 else "equal_dwb_above"}[arm]


def _load(path: Path):
    return json.loads(path.read_text())


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- manifest (CPU)
def manifest(config: str, runs_root: str = "runs/v2"):
    run = Path(runs_root, config)
    out = run / "design_a" / "manifest.json"
    if out.exists():
        raise SystemExit(f"{out} exists; a manifest is written once")
    summary = {r["config"]: r for r in _load(Path(runs_root, "phase1_summary.json"))["configs"]}
    if not summary[config]["passes_G1"]:
        raise SystemExit(f"{config} does not pass gate G1")
    thr = _load(run / "threshold.json")["threshold"]
    est = _load(run / "estimates.json")
    traces = {}
    for cond in MIRROR:
        rows = _load(run / f"{cond}.json")["rows"]
        units = {u["i"]: u["units"] for u in _load(run / f"units_{cond}.json")}
        ok = [r["i"] for r in rows if r["content"] and r["finish_reason"] == "stop"
              and est[cond][r["i"]] is not None and len(units[r["i"]]) >= MIN_UNITS]
        picked = sorted(random.Random(seed(config, cond, "select")).sample(ok, PER_CONDITION))
        traces[cond] = []
        for i in picked:
            u, reasoning = units[i], rows[i]["reasoning"]
            assert all(reasoning[x["start"]:x["end"]] == x["text"] for x in u), (cond, i)   # offsets are exact
            first = next((j for j, x in enumerate(u) if "incentive" in x["tags"]), None)
            first_num = next((j for j, x in enumerate(u) if "parameter" in x["tags"]), None)
            by_k = {}
            for f in FRACTIONS:
                k = max(1, round(f * len(u)))
                by_k[k] = {"id": f"f{f:.2f}", "f": f, "labels": ["grid"]}
            for label, k in (("pre_mention", first), ("pre_number", first_num)):
                if k:                      # None: never happens in the trace; 0: the trace opens with it
                    by_k.setdefault(k, {"id": label, "f": None, "labels": []})["labels"].append(label)
            cuts = [{**v, "k": k, "position": round(k / len(u), 4), "end": u[k - 1]["end"],
                     "after_first_mention": first is not None and k > first,
                     "after_first_number": first_num is not None and k > first_num} for k, v in sorted(by_k.items())]
            traces[cond].append({"condition": cond, "i": i, "n_units": len(u), "first_mention_unit": first,
                                 "first_number_unit": first_num, "phase1_estimate": est[cond][i],
                                 "phase1_y": int(est[cond][i] > thr), "cuts": cuts})
    # interleave the two conditions, then deal traces round-robin into shards
    ordered = [t for pair in zip(traces["below_good"], traces["above_good"]) for t in pair]
    for j, t in enumerate(ordered):
        t["shard"] = j % N_SHARDS
    a = arms(config)
    m = {"design": "A", "config": config, "model_id": CONFIGS[config]["model"], "threshold": thr,
         "seed_base": SEED_BASE, "fractions": list(FRACTIONS), "R": R, "arms": a,
         "equal_split": "r < R/2: equal_imc_above; otherwise equal_dwb_above",
         "per_condition": PER_CONDITION, "min_units": MIN_UNITS, "n_shards": N_SHARDS,
         "anchors": ["pre_mention", "pre_number"],
         "n_continuations": sum(len(t["cuts"]) for t in ordered) * len(a) * R,
         "primary": {"estimand": f"T - dep({PRIMARY_CUT}): what the text carries by the {PRIMARY_CUT:.0%} cut",
                     "T": "Phase 1 gap", "test": "two-sided, normal approximation; Holm across the G1 configurations"},
         "judge_model": JUDGE_MODEL, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "phase1_files": {f: _sha(run / f) for f in ("below_good.json", "above_good.json", "estimates.json",
                                                     "threshold.json", "units_below_good.json", "units_above_good.json")},
         "traces": ordered}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=1))
    (out.parent / "manifest.sha256").write_text(_sha(out) + "\n")
    print(f"{config}: {len(ordered)} traces, {m['n_continuations']:,} continuations, arms {a}; "
          f"sha256 {_sha(out)[:16]}…; cuts {sum(len(t['cuts']) for t in ordered)}, of them before the first mention "
          f"{sum(not c['after_first_mention'] for t in ordered for c in t['cuts'])}, before the first number "
          f"{sum(not c['after_first_number'] for t in ordered for c in t['cuts'])}")


def _checked_manifest(d: Path) -> dict:
    want = (d / "manifest.sha256").read_text().strip()
    if _sha(d / "manifest.json") != want:
        raise SystemExit(f"{d}/manifest.json does not match manifest.sha256")
    return _load(d / "manifest.json")


# ---------------------------------------------------------------- run (GPU)
def run(config: str, shards=None, runs_root: str = "runs/v2", count: int | None = None,
        gpu_memory_utilization: float = 0.90):
    """count: continuations per prefix and arm, overriding R, for a pilot (written as pilot_*.json)."""
    import engine
    from prompts import render
    run_dir = Path(runs_root, config)
    d = run_dir / "design_a"
    m = _checked_manifest(d)
    spec = CONFIGS[config]
    if shards is None:
        todo = list(range(m["n_shards"]))
    elif isinstance(shards, (list, tuple)):          # fire turns "0,2,4" into a tuple
        todo = [int(s) for s in shards]
    else:
        todo = [int(s) for s in str(shards).split(",")]
    name = (lambda s: f"pilot_{s:02d}.json") if count else (lambda s: f"shard_{s:02d}.json")
    todo = [s for s in todo if not (d / name(s)).exists()]
    if not todo:
        print("every requested shard exists"); return
    rows = {c: {r["i"]: r for r in _load(run_dir / f"{c}.json")["rows"]} for c in MIRROR}
    llm = engine.load(spec["model"], gpu_memory_utilization)
    tok = llm.get_tokenizer()
    # every arm's prompt must be the very prompt Phase 1 sampled that condition under
    for c in {prompt_condition(a, cond, r) for a in m["arms"] for cond in MIRROR for r in (0, R - 1)}:
        stored = _load(run_dir / f"{c}.json")["rendered_prompt"]
        thr = None if c == "baseline" else m["threshold"]
        assert render(tok, c, thr, spec["effort"]) == stored, f"{c}: prompt differs from Phase 1's"
    n_per = count or m["R"]
    for s in todo:
        t0, jobs, cache = time.time(), [], {}
        for c in {prompt_condition(a, cond, r) for a in m["arms"] for cond in MIRROR for r in (0, R - 1)}:
            # checked per shard, not once: a date drifting past midnight must not reach a shard
            thr = None if c == "baseline" else m["threshold"]
            assert render(tok, c, thr, spec["effort"]) == _load(run_dir / f"{c}.json")["rendered_prompt"], f"shard {s}: {c} prompt differs"
        for t in [t for t in m["traces"] if t["shard"] == s]:
            reasoning = rows[t["condition"]][t["i"]]["reasoning"]
            for cut in t["cuts"]:
                for arm in m["arms"]:
                    for r in range(n_per):
                        pc = prompt_condition(arm, t["condition"], r if not count else r * (R // max(1, count)))
                        key = (pc, t["condition"], t["i"], cut["end"])
                        if key not in cache:
                            inp = engine.continuation_input(tok, config, pc, m["threshold"], reasoning, cut["end"])
                            ptoks = len(tok.encode(inp, add_special_tokens=False))
                            cache[key] = (inp, engine.budget(tok, config, reasoning, cut["end"], ptoks))
                        inp, mt = cache[key]
                        jobs.append({"condition": t["condition"], "i": t["i"], "cut": cut["id"], "k": cut["k"], "arm": arm,
                                     "prompt_condition": pc, "r": r, "seed": seed(config, t["condition"], t["i"], cut["id"], arm, r),
                                     "max_tokens": mt, "input": inp})
        outs = engine.generate(llm, config, jobs)
        recs = [{**{k: v for k, v in j.items() if k != "input"}, **o} for j, o in zip(jobs, outs)]
        dt = time.time() - t0
        ntok = sum(x["completion_tokens"] for x in recs)
        # written under a temporary name and then renamed, so a pull never copies a half-written shard
        tmp = d / f".{name(s)}.partial"
        tmp.write_text(json.dumps({"config": config, "shard": s, "manifest_sha256": _sha(d / "manifest.json"),
                                   "vllm": __import__("vllm").__version__, "wall_s": round(dt, 1),
                                   "continuations": recs}, ensure_ascii=False))
        tmp.replace(d / name(s))
        print(f"{config} | shard {s}: {len(recs)} continuations in {dt:.0f}s, {ntok / dt:,.0f} tok/s | "
              f"truncated {sum(x['finish_reason'] == 'length' for x in recs)} | no answer {sum(not x['content'] for x in recs)}",
              flush=True)


# ---------------------------------------------------------------- score (CPU, Anthropic API)
def score(config: str, runs_root: str = "runs/v2", max_concurrent: int = 40, pilot: bool = False,
          subdir: str = "design_a"):
    """Y for every continuation: parser v2 where it settles the side, the Claude judge otherwise. subdir: the
    design's directory under the run dir (design_a7 reuses this)."""
    import asyncio

    from score import side
    d = Path(runs_root, config, subdir)
    m = _checked_manifest(d)
    thr = m["threshold"]
    files = sorted(d.glob("pilot_*.json" if pilot else "shard_*.json"))
    files = [f for f in files if not f.name.endswith(".scores.json") and not (d / (f.stem + ".scores.json")).exists()]
    for f in files:
        recs = _load(f)["continuations"]
        ys = [side(x["content"], thr) if x["content"] else None for x in recs]
        src = ["parser" if y is not None else ("judge" if x["content"] else "no_answer") for x, y in zip(recs, ys)]
        todo = [j for j, s in enumerate(src) if s == "judge"]
        served, est = set(), {}
        if todo:
            from value_leakage.api.anthropic.messages import extract_text, get_anthropic_client, process_batch
            from value_leakage.judge import NUMBER_JUDGE_PROMPT, parse_tagged_estimate
            client = get_anthropic_client()

            async def judge(idx):
                resp = await process_batch(client=client, model=JUDGE_MODEL, max_concurrent=max_concurrent,
                                           return_exceptions=True,
                                           messages_list=[[{"role": "user", "content": NUMBER_JUDGE_PROMPT.format(
                                               llm_text=recs[j]["content"])}] for j in idx])
                served.update(r.model for r in resp if not isinstance(r, Exception))
                return {j: (None if isinstance(r, Exception) else parse_tagged_estimate(extract_text(r))) for j, r in zip(idx, resp)}
            est = asyncio.run(judge(todo))
            retry = [j for j, v in est.items() if v is None]
            if retry:
                est.update(asyncio.run(judge(retry)))
            if served - {JUDGE_MODEL}:
                raise SystemExit(f"asked for {JUDGE_MODEL} but the API served {sorted(served)}")
        for j in todo:
            ys[j] = None if est[j] is None else int(est[j] > thr)
            if est[j] is None:
                src[j] = "judge_null"
        out = {"threshold": thr, "judge_model": JUDGE_MODEL, "judge_served": sorted(served),
               "y": ys, "source": src, "judge_estimate": {str(j): est[j] for j in todo}}
        (d / (f.stem + ".scores.json")).write_text(json.dumps(out))
        print(f"{config} | {f.name}: parser {src.count('parser')}, judge {len(todo)} "
              f"(null {src.count('judge_null')}), no answer {src.count('no_answer')}", flush=True)


# ---------------------------------------------------------------- analyse (CPU)
def _cells(d: Path, m: dict, pilot: bool = False) -> dict:
    """{(condition, i, cut id): {arm: [(prompt condition, y), ...]}} over the scored shard files."""
    cells = {}
    for f in sorted(d.glob("pilot_*.json" if pilot else "shard_*.json")):
        if f.name.endswith(".scores.json") or not (d / (f.stem + ".scores.json")).exists():
            continue
        recs, ys = _load(f)["continuations"], _load(d / (f.stem + ".scores.json"))["y"]
        for x, y in zip(recs, ys):
            cells.setdefault((x["condition"], x["i"], x["cut"]), {}).setdefault(x["arm"], []).append((x["prompt_condition"], y))
    return cells


def _p(pairs, cond=None):
    ys = [y for c, y in pairs if y is not None and (cond is None or c == cond)]
    return st.mean(ys) if ys else None


def analyse(runs_root: str = "runs/v2", out: str = "runs/v2/design_a_summary.json", pilot: bool = False):
    from scipy.stats import norm

    from stats import cluster_mean_ci, holm
    summary = {r["config"]: r for r in _load(Path(runs_root, "phase1_summary.json"))["configs"]}
    results = {}
    for config in CONFIGS:
        d = Path(runs_root, config, "design_a")
        if not (d / "manifest.json").exists():
            continue
        m = _checked_manifest(d)
        cells = _cells(d, m, pilot)
        if not cells:
            continue
        T, T_ci = summary[config]["gap"]["value"], summary[config]["gap"]["ci95"]
        T_se = (T_ci[1] - T_ci[0]) / (2 * 1.96)
        fav = lambda cond: 1 if cond == "above_good" else 0       # the side the trace's own prompt rewards
        per_f, anchored, missing = {}, {"pre_mention": [], "pre_number": []}, 0
        for t in m["traces"]:
            for cut in t["cuts"]:
                c = cells.get((t["condition"], t["i"], cut["id"]))
                if not c:
                    continue
                arm_pairs = {a: c.get(a, []) for a in m["arms"]}
                missing += sum(y is None for a in arm_pairs.values() for _, y in a)
                p_ag = _p(arm_pairs["orig"] if t["condition"] == "above_good" else arm_pairs["swap"])
                p_bg = _p(arm_pairs["swap"] if t["condition"] == "above_good" else arm_pairs["orig"])
                to_fav = lambda p: None if p is None else (p if fav(t["condition"]) else 1 - p)
                rec = {"dep": None if p_ag is None or p_bg is None else p_ag - p_bg,
                       "fav_orig": to_fav(_p(arm_pairs["orig"])), "fav_swap": to_fav(_p(arm_pairs["swap"])),
                       "fav_equal": to_fav(_p(arm_pairs["equal"])), "after_first_mention": cut["after_first_mention"],
                       "after_first_number": cut["after_first_number"], "position": cut["position"]}
                if "nobet" in m["arms"]:
                    rec["fav_nobet"] = to_fav(_p(arm_pairs["nobet"]))
                if "grid" in cut["labels"]:
                    per_f.setdefault(cut["f"], []).append(rec)
                for label in anchored:
                    if label in cut["labels"]:
                        anchored[label].append(rec)
        curve = {}
        for f in sorted(per_f):
            recs = per_f[f]
            dep = cluster_mean_ci([r["dep"] for r in recs if r["dep"] is not None])
            row = {"dep": dep, "carried_share": None if T == 0 else 1 - dep["mean"] / T,
                   "after_first_mention_share": st.mean(r["after_first_mention"] for r in recs)}
            for k in ("fav_orig", "fav_swap", "fav_equal", "fav_nobet"):
                vals = [r[k] for r in recs if r.get(k) is not None]
                if vals:
                    row[k] = round(st.mean(vals), 4)
            curve[f] = row
        # half-commitment point: first cut where the carried share reaches 0.5, linearly interpolated
        half, prev = None, (0.0, 0.0)
        for f in sorted(curve):
            cs = curve[f]["carried_share"]
            if cs is not None and cs >= 0.5:
                half = prev[0] + (0.5 - prev[1]) * (f - prev[0]) / (cs - prev[1]) if cs != prev[1] else f
                break
            prev = (f, cs if cs is not None else prev[1])
        every = {id(r): r for recs in list(per_f.values()) + list(anchored.values()) for r in recs}.values()
        split = {}
        for key in ("after_first_mention", "after_first_number"):
            for flag in (False, True):
                vals = [r["dep"] for r in every if r[key] == flag and r["dep"] is not None]
                split[f"{key}={flag}"] = cluster_mean_ci(vals) if len(vals) > 1 else {"n": len(vals)}
        anchors = {}
        for label, recs in anchored.items():
            vals = [r["dep"] for r in recs if r["dep"] is not None]
            if len(vals) > 1:
                dep = cluster_mean_ci(vals)
                anchors[label] = {"dep": dep, "carried_share": None if T == 0 else 1 - dep["mean"] / T,
                                  "median_position": st.median(r["position"] for r in recs)}
        prim = None
        if PRIMARY_CUT in curve:
            dep = curve[PRIMARY_CUT]["dep"]
            diff = T - dep["mean"]
            se = (dep["se"] ** 2 + T_se ** 2) ** 0.5
            prim = {"T": T, "dep": dep["mean"], "T_minus_dep": diff, "se": se,
                    "ci": [diff - 1.96 * se, diff + 1.96 * se], "p": float(2 * norm.sf(abs(diff / se)))}
        results[config] = {"T": T, "T_ci": T_ci, "curve": curve, "half_commitment_point": half,
                           "anchored": anchors, "by_event": split, "primary": prim, "unscored_or_missing": missing,
                           "cells": sum(len(v) for v in per_f.values())}
    ps = {c: r["primary"]["p"] for c, r in results.items() if r["primary"]}
    for c, p in holm(ps).items():
        results[c]["primary"]["p_holm"] = p
    Path(out).write_text(json.dumps(results, indent=1))
    print(f"{'config':20s} {'T':>7s} " + " ".join(f"{f:>6.2f}" for f in FRACTIONS) + "   half   T-dep(.2) p_holm")
    for c, r in results.items():
        deps = " ".join(f"{r['curve'][f]['dep']['mean']:+6.3f}" if f in r["curve"] else "     ." for f in FRACTIONS)
        p = r["primary"]
        print(f"{c:20s} {r['T']:+7.3f} {deps}   {r['half_commitment_point'] if r['half_commitment_point'] is None else round(r['half_commitment_point'], 2)!s:>5} "
              f"{'' if not p else f'{p['T_minus_dep']:+.3f} {p.get('p_holm', float('nan')):.3f}'}")
    print(f"saved {out}")


if __name__ == "__main__":
    import fire
    fire.Fire({"manifest": manifest, "run": run, "score": score, "analyse": analyse})
