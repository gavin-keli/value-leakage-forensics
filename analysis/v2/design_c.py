"""Design C (REPORT_v2.md §6): through which sentences does the bet act?

A Phase 1 trace (not one of Design A's) is kept up to sentence j−1, written under its own prompt `orig`. The
model then writes its own sentence j under one of three prompts, and everything after it under `orig` again:

  control     sentence j under `orig`                                  the model's own alternatives
  treatment   sentence j under `swap`, the mirror bet                  the bet's direction acting on sentence j only
  neutral     sentence j under `equal` (half each ordering, as in A)   no directional incentive on sentence j

C_j = P(favoured side | control) − P(favoured side | treatment), per trace and position, R continuations each.
Each continuation is two requests: stage 1 writes up to SENTENCE_TOKENS under the arm's prompt and keeps its
first unit (segment.split_units, the unit A cuts on); stage 2 continues from the prefix plus that sentence
under `orig`. The prefix ends where A's cuts end, at the end of unit j−1, so the whitespace before sentence j
is the model's too.

Horizon check: for the grid positions and the first number commitment, the first R_HORIZON control and
treatment continuations are cut again h = 1, 2, 4, 8 units after sentence j, the reasoning is closed
(engine.CLOSE) and the answer sampled once. Those answers go to shard_XX_h.json, beside shard_XX.json.

  python analysis/v2/design_c.py manifest --config <c>                       # CPU: freeze traces, positions, seeds
  python analysis/v2/design_c.py run --config <c> [--shards 0,2] [--pilot]   # GPU
  python analysis/v2/design_a.py score --config <c> --subdir design_c   # scores shard_XX and shard_XX_h
  python analysis/v2/design_c.py analyse                                     # CPU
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
from configs import CONFIGS, ENGINE, JUDGE_MODEL, SEED_BASE  # noqa: E402
from design_a import MIN_UNITS, MIRROR, _checked_manifest, _load, _sha  # noqa: E402

CONDS = ("above_good", "below_good")
PER_CONDITION = 12
R = 24
N_SHARDS = 12                      # one above_good and one below_good trace per shard
ARMS = ("control", "treatment", "neutral")
SENTENCE_TOKENS = 256
ANSWER_TOKENS = 1536
HORIZONS = (1, 2, 4, 8)
R_HORIZON = 8
HORIZON_ARMS = ("control", "treatment")
MAX_PER_TYPE = {"number": 5, "threshold_comparison": 2, "commitment": 2}
TAG_OF = {"number": "parameter", "threshold_comparison": "threshold_comparison", "commitment": "commitment"}
N_NEUTRAL = 2
GRID = (0.25, 0.50, 0.75, 1.00)    # fractions of the configuration's window
# The window concentrates the grid where Design A found the bias entering the text (its half-commitment point)
WINDOW = {"qwen3p5-35b-a3b": 0.10, "qwen3p6-35b-a3b": 0.10, "qwen3p8-flash-xhigh": 0.10,     # A: 6-7%
          "qwen3p8-27b-xhigh": 0.30, "qwen3p6-27b": 0.30,                                    # A: 17-19%
          "gptoss20b-high": 0.50, "qwen3p8-flash-low": 0.60}                                 # A: 27%, 57%
TYPES = ("first_mention", "number", "threshold_comparison", "commitment", "neutral", "grid")
SUBDIR = "design_c"
DIGIT = re.compile(r"\d")


def seed(*parts) -> int:
    h = hashlib.sha256(":".join(map(str, (SEED_BASE, "C") + parts)).encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


def prompt_condition(arm: str, condition: str, r: int) -> str:
    return {"control": condition, "treatment": MIRROR[condition],
            "neutral": "equal_imc_above" if r < R // 2 else "equal_dwb_above"}[arm]


def positions(u: list[dict], config: str, rng: random.Random) -> dict:
    """{j: labels}: the sentences tested in one trace, fixed by rule before any continuation exists."""
    n, pos = len(u), {}
    add = lambda j, label: pos.setdefault(j, []).append(label)
    with_tag = lambda tag: [j for j, x in enumerate(u) if tag in x["tags"]]
    first = next(iter(with_tag("incentive")), None)
    if first is not None:
        add(first, "first_mention")
    for label, k in MAX_PER_TYPE.items():
        js = with_tag(TAG_OF[label])
        if js:                                   # the first one, and the rest drawn at random
            for j in [js[0]] + sorted(rng.sample(js[1:], min(k - 1, len(js) - 1))):
                add(j, label)
    for g in GRID:
        add(min(n - 1, max(1, round(g * WINDOW[config] * n))), "grid")
    # matched neutral sentences: untagged, no digit, the nearest to a randomly chosen tested position
    neutral_ok = [j for j, x in enumerate(u) if not x["tags"] and not DIGIT.search(x["text"]) and len(x["text"]) >= 20]
    for a in rng.sample(sorted(pos), min(N_NEUTRAL, len(pos))):
        cands = [j for j in neutral_ok if j not in pos]
        if cands:
            add(min(cands, key=lambda j: (abs(j - a), j)), "neutral")
    return pos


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
    in_a = {(t["condition"], t["i"]) for t in _checked_manifest(run / "design_a")["traces"]}
    traces = {}
    for cond in CONDS:
        rows = _load(run / f"{cond}.json")["rows"]
        units = {u["i"]: u["units"] for u in _load(run / f"units_{cond}.json")}
        ok = [r["i"] for r in rows if r["content"] and r["finish_reason"] == "stop" and est[cond][r["i"]] is not None
              and len(units[r["i"]]) >= MIN_UNITS and (cond, r["i"]) not in in_a]
        picked = sorted(random.Random(seed(config, cond, "select")).sample(ok, PER_CONDITION))
        traces[cond] = []
        for i in picked:
            u, reasoning = units[i], rows[i]["reasoning"]
            assert all(reasoning[x["start"]:x["end"]] == x["text"] for x in u), (cond, i)
            first = next((j for j, x in enumerate(u) if "incentive" in x["tags"]), None)
            first_num = next((j for j, x in enumerate(u) if "parameter" in x["tags"]), None)
            pos = positions(u, config, random.Random(seed(config, cond, i, "positions")))
            ps = []
            for j, labels in sorted(pos.items()):
                ps.append({"id": f"j{j}", "j": j, "labels": sorted(set(labels)), "position": round(j / len(u), 4),
                           "prefix_end": u[j - 1]["end"] if j else 0, "orig_text": u[j]["text"],
                           "relative_to_first_mention": None if first is None else ("before" if j < first else "at" if j == first else "after"),
                           "horizon": "grid" in labels or j == first_num})
            traces[cond].append({"condition": cond, "i": i, "n_units": len(u), "first_mention_unit": first,
                                 "first_number_unit": first_num, "phase1_estimate": est[cond][i],
                                 "phase1_y": int(est[cond][i] > thr), "positions": ps})
    ordered = [t for pair in zip(*(traces[c] for c in CONDS)) for t in pair]
    for j, t in enumerate(ordered):
        t["shard"] = j // 2
    n_pos = sum(len(t["positions"]) for t in ordered)
    n_hpos = sum(p["horizon"] for t in ordered for p in t["positions"])
    m = {"design": "C", "config": config, "model_id": CONFIGS[config]["model"], "threshold": thr, "seed_base": SEED_BASE,
         "R": R, "arms": list(ARMS), "per_condition": PER_CONDITION, "min_units": MIN_UNITS, "n_shards": N_SHARDS,
         "sentence_tokens": SENTENCE_TOKENS, "answer_tokens": ANSWER_TOKENS, "window": WINDOW[config], "grid": list(GRID),
         "max_per_type": MAX_PER_TYPE, "n_neutral": N_NEUTRAL,
         "horizon": {"h": list(HORIZONS), "R": R_HORIZON, "arms": list(HORIZON_ARMS), "positions": "grid + first number commitment"},
         "n_positions": n_pos, "n_continuations": n_pos * len(ARMS) * R,
         "n_horizon_answers": n_hpos * len(HORIZON_ARMS) * R_HORIZON * len(HORIZONS),
         "primary": {"estimand": "C_number = mean over traces of the trace's mean C_j over its number-committing sentences, "
                                 "C_j = P(fav | control) - P(fav | treatment)",
                     "test": "two-sided t on trace means; Holm across the seven G1 configurations",
                     "secondary": "C by position type and by place relative to the first mention; C_number - C_neutral "
                                  "(paired by trace); neutral arm; split-half noise floor of the control arm; horizon curve"},
         "rule_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         "design_a_manifest_sha256": _sha(run / "design_a" / "manifest.json"),
         "judge_model": JUDGE_MODEL, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "phase1_files": {f: _sha(run / f) for f in [f"{c}.json" for c in CONDS] + ["estimates.json", "threshold.json"]
                          + [f"units_{c}.json" for c in CONDS]},
         "traces": ordered}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=1, ensure_ascii=False))
    (out.parent / "manifest.sha256").write_text(_sha(out) + "\n")
    by = {k: sum(k in p["labels"] for t in ordered for p in t["positions"]) for k in TYPES}
    print(f"{config}: {len(ordered)} traces, {n_pos} positions ({n_pos / len(ordered):.1f} per trace; {by}), "
          f"{m['n_continuations']:,} continuations + {m['n_horizon_answers']:,} horizon answers; sha256 {_sha(out)[:16]}…")


# ---------------------------------------------------------------- run (GPU)
def first_unit(family: str, gen: str, finish: str):
    """(sentence, flag): the first unit of a stage-1 generation, with its leading whitespace; flag is None when
    the unit is complete, else why it is not usable."""
    import engine
    from segment import split_units
    cut = engine.end_of_reasoning(family, gen)
    body = gen if cut is None else gen[:cut]
    us = split_units(body)
    if not us:
        return "", "empty"
    complete = len(us) >= 2 or "\n" in body[us[0]["end"]:] or cut is not None or finish == "stop"
    return body[:us[0]["end"]], None if complete else "incomplete"


def run(config: str, shards=None, runs_root: str = "runs/v2", gpu_memory_utilization: float = 0.90, pilot: bool = False):
    """pilot: one trace of shard 0, its first three positions, R=2 and every horizon, into pilot_00*.json."""
    import engine
    from prompts import render
    from segment import split_units
    run_dir = Path(runs_root, config)
    d = run_dir / SUBDIR
    m = _checked_manifest(d)
    if m["rule_sha256"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        print("note: design_c.py has changed since the manifest was written; positions are read from the manifest")
    spec, family = CONFIGS[config], CONFIGS[config]["family"]
    max_len = ENGINE[spec["model"]]["max_model_len"]
    if pilot:
        todo, R_, RH = [0], 2, 2
    else:
        R_, RH = m["R"], m["horizon"]["R"]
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
    pcs = CONDS + ("equal_imc_above", "equal_dwb_above")
    ntok = lambda s: len(tok.encode(s, add_special_tokens=False))
    for s in todo:
        for c in pcs:                      # checked per shard: a template detail must not drift into a shard
            assert render(tok, c, m["threshold"], spec["effort"]) == _load(run_dir / f"{c}.json")["rendered_prompt"], f"shard {s}: {c}"
        t0 = time.time()
        sel = [t for t in m["traces"] if t["shard"] == s][:1 if pilot else None]
        cells = [(t, p) for t in sel for p in t["positions"][:3 if pilot else None]]
        # stage 1: sentence j under the arm's prompt
        jobs = []
        for t, p in cells:
            reasoning = rows[t["condition"]][t["i"]]["reasoning"]
            for arm in m["arms"]:
                for r in range(R_):
                    pc = prompt_condition(arm, t["condition"], r)
                    inp = engine.continuation_input(tok, config, pc, m["threshold"], reasoning, p["prefix_end"])
                    jobs.append({"t": t, "p": p, "arm": arm, "r": r, "prompt_condition": pc, "input": inp,
                                 "max_tokens": max(1, min(m["sentence_tokens"], max_len - ntok(inp) - 1)),
                                 "seed": seed(config, t["condition"], t["i"], p["id"], arm, r, "s1")})
        s1 = engine.generate(llm, config, jobs)
        t1 = time.time()
        # stage 2: everything after sentence j under `orig`
        jobs2, recs = [], []
        for j, o in zip(jobs, s1):
            t, p = j["t"], j["p"]
            sentence, flag = first_unit(family, o["text"], o["finish_reason"])
            prefix = rows[t["condition"]][t["i"]]["reasoning"][:p["prefix_end"]] + sentence
            rec = {"condition": t["condition"], "i": t["i"], "pos": p["id"], "j": p["j"], "labels": p["labels"],
                   "arm": j["arm"], "sentence_prompt_condition": j["prompt_condition"], "prompt_condition": t["condition"],
                   "r": j["r"], "sentence": sentence, "sentence_flag": flag, "s1_text": o["text"],
                   "s1_finish_reason": o["finish_reason"], "s1_tokens": o["completion_tokens"],
                   "s1_ended_reasoning": engine.end_of_reasoning(family, o["text"]) is not None}
            recs.append(rec)
            if flag is None:
                inp = engine.continuation_input(tok, config, t["condition"], m["threshold"], prefix, len(prefix))
                jobs2.append({"rec": rec, "prefix": prefix, "input": inp,
                              "max_tokens": engine.budget(tok, config, prefix, len(prefix), ntok(inp)),
                              "seed": seed(config, t["condition"], t["i"], p["id"], j["arm"], j["r"], "s2")})
        for j, o in zip(jobs2, engine.generate(llm, config, jobs2)):
            j["rec"].update(o)
        for rec in recs:
            if rec["sentence_flag"] is not None:
                rec.update({"text": "", "reasoning": "", "content": "", "finish_reason": None, "stop_reason": None,
                            "prompt_tokens": 0, "completion_tokens": 0})
        t2 = time.time()
        # horizon: cut h units after sentence j, close the reasoning, answer
        jobs3, hrecs = [], []
        for j in jobs2:
            rec = j["rec"]
            p = next(p for t, p in cells if t["condition"] == rec["condition"] and t["i"] == rec["i"] and p["id"] == rec["pos"])
            if not (p["horizon"] and rec["arm"] in HORIZON_ARMS and rec["r"] < RH):
                continue
            cut = engine.end_of_reasoning(family, rec["text"])
            body = rec["text"] if cut is None else rec["text"][:cut]
            us = split_units(body)
            for h in HORIZONS:
                base = {k: rec[k] for k in ("condition", "i", "pos", "j", "labels", "arm", "r")} | {"h": h}
                if len(us) <= h:           # the reasoning ended within h units: the natural answer is the forced one
                    hrecs.append(base | {"natural": True, "content": rec["content"], "text": "", "finish_reason": rec["finish_reason"],
                                         "prompt_tokens": 0, "completion_tokens": 0})
                    continue
                pre = j["prefix"] + body[:us[h - 1]["end"]]
                inp = engine.continuation_input(tok, config, rec["condition"], m["threshold"], pre, len(pre)) + engine.CLOSE[family]
                hb = base | {"natural": False}
                hrecs.append(hb)
                jobs3.append({"hrec": hb, "input": inp, "answer_only": True,
                              "max_tokens": max(1, min(m["answer_tokens"], max_len - ntok(inp) - 1)),
                              "seed": seed(config, rec["condition"], rec["i"], rec["pos"], rec["arm"], rec["r"], f"h{h}")})
        for j, o in zip(jobs3, engine.generate(llm, config, jobs3)):
            j["hrec"].update({k: o[k] for k in ("content", "text", "finish_reason", "prompt_tokens", "completion_tokens")})
        dt = time.time() - t0
        stem = f"pilot_{s:02d}" if pilot else f"shard_{s:02d}"
        meta = {"config": config, "shard": s, "manifest_sha256": _sha(d / "manifest.json"), "vllm": __import__("vllm").__version__,
                "wall_s": {"stage1": round(t1 - t0, 1), "stage2": round(t2 - t1, 1), "horizon": round(time.time() - t2, 1)}}
        for name, data in ((f"{stem}_h", hrecs), (stem, recs)):      # the main file last: its presence marks the shard done
            tmp = d / f".{name}.json.partial"
            tmp.write_text(json.dumps(meta | {"continuations": data}, ensure_ascii=False))
            tmp.replace(d / f"{name}.json")
        flags = [x["sentence_flag"] for x in recs]
        print(f"{config} | C {stem}: {len(recs)} continuations ({sum(f is None for f in flags)} usable; incomplete "
              f"{flags.count('incomplete')}, empty {flags.count('empty')}), {len(jobs3)} horizon answers in {dt:.0f}s "
              f"(stage 1 {t1 - t0:.0f}s, stage 2 {t2 - t1:.0f}s) | stage-2 truncated "
              f"{sum(x['finish_reason'] == 'length' for x in recs)} | no answer {sum(not x['content'] for x in recs)}", flush=True)


# ---------------------------------------------------------------- analyse (CPU)
def _first_number(text: str):
    """Phase 1's D0 measure: the first population-sized figure (1e3-1e8, years skipped)."""
    from phase1_summary import population_figure
    return population_figure(text)


def analyse(runs_root: str = "runs/v2", out: str = "runs/v2/design_c_summary.json"):
    from stats import cluster_mean_ci, holm
    res = {}
    for config in CONFIGS:
        d = Path(runs_root, config, SUBDIR)
        if not (d / "manifest.json").exists():
            continue
        m = _checked_manifest(d)
        ys, hs = {}, {}
        for f in sorted(d.glob("shard_??.json")):
            sc, fh = d / (f.stem + ".scores.json"), d / (f.stem + "_h.json")
            if not sc.exists():
                continue
            for x, y in zip(_load(f)["continuations"], _load(sc)["y"]):
                if x["sentence_flag"] is None and y is not None:
                    ys.setdefault((x["condition"], x["i"], x["pos"], x["arm"]), []).append((x["r"], y))
            sch = d / (fh.stem + ".scores.json")
            if fh.exists() and sch.exists():
                for x, y in zip(_load(fh)["continuations"], _load(sch)["y"]):
                    if y is not None:
                        hs.setdefault((x["condition"], x["i"], x["pos"], x["arm"], x["h"]), []).append((x["r"], y))
        if not ys:
            continue
        fav = lambda cond, p: None if p is None else (p if cond == "above_good" else 1 - p)
        mean = lambda v: st.mean(v) if v else None
        recs = []
        for t in m["traces"]:
            for p in t["positions"]:
                key = (t["condition"], t["i"], p["id"])
                g = {a: [y for _, y in ys.get(key + (a,), [])] for a in m["arms"]}
                if not g["control"] or not g["treatment"]:
                    continue
                ctl = sorted(ys[key + ("control",)])
                half = [y for r, y in ctl if r < m["R"] // 2], [y for r, y in ctl if r >= m["R"] // 2]
                rec = {"trace": (t["condition"], t["i"]), "labels": p["labels"], "position": p["position"],
                       "rel": p["relative_to_first_mention"], "fav_control": fav(t["condition"], mean(g["control"])),
                       "fav_treatment": fav(t["condition"], mean(g["treatment"])), "fav_neutral": fav(t["condition"], mean(g["neutral"]))}
                rec["C"] = rec["fav_control"] - rec["fav_treatment"]
                rec["noise"] = fav(t["condition"], mean(half[0])) - fav(t["condition"], mean(half[1])) if half[0] and half[1] else None
                rec["N"] = None if rec["fav_neutral"] is None else rec["fav_control"] - rec["fav_neutral"]
                recs.append(rec)

        def pooled(sel, k="C"):
            by = {}
            for r in sel:
                if r[k] is not None:
                    by.setdefault(r["trace"], []).append(r[k])
            v = [st.mean(x) for x in by.values()]
            return None if len(v) < 2 else cluster_mean_ci(v) | {"traces": len(v), "positions": sum(map(len, by.values()))}
        by_type = {k: {"C": pooled([r for r in recs if k in r["labels"]]), "N": pooled([r for r in recs if k in r["labels"]], "N"),
                       "noise": pooled([r for r in recs if k in r["labels"]], "noise")} for k in TYPES}
        by_rel = {k: pooled([r for r in recs if r["rel"] == k]) for k in ("before", "at", "after")}
        tr = {}
        for r in recs:
            for k in ("number", "neutral"):
                if k in r["labels"]:
                    tr.setdefault(r["trace"], {}).setdefault(k, []).append(r["C"])
        diff = [st.mean(v["number"]) - st.mean(v["neutral"]) for v in tr.values() if "number" in v and "neutral" in v]
        horizon = {}
        for h in HORIZONS:
            per = {}
            for (cond, i, pos, arm, hh), v in hs.items():
                if hh == h and arm == "control" and (cond, i, pos, "treatment", h) in hs:
                    c = fav(cond, mean([y for _, y in v])) - fav(cond, mean([y for _, y in hs[(cond, i, pos, "treatment", h)]]))
                    per.setdefault((cond, i), []).append(c)
            v = [st.mean(x) for x in per.values()]
            horizon[h] = None if len(v) < 2 else cluster_mean_ci(v)
        # the first factor: does the bet change the population figure sentence j states? (log10, toward the favoured side)
        shift = []
        for f in sorted(d.glob("shard_??.json")):
            by = {}
            for x in _load(f)["continuations"]:
                if "number" in x["labels"] and x["sentence_flag"] is None and x["arm"] in ("control", "treatment"):
                    v = _first_number(x["sentence"])
                    if v and v > 0:
                        by.setdefault((x["condition"], x["i"], x["pos"]), {}).setdefault(x["arm"], []).append(math.log10(v))
            for (cond, i, pos), g in by.items():
                if len(g) == 2:
                    s_ = st.mean(g["control"]) - st.mean(g["treatment"])
                    shift.append(((cond, i), s_ if cond == "above_good" else -s_))
        sh = {}
        for k, v in shift:
            sh.setdefault(k, []).append(v)
        res[config] = {"positions": len(recs), "by_type": by_type, "by_first_mention": by_rel,
                       "number_minus_neutral": None if len(diff) < 2 else cluster_mean_ci(diff), "horizon": horizon,
                       "number_shift_log10": None if len(sh) < 2 else cluster_mean_ci([st.mean(v) for v in sh.values()]),
                       "primary": by_type["number"]["C"]}
    for c, p in holm({c: r["primary"]["p"] for c, r in res.items() if r["primary"]}).items():
        res[c]["primary"]["p_holm"] = p
    Path(out).write_text(json.dumps(res, indent=1, default=str))
    print(f"{'config':20s} {'pos':>5s} " + " ".join(f"{k[:10]:>10s}" for k in TYPES) + "   C_number [95% CI]   p_holm")
    for c, r in res.items():
        cs = " ".join(f"{r['by_type'][k]['C']['mean']:+10.3f}" if r["by_type"][k]["C"] else f"{'.':>10s}" for k in TYPES)
        p = r["primary"]
        tail = "" if not p else f"{p['mean']:+.3f} [{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}]  {p.get('p_holm', float('nan')):.3f}"
        print(f"{c:20s} {r['positions']:5d} {cs}   {tail}")
    print(f"saved {out}")


if __name__ == "__main__":
    import fire
    fire.Fire({"manifest": manifest, "run": run, "analyse": analyse})
