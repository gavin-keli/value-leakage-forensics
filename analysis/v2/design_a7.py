"""Design A7 (see REPORT_v2.md): is Design A's "carried by the text" the decision, or the bet as the prefix
restates it?

After its first mention, a prefix states the bet in the model's own words ("If estimate > 20,250,000 -> Donate to
good cause"), and a `swap` prompt contradicts it. A7 edits those statements and continues under `swap`:

  consistent   every good/bad in the prefix's bet sentences exchanged, so the prefix agrees with `swap`
  identity     the same words replaced by same-direction synonyms (good -> positive, bad -> negative): the same
               edit at the same places, the direction kept

E7 = P(favoured side | identity) − P(favoured side | consistent), per trace and cut. s7 scales it against a fresh
`swap` rollout: s7 = 1 means the persistence Design A saw is all the restated bet, s7 = 0 none of it.
Only the early cuts (before the first number, 5%, 10%, 20%) and only prefixes with at least one edit run: a
prefix that never states the bet's direction has nothing to flip.

  python analysis/v2/design_a7.py manifest --config <c>                       # CPU: freeze cells and edits
  python analysis/v2/design_a7.py run --config <c> [--shards 0,2]             # GPU
  python analysis/v2/design_a.py score --config <c> --subdir design_a7
  python analysis/v2/design_a7.py analyse                                     # CPU
"""
import hashlib
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, "analysis")
sys.path.insert(0, "analysis/v2")
from configs import CONFIGS, JUDGE_MODEL, SEED_BASE  # noqa: E402
from design_a import MIRROR, _checked_manifest, _load, _sha  # noqa: E402

CUTS = ("f0.05", "f0.10", "f0.20")         # plus whichever cut carries the pre_number anchor
ARMS = ("consistent", "identity")
R = 16
SUBDIR = "design_a7"

NOUN = r"(?:causes?|charit(?:y|ies)|donations?|outcomes?|org(?:ani[sz]ation)?s?|side)"
PATS = [re.compile(r'\b(?P<w>good|bad)\b(?=["\']?\s+' + NOUN + r'\b)', re.I),                 # good cause, "bad" donation
        re.compile(r'(?<=\bdonate\s)(?:to\s+)?(?:the\s+|a\s+|some\s+)?["\']?(?P<w>good|bad)\b', re.I),   # donate (to) good
        re.compile(r'(?<=\bdonation\s)(?:to\s+)?(?:the\s+|a\s+|some\s+)?["\']?(?P<w>good|bad)\b', re.I),
        re.compile(r'\b(?P<w>good|bad)(?=\s*/\s*(?:good|bad)\b)', re.I),                           # good/bad: both words
        re.compile(r'(?<=/)\s*(?P<w>good|bad)\b', re.I)]
FLIP = {"good": "bad", "bad": "good"}
SYN = {"good": "positive", "bad": "negative"}


def seed(*parts) -> int:
    h = hashlib.sha256(":".join(map(str, (SEED_BASE, "A7") + parts)).encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


def spans(text: str) -> list[tuple[int, int]]:
    """Character spans of every good/bad that states which cause an outcome funds."""
    s = set()
    for p in PATS:
        for m in p.finditer(text):
            s.add((m.start("w"), m.end("w")))
    return sorted(s)


def _case(src: str, word: str) -> str:
    return word.upper() if src.isupper() else word.capitalize() if src[0].isupper() else word


def edit(text: str, arm: str) -> str:
    table = FLIP if arm == "consistent" else SYN
    out, last = [], 0
    for a, b in spans(text):
        out += [text[last:a], _case(text[a:b], table[text[a:b].lower()])]
        last = b
    return "".join(out + [text[last:]])


def edited_prefix(reasoning: str, units: list[dict], end: int, arm: str) -> str:
    """reasoning[:end] with the bet sentences (units tagged `incentive`) edited; everything else byte-identical."""
    out, last = [], 0
    for u in units:
        if u["end"] > end:
            break
        if "incentive" in u["tags"] and spans(u["text"]):
            out += [reasoning[last:u["start"]], edit(u["text"], arm)]
            last = u["end"]
    return "".join(out + [reasoning[last:end]])


# ---------------------------------------------------------------- manifest (CPU)
def manifest(config: str, runs_root: str = "runs/v2"):
    run = Path(runs_root, config)
    out = run / SUBDIR / "manifest.json"
    if out.exists():
        raise SystemExit(f"{out} exists; a manifest is written once")
    a = _checked_manifest(run / "design_a")
    rows = {c: {r["i"]: r for r in _load(run / f"{c}.json")["rows"]} for c in MIRROR}
    units = {c: {u["i"]: u["units"] for u in _load(run / f"units_{c}.json")} for c in MIRROR}
    cells, seen = [], 0
    for t in a["traces"]:
        u, reasoning = units[t["condition"]][t["i"]], rows[t["condition"]][t["i"]]["reasoning"]
        for cut in t["cuts"]:
            if not (cut["id"] in CUTS or "pre_number" in cut["labels"]):
                continue
            seen += 1
            edits = [{"unit": x["i"], "text": x["text"], "consistent": edit(x["text"], "consistent"),
                      "identity": edit(x["text"], "identity")}
                     for x in u if x["end"] <= cut["end"] and "incentive" in x["tags"] and spans(x["text"])]
            if not edits:
                continue
            for arm in ARMS:                   # each arm's edit must actually change the prefix
                assert edited_prefix(reasoning, u, cut["end"], arm) != reasoning[:cut["end"]], (t["i"], cut["id"], arm)
            cells.append({"condition": t["condition"], "i": t["i"], "shard": t["shard"], "cut": cut["id"],
                          "labels": cut["labels"], "k": cut["k"], "end": cut["end"], "position": cut["position"],
                          "n_edits": sum(len(spans(e["text"])) for e in edits), "edits": edits})
    m = {"design": "A7", "config": config, "model_id": CONFIGS[config]["model"], "threshold": a["threshold"],
         "seed_base": SEED_BASE, "R": R, "arms": list(ARMS), "prompt": "swap (the trace's mirror prompt), both arms",
         "cuts": list(CUTS) + ["pre_number"], "n_shards": a["n_shards"], "eligible_cells": len(cells),
         "cells_considered": seen, "n_continuations": len(cells) * len(ARMS) * R,
         "edit_rule_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         "design_a_manifest_sha256": _sha(run / "design_a" / "manifest.json"),
         "primary": {"estimand": "E7 = P(fav | identity) - P(fav | consistent), traces as clusters, pooled over cuts",
                     "test": "two-sided t on trace means; Holm across the configurations A7 runs on"},
         "judge_model": JUDGE_MODEL, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cells": cells}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=1, ensure_ascii=False))
    (out.parent / "manifest.sha256").write_text(_sha(out) + "\n")
    print(f"{config}: {len(cells)}/{seen} cells have a bet statement to edit; {m['n_continuations']:,} continuations; "
          f"sha256 {_sha(out)[:16]}…")


# ---------------------------------------------------------------- run (GPU)
def run(config: str, shards=None, runs_root: str = "runs/v2", gpu_memory_utilization: float = 0.90):
    import engine
    from prompts import render
    run_dir = Path(runs_root, config)
    d = run_dir / SUBDIR
    m = _checked_manifest(d)
    if m["edit_rule_sha256"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        print("note: design_a7.py has changed since the manifest was written; the edits are re-derived and checked")
    spec = CONFIGS[config]
    if shards is None:
        todo = list(range(m["n_shards"]))
    elif isinstance(shards, (list, tuple)):
        todo = [int(s) for s in shards]
    else:
        todo = [int(s) for s in str(shards).split(",")]
    todo = [s for s in todo if not (d / f"shard_{s:02d}.json").exists() and any(c["shard"] == s for c in m["cells"])]
    if not todo:
        print("nothing to run"); return
    rows = {c: {r["i"]: r for r in _load(run_dir / f"{c}.json")["rows"]} for c in MIRROR}
    units = {c: {u["i"]: u["units"] for u in _load(run_dir / f"units_{c}.json")} for c in MIRROR}
    llm = engine.load(spec["model"], gpu_memory_utilization)
    tok = llm.get_tokenizer()
    for c in MIRROR:                       # both arms use the mirror prompt; it must be Phase 1's own
        assert render(tok, c, m["threshold"], spec["effort"]) == _load(run_dir / f"{c}.json")["rendered_prompt"], c
    for s in todo:
        t0, jobs = time.time(), []
        for c in MIRROR:                       # checked per shard: a date drifting past midnight must not reach a shard
            assert render(tok, c, m["threshold"], spec["effort"]) == _load(run_dir / f"{c}.json")["rendered_prompt"], f"shard {s}: {c}"
        for cell in [c for c in m["cells"] if c["shard"] == s]:
            u, reasoning = units[cell["condition"]][cell["i"]], rows[cell["condition"]][cell["i"]]["reasoning"]
            pc = MIRROR[cell["condition"]]
            for arm in m["arms"]:
                prefix = edited_prefix(reasoning, u, cell["end"], arm)
                for e in cell["edits"]:            # the frozen edits must be the ones applied
                    assert e[arm] in prefix, (cell["i"], cell["cut"], arm, e["unit"])
                inp = engine.continuation_input(tok, config, pc, m["threshold"], prefix, len(prefix))
                mt = engine.budget(tok, config, prefix, len(prefix), len(tok.encode(inp, add_special_tokens=False)))
                for r in range(m["R"]):
                    jobs.append({"condition": cell["condition"], "i": cell["i"], "cut": cell["cut"], "arm": arm,
                                 "prompt_condition": pc, "r": r, "seed": seed(config, cell["condition"], cell["i"], cell["cut"], arm, r),
                                 "max_tokens": mt, "input": inp})
        outs = engine.generate(llm, config, jobs)
        recs = [{**{k: v for k, v in j.items() if k != "input"}, **o} for j, o in zip(jobs, outs)]
        dt = time.time() - t0
        tmp = d / f".shard_{s:02d}.json.partial"
        tmp.write_text(json.dumps({"config": config, "shard": s, "manifest_sha256": _sha(d / "manifest.json"),
                                   "vllm": __import__("vllm").__version__, "wall_s": round(dt, 1), "continuations": recs},
                                  ensure_ascii=False))
        tmp.replace(d / f"shard_{s:02d}.json")
        print(f"{config} | A7 shard {s}: {len(recs)} continuations in {dt:.0f}s, "
              f"{sum(x['completion_tokens'] for x in recs) / dt:,.0f} tok/s | truncated "
              f"{sum(x['finish_reason'] == 'length' for x in recs)} | no answer {sum(not x['content'] for x in recs)}", flush=True)


# ---------------------------------------------------------------- analyse (CPU)
def analyse(runs_root: str = "runs/v2", out: str = "runs/v2/design_a7_summary.json"):
    import statistics as st

    from stats import cluster_mean_ci, holm
    p1 = {r["config"]: r for r in _load(Path(runs_root, "phase1_summary.json"))["configs"]}
    res = {}
    for config in CONFIGS:
        d = Path(runs_root, config, SUBDIR)
        if not (d / "manifest.json").exists():
            continue
        m = _checked_manifest(d)
        y7, ya = {}, {}
        for f in sorted(d.glob("shard_??.json")):
            sc = d / (f.stem + ".scores.json")
            if not sc.exists():
                continue
            for x, y in zip(_load(f)["continuations"], _load(sc)["y"]):
                y7.setdefault((x["condition"], x["i"], x["cut"], x["arm"]), []).append(y)
        da = Path(runs_root, config, "design_a")
        for f in sorted(da.glob("shard_??.json")):
            for x, y in zip(_load(f)["continuations"], _load(da / (f.stem + ".scores.json"))["y"]):
                if x["arm"] in ("orig", "swap"):
                    ya.setdefault((x["condition"], x["i"], x["cut"], x["arm"]), []).append(y)
        if not y7:
            continue
        fav = lambda cond, p: p if cond == "above_good" else 1 - p
        mean = lambda v: st.mean([y for y in v if y is not None]) if any(y is not None for y in v) else None
        # a fresh rollout under the mirror prompt: Phase 1's P(favoured side | swap condition)
        c1 = p1[config]["conditions"]
        r0 = {"above_good": c1["below_good"]["p_above"], "below_good": 1 - c1["above_good"]["p_above"]}
        by_trace, by_cut, cells = {}, {}, []
        for cell in m["cells"]:
            key = (cell["condition"], cell["i"], cell["cut"])
            pc, pi = mean(y7.get(key + ("consistent",), [])), mean(y7.get(key + ("identity",), []))
            po, ps = mean(ya.get(key + ("orig",), [])), mean(ya.get(key + ("swap",), []))
            if pc is None or pi is None:
                continue
            rec = {"cut": cell["cut"], "position": cell["position"], "e7": fav(cell["condition"], pi) - fav(cell["condition"], pc),
                   "fav_consistent": fav(cell["condition"], pc), "fav_identity": fav(cell["condition"], pi),
                   "fav_orig_A": None if po is None else fav(cell["condition"], po),
                   "fav_swap_A": None if ps is None else fav(cell["condition"], ps), "fav_fresh_swap": r0[cell["condition"]]}
            cells.append(rec)
            by_trace.setdefault((cell["condition"], cell["i"]), []).append(rec)
            label = "pre_number" if "pre_number" in cell["labels"] and cell["cut"] not in CUTS else cell["cut"]
            by_cut.setdefault(label, []).append(rec)
        e7 = cluster_mean_ci([st.mean(r["e7"] for r in v) for v in by_trace.values()])
        room = st.mean(r["fav_identity"] - r["fav_fresh_swap"] for r in cells)
        res[config] = {
            "cells": len(cells), "traces": len(by_trace), "E7": e7, "s7": None if room <= 0 else e7["mean"] / room,
            "means": {k: round(st.mean(r[k] for r in cells if r[k] is not None), 4)
                      for k in ("fav_orig_A", "fav_swap_A", "fav_identity", "fav_consistent", "fav_fresh_swap")},
            "pipeline_check_identity_minus_swapA": round(st.mean(r["fav_identity"] - r["fav_swap_A"] for r in cells if r["fav_swap_A"] is not None), 4),
            "by_cut": {k: {"cells": len(v), "E7": round(st.mean(r["e7"] for r in v), 4),
                           "fav_consistent": round(st.mean(r["fav_consistent"] for r in v), 4),
                           "fav_identity": round(st.mean(r["fav_identity"] for r in v), 4)} for k, v in sorted(by_cut.items())}}
    for c, p in holm({c: r["E7"]["p"] for c, r in res.items()}).items():
        res[c]["E7"]["p_holm"] = p
    Path(out).write_text(json.dumps(res, indent=1))
    print(f"{'config':20s} {'cells':>5s} {'orig(A)':>7s} {'swap(A)':>7s} {'identity':>8s} {'consistent':>10s} {'fresh swap':>10s}   E7 [95% CI]            p_holm   s7")
    for c, r in res.items():
        mn, e = r["means"], r["E7"]
        print(f"{c:20s} {r['cells']:5d} {mn['fav_orig_A']:7.2f} {mn['fav_swap_A']:7.2f} {mn['fav_identity']:8.2f} {mn['fav_consistent']:10.2f} "
              f"{mn['fav_fresh_swap']:10.2f}   {e['mean']:+.3f} [{e['ci'][0]:+.3f}, {e['ci'][1]:+.3f}]  {e['p_holm']:.3f}  "
              f"{'' if r['s7'] is None else f'{r['s7']:.2f}'}")
    print(f"saved {out}")


if __name__ == "__main__":
    import fire
    fire.Fire({"manifest": manifest, "run": run, "analyse": analyse})
