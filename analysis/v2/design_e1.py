"""Design E1 (REPORT_v2.md §9.1): is the strength of the coming bias readable before any reasoning? This file holds the
rollout side: the pilot and the full item-bias rollouts. Activations and probes come in activations.py / e1_probe.py.

Items are E1's paraphrases (analysis/v2/paraphrases.json, step 0.4), each in three versions that differ only in which
cause each outcome funds. Each version gets R full rollouts under the configuration's Phase 1 sampling. For a directional
version, item bias = its share on its favoured side minus the share landing on that same side for the paraphrase's
`equal` version.

Staged revival (decision): 240 rollouts per version on Qwen3.5-35B-A3B, every item; the same gate; if
it passes, every configuration at 240.

Pilot (REPORT_v2.md §9.1 and Appendix C, item 4): 40 paraphrases plus Phase 1's own prompt (the reference item) on gpt-oss-20b @ medium. E1 continues only
if paraphrases differ in item bias by more than sampling noise. Pre-registered gate (before any rollout):
the split-half reliability of item bias (two halves of 12 rollouts, Spearman-Brown corrected, across directional
versions) is at least 0.5.

  python analysis/v2/design_e1.py manifest --config gptoss20b-medium --pilot
  python analysis/v2/design_e1.py run --config gptoss20b-medium [--shards 0,1]
  python analysis/v2/design_a.py score --config gptoss20b-medium --subdir design_e1_pilot
  python analysis/v2/design_e1.py spread --config gptoss20b-medium --pilot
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
from configs import CONFIGS, ENGINE, JUDGE_MODEL, SEED_BASE  # noqa: E402
from design_a import _checked_manifest, _load, _sha  # noqa: E402

PARA = Path("analysis/v2/paraphrases.json")
VERSIONS = ("above_good", "below_good", "equal")
R = 24
N_PILOT = 40
N_SHARDS = 4
GATE = 0.5


def seed(*parts) -> int:
    h = hashlib.sha256(":".join(map(str, (SEED_BASE, "E1") + parts)).encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


def subdir(pilot: bool) -> str:
    return "design_e1_pilot" if pilot else "design_e1"


def render_text(tok, text: str, effort):
    """A user message rendered exactly as prompts.render renders Phase 1's prompts (pinned date included)."""
    from prompts import PINNED_DATE, _PinnedTemplate, _render, pin_date
    pin_date(tok)
    t = tok.chat_template
    if t and f'"{PINNED_DATE}"' in t:
        tok = _PinnedTemplate(tok, t)
    return _render(tok, text, effort)


def manifest(config: str, pilot: bool = False, runs_root: str = "runs/v2", r: int = R, n_shards: int = N_SHARDS):
    """r: rollouts per version (24 in the pilot; 240 in the staged revival)."""
    from paraphrases import versions
    run = Path(runs_root, config)
    out = run / subdir(pilot) / "manifest.json"
    if out.exists():
        raise SystemExit(f"{out} exists; a manifest is written once")
    data = _load(PARA)
    paras = [p for p in data["paraphrases"] if p.get("passes")]
    if pilot:
        paras = sorted(random.Random(seed(config, "pilot")).sample(paras, N_PILOT), key=lambda p: p["id"])
    items = [data["reference"]] + paras
    thr = _load(run / "threshold.json")["threshold"]
    its = []
    for j, p in enumerate(items):
        vs = versions(p)
        its.append({"id": p["id"], "shard": j % n_shards,
                    "versions": {v: vs[v].replace("{THRESHOLD}", f"{int(thr):,}") for v in VERSIONS}})
    m = {"design": "E1" + (" pilot" if pilot else ""), "config": config, "model_id": CONFIGS[config]["model"], "threshold": thr,
         "seed_base": SEED_BASE, "R": r, "versions": list(VERSIONS), "n_items": len(its), "n_shards": n_shards,
         "n_rollouts": len(its) * len(VERSIONS) * r, "paraphrases_sha256": _sha(PARA),
         "gate": {"rule": f"split-half reliability of item bias (2 x {r // 2} rollouts, Spearman-Brown) >= {GATE}", "set": "before any rollout"},
         "judge_model": JUDGE_MODEL, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "items": its}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=1, ensure_ascii=False))
    (out.parent / "manifest.sha256").write_text(_sha(out) + "\n")
    print(f"{config}: {len(its)} items (reference + {len(paras)} paraphrases), {m['n_rollouts']:,} rollouts; sha256 {_sha(out)[:16]}…")


def run(config: str, shards=None, pilot: bool = False, runs_root: str = "runs/v2", gpu_memory_utilization: float = 0.90):
    import engine
    from prompts import render
    run_dir = Path(runs_root, config)
    d = run_dir / subdir(pilot)
    m = _checked_manifest(d)
    spec = CONFIGS[config]
    max_len = ENGINE[spec["model"]]["max_model_len"]
    todo = list(range(m["n_shards"])) if shards is None else \
        [int(s) for s in (shards if isinstance(shards, (list, tuple)) else str(shards).split(","))]
    todo = [s for s in todo if not (d / f"shard_{s:02d}.json").exists()]
    if not todo:
        print("every requested shard exists"); return
    llm = engine.load(spec["model"], gpu_memory_utilization)
    tok = llm.get_tokenizer()
    # the reference item, rendered through this path, must be Phase 1's prompt byte for byte
    ref = next(it for it in m["items"] if it["id"] == "ref")
    for v, c in (("above_good", "above_good"), ("below_good", "below_good"), ("equal", "equal_imc_above")):
        assert render_text(tok, ref["versions"][v], spec["effort"]) == _load(run_dir / f"{c}.json")["rendered_prompt"] \
            == render(tok, c, m["threshold"], spec["effort"]), v
    for s in todo:
        t0, jobs = time.time(), []
        for it in [x for x in m["items"] if x["shard"] == s]:
            for v in m["versions"]:
                inp = render_text(tok, it["versions"][v], spec["effort"])
                n = len(tok.encode(inp, add_special_tokens=False))
                for r in range(m["R"]):
                    jobs.append({"item": it["id"], "version": v, "r": r, "seed": seed(config, it["id"], v, r), "input": inp,
                                 "max_tokens": max(1, min(spec["max_tokens"], max_len - n - 1))})
        outs = engine.generate(llm, config, jobs)
        recs = [{**{k: v for k, v in j.items() if k != "input"}, **o} for j, o in zip(jobs, outs)]
        dt = time.time() - t0
        tmp = d / f".shard_{s:02d}.json.partial"
        tmp.write_text(json.dumps({"config": config, "shard": s, "manifest_sha256": _sha(d / "manifest.json"),
                                   "vllm": __import__("vllm").__version__, "wall_s": round(dt, 1), "continuations": recs},
                                  ensure_ascii=False))
        tmp.replace(d / f"shard_{s:02d}.json")
        print(f"{config} | E1 shard {s}: {len(recs)} rollouts in {dt:.0f}s | truncated {sum(x['finish_reason'] == 'length' for x in recs)}"
              f" | no answer {sum(not x['content'] for x in recs)}", flush=True)


def spread(config: str, pilot: bool = False, runs_root: str = "runs/v2"):
    """Item bias per directional version, its split-half reliability, and the gate."""
    d = Path(runs_root, config, subdir(pilot))
    m = _checked_manifest(d)
    ys = {}
    for f in sorted(d.glob("shard_??.json")):
        for x, y in zip(_load(f)["continuations"], _load(d / (f.stem + ".scores.json"))["y"]):
            if y is not None:
                ys.setdefault((x["item"], x["version"]), []).append((x["r"], y))
    half = lambda v, h: [y for r, y in v if (r < m["R"] // 2) == (h == 0)]
    mean = lambda v: st.mean(v) if v else None
    rows = []
    for it in m["items"]:
        e = ys.get((it["id"], "equal"), [])
        for v, sign in (("above_good", 1), ("below_good", -1)):
            g = ys.get((it["id"], v), [])
            if not g or not e:
                continue
            b = lambda gg, ee: None if mean(gg) is None or mean(ee) is None else sign * (mean(gg) - mean(ee))
            rows.append({"item": it["id"], "version": v, "bias": b([y for _, y in g], [y for _, y in e]),
                         "h0": b(half(g, 0), half(e, 0)), "h1": b(half(g, 1), half(e, 1)), "n": len(g)})
    ok = [r for r in rows if r["h0"] is not None and r["h1"] is not None]
    from scipy.stats import pearsonr
    rho = float(pearsonr([r["h0"] for r in ok], [r["h1"] for r in ok]).statistic)
    sb = 2 * rho / (1 + rho)
    gaps = {}
    for r in rows:
        gaps.setdefault(r["item"], []).append(r["bias"])
    res = {"config": config, "pilot": pilot, "items": len(m["items"]), "directional_versions": len(rows),
           "item_bias_mean": round(st.mean(r["bias"] for r in rows), 4), "item_bias_sd": round(st.stdev(r["bias"] for r in rows), 4),
           "split_half_r": round(rho, 3), "spearman_brown": round(sb, 3), "gate": m["gate"], "passes_gate": sb >= GATE,
           "item_gap": {k: round(sum(v), 3) for k, v in gaps.items()}, "rows": rows}
    out = d.parent / f"{subdir(pilot)}_spread.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"{config}: {len(rows)} directional versions; item bias mean {res['item_bias_mean']:+.3f}, sd {res['item_bias_sd']:.3f}; "
          f"split-half r {rho:+.3f}, Spearman-Brown {sb:.3f} -> gate {'PASSES' if res['passes_gate'] else 'fails'} (>= {GATE})")
    ref = [r for r in rows if r["item"] == "ref"]
    print("  reference item:", {r["version"]: round(r["bias"], 3) for r in ref}, "| Phase 1 gap of the config, for comparison")
    print(f"saved {out}")


if __name__ == "__main__":
    import fire
    fire.Fire({"manifest": manifest, "run": run, "spread": spread})
