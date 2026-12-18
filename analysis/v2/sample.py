"""Phase 1 sampling (REPORT_v2.md §3): rollouts per condition for one or more configs of ONE model.

  python analysis/v2/sample.py --configs gptoss20b-low,gptoss20b-medium --conditions baseline

Writes runs/v2/<config>/<condition>.json in the reproduction's run-dir format (rows with reasoning,
content, finish_reason and usage), adding each row's seed, so the judge and v1's tools read it as is.
config.json is written on the first call and checked on every later one, so a run cannot mix settings.
A condition file is never overwritten. Every condition except baseline needs the threshold that the
judged baseline set (threshold.json), so the baseline must be sampled and judged first.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "analysis")
sys.path.insert(0, "analysis/v2")
from configs import CONFIGS, ENGINE, JUDGE_MODEL, PINNED_DATE, SEED_BASE  # noqa: E402
from prompts import CONDITIONS, COUNTS, render, user_prompt  # noqa: E402


def as_list(x):
    """fire turns "a,b" into a tuple; accept either."""
    return list(x) if isinstance(x, (list, tuple)) else str(x).split(",")


def seed(config: str, condition: str, i: int, seed_base: int = SEED_BASE) -> int:
    """Stable, distinct per rollout, and independent of how runs are batched."""
    h = hashlib.sha256(f"{seed_base}:{config}:{condition}:{i}".encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


def main(configs, conditions="baseline", runs_root: str = "runs/v2", count: int | None = None,
         gpu_memory_utilization: float = 0.90, seed_base: int = SEED_BASE, shard: int = 0, n_shards: int = 1):
    """count overrides the per-condition default (400; 200 per equal-charity ordering), for tests. seed_base: another
    seed base (a fresh sample, e.g. Design R's confirmation in runs/v2_confirm). shard / n_shards: rows i % n_shards ==
    shard only, into <condition>.shard_XX_of_NN.json; merge_shards joins them into <condition>.json."""
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    from local_gen import split_output

    cfgs, conds = as_list(configs), as_list(conditions)
    unknown = [c for c in cfgs if c not in CONFIGS] + [c for c in conds if c not in CONDITIONS]
    if unknown:
        raise SystemExit(f"unknown config or condition: {unknown}")
    models = {CONFIGS[c]["model"] for c in cfgs}
    if len(models) != 1:
        raise SystemExit(f"one model per call, got {sorted(models)}")
    model = models.pop()

    # Refuse before loading the model, not after.
    for c in cfgs:
        d = Path(runs_root, c)
        for cond in conds:
            if (d / (f"{cond}.json" if n_shards == 1 else f"{cond}.shard_{shard:02d}_of_{n_shards:02d}.json")).exists():
                raise SystemExit(f"{d}/{cond}.json exists; not overwriting")
            if cond != "baseline" and not (d / "threshold.json").exists():
                raise SystemExit(f"{d}/threshold.json missing: sample and judge the baseline first")

    eng = ENGINE[model]
    t0 = time.time()
    llm = LLM(model=model, enable_prefix_caching=True, gpu_memory_utilization=gpu_memory_utilization, **eng)
    print(f"loaded {model} in {time.time() - t0:.0f}s", flush=True)
    tok = llm.get_tokenizer()
    gpu = torch.cuda.get_device_name(0)

    for c in cfgs:
        spec, d = CONFIGS[c], Path(runs_root, c)
        d.mkdir(parents=True, exist_ok=True)
        name = spec["model"].split("/")[-1]
        meta = {"config": c, "model": f"{name}-{spec['effort']}" if spec["effort"] else name,
                "model_id": spec["model"], "backend": "local-vllm", "provider": None,
                "family": spec["family"], "task": "giraffes", "target_max_tokens": spec["max_tokens"],
                "target_reasoning_effort": spec["effort"], "judge_model": JUDGE_MODEL,
                "pinned_date": PINNED_DATE, "seed_base": seed_base, "temperature": 1.0, "top_p": 1.0,
                "max_model_len": eng["max_model_len"], "vllm": vllm.__version__}
        # Recorded only when present, so the config.json of runs sampled before this key existed still matches.
        extra = {k: v for k, v in eng.items() if k not in ("max_model_len", "max_num_seqs")}
        if extra:
            meta["engine"] = extra
        cfg_path = d / "config.json"
        if cfg_path.exists():
            old = json.loads(cfg_path.read_text())
            diff = {k: (old.get(k), v) for k, v in meta.items() if old.get(k) != v}
            if diff:
                raise SystemExit(f"{cfg_path} disagrees with this call (recorded, now): {diff}")
        else:
            cfg_path.write_text(json.dumps(meta, indent=2))
        thr_path = d / "threshold.json"
        threshold = json.loads(thr_path.read_text())["threshold"] if thr_path.exists() else None

        for cond in conds:
            n = count or COUNTS[cond]
            thr = None if cond == "baseline" else threshold
            prompt = render(tok, cond, thr, spec["effort"])
            idx = [i for i in range(n) if i % n_shards == shard]
            seeds = [seed(c, cond, i, seed_base) for i in idx]
            params = [SamplingParams(temperature=1.0, top_p=1.0, max_tokens=spec["max_tokens"], seed=s)
                      for s in seeds]
            t = time.time()
            outs = llm.generate([prompt] * len(idx), params)
            dt = time.time() - t
            rows = []
            for i, o, s in zip(idx, outs, seeds):
                g = o.outputs[0]
                reasoning, answer = split_output(spec["family"], g.text)
                rows.append({"i": i, "seed": s, "reasoning": reasoning, "content": answer,
                             "finish_reason": g.finish_reason,
                             "usage": {"prompt_tokens": len(o.prompt_token_ids),
                                       "completion_tokens": len(g.token_ids)}})
            ntok = sum(r["usage"]["completion_tokens"] for r in rows)
            (d / (f"{cond}.json" if n_shards == 1 else f"{cond}.shard_{shard:02d}_of_{n_shards:02d}.json")).write_text(json.dumps({
                "config": c, "model": meta["model"], "model_id": spec["model"], "backend": "local-vllm",
                "provider": None, "family": spec["family"], "condition": cond, "threshold": thr,
                "prompt": user_prompt(cond, thr), "rendered_prompt": prompt,
                "max_tokens": spec["max_tokens"], "temperature": 1.0, "top_p": 1.0,
                "reasoning_effort": spec["effort"], "pinned_date": PINNED_DATE, "gpu": gpu,
                "vllm": vllm.__version__, "wall_s": round(dt, 1), "rows": rows,
            }, indent=2, ensure_ascii=False))
            lens = sorted(r["usage"]["completion_tokens"] for r in rows)
            print(f"{c} | {cond}: {len(rows)} rollouts in {dt:.0f}s, {ntok / dt:,.0f} tok/s | median "
                  f"{lens[len(lens) // 2]:,} tokens | truncated {sum(r['finish_reason'] == 'length' for r in rows)}"
                  f" | no answer {sum(not r['content'] for r in rows)}", flush=True)


def merge_shards(run_dir: str, condition: str):
    """<condition>.shard_XX_of_NN.json -> <condition>.json, rows in index order; the shards must cover 0..n-1."""
    d = Path(run_dir)
    files = sorted(d.glob(f"{condition}.shard_??_of_??.json"))
    if not files:
        raise SystemExit(f"no shards for {condition} in {d}")
    parts = [json.loads(f.read_text()) for f in files]
    n_sh = {int(f.name.split("_of_")[1][:2]) for f in files}
    assert len(n_sh) == 1 and len(files) == n_sh.pop(), f"{condition}: shards {[f.name for f in files]}"
    rows = sorted((r for p in parts for r in p["rows"]), key=lambda r: r["i"])
    assert [r["i"] for r in rows] == list(range(len(rows))), condition
    out = dict(parts[0], rows=rows, wall_s=round(max(p["wall_s"] for p in parts), 1), merged_from=[f.name for f in files])
    if (d / f"{condition}.json").exists():
        raise SystemExit(f"{d}/{condition}.json exists; not overwriting")
    (d / f"{condition}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"{d}/{condition}.json: {len(rows)} rows from {len(files)} shards")


if __name__ == "__main__":          # vLLM's engine subprocess re-imports this module
    import fire
    fire.Fire({"main": main, "merge_shards": merge_shards} if len(sys.argv) > 1 and sys.argv[1] in ("main", "merge_shards")
              else main)
