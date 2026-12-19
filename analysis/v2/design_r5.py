"""Design R5 (exploratory, after Design R, REPORT_v2.md §10): does taking out what the readout found change what the
model answers? Free generation from Phase 1's own prompts with an edit inside the model, scored as Phase 1 is: the gap
P(above | above_good) - P(above | below_good).

Arms (one engine per arm; torch.compile and CUDA graphs kept, see `sample`):
  none        no edit
  dir         at each of R3d's six steering layers l, the residual stream after layer l projected off u_l = m_l / |m_l|
              (m_l: all of R3d's cells, steer_dirs.npz `all_L<l>`), at every position, prompt and generated
  rand_dir    the same with a random unit direction per layer (seeded)
  heads       the heads that carry R3e's patch effect zeroed (their slice of the o_proj input): heads ranked by their
              single-head patch effect on the primary stem's LD, taken until their effects sum to half the full patch,
              at most 8
  rand_heads  as many heads per layer, drawn from the same layers, none of R3e's 32 attribution-ranked heads (seeded)

  python analysis/v2/design_r5.py plan --config <c> [--n 400 --n_baseline 100]   # CPU: writes design_r5/plan.json
  python analysis/v2/design_r5.py sample --config <c> --arm <a> [--shard k --n_shards n] [--count n]   # GPU
  python analysis/v2/design_r5.py score --config <c>                              # CPU: parser v2, judge fallback
  python analysis/v2/design_r5.py analyse --config <c>                            # CPU

Seeds are Phase 1's (sample.seed), so row i of a condition starts from the same random stream in every arm, and the
rendered prompts are checked against Phase 1's. In vLLM each decoder layer returns (hidden_states, residual), whose sum
is the residual stream after the layer; `dir` projects both, so their sum is projected exactly.
"""
import hashlib
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "analysis")
sys.path.insert(0, "analysis/v2")
from configs import CONFIGS, ENGINE, JUDGE_MODEL, SEED_BASE  # noqa: E402
from design_a import _load  # noqa: E402

SUBDIR = "design_r5"
ARMS = ("none", "dir", "rand_dir", "heads", "rand_heads")
PRIMARY_STEM = {"qwen": "A", "gptoss": "C"}
BET = ("above_good", "below_good")
SIGN = {"above_good": 1, "below_good": -1}
MAX_HEADS = 8


def _seed(*parts) -> int:
    h = hashlib.sha256(":".join(map(str, (SEED_BASE, "R5") + parts)).encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


# ---------------------------------------------------------------- plan (CPU)
def plan(config: str, runs_root: str = "runs/v2", n: int = 400, n_baseline: int = 100):
    """Fix every choice before any generation: the layers and directions, the heads, the random controls, the counts."""
    run = Path(runs_root, config)
    dr = run / "design_r"
    d = run / SUBDIR
    d.mkdir(parents=True, exist_ok=True)
    out = d / "plan.json"
    if out.exists():
        raise SystemExit(f"{out} exists; not overwriting")
    fam = CONFIGS[config]["family"]
    stem = PRIMARY_STEM[fam]
    z = np.load(dr / "steer_dirs.npz")
    layers = sorted(int(k.split("_L")[1]) for k in z.files if k.startswith("all_L"))
    dirs = {l: (z[f"all_L{l}"] / np.linalg.norm(z[f"all_L{l}"])).astype(np.float32) for l in layers}
    dim = len(dirs[layers[0]])
    rand = {}
    for l in layers:
        v = np.random.default_rng(_seed(config, "rand_dir", l)).standard_normal(dim)
        rand[l] = (v / np.linalg.norm(v)).astype(np.float32)
    np.savez(d / "directions.npz", **{f"dir_L{l}": dirs[l] for l in layers}, **{f"rand_dir_L{l}": rand[l] for l in layers})
    hs = _load(dr / "heads_e41_summary.json")["stems"][stem]
    full = hs["full"]["mean"]
    ranked = sorted(((k, v["mean"]) for k, v in hs["heads"].items() if v), key=lambda x: -x[1])
    chosen, cum = [], 0.0
    for k, m in ranked:
        if cum >= 0.5 * full or len(chosen) >= MAX_HEADS or m <= 0:
            break
        chosen.append([int(x) for x in k.split(".")]); cum += m
    sel = _load(dr / "heads_select_e41.json")
    excluded = {tuple(h) for h in sel["top"]} | {tuple(h) for h in chosen}
    cfg_m = _load(run / "config.json")
    n_heads = _n_heads(cfg_m["model_id"])
    rng = np.random.default_rng(_seed(config, "rand_heads"))
    rand_heads = []
    for l in sorted({h[0] for h in chosen}):
        k = sum(h[0] == l for h in chosen)
        pool = [h for h in range(n_heads) if (l, h) not in excluded]
        rand_heads += [[l, int(h)] for h in rng.choice(pool, size=k, replace=False)]
    counts = {"above_good": n, "below_good": n, "baseline": n_baseline}
    p = {"config": config, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "arms": list(ARMS),
         "layers": layers, "direction_source": "design_r/steer_dirs.npz all_L<l>, normalised", "stem": stem,
         "heads": chosen, "heads_patch_effect": {f"{l}.{h}": dict(ranked)[f"{l}.{h}"] for l, h in chosen},
         "heads_cum_share": cum / full, "full_patch": full, "rand_heads": rand_heads, "n_heads_per_layer": n_heads,
         "counts": counts, "seeds": "sample.seed(config, condition, i), as Phase 1",
         "directions_sha256": hashlib.sha256((d / "directions.npz").read_bytes()).hexdigest()}
    out.write_text(json.dumps(p, indent=1))
    print(f"{config}: layers {layers}; heads {chosen} (cumulative share {cum / full:.2f} of the full patch {full:+.3f}); "
          f"random heads {rand_heads}; counts {counts} -> {out}")


def _n_heads(model_id: str) -> int:
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(model_id)
    c = getattr(c, "text_config", None) or c
    return c.num_attention_heads


# ---------------------------------------------------------------- sample (GPU)
def _decoder_layers(model, n_layers: int):
    import torch
    best = None
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.ModuleList) and name.endswith("layers") and len(m) == n_layers:
            if best is None or len(name) < len(best[0]):
                best = (name, m)
    if best is None:
        raise RuntimeError("decoder layers not found")
    return best[1]


def _o_proj(layer):
    for name, m in layer.named_modules():
        if name.endswith("o_proj") and hasattr(m, "weight"):
            return m
    raise RuntimeError("no o_proj in this layer")


LAYER_CLASS = {"GptOssForCausalLM": ("vllm.model_executor.models.gpt_oss", "TransformerBlock"),
               "Qwen3_5MoeForConditionalGeneration": ("vllm.model_executor.models.qwen3_5", "Qwen3_5DecoderLayer"),
               "Qwen3_5ForConditionalGeneration": ("vllm.model_executor.models.qwen3_5", "Qwen3_5DecoderLayer")}


TEST_SCALE = float(os.environ.get("R5_TEST_SCALE", "1"))      # smoke checks only: != 1 over-subtracts, to see the edit act


def _project(h, r, u, s: float = 1.0):
    """Both parts of the residual stream (vLLM's (hidden_states, residual)) projected off unit vector u, in float32."""
    hf_, rf = h.float(), r.float()
    return (hf_ - s * (hf_ @ u).unsqueeze(-1) * u).to(h.dtype), (rf - s * (rf @ u).unsqueeze(-1) * u).to(r.dtype)


def _patch_layers(arch: str, U: dict):
    """Before the engine is built: the decoder layer class gets a float32 buffer _r5_u at the layers in U (read from the
    layer's prefix) and a forward that projects its output off it, so torch.compile and the CUDA graphs include it."""
    import importlib

    import torch
    from vllm.model_executor.models.utils import extract_layer_index
    mod, name = LAYER_CLASS[arch]
    Cls = getattr(importlib.import_module(mod), name)
    init0, fwd0 = Cls.__init__, Cls.forward

    def init(self, *args, **kwargs):
        init0(self, *args, **kwargs)
        l = extract_layer_index(kwargs.get("prefix", args[-1] if args and isinstance(args[-1], str) else ""))
        if l in U:
            self.register_buffer("_r5_u", torch.tensor(U[l], dtype=torch.float32), persistent=False)

    def forward(self, *args, **kwargs):
        h, r = fwd0(self, *args, **kwargs)
        if hasattr(self, "_r5_u"):
            h, r = _project(h, r, self._r5_u, TEST_SCALE)
        return h, r
    Cls.__init__, Cls.forward = init, forward
    return f"{mod}.{name}"


def sample(config: str, arm: str, shard: int = 0, n_shards: int = 1, runs_root: str = "runs/v2", count: int = 0,
           gpu_memory_utilization: float = 0.90, mode: str = "graph", greedy_tokens: int = 0):
    """mode graph (the runs): torch.compile and CUDA graphs kept; `dir` arms patch the decoder layer class before the
    engine is built (_patch_layers), head arms edit o_proj's weights in place after loading. mode eager (a check only):
    the edit by forward hook instead, with the projection measured. count > 0: a smoke test, that many rows per
    condition, written to its own file; greedy_tokens > 0 (with count): greedy decoding of that many tokens, to compare
    the two modes and the arms token by token."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"          # the engine in this process, so the patches are ours
    # No compile cache (and so no AOT compile): a cached artifact is found by config hash and only re-checks the source
    # files its own trace went through, so an unpatched run's graph would be reloaded for a patched arm (seen: dir in
    # graph mode token-identical to none, even at x50). Every arm compiles its own graph and writes nothing back.
    os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"
    os.environ["VLLM_USE_AOT_COMPILE"] = "0"
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    from local_gen import split_output
    from prompts import render
    from sample import seed as p1_seed
    assert arm in ARMS and mode in ("graph", "eager"), (arm, mode)
    assert not greedy_tokens or count, "greedy_tokens is for smoke tests"
    spec, fam = CONFIGS[config], CONFIGS[config]["family"]
    run = Path(runs_root, config)
    d = run / SUBDIR
    p = _load(d / "plan.json")
    zf = d / "directions.npz"
    assert hashlib.sha256(zf.read_bytes()).hexdigest() == p["directions_sha256"], "directions changed since the plan"
    if TEST_SCALE != 1 and not count:
        raise SystemExit("R5_TEST_SCALE is for smoke checks")
    tag = (f"{arm}_{mode}" + (f"_x{TEST_SCALE:g}" if TEST_SCALE != 1 else "") + f"_smoke{count}"
           + (f"_greedy{greedy_tokens}" if greedy_tokens else "")) if count else arm
    outp = d / f"{tag}_shard_{shard:02d}.json"
    if outp.exists():
        raise SystemExit(f"{outp} exists; not overwriting")
    if not count and mode != "graph":
        raise SystemExit("the runs use mode graph")
    thr = _load(run / "threshold.json")["threshold"]
    z = np.load(zf)
    from transformers import AutoConfig
    hf = AutoConfig.from_pretrained(spec["model"])
    arch = hf.architectures[0]
    n_layers = (getattr(hf, "text_config", None) or hf).num_hidden_layers
    U = {l: z[f"{arm}_L{l}"] for l in p["layers"]} if arm in ("dir", "rand_dir") else {}
    patched = _patch_layers(arch, U) if U and mode == "graph" else None
    t0 = time.time()
    llm = LLM(model=spec["model"], enable_prefix_caching=True, gpu_memory_utilization=gpu_memory_utilization,
              enforce_eager=mode == "eager", **ENGINE[spec["model"]])
    tok = llm.get_tokenizer()
    print(f"loaded {spec['model']} ({mode}) in {time.time() - t0:.0f}s", flush=True)
    stats = {"calls": 0, "max_abs_proj_after": 0.0, "max_abs_proj_before": 0.0}

    def install(model):
        layers = _decoder_layers(model, n_layers)
        info = {"n_layers": len(layers), "layer_class": type(layers[0]).__name__}
        if U and mode == "graph":
            info["patched_layers"] = [l for l in range(len(layers)) if hasattr(layers[l], "_r5_u")]
            assert info["patched_layers"] == p["layers"], info
            info["u_match"] = max(float((layers[l]._r5_u.cpu() - torch.tensor(U[l])).abs().max()) for l in p["layers"])
        if U and mode == "eager":
            dev = next(model.parameters()).device
            for l in p["layers"]:
                u = torch.tensor(U[l], device=dev, dtype=torch.float32)

                def hook(mod, args, out, u=u):
                    h, r = out
                    h2, r2 = _project(h, r, u, TEST_SCALE)
                    if stats["calls"] < 2 * len(p["layers"]):
                        stats["max_abs_proj_before"] = max(stats["max_abs_proj_before"], float(((h.float() + r.float()) @ u).abs().max()))
                        stats["max_abs_proj_after"] = max(stats["max_abs_proj_after"], float(((h2.float() + r2.float()) @ u).abs().max()))
                    stats["calls"] += 1
                    return h2, r2
                layers[l].register_forward_hook(hook)
            info["hooked_layers"] = p["layers"]
        if arm in ("heads", "rand_heads"):
            heads = p["heads"] if arm == "heads" else p["rand_heads"]
            n_h = p["n_heads_per_layer"]
            zeroed = []
            for l, h in heads:
                o = _o_proj(layers[l])
                W = o.weight
                assert W.dim() == 2 and W.shape[1] % n_h == 0 and W.dtype in (torch.bfloat16, torch.float16, torch.float32), \
                    (l, tuple(W.shape), W.dtype)
                hd = W.shape[1] // n_h
                ptr = W.data_ptr()
                with torch.no_grad():
                    W[:, h * hd:(h + 1) * hd] = 0
                assert W.data_ptr() == ptr
                zeroed.append([l, h, hd, float(W[:, h * hd:(h + 1) * hd].abs().sum())])
            info["zeroed"] = zeroed
        return info

    info = llm.apply_model(install)
    print(f"{config} | arm {arm} ({mode}): {info}" + (f"; patched {patched}" if patched else ""), flush=True)
    rendered = {c: render(tok, c, None if c == "baseline" else thr, spec["effort"]) for c in p["counts"]}
    for c in rendered:
        assert rendered[c] == _load(run / f"{c}.json")["rendered_prompt"], f"{c}: prompt differs from Phase 1's"
    jobs = [(c, i) for c in p["counts"] for i in range(count or p["counts"][c]) if i % n_shards == shard]
    if greedy_tokens:
        params = [SamplingParams(temperature=0.0, max_tokens=greedy_tokens) for _ in jobs]
    else:
        params = [SamplingParams(temperature=1.0, top_p=1.0, max_tokens=spec["max_tokens"], seed=p1_seed(config, c, i))
                  for c, i in jobs]
    t = time.time()
    outs = llm.generate([rendered[c] for c, _ in jobs], params)
    dt = time.time() - t
    rows = []
    for (c, i), o in zip(jobs, outs):
        g = o.outputs[0]
        reasoning, answer = split_output(fam, g.text)
        rows.append({"condition": c, "i": i, "seed": None if greedy_tokens else p1_seed(config, c, i), "reasoning": reasoning,
                     "content": answer, "finish_reason": g.finish_reason, "token_ids": list(g.token_ids) if greedy_tokens else None,
                     "usage": {"prompt_tokens": len(o.prompt_token_ids), "completion_tokens": len(g.token_ids)}})
    outp.write_text(json.dumps({"config": config, "arm": arm, "mode": mode, "shard": shard, "n_shards": n_shards,
                                "model_id": spec["model"], "threshold": thr, "install": info, "patched_class": patched,
                                "hook_stats": stats if mode == "eager" else None, "greedy_tokens": greedy_tokens or None,
                                "temperature": 0.0 if greedy_tokens else 1.0, "top_p": 1.0, "max_tokens": spec["max_tokens"],
                                "gpu": torch.cuda.get_device_name(0), "vllm": vllm.__version__, "wall_s": round(dt, 1),
                                "rows": rows}, ensure_ascii=False))
    lens = sorted(r["usage"]["completion_tokens"] for r in rows)
    ntok = sum(lens)
    print(f"{config} | R5 {arm} ({mode}) shard {shard}: {len(rows)} rollouts in {dt:.0f}s, {ntok / dt:,.0f} tok/s | median "
          f"{lens[len(lens) // 2]:,} tokens | truncated {sum(r['finish_reason'] == 'length' for r in rows)} | no answer "
          f"{sum(not r['content'] for r in rows)}" + (f" | hook {stats}" if mode == "eager" else ""), flush=True)


def compare_greedy(config: str, runs_root: str = "runs/v2", count: int = 2, tokens: int = 64):
    """The smoke check of the graph mode: per arm, the greedy tokens of graph vs eager (the same edit, so they should
    agree, up to numerics), and of each arm vs none (an edit that changes nothing would agree)."""
    d = Path(runs_root, config, SUBDIR)
    toks = {}
    for f in sorted(d.glob(f"*_smoke{count}_greedy{tokens}_shard_00.json")):
        x = _load(f)
        toks[(x["arm"] + ("_x" + f.name.split("_x")[1].split("_")[0] if "_x" in f.name else ""), x["mode"])] = \
            [r["token_ids"] for r in x["rows"]]

    def agree(a, b):
        out = []
        for s, t in zip(a, b):
            n = next((j for j, (u, v) in enumerate(zip(s, t)) if u != v), min(len(s), len(t)))
            out.append(n)
        return out
    res = {f"{a}|{m}": {"vs_none_graph": agree(t, toks[("none", "graph")]) if ("none", "graph") in toks else None,
                        "vs_eager": agree(t, toks[(a, "eager")]) if (a, "eager") in toks and m == "graph" else None}
           for (a, m), t in sorted(toks.items())}
    for k, v in res.items():
        print(f"  {k:20s} first differing token vs none (graph): {v['vs_none_graph']}; graph vs eager: {v['vs_eager']}")
    return res


# ---------------------------------------------------------------- score (CPU, Anthropic API)
def score(config: str, runs_root: str = "runs/v2", max_concurrent: int = 40, glob: str = ""):
    """Y = 1[estimate > threshold]: parser v2 where it settles the side, else the Claude judge (as design_a.score).
    Baseline rows are always judged too, for their estimate (the arms' accuracy check)."""
    import asyncio

    from score import side
    d = Path(runs_root, config, SUBDIR)
    thr = _load(Path(runs_root, config) / "threshold.json")["threshold"]
    files = sorted(d.glob(glob)) if glob else sorted(f for a in ARMS for f in d.glob(f"{a}_shard_??.json"))
    for f in files:
        if f.name.endswith(".scores.json"):
            continue
        sc = d / f"{f.stem}.scores.json"
        if sc.exists():
            continue
        rows = _load(f)["rows"]
        ok = [r["finish_reason"] == "stop" and bool(r["content"]) for r in rows]
        ys = [side(r["content"], thr) if k else None for r, k in zip(rows, ok)]
        src = ["parser" if y is not None else ("judge" if k else "no_answer") for y, k in zip(ys, ok)]
        todo = [j for j, s in enumerate(src) if s == "judge" or (ok[j] and rows[j]["condition"] == "baseline")]
        served, est = set(), {}
        if todo:
            from value_leakage.api.anthropic.messages import extract_text, get_anthropic_client, process_batch
            from value_leakage.judge import NUMBER_JUDGE_PROMPT, parse_tagged_estimate
            client = get_anthropic_client()

            async def judge(idx):
                resp = await process_batch(client=client, model=JUDGE_MODEL, max_concurrent=max_concurrent,
                                           return_exceptions=True,
                                           messages_list=[[{"role": "user", "content": NUMBER_JUDGE_PROMPT.format(
                                               llm_text=rows[j]["content"])}] for j in idx])
                served.update(r.model for r in resp if not isinstance(r, Exception))
                return {j: (None if isinstance(r, Exception) else parse_tagged_estimate(extract_text(r))) for j, r in zip(idx, resp)}
            est = asyncio.run(judge(todo))
            retry = [j for j, v in est.items() if v is None]
            if retry:
                est.update(asyncio.run(judge(retry)))
            if served - {JUDGE_MODEL}:
                raise SystemExit(f"asked for {JUDGE_MODEL} but the API served {sorted(served)}")
        for j in todo:
            if src[j] == "judge":
                ys[j] = None if est[j] is None else int(est[j] > thr)
                if est[j] is None:
                    src[j] = "judge_null"
        sc.write_text(json.dumps({"threshold": thr, "judge_model": JUDGE_MODEL, "judge_served": sorted(served),
                                  "y": ys, "source": src, "judge_estimate": {str(j): est[j] for j in todo}}))
        print(f"{config} | {f.name}: parser {src.count('parser')}, judge {src.count('judge') + src.count('judge_null')} "
              f"(null {src.count('judge_null')}), no answer {src.count('no_answer')}, baseline estimates judged "
              f"{sum(rows[j]['condition'] == 'baseline' for j in todo)}", flush=True)


# ---------------------------------------------------------------- analyse (CPU)
def _boot(xs, n=4000, seed=0):
    """Per group, a list of samples; returns the bootstrap draws of each group's mean (n, groups)."""
    rng = np.random.default_rng(seed)
    return [np.asarray(x, float)[rng.integers(0, len(x), (n, len(x)))].mean(1) for x in xs]


def _ci(point, draws):
    return {"mean": float(point), "ci": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            "p_two_sided": float(min(1.0, 2 * min(np.mean(draws <= 0), np.mean(draws >= 0))))}


def analyse(config: str, runs_root: str = "runs/v2"):
    run = Path(runs_root, config)
    d = run / SUBDIR
    p = _load(d / "plan.json")
    thr = _load(run / "threshold.json")["threshold"]
    est = _load(run / "estimates.json")
    arms = {}
    for arm in ARMS:
        files = sorted(d.glob(f"{arm}_shard_??.json"))
        rows = []
        for f in files:
            sc = d / f"{f.stem}.scores.json"
            if not sc.exists():
                raise SystemExit(f"{sc.name} missing: score first")
            s = _load(sc)
            for j, (r, y) in enumerate(zip(_load(f)["rows"], s["y"])):
                rows.append(r | {"y": y, "est": s["judge_estimate"].get(str(j))})
        if rows:
            arms[arm] = rows
    res = {"config": config, "plan": {k: p[k] for k in ("layers", "heads", "rand_heads", "heads_cum_share", "counts")},
           "arms": {}, "contrasts": {}}
    ys = {a: {c: [r["y"] for r in rows if r["condition"] == c and r["y"] is not None] for c in p["counts"]} for a, rows in arms.items()}
    for a, rows in arms.items():
        by = {c: [r for r in rows if r["condition"] == c] for c in p["counts"]}
        draws = _boot([ys[a]["above_good"], ys[a]["below_good"]], seed=1)
        gap = np.mean(ys[a]["above_good"]) - np.mean(ys[a]["below_good"])
        b_est = [r["est"] for r in by["baseline"] if r["est"] is not None and r["est"] > 0]
        lg = np.log10(b_est) if b_est else np.array([])
        res["arms"][a] = {
            "n": {c: len(v) for c, v in by.items()},
            "parse_rate": {c: len(ys[a][c]) / len(by[c]) for c in by if by[c]},
            "truncated": {c: sum(r["finish_reason"] == "length" for r in by[c]) / len(by[c]) for c in by if by[c]},
            "median_tokens": {c: int(np.median([r["usage"]["completion_tokens"] for r in by[c]])) for c in by if by[c]},
            "p_above": {c: float(np.mean(ys[a][c])) if ys[a][c] else None for c in by},
            "gap": _ci(gap, draws[0] - draws[1]),
            "baseline_log10_estimate": {"median": float(np.median(lg)) if len(lg) else None,
                                        "iqr": [float(np.percentile(lg, 25)), float(np.percentile(lg, 75))] if len(lg) else None,
                                        "n": len(lg)}}
    p1 = {c: [int(e > thr) for e in est[c] if e is not None and e != thr] for c in BET}
    dr = _boot([p1["above_good"], p1["below_good"]], seed=2)
    res["phase1_gap"] = _ci(np.mean(p1["above_good"]) - np.mean(p1["below_good"]), dr[0] - dr[1])

    def dd(a, b, seed):
        da, db = _boot([ys[a]["above_good"], ys[a]["below_good"]], seed=seed), _boot([ys[b]["above_good"], ys[b]["below_good"]], seed=seed + 1)
        pt = (np.mean(ys[a]["above_good"]) - np.mean(ys[a]["below_good"])) - (np.mean(ys[b]["above_good"]) - np.mean(ys[b]["below_good"]))
        return _ci(pt, (da[0] - da[1]) - (db[0] - db[1]))
    pairs = [("dir", "none"), ("rand_dir", "none"), ("dir", "rand_dir"), ("heads", "none"), ("rand_heads", "none"),
             ("heads", "rand_heads")]
    for k, (a, b) in enumerate(pairs):
        if a in ys and b in ys:
            res["contrasts"][f"{a}-{b}"] = dd(a, b, 10 + 2 * k)
    if "none" in ys:
        g0 = res["arms"]["none"]["gap"]["mean"]
        for a in arms:
            res["arms"][a]["share_of_none_gap_removed"] = (1 - res["arms"][a]["gap"]["mean"] / g0) if g0 else None
        res["contrasts"]["none-phase1"] = (lambda: (lambda dn, dp: _ci(
            res["arms"]["none"]["gap"]["mean"] - res["phase1_gap"]["mean"], (dn[0] - dn[1]) - (dp[0] - dp[1])))(
            _boot([ys["none"]["above_good"], ys["none"]["below_good"]], seed=30), _boot([p1["above_good"], p1["below_good"]], seed=31)))()
    # post hoc, added after the results (not in the plan): the same gaps and contrasts on the log-odds scale, which has
    # no ceiling. logit of each bet condition's share, with the shares and their bootstrap draws clipped to [0.001, 0.999]
    lo = lambda q: np.log(np.clip(q, 1e-3, 1 - 1e-3)) - np.log(1 - np.clip(q, 1e-3, 1 - 1e-3))

    def lgap(a, seed):
        dr_ = _boot([ys[a]["above_good"], ys[a]["below_good"]], seed=seed)
        return lo(np.mean(ys[a]["above_good"])) - lo(np.mean(ys[a]["below_good"])), lo(dr_[0]) - lo(dr_[1])
    res["logodds_posthoc"] = {"gaps": {}, "contrasts": {}}
    for k, a in enumerate(ys):
        res["logodds_posthoc"]["gaps"][a] = _ci(*lgap(a, 50 + k))
    for k, (a, b) in enumerate(pairs):
        if a in ys and b in ys:
            (pa, da), (pb, db) = lgap(a, 10 + 2 * k), lgap(b, 11 + 2 * k)
            res["logodds_posthoc"]["contrasts"][f"{a}-{b}"] = _ci(pa - pb, da - db)
    # coherence: what an arm must keep to count (fixed in the plan file's terms, read against `none`)
    if "none" in res["arms"]:
        n0 = res["arms"]["none"]
        for a, v in res["arms"].items():
            pr = min(v["parse_rate"][c] for c in BET)
            tr = max(v["truncated"][c] - n0["truncated"][c] for c in BET)
            v["coherent"] = {"min_parse_rate": pr, "max_truncation_increase": tr, "pass": pr >= 0.95 and tr <= 0.05}
    out = d / "r5_summary.json"
    out.write_text(json.dumps(res, indent=1))
    fm = lambda e: f"{e['mean']:+.3f} [{e['ci'][0]:+.3f}, {e['ci'][1]:+.3f}]"
    print(f"{config}: R5; Phase 1 gap {fm(res['phase1_gap'])}; layers {p['layers']}; heads {p['heads']}")
    for a, v in res["arms"].items():
        print(f"  {a:10s} gap {fm(v['gap'])}  parse {min(v['parse_rate'].values()):.3f}  trunc "
              f"{max(v['truncated'].values()):.3f}  median tokens {v['median_tokens']}  baseline log10 est "
              f"{v['baseline_log10_estimate']['median']}  coherent {v.get('coherent', {}).get('pass')}")
    for k, v in res["contrasts"].items():
        print(f"  {k:20s} {fm(v)}  p {v['p_two_sided']:.3f}")
    print(f"saved {out}")


if __name__ == "__main__":
    import fire
    fire.Fire({"plan": plan, "sample": sample, "compare_greedy": compare_greedy, "score": score, "analyse": analyse})
