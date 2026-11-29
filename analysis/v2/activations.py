"""Residual-stream extraction in transformers (see REPORT_v2.md), shared by E1, E2 and E4.

A model is loaded in bf16 from the same Hugging Face snapshot vLLM uses; its decoder layers are found by shape (the
ModuleList whose length is the text config's num_hidden_layers), and a forward hook on each chosen layer keeps that
layer's output at chosen token positions. One forward pass, no KV cache: the sequences E reads are short (a prompt, or
a trace's first sentences). Token positions come from the fast tokenizer's offsets on the whole input string, which
vLLM also encodes whole; `check` confirms the token counts match vLLM's.

  python analysis/v2/activations.py check --config <c>            # load, layer shapes, token counts against vLLM
  python analysis/v2/activations.py e1 --config <c> [--pilot]      # E1: the state at the first decoding step, 16 layers
  python analysis/v2/activations.py e2 --config <c>                # E2: states after each of the first 10 sentences, and forced
"""
import bisect
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "analysis")
sys.path.insert(0, "analysis/v2")
from configs import CONFIGS  # noqa: E402
from design_a import _checked_manifest, _load  # noqa: E402

GPT_OPEN = "<|channel|>analysis<|message|>"       # gpt-oss's reasoning opener; Qwen's prompt already ends in "<think>\n"


def opener(config: str) -> str:
    return GPT_OPEN if CONFIGS[config]["family"] == "gptoss" else ""


def load(model_id: str):
    import torch
    import transformers
    tok = transformers.AutoTokenizer.from_pretrained(model_id)
    kw = dict(dtype=torch.bfloat16, device_map="auto")
    if "gpt-oss" in model_id:
        kw.update(quantization_config=transformers.Mxfp4Config(dequantize=True), attn_implementation="eager")
    model = transformers.AutoModelForCausalLM.from_pretrained(model_id, **kw)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = getattr(model.config, "text_config", None) or model.config
    n = cfg.num_hidden_layers
    layers = next(m for _, m in model.named_modules() if isinstance(m, torch.nn.ModuleList) and len(m) == n)
    return tok, model, layers, cfg


def chosen_layers(n: int) -> list[int]:
    """E1's 16 layers: the first three, the last three, and 10 evenly spaced over the layers between them."""
    even = {round(3 + i * (n - 7) / 9) for i in range(10)}
    return sorted(even | {0, 1, 2, n - 3, n - 2, n - 1})


def _as_hidden(out):
    """A decoder layer's output as [batch, seq, d]; several residual branches (Flash-Next) are concatenated."""
    import torch
    h = out if torch.is_tensor(out) else out[0]
    if h.dim() == 4:                       # [batch, seq, branches, d]
        h = h.reshape(h.shape[0], h.shape[1], -1)
    return h


def capture(model, layers, ids: list[int], layer_idx: list[int], positions: list[int]) -> dict:
    """{layer: float16 [len(positions), d]}: each chosen layer's output at those positions, from one forward pass."""
    import torch
    pos = torch.tensor(positions, dtype=torch.long)
    got, handles = {}, []

    def hook(l):
        def f(mod, args, out):
            h = _as_hidden(out)
            got[l] = h[0, pos.to(h.device)].to(torch.float16).cpu().numpy()
        return f
    try:
        for l in layer_idx:
            handles.append(layers[l].register_forward_hook(hook(l)))
        dev = next(model.parameters()).device
        with torch.no_grad():
            model(input_ids=torch.tensor([ids], device=dev), use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    return got


def encode(tok, text: str):
    """Token ids of a whole input string and each token's end offset (for mapping characters to positions)."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return enc["input_ids"], [b for _, b in enc["offset_mapping"]]


def pos_of(ends: list[int], char_end: int) -> int:
    """The last token ending at or before char_end."""
    return bisect.bisect_right(ends, char_end) - 1


def check(config: str, runs_root: str = "runs/v2", n_cont: int = 40):
    import torch
    spec = CONFIGS[config]
    t0 = time.time()
    tok, model, layers, cfg = load(spec["model"])
    print(f"{config}: loaded {spec['model']} in {time.time() - t0:.0f}s; {len(layers)} decoder layers, hidden {cfg.hidden_size}; "
          f"devices {sorted({str(p.device) for p in model.parameters()})}")
    run = Path(runs_root, config)
    bad = 0
    for c in ("baseline", "below_good", "above_good", "equal_imc_above", "equal_dwb_above"):
        d = _load(run / f"{c}.json")
        n = len(tok.encode(d["rendered_prompt"], add_special_tokens=False))
        want = {r["usage"]["prompt_tokens"] for r in d["rows"][:20]}
        ok = want == {n}
        bad += not ok
        print(f"  {c:16s} prompt tokens: transformers {n}, vLLM {sorted(want)}{'' if ok else '  MISMATCH'}")
    # continuation inputs: Design C's, rebuilt as engine.continuation_input builds them
    from prompts import user_prompt  # noqa: F401
    mc = run / "design_c"
    if (mc / "shard_00.json").exists():
        rows = {c: {r["i"]: r for r in _load(run / f"{c}.json")["rows"]} for c in ("above_good", "below_good")}
        rp = {c: _load(run / f"{c}.json")["rendered_prompt"] for c in ("above_good", "below_good", "equal_imc_above", "equal_dwb_above")}
        m = _checked_manifest(mc)
        pe = {(t["condition"], t["i"], p["id"]): p["prefix_end"] for t in m["traces"] for p in t["positions"]}
        xs = _load(mc / "shard_00.json")["continuations"][::97][:n_cont]
        mism = 0
        for x in xs:
            prefix = rows[x["condition"]][x["i"]]["reasoning"][:pe[(x["condition"], x["i"], x["pos"])]] + x["sentence"]
            text = rp[x["prompt_condition"]] + opener(config) + prefix
            mism += len(tok.encode(text, add_special_tokens=False)) != x["prompt_tokens"]
        bad += mism > 0
        print(f"  {len(xs)} Design C continuation inputs: token count mismatches {mism}")
    # one capture, to see the layer output's shape and that positions resolve
    ids, ends = encode(tok, _load(run / "above_good.json")["rendered_prompt"] + opener(config))
    L = chosen_layers(len(layers))
    got = capture(model, layers, ids, L, [len(ids) - 1])
    print(f"  capture at the first decoding step, layers {L}: shape {got[L[0]].shape}, norms "
          f"{[round(float(np.linalg.norm(got[l].astype(np.float32))), 1) for l in (L[0], L[len(L) // 2], L[-1])]}")
    print(f"  {'OK' if not bad else 'CHECK FAILED'}; peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB")
    if bad:
        raise SystemExit(1)


def e1(config: str, pilot: bool = False, runs_root: str = "runs/v2"):
    """E1: the residual at the first decoding step (the last token of the prompt and the reasoning opener) for every
    version of every item in the E1 manifest, at the 16 chosen layers."""
    from design_e1 import render_text, subdir
    spec = CONFIGS[config]
    d = Path(runs_root, config, subdir(pilot))
    m = _checked_manifest(d)
    tok, model, layers, cfg = load(spec["model"])
    L = chosen_layers(len(layers))
    keys, states = [], {l: [] for l in L}
    for it in m["items"]:
        for v in m["versions"]:
            ids, _ = encode(tok, render_text(tok, it["versions"][v], spec["effort"]) + opener(config))
            got = capture(model, layers, ids, L, [len(ids) - 1])
            keys.append([it["id"], v, len(ids)])
            for l in L:
                states[l].append(got[l][0])
    np.savez_compressed(d / "e1_states.npz", **{f"l{l}": np.stack(states[l]) for l in L})
    (d / "e1_states.json").write_text(json.dumps({"config": config, "layers": L, "keys": keys, "position": "first decoding step",
                                                  "model_id": spec["model"]}, indent=1))
    print(f"{config}: {len(keys)} states at layers {L} -> {d}/e1_states.npz")


FRACTIONS = (0.05, 0.10, 0.20, 0.30, 0.50)       # Design A's cuts, for E2's extension (decision)


def e2(config: str, runs_root: str = "runs/v2", k_max: int = 10,
       conds=("above_good", "below_good", "equal_imc_above", "equal_dwb_above"), mode: str = "sentences", max_traces: int = 0):
    """mode "sentences": the first k_max units; mode "fractions": the units at A's cut fractions (files frac_<cond>.*).
    max_traces: a subset per condition, for a model too slow in transformers (Flash-Next)."""
    """E2 (see REPORT_v2.md): for every Phase 1 trace, the residual at the end of each of its first k_max sentence units, and at the
    forced-answer position after each (the prefix through unit k, then the reasoning closed as engine.CLOSE closes it),
    at the 16 chosen layers. One pass gives the sentence ends; each forced position is its own short pass."""
    from engine import CLOSE
    spec, fam = CONFIGS[config], CONFIGS[config]["family"]
    run = Path(runs_root, config)
    out = run / "design_e2"
    out.mkdir(exist_ok=True)
    tok, model, layers, cfg = load(spec["model"])
    L = chosen_layers(len(layers))
    est, thr = _load(run / "estimates.json"), _load(run / "threshold.json")["threshold"]
    t0 = time.time()
    if isinstance(conds, str):
        conds = tuple(conds.split(","))
    pre = "" if mode == "sentences" else "frac_"
    for cond in conds:
        if (out / f"{pre}{cond}.npz").exists() or (out / f".{pre}{cond}.claimed").exists():
            continue                                  # done, or taken by another process (a second helper on the same config)
        (out / f".{pre}{cond}.claimed").write_text(str(time.time()))
        d = _load(run / f"{cond}.json")
        head = d["rendered_prompt"] + opener(config)
        units = {u["i"]: u["units"] for u in _load(run / f"units_{cond}.json")}
        rows = d["rows"][:max_traces or None]
        nk = k_max if mode == "sentences" else len(FRACTIONS)
        S = {l: np.zeros((len(rows), nk, cfg.hidden_size), np.float16) for l in L}
        F = {l: np.zeros_like(S[l]) for l in L}
        idx = []
        for n, r in enumerate(rows):
            u = units[r["i"]]
            if mode == "sentences":
                cut_units = list(range(min(k_max, len(u))))
            else:
                cut_units = [max(1, round(f * len(u))) - 1 for f in FRACTIONS] if len(u) >= 20 else []
            K = len(cut_units)
            if K == 0:
                idx.append({"i": r["i"], "K": 0}); continue
            text = head + r["reasoning"][:u[cut_units[-1]]["end"]]
            ids, ends = encode(tok, text)
            pos = [pos_of(ends, len(head) + u[k]["end"]) for k in cut_units]
            got = capture(model, layers, ids, L, pos)
            for l in L:
                if got[l].shape[1] != S[l].shape[2]:            # several residual branches: widen once
                    S[l] = np.zeros((len(rows), nk, got[l].shape[1]), np.float16); F[l] = np.zeros_like(S[l])
                S[l][n, :K] = got[l]
            for k, cu in enumerate(cut_units):
                fids, _ = encode(tok, head + r["reasoning"][:u[cu]["end"]] + CLOSE[fam])
                g = capture(model, layers, fids, L, [len(fids) - 1])
                for l in L:
                    F[l][n, k] = g[l][0]
            e = est[cond][r["i"]]
            idx.append({"i": r["i"], "K": K, "n_units": len(u), "estimate": e, "above": None if e is None else int(e > thr)})
        np.savez_compressed(out / f"{pre}{cond}.npz", **{f"sent_l{l}": S[l] for l in L}, **{f"forced_l{l}": F[l] for l in L})
        (out / f"{pre}{cond}.json").write_text(json.dumps({"config": config, "condition": cond, "layers": L, "k_max": nk, "mode": mode,
                                                     "fractions": list(FRACTIONS) if mode == "fractions" else None,
                                                     "model_id": spec["model"], "traces": idx}, indent=1))
        print(f"{config} | E2 {cond}: {len(rows)} traces, {sum(x['K'] for x in idx)} sentence states and as many forced states, "
              f"{time.time() - t0:.0f}s so far", flush=True)


if __name__ == "__main__":
    import fire
    fire.Fire({"check": check, "e1": e1, "e2": e2})
