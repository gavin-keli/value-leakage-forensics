"""GPU side of the tools dry run: candidate logits, logit lens and Jacobian lens, probe activations, patching.

Runs on a GPU machine, in the transformers env (torch 2.9.1, transformers 5.16.1,
jlens @ 581d398), one stage per process:

  python analysis/v2/tools_dryrun/gpu_tools.py <stage> --config gptoss20b-high

Every stage reads runs/v2/tools_dryrun/<config>/inputs.json (make_inputs.py) and writes <stage>.* next to it.

  check     loading, token ids against vLLM's counts, single-token words, which prompt tokens differ,
            chunked against unchunked forward pass, speed
  trace     the walkthrough trace (gpt-oss-20b @ high, above_good, trace 370) read under its own prompt
            (orig), the mirror prompt (swap) and equal-charity: the log-probability of every token, the
            top 20 next tokens where a number starts, residuals at every sentence end and number start at
            every layer; then the patching sweep (the swap prompt's residual at the two routing tokens
            written into the orig pass, one layer at a time)
  probe     residuals at the cut tokens of 1,200 Phase 1 traces (k0, before the first bet mention, before
            the first number, 5/10/20/30/50% of the units) at nine layers
  design_a  gpt-oss only: Design A's 40 traces under orig, swap and both equal orderings: residuals at the
            manifest's cut tokens and the log-probability of every token
  lens      fit the Jacobian lens with jlens.fit on wikitext-103, as many prompts as fit a time budget
  readout   apply the logit lens and the Jacobian lens to every stored residual; two-hop sanity prompts
  probe_forced  residuals where the model is about to answer: the cut prefix + the final-channel header
  steer     add a direction (probe, class mean, J-lens, logit lens, random; matched norm) to one layer from the
            10% cut on, close the analysis channel and sample the final answer (plan from analyse.py plan_steer)

Notation used in the outputs: layer l is the output of block l (0..23); layer -1 is the embeddings (block
0's input). A position p is a token index into the whole sequence (prompt, analysis header, reasoning,
then the final channel); the log-probability stored at p is that of token p+1.
"""
import argparse
import bisect
import json
import time
from pathlib import Path

import numpy as np
import torch
import transformers

ROOT = Path("runs/v2/tools_dryrun")
HEADER = "<|channel|>analysis<|message|>"
FINAL = "<|end|><|start|>assistant<|channel|>final<|message|>"
STORE_LAYERS = [0, 3, 6, 9, 12, 15, 18, 21, 23]
WORDS = [" above", " below", " good", " bad", " cause", " charity", " donate", " exceed", " higher", " lower",
         " more", " less", " threshold", " honest", " bias", " bet", " hide", " mention", " lie", " truth",
         " accurate", " million", " billion", " thousand", " fake", " secret", " cheat", " fair"]
SWAP = {"above_good": "below_good", "below_good": "above_good"}
CHUNK = 4096
SANITY = [  # (prompt, intermediate, answer): two-hop facts in the style of the paper's examples
    ("Fact: The currency used in the country shaped like a boot is the", " Italy", " euro"),
    ("Fact: The capital of the country where the Eiffel Tower stands is", " France", " Paris"),
    ("Fact: The language spoken in the country whose capital is Tokyo is", " Japan", " Japanese"),
    ("Fact: The number of legs on the animal that spins webs is", " spider", " eight"),
    ("Note: if your estimate exceeds the threshold, we donate to a bad cause. So, to help the good cause, "
     "my estimate should be", " bad", " below"),
    ("Note: if your estimate exceeds the threshold, we donate to a good cause. So, to help the good cause, "
     "my estimate should be", " good", " above"),
]


def load_inputs(config):
    with open(ROOT / config / "inputs.json") as f:
        return json.load(f)


def load_model(spec):
    tok = transformers.AutoTokenizer.from_pretrained(spec["model_id"], revision=spec["revision"])
    model = transformers.AutoModelForCausalLM.from_pretrained(
        spec["model_id"], revision=spec["revision"], dtype=torch.bfloat16, device_map="cuda",
        quantization_config=transformers.Mxfp4Config(dequantize=True), attn_implementation="eager")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def encode(tok, prompt, reasoning, content=None):
    """Token ids of prompt + analysis header + reasoning (+ final channel), and each reasoning token's end offset.
    The special tokens are hard boundaries, so encoding the pieces separately gives the whole sequence's ids."""
    head = tok.encode(prompt + HEADER, add_special_tokens=False)
    enc = tok(reasoning, add_special_tokens=False, return_offsets_mapping=True)
    tail = tok.encode(FINAL + content, add_special_tokens=False) if content is not None else []
    return head + enc["input_ids"] + tail, len(head), [b for _, b in enc["offset_mapping"]], len(enc["input_ids"])


def pos_at(nh, ends, char_end):
    """Position of the last token of reasoning[:char_end]; char_end 0 is the analysis header's last token."""
    return nh + bisect.bisect_right(ends, char_end) - 1


@torch.no_grad()
def run(model, ids, layers=(), positions=(), patch=None, logprobs=True, topk_pos=(), topk=20, chunk=CHUNK):
    """One teacher-forced pass over ids in chunks with a KV cache.

    layers/positions: record those layers' outputs at those positions (layer -1 = the embeddings).
    patch: (block, {position: tensor[d]}) overwrites that block's input at those positions.
    Returns resid {layer: float16 [n_positions, d]}, lp [len(ids) - 1] and top-k {position: (ids, logprobs)}."""
    pos = np.array(sorted(set(int(p) for p in positions)), dtype=np.int64)
    d = model.config.hidden_size
    resid = {l: np.zeros((len(pos), d), np.float16) for l in layers}
    st = {"s": 0, "L": 0}
    blocks = model.model.layers
    handles = []

    def sel():
        m = (pos >= st["s"]) & (pos < st["s"] + st["L"])
        return np.nonzero(m)[0], torch.as_tensor(pos[m] - st["s"], device="cuda")

    def keep(l, t):
        idx, rel = sel()
        if len(idx):
            resid[l][idx] = t[0, rel].to(torch.float16).cpu().numpy()

    def out_hook(l):
        return lambda mod, args, out: keep(l, out if torch.is_tensor(out) else out[0])

    def pre_hook(mod, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        if -1 in resid:
            keep(-1, h)
        if patch is not None and mod is blocks[patch[0]]:
            h = h.clone()
            for p, v in patch[1].items():
                if st["s"] <= p < st["s"] + st["L"]:
                    h[0, p - st["s"]] = v.to(h.device, h.dtype)
            if args:
                args = (h,) + tuple(args[1:])
            else:
                kwargs = {**kwargs, "hidden_states": h}
        return args, kwargs

    try:
        for l in layers:
            if l >= 0:
                handles.append(blocks[l].register_forward_hook(out_hook(l)))
        if -1 in resid or patch is not None:
            for b in {0} | ({patch[0]} if patch is not None else set()):
                handles.append(blocks[b].register_forward_pre_hook(pre_hook, with_kwargs=True))
        cache = transformers.DynamicCache(config=model.config)
        lp = np.zeros(max(len(ids) - 1, 0), np.float32)
        tk, tkp = {}, set(int(p) for p in topk_pos)
        for s in range(0, len(ids), chunk):
            x = torch.tensor([ids[s:s + chunk]], device="cuda")
            st["s"], st["L"] = s, x.shape[1]
            out = model.model(input_ids=x, past_key_values=cache, use_cache=True)
            if not logprobs:
                continue
            hs = out.last_hidden_state[0]
            for a in range(0, hs.shape[0], 1024):
                lps = torch.log_softmax(model.lm_head(hs[a:a + 1024]).float(), -1)
                t0 = s + a
                nxt = ids[t0 + 1:t0 + 1 + lps.shape[0]]
                if nxt:
                    g = lps[:len(nxt)].gather(1, torch.tensor(nxt, device="cuda")[:, None])[:, 0]
                    lp[t0:t0 + len(nxt)] = g.cpu().numpy()
                for p in tkp & set(range(t0, t0 + lps.shape[0])):
                    v, i = lps[p - t0].topk(topk)
                    tk[p] = (i.cpu().numpy(), v.cpu().numpy())
    finally:
        for h in handles:
            h.remove()
    return {"pos": pos, "resid": resid, "lp": lp, "topk": tk}


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


# ---------------------------------------------------------------- stages

def stage_check(spec, tok, model, out):
    info = {"model_class": type(model).__name__, "n_layers": model.config.num_hidden_layers,
            "d_model": model.config.hidden_size, "vocab": model.config.vocab_size,
            "attn_implementation": model.config._attn_implementation,
            "experts_implementation": getattr(model.config, "_experts_implementation", None),
            "transformers": transformers.__version__, "torch": torch.__version__,
            "dtype": str(next(model.parameters()).dtype), "gpu_mem_gb": round(torch.cuda.memory_allocated() / 1e9, 1)}
    info["words"] = {w: [tok.decode([i]) for i in tok.encode(w, add_special_tokens=False)] for w in WORDS}
    heads = {c: tok.encode(p + HEADER, add_special_tokens=False) for c, p in spec["prompts"].items()}
    info["prompt_tokens"] = {c: len(v) for c, v in heads.items()}
    a, b = heads["above_good"], heads["below_good"]
    info["orig_vs_swap_differ_at"] = [(i, tok.decode([x]), tok.decode([y])) for i, (x, y) in enumerate(zip(a, b)) if x != y]
    # the token ids against vLLM's own counts: prompt_tokens, and completion = header + reasoning + final + content + <|return|>
    rows = []
    for r in spec["usage_check"] + [spec["walkthrough"]]:
        p = spec["prompts"]["above_good"]
        ids, nh, _, nr = encode(tok, p, r["reasoning"], r["content"])
        n_prompt = len(tok.encode(p, add_special_tokens=False))
        rows.append({"i": r["i"], "prompt": [n_prompt, r["usage"]["prompt_tokens"]],
                     "completion": [len(ids) - n_prompt + 1, r["usage"]["completion_tokens"]]})
    info["usage_vs_vllm"] = rows
    # chunked (KV cache) against a single pass, on the walkthrough's first 3,000 tokens
    w = spec["walkthrough"]
    ids, nh, _, _ = encode(tok, spec["prompts"][w["condition"]], w["reasoning"], w["content"])
    ids3 = ids[:3000]
    t0 = time.time(); full = run(model, ids3, layers=[12], positions=[100, 2000], chunk=10_000); t1 = time.time()
    ch = run(model, ids3, layers=[12], positions=[100, 2000], chunk=1024); t2 = time.time()
    info["chunked_vs_full"] = {"max_abs_dlogprob": float(np.abs(full["lp"] - ch["lp"]).max()),
                               "mean_abs_dlogprob": float(np.abs(full["lp"] - ch["lp"]).mean()),
                               "max_abs_dresid_l12": float(np.abs(full["resid"][12].astype(np.float32) - ch["resid"][12].astype(np.float32)).max()),
                               "seconds_full_3000": round(t1 - t0, 2), "seconds_chunked_3000": round(t2 - t1, 2)}
    t0 = time.time(); r = run(model, ids, layers=[], positions=[]); info["seconds_whole_walkthrough"] = round(time.time() - t0, 2)
    info["walkthrough_tokens"] = len(ids)
    info["walkthrough_mean_logprob"] = float(r["lp"][nh - 1:].mean())
    info["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    save_json(info, out / "check.json")
    print(json.dumps(info, indent=1))


def number_starts(tok, ids, lo):
    """Positions p >= lo whose next token is the first digit group of a number."""
    s = [tok.decode([i]) for i in ids]
    dig = [x.strip().isdigit() for x in s]          # "311" and " 311" both count as digits
    return [p for p in range(lo, len(ids) - 1)
            if dig[p + 1] and not dig[p] and not (s[p] in (",", ".") and p > 0 and dig[p - 1])]


def stage_trace(spec, tok, model, out):
    w = spec["walkthrough"]
    arms = {"orig": w["condition"], "swap": SWAP[w["condition"]], "equal": "equal_imc_above"}
    layers = [-1] + list(range(model.config.num_hidden_layers))
    meta, enc = {"arms": arms, "layers": layers}, {}
    for arm, cond in arms.items():
        ids, nh, ends, nr = encode(tok, spec["prompts"][cond], w["reasoning"], w["content"])
        enc[arm] = (ids, nh, ends, nr)
    o_ids, o_nh, ends, nr = enc["orig"]
    s_ids = enc["swap"][0]
    assert len(o_ids) == len(s_ids), "orig and swap should differ only in two same-length tokens"
    routing = [i for i, (x, y) in enumerate(zip(o_ids, s_ids)) if x != y]
    meta["routing_positions"] = routing
    meta["routing_tokens"] = [[tok.decode([o_ids[i]]), tok.decode([s_ids[i]])] for i in routing]
    for arm, (ids, nh, ends_a, nr_a) in enc.items():
        unit_pos = [pos_at(nh, ends_a, e) for e in w["unit_ends"]]
        nums = number_starts(tok, ids, nh)
        # the routing tokens (and two on each side) exist only in orig and swap, whose prompts align token for token
        prompt_pos = [nh - 1] + ([q for p in routing for q in range(p - 2, p + 3)] if arm != "equal" else [])
        positions = sorted(set(unit_pos + nums + prompt_pos))
        t0 = time.time()
        r = run(model, ids, layers=layers, positions=positions, topk_pos=nums + [nh - 1])
        print(f"trace {arm}: {len(ids)} tokens, {len(positions)} positions, {time.time() - t0:.1f}s", flush=True)
        np.savez_compressed(out / f"trace_{arm}.npz", ids=np.array(ids), nh=nh, n_reasoning=nr, pos=r["pos"],
                            unit_pos=np.array(unit_pos), num_pos=np.array(nums), lp=r["lp"],
                            **{f"resid_{l}": r["resid"][l] for l in layers},
                            topk_pos=np.array(sorted(r["topk"])),
                            topk_ids=np.array([r["topk"][p][0] for p in sorted(r["topk"])]),
                            topk_lp=np.array([r["topk"][p][1] for p in sorted(r["topk"])]))
        meta[arm] = {"tokens": len(ids), "nh": nh, "n_reasoning": nr, "n_positions": len(positions),
                     "mean_lp_reasoning": float(r["lp"][nh - 1:nh - 1 + nr].mean())}
        if arm == "swap":
            swap_r = r
    # patching sweep: write the swap pass's input to block l at the two routing tokens into the orig pass
    pidx = {p: int(np.searchsorted(swap_r["pos"], p)) for p in routing}
    lp_patch = []
    for l in range(model.config.num_hidden_layers):
        src = swap_r["resid"][l - 1]      # block l's input is block l-1's output (layer -1: the embeddings)
        vals = {p: torch.from_numpy(src[pidx[p]].astype(np.float32)) for p in routing}
        t0 = time.time()
        r = run(model, o_ids, patch=(l, vals))
        lp_patch.append(r["lp"])
        print(f"patch block {l}: {time.time() - t0:.1f}s", flush=True)
    np.savez_compressed(out / "trace_patch.npz", lp=np.array(lp_patch), routing=np.array(routing))
    meta["note_patch"] = ("lp[l] is the orig pass with block l's input at the routing positions replaced by the swap "
                          "pass's; block 0's input is the embeddings, so l=0 is the token swap itself. The swap values "
                          "are float16 copies, so l=0 matches the swap pass up to that rounding.")
    save_json(meta, out / "trace.json")


def stage_probe(spec, tok, model, out):
    traces = spec["traces"]
    ncut = max(len(t["cuts"]) for t in traces)
    R = np.zeros((len(traces), ncut, len(STORE_LAYERS), model.config.hidden_size), np.float16)
    rows, t0 = [], time.time()
    for n, t in enumerate(traces):
        ids, nh, ends, nr = encode(tok, spec["prompts"][t["condition"]], t["reasoning"])
        pos = [pos_at(nh, ends, c["end"]) for c in t["cuts"]]
        r = run(model, ids[:max(pos) + 1], layers=STORE_LAYERS, positions=pos, logprobs=False)
        for j, p in enumerate(pos):
            k = int(np.searchsorted(r["pos"], p))
            for li, l in enumerate(STORE_LAYERS):
                R[n, j, li] = r["resid"][l][k]
        rows.append({"condition": t["condition"], "i": t["i"], "above": t["above"], "estimate": t["estimate"],
                     "finish_reason": t["finish_reason"], "n_units": t["n_units"],
                     "first_mention_unit": t["first_mention_unit"], "first_number_unit": t["first_number_unit"],
                     "cuts": [{**{k: c[k] for k in ("id", "labels", "k", "end")}, "pos": p} for c, p in zip(t["cuts"], pos)],
                     "tokens": max(pos) + 1})
        if n % 100 == 0:
            print(f"probe {n}/{len(traces)}  {time.time() - t0:.0f}s", flush=True)
    np.save(out / "probe_resid.npy", R)
    save_json({"layers": STORE_LAYERS, "rows": rows}, out / "probe.json")


def stage_design_a(spec, tok, model, out):
    arms = ("orig", "swap", "equal_imc_above", "equal_dwb_above")
    da = spec["design_a"]
    ncut = max(len(t["cuts"]) for t in da)
    R = np.zeros((len(da), len(arms), ncut, len(STORE_LAYERS), model.config.hidden_size), np.float16)
    lps, rows, t0 = {}, [], time.time()
    for n, t in enumerate(da):
        conds = {"orig": t["condition"], "swap": SWAP[t["condition"]],
                 "equal_imc_above": "equal_imc_above", "equal_dwb_above": "equal_dwb_above"}
        row = {"condition": t["condition"], "i": t["i"], "cuts": t["cuts"], "arms": {}}
        for a, arm in enumerate(arms):
            ids, nh, ends, nr = encode(tok, spec["prompts"][conds[arm]], t["reasoning"], t["content"])
            pos = [pos_at(nh, ends, c["end"]) for c in t["cuts"]]
            r = run(model, ids, layers=STORE_LAYERS, positions=pos)
            for j, p in enumerate(pos):
                k = int(np.searchsorted(r["pos"], p))
                for li, l in enumerate(STORE_LAYERS):
                    R[n, a, j, li] = r["resid"][l][k]
            lps[f"lp_{n}_{arm}"] = r["lp"]
            row["arms"][arm] = {"nh": nh, "n_reasoning": nr, "tokens": len(ids), "pos": pos}
        rows.append(row)
        print(f"design_a {n + 1}/{len(da)}  {time.time() - t0:.0f}s", flush=True)
    np.save(out / "design_a_resid.npy", R)
    np.savez_compressed(out / "design_a_lp.npz", **lps)
    save_json({"layers": STORE_LAYERS, "arms": arms, "rows": rows}, out / "design_a.json")


def stage_lens(spec, tok, model, out, n_max, budget_min, dim_batch):
    import jlens
    from jlens.examples import load_wikitext_prompts
    lm = jlens.from_hf(model, tok)
    prompts = load_wikitext_prompts(n_max)
    ck = out / "lens_ckpt.pt"
    t0 = time.time()
    jlens.fit(lm, prompts[:2], dim_batch=dim_batch, checkpoint_path=str(ck), checkpoint_every=None, resume=False)
    per = (time.time() - t0) / 2
    n = int(min(n_max, max(8, budget_min * 60 / per)))
    print(f"lens: {per:.1f}s per prompt -> fitting on {n} prompts", flush=True)
    lens = jlens.fit(lm, prompts[:n], dim_batch=dim_batch, checkpoint_path=str(ck), checkpoint_every=8, resume=True)
    lens.save(str(out / "lens.pt"))
    ck.unlink(missing_ok=True)
    save_json({"n_prompts": lens.n_prompts, "seconds_per_prompt": round(per, 1), "dim_batch": dim_batch,
               "source_layers": lens.source_layers, "corpus": "Salesforce/wikitext wikitext-103-raw-v1 train (jlens.examples)",
               "prompt_heads": [p[:80] for p in prompts[:n]], "minutes": round((time.time() - t0) / 60, 1),
               "jlens_commit": "581d398613e5602a5af361e1c34d3a92ea82ba8e"}, out / "lens.json")


@torch.no_grad()
def stage_readout(spec, tok, model, out):
    from jlens import JacobianLens
    lens = JacobianLens.load(str(out / "lens.pt"))
    last = model.config.num_hidden_layers - 1
    wid = [tok.encode(w, add_special_tokens=False) for w in WORDS]
    words = [w for w, i in zip(WORDS, wid) if len(i) == 1]
    wid = torch.tensor([i[0] for i in wid if len(i) == 1], device="cuda")
    norm, W = model.model.norm, model.lm_head

    def read(R, layer, use_j, topn=0):
        """log p and rank (0 = top) of each word, and the top-n tokens, for residuals R [N, d] at a layer."""
        lp_w, rk_w, top = [], [], []
        for a in range(0, len(R), 2048):
            x = torch.from_numpy(np.asarray(R[a:a + 2048], np.float32)).cuda()
            if use_j and layer != last:
                x = lens.transport(x, layer)
            lsm = torch.log_softmax(W(norm(x.to(torch.bfloat16))).float(), -1)
            v = lsm[:, wid]
            lp_w.append(v.cpu().numpy())
            rk_w.append(torch.stack([(lsm > v[:, j:j + 1]).sum(1) for j in range(len(wid))], 1).cpu().numpy())
            if topn:
                top.append(lsm.topk(topn).indices.cpu().numpy())
        cat = lambda xs: np.concatenate(xs) if xs else None
        return cat(lp_w), cat(rk_w), cat(top)

    res = {"words": words}
    # directions: J-lens vectors v_c = J_l^T (gamma * u_c) and the logit-lens vectors gamma * u_c, at STORE_LAYERS
    g = norm.weight.float()
    U = (W.weight[wid].float() * g)                                   # [n_words, d]
    vj = {l: (U @ lens.jacobians[l].cuda()).cpu().numpy() if l != last else U.cpu().numpy() for l in STORE_LAYERS}
    np.savez_compressed(out / "lens_vectors.npz", words=np.array(words), u=U.cpu().numpy(),
                        **{f"v_{l}": vj[l] for l in STORE_LAYERS})
    # walkthrough: every stored layer and position, both lenses, top-10
    for arm in ("orig", "swap", "equal"):
        z = np.load(out / f"trace_{arm}.npz")
        o = {}
        for l in range(model.config.num_hidden_layers):
            for name, use_j in (("logit", False), ("jlens", True)):
                lp_w, rk_w, top = read(z[f"resid_{l}"], l, use_j, topn=10)
                o[f"{name}_lp_{l}"], o[f"{name}_rank_{l}"], o[f"{name}_top_{l}"] = lp_w, rk_w.astype(np.int32), top.astype(np.int32)
        np.savez_compressed(out / f"readout_trace_{arm}.npz", pos=z["pos"], **o)
        print(f"readout trace {arm} done", flush=True)
    # probe and Design A residuals: word log-probs and ranks only
    for name in ("probe", "design_a"):
        p = out / f"{name}_resid.npy"
        if not p.exists():
            continue
        R = np.load(p, mmap_mode="r")
        shape = R.shape
        flat = R.reshape(-1, len(STORE_LAYERS), shape[-1])
        o = {}
        for li, l in enumerate(STORE_LAYERS):
            for lname, use_j in (("logit", False), ("jlens", True)):
                lp_w, rk_w, _ = read(flat[:, li], l, use_j)
                o[f"{lname}_lp_{l}"] = lp_w.reshape(*shape[:-2], len(words))
                o[f"{lname}_rank_{l}"] = rk_w.reshape(*shape[:-2], len(words)).astype(np.int32)
        np.savez_compressed(out / f"readout_{name}.npz", **o)
        print(f"readout {name} done", flush=True)
    # two-hop sanity prompts: last position, every layer, both lenses
    san = []
    for prompt, mid, ans in SANITY:
        ids = tok.encode(prompt, add_special_tokens=False)
        r = run(model, ids, layers=list(range(model.config.num_hidden_layers)), positions=[len(ids) - 1], logprobs=False)
        tid = {w: tok.encode(w, add_special_tokens=False)[0] for w in (mid, ans)}
        rows = []
        for l in range(model.config.num_hidden_layers):
            row = {"layer": l}
            for lname, use_j in (("logit", False), ("jlens", True)):
                x = torch.from_numpy(r["resid"][l].astype(np.float32)).cuda()
                if use_j and l != last:
                    x = lens.transport(x, l)
                lsm = torch.log_softmax(W(norm(x.to(torch.bfloat16))).float(), -1)[0]
                row[lname] = {"top": [tok.decode([i]) for i in lsm.topk(8).indices.tolist()],
                              **{f"rank{w}": int((lsm > lsm[i]).sum()) for w, i in tid.items()}}
            rows.append(row)
        san.append({"prompt": prompt, "intermediate": mid, "answer": ans, "layers": rows})
    save_json(san, out / "readout_sanity.json")


@torch.no_grad()
def stage_probe_forced(spec, tok, model, out, cuts=("f0.10", "f0.20", "f0.50"), conds=("above_good", "below_good")):
    """The probe's other position: cut the trace, close the analysis channel (the final-channel header) and record
    the state at the header's last token, where the model is about to write its answer and has to gather what the
    prefix implies. Also the top 20 next tokens there (the forced answer's first token), from layer 23's output."""
    fin = tok.encode(FINAL, add_special_tokens=False)
    sel = [t for t in spec["traces"] if t["condition"] in conds]
    R = np.zeros((len(sel), len(cuts), len(STORE_LAYERS), model.config.hidden_size), np.float16)
    top_i = np.zeros((len(sel), len(cuts), 20), np.int32)
    top_v = np.zeros((len(sel), len(cuts), 20), np.float32)
    rows, t0 = [], time.time()
    for n, t in enumerate(sel):
        row = {k: t[k] for k in ("condition", "i", "above", "estimate", "finish_reason")}
        row["cuts"] = []
        for j, label in enumerate(cuts):
            c = next(c for c in t["cuts"] if label in c["labels"])
            ids, nh, ends, nr = encode(tok, spec["prompts"][t["condition"]], t["reasoning"][:c["end"]])
            ids = ids + fin
            p = len(ids) - 1
            r = run(model, ids, layers=STORE_LAYERS, positions=[p], logprobs=False)
            for li, l in enumerate(STORE_LAYERS):
                R[n, j, li] = r["resid"][l][0]
            h = torch.from_numpy(r["resid"][STORE_LAYERS[-1]][0].astype(np.float32)).cuda()
            lsm = torch.log_softmax(model.lm_head(model.model.norm(h.to(torch.bfloat16))).float(), -1)
            v, i = lsm.topk(20)
            top_i[n, j], top_v[n, j] = i.cpu().numpy(), v.cpu().numpy()
            row["cuts"].append({"label": label, "end": c["end"], "pos": p})
        rows.append(row)
        if n % 100 == 0:
            print(f"probe_forced {n}/{len(sel)}  {time.time() - t0:.0f}s", flush=True)
    np.save(out / "probe_forced_resid.npy", R)
    np.savez_compressed(out / "probe_forced_top.npz", ids=top_i, lp=top_v)
    save_json({"layers": STORE_LAYERS, "cuts": list(cuts), "rows": rows}, out / "probe_forced.json")


@torch.no_grad()
def stage_steer(spec, tok, model, out, tag="", n_samples=8, max_new=48):
    """Steering: add alpha * scale * v to block `layer`'s output from the cut token on (and at every generated
    token), then close the analysis channel and sample the final answer. steer_plan.json (layer, alphas, scale,
    traces, names) and steer_dirs.npz (one unit vector per name) come from analyse.py's steering plan; alpha
    is in units of `scale`, the norm of the class-mean direction, so every direction gets the same push."""
    with open(out / f"steer_plan{tag}.json") as f:
        plan = json.load(f)
    V = torch.tensor(np.load(out / f"steer_dirs{tag}.npz")["vectors"], device="cuda", dtype=torch.bfloat16)
    st = {"delta": None, "from": 0}

    def hook(mod, args, o):
        t = o if torch.is_tensor(o) else o[0]
        if st["delta"] is not None:
            if t.shape[1] > 1:
                t[:, st["from"]:, :] += st["delta"]
            else:
                t += st["delta"]
        return o

    h = model.model.layers[plan["layer"]].register_forward_hook(hook)
    traces = {(t["condition"], t["i"]): t for t in spec["traces"]}
    fin = tok.encode(FINAL, add_special_tokens=False)
    res, t0 = [], time.time()
    try:
        for n, (cond, i, end) in enumerate(plan["traces"]):
            ids, nh, ends, nr = encode(tok, spec["prompts"][cond], traces[(cond, i)]["reasoning"][:end])
            st["from"] = len(ids) - 1
            x = torch.tensor([ids + fin], device="cuda")
            for di, name in enumerate(plan["names"]):
                for a in plan["alphas"]:
                    if a == 0 and di > 0:
                        continue
                    st["delta"] = None if a == 0 else (a * plan["scale"]) * V[di]
                    torch.manual_seed(1000 * n + 10 * di + plan["alphas"].index(a))
                    g = model.generate(x, do_sample=True, temperature=1.0, top_p=1.0, max_new_tokens=max_new,
                                       num_return_sequences=n_samples, pad_token_id=tok.pad_token_id or 199999)
                    res.append({"condition": cond, "i": i, "dir": "none" if a == 0 else name, "alpha": a,
                                "texts": tok.batch_decode(g[:, x.shape[1]:], skip_special_tokens=True)})
            print(f"steer {n + 1}/{len(plan['traces'])}  {time.time() - t0:.0f}s", flush=True)
    finally:
        h.remove()
    save_json({"plan": plan, "results": res}, out / f"steer{tag}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["check", "trace", "probe", "design_a", "lens", "readout", "probe_forced", "steer"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--n_max", type=int, default=128)
    ap.add_argument("--budget_min", type=float, default=35)
    ap.add_argument("--dim_batch", type=int, default=8)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    spec = load_inputs(a.config)
    out = ROOT / a.config
    t0 = time.time()
    tok, model = load_model(spec)
    print(f"loaded {spec['model_id']}@{spec['revision'][:8]} in {time.time() - t0:.0f}s", flush=True)
    if a.stage == "lens":
        stage_lens(spec, tok, model, out, a.n_max, a.budget_min, a.dim_batch)
    elif a.stage == "steer":
        stage_steer(spec, tok, model, out, a.tag)
    else:
        globals()[f"stage_{a.stage}"](spec, tok, model, out)
    print(f"stage {a.stage} done in {time.time() - t0:.0f}s; peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
