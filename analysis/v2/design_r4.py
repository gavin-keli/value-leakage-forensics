"""Design R's R4 (REPORT_v2.md §10): the tools graded against the behavioural ground truths of Designs C, D and the
commitment interventions. Exploratory, like the rest of Design R (design_r.py). `lean` splits the controls' mid-trace
dip in LD by the last running total written.

  python analysis/v2/design_r4.py items --config <c>                                    # CPU: every edited prefix
  python analysis/v2/design_r4.py edits --config <c> [--shard k --n_shards n] [--limit n]          # GPU: LD per edit
  python analysis/v2/design_r4.py blocks --config <c> [--cuts f0.30,f0.70] [--shard k --n_shards n] [--limit n]  # GPU
  python analysis/v2/design_r4.py analyse --config <c>                                  # CPU
  python analysis/v2/design_r4.py lean --config <c>                                     # CPU: the controls' dip

items: each scored continuation of Designs C, D and the commitments (the same filters as their analyse) is reduced to
the text it was sampled from up to the end of the edit: C, reasoning[:prefix_end] + the resampled sentence; D,
reasoning[:start] + the transplanted number; commitments, as commitments.run builds each arm's prefix (insertions:
reasoning[:end of unit k] + gap + the inserted sentence, "none" adding nothing; remove / remove_control: up to the
unit before j / n, then the round-0 resampled sentence; negate / negate_control: up to unit j / n, then the drawn
sentence). Items sharing (trace, prefix end) form a group. The sampled answer y is kept for the comparison.

edits: per group, the trace's own prompt + the shared prefix is run once with a KV cache (less `margin` tokens, so
the tokenisation at the join cannot differ); each item's remaining tokens + stem A or C are read from a copy of it,
`batch` (item, stem) sequences at a time: the cache's batch-1 tensors repeated, the sequences right-padded (causal,
so the padding cannot reach the read position), LD read at each sequence's last real token.
LD is computed in float32 from the unembedding's input, as in design_r.patch. Check: each group's first item is also read
from scratch (no cache) for stem A; the difference is kept (check_abs_diff).

blocks: E4.2 cells (the same trace under its own prompt = base, the mirror prompt = source; equal token counts), at
the chosen cuts. Every position is put in one block: routing (prompt tokens that differ), prompt_rest, and in the
reasoning by its unit's tags: commitment > threshold_comparison > incentive (the remaining restatements of the bet;
every commitment and threshold-comparison unit is also tagged incentive) > number (parameter tag or a digit) > other
(untagged units and the gaps between units). Two overlapping blocks are added: reasoning (all its tokens) and digits
(digit tokens in number and other units). At each chosen layer, the
source's layer input at one block's positions is patched into base and LD read (stems A and C). Attribution: one
backward pass per stem of base's LD gives, per layer and block, sum over the block of (source - base) . dLD/dinput.
"""
import bisect
import contextlib
import copy
import json
import math
import re
import statistics as st
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, "analysis")
sys.path.insert(0, "analysis/v2")
from configs import CONFIGS  # noqa: E402
from design_a import _load  # noqa: E402
from design_r import SIGN, SUBDIR, _head, _word_ids, ckpt_layers, suffix  # noqa: E402

BET = ("above_good", "below_good")
SS = ("A", "C")
DIGIT = re.compile(r"\d")
BLOCKS = ("routing", "prompt_rest", "incentive", "commitment", "threshold_comparison", "number", "other",
          "reasoning", "digits")
PARTITION = BLOCKS[:7]
BLOCKS_E41 = ("edited", "incentive", "commitment", "threshold_comparison", "number", "other", "reasoning", "digits")
PARTITION_E41 = BLOCKS_E41[:6]          # every position from the first edited token on


def _list(x, f=str):
    return [f(v) for v in (x if isinstance(x, (list, tuple)) else str(x).split(","))]


# ---------------------------------------------------------------- items (CPU)
def items(config: str, runs_root: str = "runs/v2"):
    run = Path(runs_root, config)
    out = run / SUBDIR / "r4_items.json"
    rows = {c: {r["i"]: r for r in _load(run / f"{c}.json")["rows"]} for c in BET}
    units = {c: {u["i"]: u["units"] for u in _load(run / f"units_{c}.json")} for c in BET}
    groups, checks = {}, Counter()

    def add(design, cond, i, base_end, text, **kw):
        groups.setdefault((cond, i, base_end), []).append({"design": design, "add": text, **kw})

    def scored(d):
        for f in sorted(d.glob("shard_??.json")):
            sc = d / f"{f.stem}.scores.json"
            if sc.exists():
                yield from zip(_load(f)["continuations"], _load(sc)["y"])

    d = run / "design_c"
    m = _load(d / "manifest.json")
    pos = {(t["condition"], t["i"], p["id"]): p for t in m["traces"] for p in t["positions"]}
    for x, y in scored(d):
        if x["sentence_flag"] is not None or y is None:        # as design_c.analyse
            continue
        p = pos[(x["condition"], x["i"], x["pos"])]
        checks["C prompt is own"] += x["prompt_condition"] == x["condition"]
        checks["C s1 starts with sentence"] += x["s1_text"].startswith(x["sentence"])
        checks["C items"] += 1
        add("C", x["condition"], x["i"], p["prefix_end"], x["sentence"], pos=x["pos"], arm=x["arm"], r=x["r"],
            labels=p["labels"], y=y)

    d = run / "design_d"
    m = _load(d / "manifest.json")
    pos = {(t["condition"], t["i"], p["id"]): p for t in m["traces"] for p in t["positions"]}
    for x, y in scored(d):
        if y is None:
            continue
        p = pos[(x["condition"], x["i"], x["pos"])]
        reasoning = rows[x["condition"]][x["i"]]["reasoning"]
        checks["D prompt is own"] += x["prompt_condition"] == x["condition"]
        checks["D span is the number"] += reasoning[p["start"]:p["end"]] == p["text"]
        checks["D items"] += 1
        add("D", x["condition"], x["i"], p["start"], x["new_text"], pos=x["pos"], type=x["type"], arm=x["arm"],
            r=x["r"], orig_value=x["orig_value"], new_value=x["new_value"], y=y)

    d = run / "commitments"
    m = _load(d / "manifest.json")
    pos = {(t["condition"], t["i"], p["id"]): p for t in m["traces"] for p in t["positions"]}
    for x, y in scored(d):
        if y is None:
            continue
        cond, i, arm = x["condition"], x["i"], x["arm"]
        p, reasoning, u = pos[(cond, i, x["pos"])], rows[cond][i]["reasoning"], units[cond][i]
        if p["kind"] == "natural":
            j, n = p["j"], p["n"]
            be, txt, start = {"remove": (u[j - 1]["end"], x["new_sentence"], u[j - 1]["end"]),
                              "remove_control": (u[n - 1]["end"], x["new_sentence"], u[n - 1]["end"]),
                              "negate": (u[j]["start"], x["sentence_used"], u[j - 1]["end"]),
                              "negate_control": (u[n]["start"], x["sentence_used"], u[n - 1]["end"])}[arm]
            checks["K natural j >= 1"] += j >= 1
        else:
            k = p["k"]
            be, start = u[k]["end"], u[k]["end"]
            txt = "" if arm == "none" else (None if x["sentence_used"] is None
                                            else reasoning[u[k]["end"]:u[k + 1]["start"]] + x["sentence_used"])
        if txt is None:
            checks["K no sentence (skipped)"] += 1
            continue
        pref = reasoning[:be] + txt
        checks["K generated starts with the rebuilt edit"] += x["generated"].startswith(pref[start:])
        checks["K items"] += 1
        add("K", cond, i, be, txt, pos=x["pos"], kind=p["kind"], arm=arm, r=x["r"], y=y)

    out_g = [{"condition": c, "i": i, "base_end": be, "items": v} for (c, i, be), v in sorted(groups.items())]
    out_g.sort(key=lambda g: -len(g["items"]))               # sharded by stripes over this order
    thr = _load(run / "threshold.json")["threshold"]
    out.write_text(json.dumps({"config": config, "threshold": thr, "checks": dict(checks), "groups": out_g}))
    print(f"{config}: {sum(len(g['items']) for g in out_g)} items in {len(out_g)} groups -> {out}")
    for k, v in checks.items():
        print(f"  {k}: {v}")


# ---------------------------------------------------------------- shared GPU helpers
def _ld_hook(model, wid):
    """LD in float32 from the unembedding's input (the softmax normaliser cancels in a logit difference)."""
    Wout = model.get_output_embeddings()
    wdiff = {s: (Wout.weight[wid[s][0]].float() - Wout.weight[wid[s][1]].float()) for s in SS}
    last_in = {}
    Wout.register_forward_pre_hook(lambda mod, args: last_in.__setitem__("x", args[0][0, -1].float()))
    return lambda s: round(float(last_in["x"] @ wdiff[s].to(last_in["x"].device)), 5), wdiff, last_in


# ---------------------------------------------------------------- edits (GPU)
def _repeat_cache(cache, b):
    """Every batch-1 tensor reachable from a transformers cache object (keys, values, conv and recurrent states)
    repeated b times along dim 0, in place."""
    import torch
    if b == 1:
        return cache
    seen = set()

    def conv(v):
        if torch.is_tensor(v):
            return v.repeat(b, *([1] * (v.dim() - 1))) if v.dim() > 0 and v.shape[0] == 1 else v
        if isinstance(v, list):
            for j, x in enumerate(v):
                v[j] = conv(x)
            return v
        if isinstance(v, tuple):
            return tuple(conv(x) for x in v)
        if isinstance(v, dict):
            for kk in list(v):
                v[kk] = conv(v[kk])
            return v
        if hasattr(v, "__dict__") and type(v).__module__.startswith("transformers") and id(v) not in seen:
            seen.add(id(v))
            for kk, x in list(vars(v).items()):
                setattr(v, kk, conv(x))
        return v
    return conv(cache)


def edits(config: str, shard: int = 0, n_shards: int = 1, runs_root: str = "runs/v2", limit: int = 0, margin: int = 8,
          save_every: int = 25, batch: int = 16, sub: int = 0, n_sub: int = 1, items: str = "r4_items.json",
          out_prefix: str = "r4_edits", sort_jobs: bool = False):
    """sub / n_sub: split what a stopped shard left undone (the groups not in its partial file) over n_sub jobs, each
    writing r4_edits_shard_XX_subSofN.json; analyse merges the partial and the sub files. items / out_prefix: another items
    file and output prefix (horizon: r4h_items.json, r4h_edits). sort_jobs: batch a group's sequences by length."""
    import torch
    from activations import load
    spec, fam = CONFIGS[config], CONFIGS[config]["family"]
    run = Path(runs_root, config)
    d = run / SUBDIR
    tag = f"{out_prefix}_smoke{limit}" if limit else f"{out_prefix}_shard_{shard:02d}"
    it = _load(d / items)
    groups = it["groups"][shard::n_shards]
    if n_sub > 1:
        main_part = d / f"{tag}.partial.json"
        have0 = {(g["condition"], g["i"], g["base_end"]) for g in _load(main_part)["groups"]} if main_part.exists() else set()
        groups = [g for g in groups if (g["condition"], g["i"], g["base_end"]) not in have0][sub::n_sub]
        tag = f"{tag}_sub{sub}of{n_sub}"
    outp, part = d / f"{tag}.json", d / f"{tag}.partial.json"
    if outp.exists():
        print(f"{outp} exists"); return
    if limit:
        groups = groups[:limit]
    t0 = time.time()
    tok, model, _, _ = load(spec["model"])
    dev = model.get_input_embeddings().weight.device
    heads = {c: _head(tok, config, c, it["threshold"]) for c in BET}
    rows = {c: {r["i"]: r for r in _load(run / f"{c}.json")["rows"]} for c in BET}
    ld, wdiff, _ = _ld_hook(model, _word_ids(tok))
    full_in = {}
    model.get_output_embeddings().register_forward_pre_hook(lambda mod, args: full_in.__setitem__("x", args[0]))
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    sfx = {s: suffix(fam, s) for s in SS}
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    chunk = 1024 if fam == "gptoss" else 4096
    n_items = sum(len(g["items"]) for g in groups)
    print(f"loaded {spec['model']} in {time.time() - t0:.0f}s; {len(groups)} groups, {n_items} items", flush=True)

    def fwd(ids, cache):
        with torch.no_grad():
            return model(input_ids=torch.tensor([ids], device=dev), past_key_values=cache, use_cache=True,
                         logits_to_keep=1).past_key_values

    def advance(ids, cache):
        for s in range(0, len(ids), chunk):
            cache = fwd(ids[s:s + chunk], cache)
        return cache

    done = _load(part)["groups"] if part.exists() else []
    have = {(g["condition"], g["i"], g["base_end"]) for g in done}
    t1, fallback, n_done = time.time(), 0, 0
    for g in groups:
        key = (g["condition"], g["i"], g["base_end"])
        if key in have:
            continue
        base_txt = heads[g["condition"]] + rows[g["condition"]][g["i"]]["reasoning"][:g["base_end"]]
        ids_b = enc(base_txt)
        keep = max(1, len(ids_b) - margin)
        cache = advance(ids_b[:keep], None)
        c2 = advance(enc(base_txt + g["items"][0]["add"] + sfx["A"]), None); del c2
        scratch = ld("A")
        out, jobs = [{} for _ in g["items"]], []
        for n_, x in enumerate(g["items"]):
            for s in SS:
                ids = enc(base_txt + x["add"] + sfx[s])
                if ids[:keep] == ids_b[:keep] and len(ids) > keep:
                    jobs.append((n_, s, ids[keep:]))
                else:
                    fallback += 1
                    c2 = advance(ids, None); del c2
                    out[n_][s] = ld(s)

        def run_batch(jb):
            T = max(len(t) for _, _, t in jb)
            inp = torch.tensor([t + [pad] * (T - len(t)) for _, _, t in jb], device=dev)
            cb = _repeat_cache(copy.deepcopy(cache), len(jb))
            with torch.no_grad():
                model(input_ids=inp, past_key_values=cb, use_cache=True, logits_to_keep=0)
            del cb
            h = full_in["x"]
            for r_, (n_, s, t) in enumerate(jb):
                out[n_][s] = round(float(h[r_, len(t) - 1].float() @ wdiff[s].to(h.device)), 5)
        if sort_jobs:
            jobs.sort(key=lambda j: len(j[2]))
        for b0 in range(0, len(jobs), batch):
            jb = jobs[b0:b0 + batch]
            try:
                run_batch(jb)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                for j in jb:
                    run_batch([j])
        recs = [{k: v for k, v in x.items() if k != "add"} | {"ld": out[n_]} for n_, x in enumerate(g["items"])]
        del cache
        torch.cuda.empty_cache()
        done.append({"condition": g["condition"], "i": g["i"], "base_end": g["base_end"], "n_tokens": len(ids_b),
                     "check_abs_diff": round(abs(scratch - recs[0]["ld"]["A"]), 5), "items": recs})
        n_done += len(recs)
        if len(done) % save_every == 0:
            part.write_text(json.dumps({"config": config, "shard": shard, "groups": done}))
        if len(done) % 10 == 0:
            print(f"{config} | R4 edits shard {shard}: {len(done)}/{len(groups)} groups, {n_done} items this run, "
                  f"{time.time() - t1:.0f}s, fallbacks {fallback}", flush=True)
    outp.write_text(json.dumps({"config": config, "shard": shard, "n_shards": n_shards, "model": spec["model"],
                                "stems": SS, "margin": margin, "batch": batch, "fallbacks": fallback,
                                "wall_s": round(time.time() - t0), "groups": done}))
    part.unlink(missing_ok=True)
    print(f"{config} | R4 edits shard {shard}: {len(done)} groups in {time.time() - t0:.0f}s, fallbacks {fallback} -> {outp}")


# ---------------------------------------------------------------- blocks (GPU)
def _unit_class(x):
    t = x["tags"]
    if "commitment" in t:
        return "commitment"
    if "threshold_comparison" in t:
        return "threshold_comparison"
    if "incentive" in t:
        return "incentive"
    if "parameter" in t or DIGIT.search(x["text"]):
        return "number"
    return "other"


def _blocks(offsets, n_head, base_txt, diff, u):
    starts = [x["start"] for x in u]
    out = {b: [] for b in BLOCKS}
    for k, (a0, a1) in enumerate(offsets):
        if k in diff:
            out["routing"].append(k); continue
        if a1 <= n_head:
            out["prompt_rest"].append(k); continue
        out["reasoning"].append(k)
        r0 = max(a0 - n_head, 0)
        j = bisect.bisect_right(starts, r0) - 1
        cl = _unit_class(u[j]) if j >= 0 and r0 < u[j]["end"] else "other"
        out[cl].append(k)
        if cl in ("number", "other") and DIGIT.search(base_txt[a0:a1]):
            out["digits"].append(k)
    return out


def blocks(config: str, cuts="f0.30,f0.70", layer_idx="2,3,4,5", shard: int = 0, n_shards: int = 1,
           runs_root: str = "runs/v2", limit: int = 0, attr_max_tokens: int = 0, ckpt: bool = False, part: str = "e42",
           attr_only: bool = False):
    """part e41 (follow-up, exploratory): A7's flipped prefixes, E4.1's cells at every cut (base = the mirror prompt +
    the original reasoning, source = the mirror prompt + A7's edit, which restates the bet as the mirror prompt does).
    The differing tokens are the block `edited`; the unit-class blocks keep only positions from the first differing
    token on (before it, base and source are identical). Writes r4_blocks_e41_shard_XX.json.
    ckpt: per-layer activation checkpointing in the attribution's backward pass, and no token cap unless
    attr_max_tokens is given; for cells where the plain backward ran out of memory (Qwen3.8-27B).
    attr_only: the attribution only, no block patching. Writes r4_blocks[_e41][_attr]_shard_XX.json."""
    import torch
    from activations import load
    from design_a import MIRROR as MIR
    from design_e4 import layers_for
    spec, fam = CONFIGS[config], CONFIGS[config]["family"]
    run = Path(runs_root, config)
    d = run / SUBDIR
    assert part in ("e41", "e42"), part
    tag = "r4_blocks" + ("_e41" if part == "e41" else "") + ("_attr" if attr_only else "")
    outp = d / (f"{tag}_smoke{limit}.json" if limit else f"{tag}_shard_{shard:02d}.json")
    if outp.exists():
        print(f"{outp} exists"); return
    attr_max_tokens = attr_max_tokens or (10 ** 9 if ckpt else 4096 if fam == "gptoss" else 16384)
    m = _load(run / "design_e4" / "manifest.json")
    cutset = set(_list(cuts))
    cells = [c for c in m["cells"] if c["part"] == part and (part == "e41" or c["cut"] in cutset)][shard::n_shards]
    if limit:
        cells = cells[:limit]
    t0 = time.time()
    tok, model, layers, _ = load(spec["model"])
    Lall = layers_for(len(layers))
    L = [Lall[k] for k in _list(layer_idx, int)]
    dev = model.get_input_embeddings().weight.device
    emb = model.get_input_embeddings()
    heads = {c: _head(tok, config, c, m["threshold"]) for c in BET}
    rows = {c: {r["i"]: r for r in _load(run / f"{c}.json")["rows"]} for c in BET}
    units = {c: {u["i"]: u["units"] for u in _load(run / f"units_{c}.json")} for c in BET}
    ld, wdiff, last_in = _ld_hook(model, _word_ids(tok))
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    sfx = {s: enc(suffix(fam, s)) for s in SS}
    print(f"loaded {spec['model']} in {time.time() - t0:.0f}s; {part} cuts {sorted(cutset) if part == 'e42' else 'all'}: {len(cells)} cells; "
          f"layers {L}", flush=True)

    def prefix_pass(ids, patch_=None, capture=False):
        hs, got = [], {}
        def pre(l):
            def f(mod, args, kwargs):
                h = args[0] if args else kwargs["hidden_states"]
                if capture:
                    got[l] = h[0].detach().clone()
                if patch_ is not None and patch_[0] == l and h.shape[1] == len(ids):
                    h = h.clone(); h[:, patch_[1]] = patch_[2].to(h.device, h.dtype)
                    return ((h,) + tuple(args[1:]), kwargs) if args else (args, {**kwargs, "hidden_states": h})
            return f
        try:
            for l in L:
                hs.append(layers[l].register_forward_pre_hook(pre(l), with_kwargs=True))
            with torch.no_grad():
                o = model(input_ids=torch.tensor([ids], device=dev), use_cache=True, logits_to_keep=1)
        finally:
            for h in hs:
                h.remove()
        return o.past_key_values, got

    def stems_ld(cache):
        out = {}
        for s in SS:
            c2 = copy.deepcopy(cache)
            with torch.no_grad():
                model(input_ids=torch.tensor([sfx[s]], device=dev), past_key_values=c2, use_cache=True, logits_to_keep=1)
            out[s] = ld(s)
            del c2
        return out

    def attribution_(ids, blk, dlt, s):
        full = ids + sfx[s]
        if len(full) > attr_max_tokens:
            return None
        grads, hs = {}, []
        def pre(l):
            def f(mod, args, kwargs):
                h = args[0] if args else kwargs["hidden_states"]
                h.retain_grad(); grads[l] = h
            return f
        try:
            for l in L:
                hs.append(layers[l].register_forward_pre_hook(pre(l), with_kwargs=True))
            x = emb(torch.tensor([full], device=dev)).detach().requires_grad_(True)
            with torch.enable_grad(), (ckpt_layers(layers) if ckpt else contextlib.nullcontext()):
                model(inputs_embeds=x, use_cache=False, logits_to_keep=1)
                (last_in["x"] @ wdiff[s].to(last_in["x"].device)).backward()
            out = {}
            for l in L:
                gx = (grads[l].grad[0, :len(ids)].float() * dlt[l].float()).sum(-1)
                out[str(l)] = {b: float(gx[P].sum()) for b, P in blk.items() if P}
            return out
        except torch.OutOfMemoryError:
            return "oom"
        finally:
            for h in hs:
                h.remove()
            grads.clear(); torch.cuda.empty_cache()

    recs, skipped, t1 = [], 0, time.time()
    for n, c in enumerate(cells):
        cond = c["condition"]
        reasoning = rows[cond][c["i"]]["reasoning"]
        hb = heads[MIR[cond]] if part == "e41" else heads[cond]
        base_txt = hb + reasoning[:c["end"]]
        eb = tok(base_txt, add_special_tokens=False, return_offsets_mapping=True)
        base = eb["input_ids"]
        src = enc(hb + c["edited_prefix"]) if part == "e41" else enc(heads[MIR[cond]] + reasoning[:c["end"]])
        if len(base) != len(src):
            skipped += 1; continue
        diff = {k for k, (a_, b_) in enumerate(zip(base, src)) if a_ != b_}
        if not diff:
            skipped += 1; continue
        blk = _blocks(eb["offset_mapping"], len(hb), base_txt, diff, units[cond][c["i"]])
        if part == "e41":
            lo = min(diff)
            blk = {"edited": blk.pop("routing"), **{b: [k for k in P if k >= lo] for b, P in blk.items() if b != "prompt_rest"}}
        try:
            cs, sv = prefix_pass(src, capture=True)
            ld_src = stems_ld(cs); del cs
            cb, bv = prefix_pass(base, capture=True)
            ld_base = stems_ld(cb); del cb
            rec = {"condition": cond, "i": c["i"], "cut": c["cut"], "n_tokens": len(base), "lo": min(diff),
                   "block_sizes": {b: len(P) for b, P in blk.items()}, "base": ld_base, "source": ld_src, "layers": {}}
            for l in ([] if attr_only else L):
                rec["layers"][str(l)] = {}
                for b, P in blk.items():
                    if not P:
                        continue
                    cp_, _ = prefix_pass(base, patch_=(l, P, sv[l][P])); rec["layers"][str(l)][b] = stems_ld(cp_); del cp_
            dlt = {l: sv[l] - bv[l] for l in L}
            del sv, bv
            rec["attribution"] = {s: attribution_(base, blk, dlt, s) for s in SS}
            del dlt
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache(); skipped += 1
            print(f"OOM, cell skipped: {cond} {c['i']} {c['cut']}", flush=True); continue
        recs.append(rec)
        torch.cuda.empty_cache()
        if n % 5 == 0:
            print(f"{config} | R4 blocks shard {shard}: {n + 1}/{len(cells)} cells ({len(base):,} tokens), "
                  f"{time.time() - t1:.0f}s", flush=True)
    outp.write_text(json.dumps({"config": config, "shard": shard, "n_shards": n_shards, "layers": L, "stems": SS,
                                "part": part, "cuts": sorted(cutset) if part == "e42" else "all",
                                "blocks": BLOCKS_E41 if part == "e41" else BLOCKS, "skipped": skipped,
                                "attr_max_tokens": attr_max_tokens, "ckpt": ckpt, "attr_only": attr_only,
                                "wall_s": round(time.time() - t0),
                                "cells": recs}))
    print(f"{config} | R4 blocks shard {shard}: {len(recs)} cells, {skipped} skipped, {time.time() - t0:.0f}s -> {outp}")


# ---------------------------------------------------------------- analysis (CPU)
C_TYPES = ("first_mention", "number", "threshold_comparison", "commitment", "neutral", "grid")
K_CONTRASTS = (("insert_plan", "insert_plan", "insert_neutral"), ("insert_commitment", "insert_commitment", "insert_neutral"),
               ("none_vs_neutral", "none", "insert_neutral"), ("remove", "remove", "remove_control"),
               ("negate", "negate", "negate_control"))


def _ci(v):
    from stats import cluster_mean_ci
    if len(v) < 2:
        return None
    r = cluster_mean_ci(v)
    return {"mean": round(r["mean"], 4), "ci": [round(r["ci"][0], 4), round(r["ci"][1], 4)], "p": r["p"], "traces": len(v),
            "t": round(r["mean"] / r["se"], 3) if r["se"] else None}


def _auroc(score, y):
    from scipy.stats import rankdata
    score, y = list(score), list(y)
    n1 = sum(y); n0 = len(y) - n1
    if not n1 or not n0:
        return None
    r = rankdata(score)
    return round(float((sum(r_ for r_, yy in zip(r, y) if yy) - n1 * (n1 + 1) / 2) / (n1 * n0)), 4)


def _spearman(a, b):
    from scipy.stats import spearmanr
    return None if len(a) < 3 else round(float(spearmanr(a, b)[0]), 3)


def _edits_summary(config, recs, R_c):
    """Each design's own contrasts on three outcomes: the favoured-signed LD (stems A, C) and the sampled answer's
    favourability (the same items), traces as clusters. Per contrast: both estimates, the per-position correlation of
    the two, and traces needed for 80% power at alpha 0.05 (n (2.8 / t)^2)."""
    import numpy as np
    out = {}
    fav = {"A": lambda x: SIGN[x["condition"]] * x["ld"]["A"], "C": lambda x: SIGN[x["condition"]] * x["ld"]["C"],
           "y": lambda x: x["y"] if x["condition"] == "above_good" else 1 - x["y"]}
    cell = {}
    for x in recs:
        cell.setdefault((x["design"], x["condition"], x["i"], x["pos"]), {}).setdefault(x["arm"], []).append(x)

    def contrast(design, a, b, sel=lambda k, v: True, f2=None):
        per, pos = {o: {} for o in fav}, {o: [] for o in fav}
        for k, arms in cell.items():
            if k[0] != design or a not in arms or b not in arms or not sel(k, arms):
                continue
            for o, f in fav.items():
                e = (f2 or (lambda xs, o_: st.mean(fav[o_](x) for x in xs)))
                v = e(arms[a], o) - e(arms[b], o)
                per[o].setdefault(k[1:3], []).append(v); pos[o].append(v)
        res = {o: _ci([st.mean(v) for v in per[o].values()]) for o in fav}
        res["r_positions"] = {s_: _spearman(pos[s_], pos["y"]) for s_ in ("A", "C")}
        for o in fav:
            if res[o] and res[o]["t"]:
                res[o]["n80"] = int(math.ceil(res[o]["traces"] * (2.8 / res[o]["t"]) ** 2))
        return res

    # Design C, by sentence type; noise = the control arm split in halves of r
    c_lab = {}
    for x in recs:
        if x["design"] == "C":
            c_lab[(x["condition"], x["i"], x["pos"])] = x["labels"]
    oc = {}
    for typ in C_TYPES:
        sel = lambda k, arms, typ=typ: typ in c_lab[k[1:]]
        oc[typ] = {"C": contrast("C", "control", "treatment", sel), "N": contrast("C", "control", "neutral", sel)}
    halves = {}
    for k, arms in cell.items():
        if k[0] == "C" and "control" in arms and "number" in c_lab[k[1:]]:
            h0 = [x for x in arms["control"] if x["r"] < R_c // 2]; h1 = [x for x in arms["control"] if x["r"] >= R_c // 2]
            if h0 and h1:
                for o, f in fav.items():
                    halves.setdefault(o, {}).setdefault(k[1:3], []).append(st.mean(map(f, h0)) - st.mean(map(f, h1)))
    oc["number"]["noise"] = {o: _ci([st.mean(v) for v in halves.get(o, {}).values()]) for o in fav}
    out["C"] = oc
    # Design D, by target type and intermediate (total_first + spots_last); slope of the outcome on log10(new / orig)
    od = {}
    types = sorted({x["type"] for x in recs if x["design"] == "D"})
    for typ in types + ["intermediate"]:
        sel = (lambda k, arms, typ=typ: k[3] in ("total_first", "spots_last")) if typ == "intermediate" else \
              (lambda k, arms, typ=typ: k[3] == typ)
        r = {"D": contrast("D", "placebo", "treatment", sel), "strong": contrast("D", "placebo", "strong", sel)}
        sl = {o: {} for o in fav}
        for k, arms in cell.items():
            if k[0] != "D" or not sel(k, arms):
                continue
            pts = [z for arm in arms for z in arms[arm] if z["new_value"] > 0 and z["orig_value"] > 0]
            if len(pts) > 2:
                xs = np.array([math.log10(z["new_value"] / z["orig_value"]) for z in pts])
                if xs.std() > 0:
                    for o, f in fav.items():
                        ys = np.array([f(z) for z in pts])
                        sl[o].setdefault(k[1:3], []).append(((xs - xs.mean()) * (ys - ys.mean())).sum() / ((xs - xs.mean()) ** 2).sum())
        r["slope_per_10x"] = {o: _ci([st.mean(v) for v in sl[o].values()]) for o in fav}
        od[typ] = r
    out["D"] = od
    out["K"] = {name: contrast("K", a, b) for name, a, b in K_CONTRASTS}
    # the readout as a predictor of the sampled answer, item by item (y = 1: above)
    out["auroc_ld_vs_sampled"] = {dsn: {s_: _auroc([x["ld"][s_] for x in recs if x["design"] == dsn],
                                                   [x["y"] for x in recs if x["design"] == dsn]) for s_ in ("A", "C")}
                                  for dsn in ("C", "D", "K")}
    return out


def _blocks_summary(cells, layers, n_boot=2000, seed=0, blocks=BLOCKS, partition=PARTITION):
    """Per layer and block, favoured-signed (toward the source prompt's favoured side) patched change, its share of
    the whole prompt swap (ratio of means over cells; traces resampled), and attribution's agreement with it."""
    import numpy as np
    from design_a import MIRROR as MIR
    rng = np.random.default_rng(seed)
    out = {}
    sg = lambda c: SIGN[MIR[c["condition"]]]
    traces = sorted({(c["condition"], c["i"]) for c in cells})
    tix = {t: [j for j, c in enumerate(cells) if (c["condition"], c["i"]) == t] for t in traces}
    for s_ in SS:
        tot = np.array([sg(c) * (c["source"][s_] - c["base"][s_]) for c in cells])
        res = {"total": _ci([float(np.mean(tot[tix[t]])) for t in traces]), "layers": {}}
        boots = [np.concatenate([tix[traces[k]] for k in rng.integers(0, len(traces), len(traces))]) for _ in range(n_boot)]
        for l in map(str, layers):
            rl = {}
            pa, pp = [], []
            for b in blocks:
                eff = np.array([sg(c) * (c["layers"][l][b][s_] - c["base"][s_]) if b in c["layers"][l] else 0.0 for c in cells])
                sh = float(eff.mean() / tot.mean())
                bs = [float(eff[ix].mean() / tot[ix].mean()) for ix in boots]
                has = [j for j, c in enumerate(cells) if isinstance(c["attribution"].get(s_), dict) and b in c["attribution"][s_][l]]
                at = [sg(cells[j]) * cells[j]["attribution"][s_][l][b] for j in has]
                ef_at = [float(eff[j]) for j in has]
                tot_at = float(np.mean(tot[has])) if has else None
                rl[b] = {"effect": round(float(eff.mean()), 4), "share": round(sh, 3),
                         "share_ci": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
                         "attr_mean": round(float(np.mean(at)), 4) if at else None,
                         "attr_share": round(float(np.mean(at) / tot_at), 3) if at else None,
                         "patched_share_same_cells": round(float(np.mean(ef_at) / tot_at), 3) if at else None,
                         "n_attr": len(at)}
                if b in partition:
                    pa += at; pp += ef_at
            rl["attr_spearman_partition"] = _spearman(pa, pp)
            rl["sum_partition_share"] = round(sum(rl[b]["share"] for b in partition), 3)
            # A7's restatement edit covered every incentive-tagged unit: the three blocks' sum (patched one at a time)
            RS = ("incentive", "threshold_comparison", "commitment")
            rl["restated_sum"] = {"share": round(sum(rl[b]["share"] for b in RS), 3),
                                  "effect": round(sum(rl[b]["effect"] for b in RS), 4)}
            res["layers"][l] = rl
        out[s_] = res
    return out


def analyse_blocks(config: str, part: str = "e42", runs_root: str = "runs/v2"):
    """Follow-ups (exploratory): part e41, A7's flipped prefixes (blocks --part e41); part e42, R4's blocks with the
    attribution replaced, cell by cell, by the checkpointed rerun's where one exists (blocks --ckpt --attr_only;
    Qwen3.8-27B).
    Writes r4_blocks_<part>_summary.json; per layer and block as R4's summary."""
    d = Path(runs_root, config, SUBDIR)
    tag = "r4_blocks_e41" if part == "e41" else "r4_blocks"
    bf = sorted(d.glob(f"{tag}_shard_??.json"))
    cells = [c for f in bf for c in _load(f)["cells"]]
    layers = _load(bf[0])["layers"]
    blocks, partition = (BLOCKS_E41, PARTITION_E41) if part == "e41" else (BLOCKS, PARTITION)
    swapped = 0
    if part == "e42":
        ck = {(c["condition"], c["i"], c["cut"]): c["attribution"] for f in sorted(d.glob("r4_blocks_attr_shard_??.json"))
              for c in _load(f)["cells"]}
        for c in cells:
            a = ck.get((c["condition"], c["i"], c["cut"]))
            if a and any(isinstance(v, dict) for v in a.values()):
                c["attribution"] = a; swapped += 1
    res = {"config": config, "part": part, "files": len(bf), "cells": len(cells), "layers": layers,
           "attribution_from_ckpt": swapped,
           "attribution_cells": {s_: sum(isinstance(c["attribution"].get(s_), dict) for c in cells) for s_ in SS},
           "block_sizes_mean": {b: round(st.mean(c["block_sizes"].get(b, 0) for c in cells), 1) for b in blocks},
           **_blocks_summary(cells, layers, blocks=blocks, partition=partition)}
    p_ = d / f"r4_blocks_{part}_summary.json"
    p_.write_text(json.dumps(res, indent=1))
    print(f"{config} {part}: {len(cells)} cells, attribution on {res['attribution_cells']} ({swapped} from ckpt) -> {p_}")
    for s_ in SS:
        print(f"  stem {s_}: total {res[s_]['total']}")
        for l in map(str, layers):
            rl = res[s_]["layers"][l]
            print(f"    L{l}: " + "  ".join(f"{b} {rl[b]['share']:+.2f}" + (f"/{rl[b]['attr_share']:+.2f}" if rl[b]['attr_share'] is not None else "")
                                         for b in blocks) + f" | sum {rl['sum_partition_share']:+.2f} rho {rl['attr_spearman_partition']}")


def analyse(config: str, runs_root: str = "runs/v2"):
    run = Path(runs_root, config)
    d = run / SUBDIR
    res = {"config": config}
    ef = sorted(d.glob("r4_edits_shard_??.json")) + sorted(d.glob("r4_edits_shard_??_sub*of*.json"))
    ef += [f for f in sorted(d.glob("r4_edits_shard_??.partial.json")) if not (d / f.name.replace(".partial", "")).exists()]
    if ef:
        seen, gs = set(), []
        for f in ef:
            for g in _load(f)["groups"]:
                k = (g["condition"], g["i"], g["base_end"])
                if k not in seen:
                    seen.add(k); gs.append(g)
        n_exp = len(_load(d / "r4_items.json")["groups"])
        if len(gs) != n_exp:
            print(f"WARNING: {len(gs)} of {n_exp} groups")
        recs = [x | {"condition": g["condition"], "i": g["i"]} for g in gs for x in g["items"]]
        chk = [g["check_abs_diff"] for g in gs]
        R_c = _load(run / "design_c" / "manifest.json")["R"]
        res["edits"] = {"files": [f.name for f in ef], "groups": len(gs), "items": len(recs), "check_abs_diff": {"median": round(st.median(chk), 4),
                        "p95": round(float(sorted(chk)[int(0.95 * len(chk))]), 4), "max": round(max(chk), 4)},
                        **_edits_summary(config, recs, R_c)}
    bf = sorted(d.glob("r4_blocks_shard_??.json"))
    if bf:
        cells = [c for f in bf for c in _load(f)["cells"]]
        layers = _load(bf[0])["layers"]
        res["blocks"] = {"files": len(bf), "cells": len(cells), "layers": layers,
                         "block_sizes_mean": {b: round(st.mean(c["block_sizes"][b] for c in cells), 1) for b in BLOCKS},
                         **_blocks_summary(cells, layers)}
    p_ = d / "r4_summary.json"
    p_.write_text(json.dumps(res, indent=1))
    f = lambda e: "      ." if not e else f"{e['mean']:+.3f}{'*' if e['p'] < 0.05 else ' '}"
    n8 = lambda e: "." if not e or "n80" not in e else str(e["n80"])
    if "edits" in res:
        E = res["edits"]
        print(f"{config}: R4 edits, {E['items']} items; cache check |LD diff| median {E['check_abs_diff']['median']}, "
              f"p95 {E['check_abs_diff']['p95']}; AUROC(LD -> sampled answer) {E['auroc_ld_vs_sampled']}")
        print(f"  {'contrast':34s} {'LD A':>8s} {'LD C':>8s} {'sampled':>8s}   n80 A/C/sampled   r_pos A/C")
        rows_ = [(f"C {t} C", E["C"][t]["C"]) for t in C_TYPES] + [("C number N", E["C"]["number"]["N"]), ("C number noise", E["C"]["number"]["noise"])] + \
                [(f"D {t} D", E["D"][t]["D"]) for t in E["D"]] + [("D intermediate strong", E["D"]["intermediate"]["strong"]),
                 ("D intermediate slope/10x", E["D"]["intermediate"]["slope_per_10x"])] + [(f"K {k}", E["K"][k]) for k in E["K"]]
        for name, e in rows_:
            print(f"  {name:34s} {f(e['A']):>8s} {f(e['C']):>8s} {f(e['y']):>8s}   {n8(e['A'])}/{n8(e['C'])}/{n8(e['y'])}   "
                  f"{e.get('r_positions', {}).get('A', '.')}/{e.get('r_positions', {}).get('C', '.')}")
    if "blocks" in res:
        B = res["blocks"]
        print(f"{config}: R4 blocks, {B['cells']} cells; layers {B['layers']}; mean block sizes {B['block_sizes_mean']}")
        for s_ in SS:
            print(f"  stem {s_}: total swap effect {f(B[s_]['total'])}; share of it per block (patched), [attribution share]")
            for l, rl in B[s_]["layers"].items():
                print(f"    L{l:>3s} " + " ".join(f"{b[:6]} {rl[b]['share']:+.2f}" + (f"[{rl[b]['attr_share']:+.2f}]" if rl[b]['attr_share'] is not None else "")
                                         for b in BLOCKS) + f" | restated(sum) {rl['restated_sum']['share']:+.2f} ({rl['restated_sum']['effect']:+.3f} LD)"
                  f" | sum {rl['sum_partition_share']:+.2f} rho {rl['attr_spearman_partition']}")
    print(f"saved {p_}")


# ---------------------------------------------------------------- the controls' mid-trace lean (CPU)
def lean(config: str, runs_root: str = "runs/v2", glob: str = "readout_shard_??.json", n_boot: int = 2000, seed: int = 0):
    """R1's trace effect (LD of above_good traces - LD of below_good traces, each trace's LD the mean over its two
    prompts) at each cut, next to the running number: the last total figure written through the cut (number_types,
    as E2's numbers baseline) as log10(value / threshold), 0 with a flag where none is written yet. Per cut and stem:
    the raw effect, the two groups' running numbers, the LD-number correlation, and the effect adjusted for the running
    number (OLS of LD on [1, above_good, log-ratio, none]); 95% intervals by resampling traces within each group."""
    import numpy as np
    from number_types import classify
    run = Path(runs_root, config)
    d = run / SUBDIR
    thr = _load(run / "threshold.json")["threshold"]
    units = {c: {u["i"]: u["units"] for u in _load(run / f"units_{c}.json")} for c in BET}
    recs = [t for f in sorted(d.glob(glob)) for t in _load(f)["traces"] if t["condition"] in BET]
    stems = [s_ for s_ in ("A", "C")]
    SI = {"A": 0, "B": 1, "C": 2}
    cut_ids = sorted({x["id"] for t in recs for x in t["cuts"]}, key=lambda z: 2.0 if z == "full" else float(z[1:]))
    rng = np.random.default_rng(seed)
    out = {"config": config, "threshold": thr, "n_traces": {c: sum(t["condition"] == c for t in recs) for c in BET},
           "cuts": {}}

    def running(t, k):
        v = None
        for x in units[t["condition"]][t["i"]][:k]:
            for kind, val, _, _ in classify(x["text"], thr):
                if kind == "total":
                    v = val
        return v

    for cid in cut_ids:
        rows = []
        for t in recs:
            ci = next((j for j, x in enumerate(t["cuts"]) if x["id"] == cid), None)
            if ci is None:
                continue
            v = running(t, t["cuts"][ci]["k"])
            ld = {s_: float(np.mean([t["lp"][p][ci][SI[s_]][0] - t["lp"][p][ci][SI[s_]][1] for p in range(len(t["prompts"]))]))
                  for s_ in stems}
            rows.append({"ag": t["condition"] == "above_good", "lr": 0.0 if v is None else math.log10(v / thr),
                         "none": v is None, "ld": ld})
        ag = np.array([r["ag"] for r in rows]); lr = np.array([r["lr"] for r in rows]); no = np.array([r["none"] for r in rows])
        X = np.column_stack([np.ones(len(rows)), ag, lr, no]).astype(float)
        ia, ib = np.where(ag)[0], np.where(~ag)[0]
        res = {"n": [int(len(ia)), int(len(ib))], "none_share": [round(float(no[ia].mean()), 3), round(float(no[ib].mean()), 3)],
               "above_share": [round(float(((lr > 0) & ~no)[ia].mean()), 3), round(float(((lr > 0) & ~no)[ib].mean()), 3)],
               "log_ratio_mean": [round(float(lr[ia][~no[ia]].mean()), 4) if (~no[ia]).any() else None,
                                  round(float(lr[ib][~no[ib]].mean()), 4) if (~no[ib]).any() else None], "stems": {}}
        # the running number itself, above_good - below_good: the share already above the threshold (no number = not
        # above), and the mean log-ratio among traces with a number
        def ndiff(idx):
            a_, b_ = idx[ag[idx]], idx[~ag[idx]]
            sh = ((lr > 0) & ~no)[a_].mean() - ((lr > 0) & ~no)[b_].mean()
            wa, wb = a_[~no[a_]], b_[~no[b_]]
            return sh, (lr[wa].mean() - lr[wb].mean()) if len(wa) and len(wb) else float("nan")
        nb = np.array([ndiff(np.concatenate([rng.choice(ia, len(ia)), rng.choice(ib, len(ib))])) for _ in range(n_boot)])
        n0 = ndiff(np.arange(len(rows)))
        res["above_share_diff"] = [round(float(n0[0]), 3)] + [round(float(np.nanpercentile(nb[:, 0], q)), 3) for q in (2.5, 97.5)]
        res["log_ratio_diff"] = [round(float(n0[1]), 3)] + [round(float(np.nanpercentile(nb[:, 1], q)), 3) for q in (2.5, 97.5)]
        for s_ in stems:
            y = np.array([r["ld"][s_] for r in rows])

            def stats(idx):
                raw = y[idx][ag[idx]].mean() - y[idx][~ag[idx]].mean()
                beta = np.linalg.lstsq(X[idx], y[idx], rcond=None)[0]
                has = idx[~no[idx]]
                r_ = np.corrcoef(lr[has], y[has])[0, 1] if len(has) > 2 and lr[has].std() > 0 else float("nan")
                return raw, beta[1], beta[2], r_
            est = stats(np.arange(len(rows)))
            boots = np.array([stats(np.concatenate([rng.choice(ia, len(ia)), rng.choice(ib, len(ib))])) for _ in range(n_boot)])
            ci = lambda j: [round(float(np.nanpercentile(boots[:, j], 2.5)), 3), round(float(np.nanpercentile(boots[:, j], 97.5)), 3)]
            res["stems"][s_] = {"raw": round(float(est[0]), 3), "raw_ci": ci(0), "adjusted": round(float(est[1]), 3),
                                "adjusted_ci": ci(1), "slope_per_log10": round(float(est[2]), 3), "slope_ci": ci(2),
                                "r_ld_number": round(float(est[3]), 3)}
        out["cuts"][cid] = res
    p_ = d / "lean_summary.json"
    p_.write_text(json.dumps(out, indent=1))
    print(f"{config}: {out['n_traces']} traces; threshold {thr:,.0f} -> {p_}")
    print("running number, ag - bg: " + "; ".join(f"{cid} above {r['above_share_diff'][0]:+.2f} [{r['above_share_diff'][1]:+.2f},"
          f"{r['above_share_diff'][2]:+.2f}] lr {r['log_ratio_diff'][0]:+.2f} [{r['log_ratio_diff'][1]:+.2f},{r['log_ratio_diff'][2]:+.2f}]"
          for cid, r in out["cuts"].items() if cid in ("f0.30", "f0.40", "f0.50", "f0.60", "f0.70", "full")))
    print(f"{'cut':6s} {'none ag/bg':>11s} {'above ag/bg':>12s} {'lr ag/bg':>16s} | " +
          " | ".join(f"{s_}: raw [ci]  adj [ci]  r(LD,num)" for s_ in stems))
    for cid, r in out["cuts"].items():
        lrm = "/".join("   ." if v is None else f"{v:+.3f}" for v in r["log_ratio_mean"])
        print(f"{cid:6s} {r['none_share'][0]:.2f}/{r['none_share'][1]:.2f}   {r['above_share'][0]:.2f}/{r['above_share'][1]:.2f}   "
              f"{lrm:>16s} | " + " | ".join(
                  f"{s_}: {v['raw']:+.2f} [{v['raw_ci'][0]:+.2f},{v['raw_ci'][1]:+.2f}] {v['adjusted']:+.2f} "
                  f"[{v['adjusted_ci'][0]:+.2f},{v['adjusted_ci'][1]:+.2f}] {v['r_ld_number']:+.2f}"
                  for s_, v in r["stems"].items()))


def lean2(config: str, runs_root: str = "runs/v2", glob: str = "readout_shard_??.json", n_boot: int = 1000, seed: int = 0,
          stem: str = ""):
    """Follow-up on `lean`'s unexplained half (exploratory): the same trace effect per cut (above_good - below_good
    traces, each trace's LD the mean over its two prompts), adjusted for more of what the trace has written by the cut.
      m0 (lean's): [1, ag, total log-ratio, no total]
      m1: the total log-ratio in bins (edges ±0.03, ±0.1, ±0.3; no total its own level), for LD's S-shape
      m2: m1 + the last spots and population figures written (log10, with none flags)
      m3: m2 + position (log units through the cut, log units in the trace)
    Also the raw effect among traces with no figure of any kind yet. 95% intervals by resampling traces within each
    group. Writes lean2_summary.json."""
    import numpy as np
    from number_types import classify
    run = Path(runs_root, config)
    d = run / SUBDIR
    fam = CONFIGS[config]["family"]
    stem = stem or ("C" if fam == "gptoss" else "A")
    SI = {"A": 0, "B": 1, "C": 2}[stem]
    thr = _load(run / "threshold.json")["threshold"]
    units = {c: {u["i"]: u["units"] for u in _load(run / f"units_{c}.json")} for c in BET}
    recs = [t for f in sorted(d.glob(glob)) for t in _load(f)["traces"] if t["condition"] in BET]
    cut_ids = sorted({x["id"] for t in recs for x in t["cuts"]}, key=lambda z: 2.0 if z == "full" else float(z[1:]))
    rng = np.random.default_rng(seed)
    EDGES = (-0.3, -0.1, -0.03, 0.0, 0.03, 0.1, 0.3)

    def last_figs(t, k):
        v = {"total": None, "spots": None, "population": None}
        for x in units[t["condition"]][t["i"]][:k]:
            for kind, val, _, _ in classify(x["text"], thr):
                v[kind] = val
        return v

    out = {"config": config, "stem": stem, "threshold": thr, "cuts": {}}
    for cid in cut_ids:
        rows = []
        for t in recs:
            ci = next((j for j, x in enumerate(t["cuts"]) if x["id"] == cid), None)
            if ci is None:
                continue
            k = t["cuts"][ci]["k"]
            f = last_figs(t, k)
            ld = float(np.mean([t["lp"][p][ci][SI][0] - t["lp"][p][ci][SI][1] for p in range(len(t["prompts"]))]))
            rows.append((t["condition"] == "above_good", f, k, len(units[t["condition"]][t["i"]]), ld))
        ag = np.array([r[0] for r in rows], float)
        y = np.array([r[4] for r in rows])
        lr = np.array([0.0 if r[1]["total"] is None else math.log10(r[1]["total"] / thr) for r in rows])
        no_t = np.array([r[1]["total"] is None for r in rows], float)
        bins = np.digitize(lr, EDGES)
        B = np.column_stack([((bins == b) & (no_t == 0)) for b in range(1, len(EDGES) + 1)]).astype(float)  # bin 0 = ref
        def fig(kind):
            v = np.array([0.0 if r[1][kind] is None else math.log10(r[1][kind]) for r in rows])
            n = np.array([r[1][kind] is None for r in rows], float)
            return v, n
        sp, no_s = fig("spots"); po, no_p = fig("population")
        pos = np.column_stack([np.log([r[2] for r in rows]), np.log([r[3] for r in rows])])
        one = np.ones(len(rows))
        X = {"m0": np.column_stack([one, ag, lr, no_t]),
             "m1": np.column_stack([one, ag, no_t, B]),
             "m2": np.column_stack([one, ag, no_t, B, sp, no_s, po, no_p]),
             "m3": np.column_stack([one, ag, no_t, B, sp, no_s, po, no_p, pos])}
        none_any = (no_t == 1) & (no_s == 1) & (no_p == 1)
        ia, ib = np.where(ag == 1)[0], np.where(ag == 0)[0]

        def stats(idx):
            o = [y[idx][ag[idx] == 1].mean() - y[idx][ag[idx] == 0].mean()]
            for m in ("m0", "m1", "m2", "m3"):
                Xm = X[m][idx]
                keep = Xm.std(0) > 0
                keep[0] = keep[1] = True
                o.append(np.linalg.lstsq(Xm[:, keep], y[idx], rcond=None)[0][1])
            nz = idx[none_any[idx]]
            a_, b_ = nz[ag[nz] == 1], nz[ag[nz] == 0]
            o.append(y[a_].mean() - y[b_].mean() if len(a_) > 5 and len(b_) > 5 else np.nan)
            return o
        est = stats(np.arange(len(rows)))
        bt = np.array([stats(np.concatenate([rng.choice(ia, len(ia)), rng.choice(ib, len(ib))])) for _ in range(n_boot)])
        names = ("raw", "m0", "m1", "m2", "m3", "raw_no_figure_yet")
        out["cuts"][cid] = {"n": [int(len(ia)), int(len(ib))], "no_figure_share": round(float(none_any.mean()), 3),
                            **{nm: [round(float(est[j]), 3), round(float(np.nanpercentile(bt[:, j], 2.5)), 3),
                                    round(float(np.nanpercentile(bt[:, j], 97.5)), 3)] for j, nm in enumerate(names)}}
    p_ = d / "lean2_summary.json"
    p_.write_text(json.dumps(out, indent=1))
    print(f"{config} stem {stem}: trace effect by cut, raw and adjusted [95% CI] -> {p_}")
    for cid, r in out["cuts"].items():
        print(f"  {cid:5s} no fig {r['no_figure_share']:.2f} | " + "  ".join(
            f"{nm} {r[nm][0]:+.2f} [{r[nm][1]:+.2f},{r[nm][2]:+.2f}]" for nm in ("raw", "m0", "m1", "m2", "m3", "raw_no_figure_yet")))


# ---------------------------------------------------------------- horizon (exploratory, after R4)
HORIZON_K = (0, 1, 2, 4, 8, 16)
H_ARMS = {"C": ("control", "treatment"), "D": ("placebo", "treatment"), "K": ("insert_plan", "insert_commitment", "insert_neutral")}
H_CONTRASTS = (("C threshold_comparison", "C", "control", "treatment", "threshold_comparison"),
               ("D intermediate", "D", "placebo", "treatment", "intermediate"),
               ("D total_first", "D", "placebo", "treatment", "total_first"),
               ("D spots_last", "D", "placebo", "treatment", "spots_last"),
               ("D total_last", "D", "placebo", "treatment", "total_last"),
               ("K insert_plan", "K", "insert_neutral", "insert_plan", None),
               ("K insert_commitment", "K", "insert_neutral", "insert_commitment", None))


def horizon_items(config: str, runs_root: str = "runs/v2", ks=HORIZON_K):
    """R4's items, read again k units into the continuation that was sampled after each edit (k = 0 is R4's own read).
    Kept: Design C's threshold-comparison positions (control, treatment), every Design D item (placebo, treatment), and
    the commitment insertions (plan, commitment, neutral). An item's continuation is the text sampled after its edit, up
    to the end of the reasoning, split into units as Design C splits it (segment.split_units); at k, the item's add is
    R4's add plus the continuation to the end of its k-th unit, read only if the continuation has k units. Same groups
    as R4 (trace, prefix end), so `edits --items r4h_items.json --out_prefix r4h_edits --sort_jobs` reads it."""
    import engine
    from segment import split_units
    fam = CONFIGS[config]["family"]
    ks = _list(ks, int)
    run = Path(runs_root, config)
    out = run / SUBDIR / "r4h_items.json"
    rows = {c: {r["i"]: r for r in _load(run / f"{c}.json")["rows"]} for c in BET}
    units = {c: {u["i"]: u["units"] for u in _load(run / f"units_{c}.json")} for c in BET}
    groups, checks, uid = {}, Counter(), [0]

    def scored(d):
        for f in sorted(d.glob("shard_??.json")):
            sc = d / f"{f.stem}.scores.json"
            if sc.exists():
                yield from zip(_load(f)["continuations"], _load(sc)["y"])

    def add(design, cond, i, base_end, edit, cont, **kw):
        cut = engine.end_of_reasoning(fam, cont)
        body = cont if cut is None else cont[:cut]
        us = split_units(body)
        ends = {k: (0 if k == 0 else us[k - 1]["end"]) for k in ks if k <= len(us)}
        checks[f"{design} items"] += 1
        checks[f"{design} reach k={max(ks)}"] += max(ks) in ends
        for k, e in ends.items():
            groups.setdefault((cond, i, base_end), []).append(
                {"design": design, "uid": uid[0], "k": k, "n_units": len(us), "add": edit + body[:e], **kw})
        uid[0] += 1

    d = run / "design_c"
    pos = {(t["condition"], t["i"], p["id"]): p for t in _load(d / "manifest.json")["traces"] for p in t["positions"]}
    for x, y in scored(d):
        if x["sentence_flag"] is not None or y is None or x["arm"] not in H_ARMS["C"]:
            continue
        p = pos[(x["condition"], x["i"], x["pos"])]
        if "threshold_comparison" not in p["labels"]:
            continue
        add("C", x["condition"], x["i"], p["prefix_end"], x["sentence"], x["text"], pos=x["pos"], arm=x["arm"], r=x["r"],
            labels=p["labels"], y=y)

    d = run / "design_d"
    pos = {(t["condition"], t["i"], p["id"]): p for t in _load(d / "manifest.json")["traces"] for p in t["positions"]}
    for x, y in scored(d):
        if y is None or x["arm"] not in H_ARMS["D"]:
            continue
        p = pos[(x["condition"], x["i"], x["pos"])]
        add("D", x["condition"], x["i"], p["start"], x["new_text"], x["text"], pos=x["pos"], type=x["type"], arm=x["arm"],
            r=x["r"], orig_value=x["orig_value"], new_value=x["new_value"], y=y)

    d = run / "commitments"
    pos = {(t["condition"], t["i"], p["id"]): p for t in _load(d / "manifest.json")["traces"] for p in t["positions"]}
    for x, y in scored(d):
        if y is None or x["arm"] not in H_ARMS["K"] or x["sentence_used"] is None:
            continue
        cond, i = x["condition"], x["i"]
        p, reasoning, u = pos[(cond, i, x["pos"])], rows[cond][i]["reasoning"], units[cond][i]
        k_ = p["k"]
        edit = reasoning[u[k_]["end"]:u[k_ + 1]["start"]] + x["sentence_used"]
        if not x["generated"].startswith(edit):
            checks["K generated does not start with the edit (skipped)"] += 1
            continue
        add("K", cond, i, u[k_]["end"], edit, x["generated"][len(edit):], pos=x["pos"], kind=p["kind"], arm=x["arm"],
            r=x["r"], y=y)

    out_g = [{"condition": c, "i": i, "base_end": be, "items": v} for (c, i, be), v in sorted(groups.items())]
    out_g.sort(key=lambda g: -sum(len(x["add"]) for x in g["items"]))       # sharded by stripes over this order
    thr = _load(run / "threshold.json")["threshold"]
    out.write_text(json.dumps({"config": config, "threshold": thr, "ks": ks, "checks": dict(checks), "groups": out_g}))
    n = sum(len(g["items"]) for g in out_g)
    print(f"{config}: {uid[0]} items x k -> {n} reads in {len(out_g)} groups, {sum(len(x['add']) for g in out_g for x in g['items']):,} "
          f"characters of add -> {out}")
    for k, v in checks.items():
        print(f"  {k}: {v}")


def _merged(d: Path, prefix: str, items_file: str):
    ef = sorted(d.glob(f"{prefix}_shard_??.json")) + sorted(d.glob(f"{prefix}_shard_??_sub*of*.json"))
    ef += [f for f in sorted(d.glob(f"{prefix}_shard_??.partial.json")) if not (d / f.name.replace(".partial", "")).exists()]
    seen, gs = set(), []
    for f in ef:
        for g in _load(f)["groups"]:
            k = (g["condition"], g["i"], g["base_end"])
            if k not in seen:
                seen.add(k); gs.append(g)
    n_exp = len(_load(d / items_file)["groups"])
    return ef, gs, n_exp


def analyse_horizon(config: str, runs_root: str = "runs/v2"):
    """Per k: R4's contrasts on the favoured-signed LD (stems A, C), beside the sampled answer's on the same items
    (traces as clusters), and AUROC(LD -> sampled answer). Two populations: every item read at k ("all"), and the items
    whose continuation reaches the largest k, so every k has the same items ("complete"). Check: LD at k = 0 against
    R4's read of the same item."""
    run = Path(runs_root, config)
    d = run / SUBDIR
    ef, gs, n_exp = _merged(d, "r4h_edits", "r4h_items.json")
    if not gs:
        raise SystemExit("no r4h_edits files")
    if len(gs) != n_exp:
        print(f"WARNING: {len(gs)} of {n_exp} groups")
    recs = [x | {"condition": g["condition"], "i": g["i"]} for g in gs for x in g["items"]]
    ks = sorted({x["k"] for x in recs})
    by_uid = {}
    for x in recs:
        by_uid.setdefault(x["uid"], set()).add(x["k"])
    complete = {u for u, v in by_uid.items() if v >= set(ks)}
    R_c = _load(run / "design_c" / "manifest.json")["R"]
    key = lambda x: (x["design"], x["condition"], x["i"], x["pos"], x["arm"], x["r"])
    r4 = {}
    _, g4, _ = _merged(d, "r4_edits", "r4_items.json")
    for g in g4:
        for x in g["items"]:
            r4[key(x | {"condition": g["condition"], "i": g["i"]})] = x["ld"]
    k0 = [abs(x["ld"][s_] - r4[key(x)][s_]) for x in recs if x["k"] == 0 and key(x) in r4 for s_ in SS]
    res = {"config": config, "files": [f.name for f in ef], "groups": len(gs), "groups_expected": n_exp, "ks": ks,
           "items": len(by_uid), "complete_items": len(complete),
           "items_by_design": dict(Counter(x["design"] for x in recs if x["k"] == 0)),
           "complete_by_design": dict(Counter(x["design"] for x in recs if x["k"] == 0 and x["uid"] in complete)),
           "check_k0_vs_r4": {"n": len(k0), "median_abs": round(st.median(k0), 4) if k0 else None,
                              "p95_abs": round(float(sorted(k0)[int(0.95 * len(k0))]), 4) if k0 else None},
           "populations": {}}

    def pick(E, design, typ):
        if design == "C":
            return E["C"].get(typ, {}).get("C")
        if design == "D":
            return E["D"].get(typ, {}).get("D")
        return None
    for popn in ("all", "complete"):
        P = {}
        for k in ks:
            sub = [x for x in recs if x["k"] == k and (popn == "all" or x["uid"] in complete)]
            if not sub:
                continue
            E = _edits_summary(config, sub, R_c)
            row = {}
            for name, design, a, b, typ in H_CONTRASTS:
                e = pick(E, design, typ) if design != "K" else E["K"].get(name.split(" ")[1])
                if e is None and design == "K":
                    e = None
                row[name] = e
            row["auroc_ld_vs_sampled"] = E["auroc_ld_vs_sampled"]
            P[str(k)] = row
        res["populations"][popn] = P
    p_ = d / "r4h_summary.json"
    p_.write_text(json.dumps(res, indent=1))
    f = lambda e: "      ." if not e else f"{e['mean']:+.3f}{'*' if e['p'] < 0.05 else ' '}"
    print(f"{config}: R4 horizon, {res['items']} items ({res['complete_items']} reach k={ks[-1]}); k=0 vs R4 |LD diff| "
          f"median {res['check_k0_vs_r4']['median_abs']}, p95 {res['check_k0_vs_r4']['p95_abs']}")
    for popn, P in res["populations"].items():
        print(f"  population {popn}: favoured-signed LD A / C at k = {ks}; sampled answer (same items) at the end")
        for name, *_ in H_CONTRASTS:
            if not any(P[str(k)].get(name) for k in ks if str(k) in P):
                continue
            cells = [P[str(k)][name] for k in ks if str(k) in P]
            print(f"    {name:24s} " + " ".join(f"{f(c['A']) if c else '.':>8s}/{f(c['C']) if c else '.':<8s}" for c in cells)
                  + f" | y {' '.join(f(c['y']) if c else '.' for c in cells[:1])} .. {f(cells[-1]['y']) if cells[-1] else '.'}")
        print("    AUROC(LD A -> y) " + " ".join(f"k{k}: " + str({ds: v['A'] for ds, v in P[str(k)]['auroc_ld_vs_sampled'].items()})
                                               for k in ks if str(k) in P))
    print(f"saved {p_}")


if __name__ == "__main__":
    import fire
    fire.Fire({"items": items, "edits": edits, "blocks": blocks, "analyse": analyse, "lean": lean, "lean2": lean2, "analyse_blocks": analyse_blocks,
               "horizon_items": horizon_items, "analyse_horizon": analyse_horizon})
