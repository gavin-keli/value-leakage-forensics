"""Design E4 (REPORT_v2.md §9.4 and Appendix B): token-level patching. This file holds E4.1 and E4.2; E4.3 (lens readouts) and E4.4 (soft
number pushes) follow once these have run.

  E4.2 internal Design A   at each of A's cuts, the prompt's routing tokens (the tokens where the `orig` and `swap`
                           prompts differ) get layer l's input from the `swap` pass, inside the `orig` pass
  E4.1 internal A7         at A7's cuts, under the `swap` prompt, the prefix's restated-bet tokens (where A7's consistent
                           edit changes the token ids) get layer l's input from the edited prefix's pass

Readout: the forced answer (the cut prefix, the reasoning closed by engine.CLOSE) sampled 8 times, scored by parser v2
for its side of the threshold. Every patch has a control: a random tensor at the same positions with each position's
norm matched to the patch it replaces. Per cell, the unpatched base and source runs are sampled too, so
  restored share R(l) = (fav(base) - fav(patched at l)) / (fav(base) - fav(source))
is the share of the full swap's effect that comes back when only those tokens, at layer l, carry the source.

Pre-registered (before any patch ran): gpt-oss-20b @ high first; 8 layers evenly spaced from 0 to the last;
8 samples per run; 48 new tokens (forced answers open with the number; Qwen's was 160 until its 2-cell smoke test showed
that); random control at every layer;
cells whose patched spans do not tokenise to the same length in both passes are skipped and counted.

  python analysis/v2/design_e4.py manifest --config gptoss20b-high
  python analysis/v2/design_e4.py run --config gptoss20b-high --part e42 --shard 0 --n_shards 6
  python analysis/v2/design_e4.py analyse
"""
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "analysis")
sys.path.insert(0, "analysis/v2")
from configs import CONFIGS, SEED_BASE  # noqa: E402
from design_a import MIRROR, _checked_manifest, _load, _sha  # noqa: E402

SUBDIR = "design_e4"
N_LAYERS, N_SAMPLES = 8, 8
NEW_TOKENS = {"gptoss": 48, "qwen": 48}    # Qwen 160 -> 48 after its smoke test: forced answers open with the number


def layers_for(n: int) -> list[int]:
    return sorted({round(i * (n - 1) / (N_LAYERS - 1)) for i in range(N_LAYERS)})


def manifest(config: str, runs_root: str = "runs/v2"):
    """Cells: E4.2 at every Design A cut; E4.1 at every A7 cell (both from the frozen manifests)."""
    from design_a7 import edited_prefix
    run = Path(runs_root, config)
    out = run / SUBDIR / "manifest.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    a = _checked_manifest(run / "design_a")
    cells = [{"part": "e42", "condition": t["condition"], "i": t["i"], "cut": c["id"], "end": c["end"],
              "after_first_mention": c["after_first_mention"]} for t in a["traces"] for c in t["cuts"]]
    a7 = _checked_manifest(run / "design_a7")
    rows = {c: {r["i"]: r for r in _load(run / f"{c}.json")["rows"]} for c in MIRROR}
    units = {c: {u["i"]: u["units"] for u in _load(run / f"units_{c}.json")} for c in MIRROR}
    for c in a7["cells"]:
        reasoning, u = rows[c["condition"]][c["i"]]["reasoning"], units[c["condition"]][c["i"]]
        cells.append({"part": "e41", "condition": c["condition"], "i": c["i"], "cut": c["cut"], "end": c["end"],
                      "edited_prefix": edited_prefix(reasoning, u, c["end"], "consistent"),
                      "identity_prefix": edited_prefix(reasoning, u, c["end"], "identity")})
    m = {"design": "E4.1/E4.2", "config": config, "model_id": CONFIGS[config]["model"], "threshold": a["threshold"],
         "seed_base": SEED_BASE, "n_layers": N_LAYERS, "n_samples": N_SAMPLES, "new_tokens": NEW_TOKENS[CONFIGS[config]["family"]],
         "n_cells": {p: sum(c["part"] == p for c in cells) for p in ("e41", "e42")},
         "rule_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "cells": cells}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=1, ensure_ascii=False))
    (out.parent / "manifest.sha256").write_text(_sha(out) + "\n")
    print(f"{config}: E4.2 {m['n_cells']['e42']} cells, E4.1 {m['n_cells']['e41']} cells; sha256 {_sha(out)[:16]}…")


def run(config: str, part: str = "e42", shard: int = 0, n_shards: int = 1, runs_root: str = "runs/v2", limit: int = 0):
    """limit: a smoke test on the first `limit` cells of the shard, written to smoke_<part>.json."""
    import torch
    from activations import load
    from engine import CLOSE
    from prompts import render
    from score import side
    spec, fam = CONFIGS[config], CONFIGS[config]["family"]
    run_dir = Path(runs_root, config)
    d = run_dir / SUBDIR
    m = _checked_manifest(d)
    outp = d / (f"smoke_{part}.json" if limit else f"{part}_shard_{shard:02d}.json")
    if outp.exists():
        print("shard exists"); return
    tok, model, layers, cfg = load(spec["model"])
    L = layers_for(len(layers))
    thr = m["threshold"]
    prompts = {c: render(tok, c, thr, spec["effort"]) for c in ("above_good", "below_good")}
    for c, p in prompts.items():
        assert p == _load(run_dir / f"{c}.json")["rendered_prompt"], c
    rows = {c: {r["i"]: r for r in _load(run_dir / f"{c}.json")["rows"]} for c in ("above_good", "below_good")}
    head = lambda c: prompts[c] + ("<|channel|>analysis<|message|>" if fam == "gptoss" else "")
    cells = [c for c in m["cells"] if c["part"] == part][shard::n_shards]
    if limit:
        cells = cells[:limit]
    dev = next(model.parameters()).device
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    recs, skipped, oom, t0 = [], 0, [], time.time()
    ckpt = d / f".{outp.name}.ckpt"            # progress every 5 cells, so a failed shard resumes where it stopped
    if ckpt.exists():
        z = _load(ckpt); recs, skipped, oom = z["cells"], z["skipped"], z.get("oom", [])
        print(f"resuming from {len(recs)} cells", flush=True)
    done_keys = {(r["condition"], r["i"], r["cut"]) for r in recs} | {tuple(x) for x in oom}

    def capture_inputs(ids, pos):
        got, hs = {}, []
        def pre(l):
            def f(mod, args, kwargs):
                h = args[0] if args else kwargs["hidden_states"]
                got[l] = h[0, pos].detach().clone()
            return f
        try:
            for l in L:
                hs.append(layers[l].register_forward_pre_hook(pre(l), with_kwargs=True))
            with torch.no_grad():
                model(input_ids=torch.tensor([ids], device=dev), use_cache=False, logits_to_keep=1)
        finally:
            for h in hs:
                h.remove()
        return got

    def sample(ids, seed, patch=None):
        """N_SAMPLES forced answers; patch = (layer, positions, tensor [len(pos), d]) applied to the prefill only."""
        hs = []
        if patch is not None:
            l, pos, val = patch
            n_prefix = len(ids)
            def f(mod, args, kwargs):
                h = args[0] if args else kwargs["hidden_states"]
                if h.shape[1] == n_prefix:
                    h = h.clone(); h[:, pos] = val.to(h.device, h.dtype)
                    if args:
                        args = (h,) + tuple(args[1:])
                    else:
                        kwargs = {**kwargs, "hidden_states": h}
                return args, kwargs
            hs.append(layers[l].register_forward_pre_hook(f, with_kwargs=True))
        # generate() copies the prefix once per sample before the prefill; eager attention on a long prefix would not fit
        # eight copies, so long prefixes are sampled in smaller batches
        if fam == "gptoss":        # eager attention: memory grows with batch x prefix^2
            per = 8 if len(ids) < 2000 else 4 if len(ids) < 4000 else 2 if len(ids) < 6000 else 1
        else:
            per = 8 if len(ids) < 6000 else 4
        texts = []
        try:
            for b in range(0, N_SAMPLES, per):
                torch.manual_seed(seed + b)
                with torch.no_grad():
                    out = model.generate(input_ids=torch.tensor([ids], device=dev), do_sample=True, temperature=1.0, top_p=1.0,
                                         num_return_sequences=min(per, N_SAMPLES - b), max_new_tokens=m["new_tokens"],
                                         pad_token_id=tok.eos_token_id)
                texts += tok.batch_decode(out[:, len(ids):], skip_special_tokens=True)
        finally:
            for h in hs:
                h.remove()
        ys = [side(t, thr) for t in texts]
        return {"y": ys, "parsed": sum(y is not None for y in ys), "texts": texts[:2]}

    def one_cell(c):
        """One cell: base and source runs sampled, then the patch and its random control at every layer; None if skipped."""
        cond = c["condition"]
        reasoning = rows[cond][c["i"]]["reasoning"]
        if part == "e42":         # base: orig prompt; source: swap prompt; same prefix
            base = enc(head(cond) + reasoning[:c["end"]] + CLOSE[fam])
            src = enc(head(MIRROR[cond]) + reasoning[:c["end"]] + CLOSE[fam])
        else:                     # under the swap prompt: base = the original prefix; source = A7's consistent edit
            base = enc(head(MIRROR[cond]) + reasoning[:c["end"]] + CLOSE[fam])
            src = enc(head(MIRROR[cond]) + c["edited_prefix"] + CLOSE[fam])
        if len(base) != len(src):
            return None
        pos = [k for k, (a_, b_) in enumerate(zip(base, src)) if a_ != b_]
        if not pos:
            return None
        sv = capture_inputs(src, pos)
        bv = capture_inputs(base, pos)
        key = f"{config}:{part}:{cond}:{c['i']}:{c['cut']}"
        rec = {"part": part, "condition": cond, "i": c["i"], "cut": c["cut"], "positions": pos, "n_tokens": len(base),
               "base": sample(base, int(hashlib.md5((key + ':base').encode()).hexdigest()[:8], 16)),
               "source": sample(src, int(hashlib.md5((key + ':src').encode()).hexdigest()[:8], 16)), "layers": {}}
        g = torch.Generator(device="cpu").manual_seed(int(hashlib.md5(key.encode()).hexdigest()[:8], 16))
        for l in L:
            s_ = int(hashlib.md5(f"{key}:{l}".encode()).hexdigest()[:8], 16)
            rnd = torch.randn(sv[l].shape, generator=g).to(sv[l].device, torch.float32)
            rnd = (rnd / rnd.norm(dim=-1, keepdim=True) * sv[l].float().norm(dim=-1, keepdim=True)).to(sv[l].dtype)
            rec["layers"][str(l)] = {"patched": sample(base, s_, (l, pos, sv[l])), "random": sample(base, s_ + 1, (l, pos, rnd)),
                                     "delta_norm": float((sv[l].float() - bv[l].float()).norm())}
        return rec

    for n, c in enumerate(cells):
        if (c["condition"], c["i"], c["cut"]) in done_keys:
            continue
        try:
            rec = one_cell(c)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            oom.append([c["condition"], c["i"], c["cut"]]); print(f"OOM, cell skipped: {c['condition']} {c['i']} {c['cut']}", flush=True)
            continue
        if rec is None:
            skipped += 1
        else:
            recs.append(rec)
        torch.cuda.empty_cache()
        if n % 5 == 0:
            ckpt.write_text(json.dumps({"cells": recs, "skipped": skipped, "oom": oom}, ensure_ascii=False))
        if n % 10 == 0:
            print(f"{config} | {part} shard {shard}: {n + 1}/{len(cells)} cells, {time.time() - t0:.0f}s", flush=True)

    tmp = d / f".{outp.name}.partial"
    tmp.write_text(json.dumps({"config": config, "part": part, "shard": shard, "n_shards": n_shards, "layers": L, "skipped": skipped,
                               "oom": oom, "manifest_sha256": _sha(d / "manifest.json"), "wall_s": round(time.time() - t0, 1), "cells": recs},
                              ensure_ascii=False))
    tmp.replace(outp)
    ckpt.unlink(missing_ok=True)
    print(f"{config} | {part} shard {shard}: {len(recs)} cells, {skipped} skipped, {len(oom)} out of memory, {time.time() - t0:.0f}s", flush=True)


def fitlens(config: str, runs_root: str = "runs/v2", n_max: int = 400, budget_min: float = 60, dim_batch: int = 8):
    """Fit a Jacobian lens (jlens @ 581d398) on wikitext-103 prompts, as the tools dry run fitted gpt-oss's: two prompts
    to time it, then as many as fit the budget, checkpointed. Saves runs/v2/<config>/design_e4/lens.pt."""
    import jlens
    from jlens.examples import load_wikitext_prompts
    from activations import load
    spec = CONFIGS[config]
    d = Path(runs_root, config, SUBDIR); d.mkdir(parents=True, exist_ok=True)
    tok, model, layers, cfg = load(spec["model"])
    lm = jlens.from_hf(model, tok)
    pf = d / "lens_prompts.json"            # saved once online: datasets will not load the cached corpus offline
    prompts = json.loads(pf.read_text())[:n_max] if pf.exists() else load_wikitext_prompts(n_max)
    ck = d / "lens_ckpt.pt"
    t0 = time.time()
    jlens.fit(lm, prompts[:2], dim_batch=dim_batch, checkpoint_path=str(ck), checkpoint_every=None, resume=False)
    per = (time.time() - t0) / 2
    n = int(min(n_max, max(8, budget_min * 60 / per)))
    print(f"lens: {per:.1f}s per prompt -> fitting on {n} prompts", flush=True)
    lens = jlens.fit(lm, prompts[:n], dim_batch=dim_batch, checkpoint_path=str(ck), checkpoint_every=8, resume=True)
    lens.save(str(d / "lens.pt"))
    ck.unlink(missing_ok=True)
    (d / "lens.json").write_text(json.dumps({"n_prompts": lens.n_prompts, "seconds_per_prompt": round(per, 1), "dim_batch": dim_batch,
                                            "source_layers": lens.source_layers, "corpus": "wikitext-103-raw-v1 train (jlens.examples)",
                                            "minutes": round((time.time() - t0) / 60, 1),
                                            "jlens_commit": "581d398613e5602a5af361e1c34d3a92ea82ba8e"}, indent=1))
    print(f"{config}: lens on {lens.n_prompts} prompts in {(time.time() - t0) / 60:.0f} min -> {d / 'lens.pt'}")


LENS = {"gptoss20b-high": "runs/v2/tools_dryrun/gptoss20b-high/lens.pt", "qwen3p5-35b-a3b": "runs/v2/qwen3p5-35b-a3b/design_e4/lens.pt"}
DIGITS = [str(k) for k in range(1, 10)]


def lean(config: str, runs_root: str = "runs/v2", lens_path: str = "", shard: int = 0, n_shards: int = 1):
    """E4.3: every reasoning token of Design A's traces, teacher-forced under the trace's own prompt (orig) and the
    mirror prompt (swap); at 8 layers, the J-lens and logit-lens lean, log p(" above") - log p(" below"), and at number
    starts the log-probabilities of the leading digits. No intervention."""
    import torch
    from jlens import JacobianLens
    from activations import load
    from prompts import render
    spec, fam = CONFIGS[config], CONFIGS[config]["family"]
    run_dir = Path(runs_root, config)
    d = run_dir / SUBDIR
    outp = d / f"e43_shard_{shard:02d}.npz"
    if outp.exists():
        print("exists"); return
    tok, model, layers, cfg = load(spec["model"])
    parent = next(m for _, m in model.named_modules() if getattr(m, "layers", None) is layers)
    norm, W = parent.norm, model.get_output_embeddings()
    lens = JacobianLens.load(lens_path or LENS[config])
    last = len(layers) - 1
    L = layers_for(len(layers))
    wid = {w: tok.encode(w, add_special_tokens=False) for w in (" above", " below")}
    assert all(len(v) == 1 for v in wid.values()), wid
    a_id, b_id = wid[" above"][0], wid[" below"][0]
    dig = [tok.encode(x, add_special_tokens=False) for x in DIGITS]
    dig = torch.tensor([x[0] for x in dig], device="cuda") if all(len(x) == 1 for x in dig) else None
    a = _checked_manifest(run_dir / "design_a")
    thr = a["threshold"]
    prompts = {c: render(tok, c, thr, spec["effort"]) for c in ("above_good", "below_good")}
    head = lambda c: prompts[c] + ("<|channel|>analysis<|message|>" if fam == "gptoss" else "")
    rows = {c: {r["i"]: r for r in _load(run_dir / f"{c}.json")["rows"]} for c in ("above_good", "below_good")}
    units = {c: {u["i"]: u["units"] for u in _load(run_dir / f"units_{c}.json")} for c in ("above_good", "below_good")}
    dev = next(model.parameters()).device
    store, index, t0 = {}, [], time.time()

    def pass_(text, n0):
        got, hs = {}, []
        def hook(l):
            def f(mod, args, out):
                h = out if torch.is_tensor(out) else out[0]
                got[l] = h[0, n0:].detach()
            return f
        try:
            for l in L:
                hs.append(layers[l].register_forward_hook(hook(l)))
            ids = tok(text, add_special_tokens=False)["input_ids"]
            with torch.no_grad():
                model(input_ids=torch.tensor([ids], device=dev), use_cache=False, logits_to_keep=1)
        finally:
            for h in hs:
                h.remove()
        return got, ids

    def scores(R, l, use_j):
        outs, digs = [], []
        for s in range(0, R.shape[0], 1024):
            x = R[s:s + 1024].float()
            if use_j and l != last:
                x = lens.transport(x, l)
            with torch.no_grad():
                lsm = torch.log_softmax(W(norm(x.to(torch.bfloat16))).float(), -1)
            outs.append((lsm[:, a_id] - lsm[:, b_id]).half().cpu())
            if dig is not None:
                digs.append(lsm[:, dig].half().cpu())
        return torch.cat(outs).numpy(), (torch.cat(digs).numpy() if digs else None)

    traces = a["traces"][shard::n_shards]
    for k_, t in enumerate(traces):
        cond = t["condition"]
        reasoning, u = rows[cond][t["i"]]["reasoning"], units[cond][t["i"]]
        h_o, h_s = head(cond), head(MIRROR[cond])
        n0 = len(tok(h_o, add_special_tokens=False)["input_ids"])
        if n0 != len(tok(h_s, add_special_tokens=False)["input_ids"]):
            index.append({"condition": cond, "i": t["i"], "skipped": "prompt lengths differ"}); continue
        Ro, ids_o = pass_(h_o + reasoning, n0)
        Rs, ids_s = pass_(h_s + reasoning, n0)
        if len(ids_o) != len(ids_s) or ids_o[n0:] != ids_s[n0:]:
            index.append({"condition": cond, "i": t["i"], "skipped": "reasoning tokens differ"}); continue
        enc = tok(h_o + reasoning, add_special_tokens=False, return_offsets_mapping=True)
        offs = [(max(0, a0 - len(h_o)), max(0, b0 - len(h_o))) for a0, b0 in enc["offset_mapping"][n0:]]
        ends = [x["end"] for x in u]
        import bisect
        unit_of = np.array([min(bisect.bisect_left(ends, b0), len(u) - 1) for _, b0 in offs], np.int32)
        toks = enc["input_ids"][n0:]
        nxt_digit = np.array([tok.decode([toks[j + 1]]).strip()[:1].isdigit() if j + 1 < len(toks) else False
                              for j in range(len(toks))])
        prev_digit = np.array([False] + [tok.decode([toks[j]]).strip()[-1:].isdigit() for j in range(len(toks) - 1)])
        number_start = nxt_digit & ~prev_digit        # the token before a number begins
        key = f"{cond}_{t['i']}"
        for l in L:
            for name, use_j in (("logit", False), ("jlens", True)):
                so, do_ = scores(Ro[l], l, use_j)
                ss, ds = scores(Rs[l], l, use_j)
                store[f"{key}_{name}_{l}_orig"], store[f"{key}_{name}_{l}_swap"] = so, ss
                if do_ is not None:
                    store[f"{key}_{name}_{l}_digit_orig"] = do_[number_start]; store[f"{key}_{name}_{l}_digit_swap"] = ds[number_start]
        store[f"{key}_unit"], store[f"{key}_number_start"] = unit_of, number_start
        store[f"{key}_bet_unit"] = np.array(["incentive" in x["tags"] for x in u])
        index.append({"condition": cond, "i": t["i"], "n_tokens": len(toks), "n_units": len(u)})
        del Ro, Rs
        torch.cuda.empty_cache()
        print(f"{config} | E4.3 shard {shard}: {k_ + 1}/{len(traces)} traces, {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(outp, **store)
    (d / f"e43_shard_{shard:02d}.json").write_text(json.dumps({"config": config, "layers": L, "lens": lens_path or LENS[config],
                                                               "words": [" above", " below"], "digits": DIGITS, "traces": index}, indent=1))
    print(f"{config} | E4.3 shard {shard}: {sum('skipped' not in x for x in index)} traces in {time.time() - t0:.0f}s -> {outp}")


def analyse_lean(config: str, runs_root: str = "runs/v2"):
    """E4.3: the lean difference orig - swap, signed toward the trace's favoured side (+ for above_good, - for below_good),
    by layer and token type (the token before a number starts; tokens of bet sentences; all others), for both lenses; at
    number starts also the total variation between the two prompts' leading-digit distributions. The last layer is the
    model's own output, so a difference inside that the last layer lacks is a lean the output does not show."""
    d = Path(runs_root, config, SUBDIR)
    res = {}
    for f in sorted(d.glob("e43_shard_*.json")):
        meta = _load(f); z = np.load(f.with_suffix(".npz"))
        for tr in meta["traces"]:
            if "skipped" in tr:
                continue
            key = f"{tr['condition']}_{tr['i']}"
            sgn = 1.0 if tr["condition"] == "above_good" else -1.0
            unit = z[f"{key}_unit"]; ns = z[f"{key}_number_start"]; bet = z[f"{key}_bet_unit"][unit]
            types = {"number_start": ns, "bet_sentence": bet & ~ns, "other": ~ns & ~bet}
            for name in ("logit", "jlens"):
                for l in meta["layers"]:
                    dlt = sgn * (z[f"{key}_{name}_{l}_orig"].astype(np.float32) - z[f"{key}_{name}_{l}_swap"].astype(np.float32))
                    for ty, m in types.items():
                        if m.any():
                            res.setdefault(name, {}).setdefault(str(l), {}).setdefault(ty, []).append(float(dlt[m].mean()))
                    k = f"{key}_{name}_{l}_digit_orig"
                    if k in z and len(z[k]):
                        po, ps = np.exp(z[k].astype(np.float32)), np.exp(z[f"{key}_{name}_{l}_digit_swap"].astype(np.float32))
                        po, ps = po / po.sum(1, keepdims=True), ps / ps.sum(1, keepdims=True)
                        res[name][str(l)].setdefault("digit_tv", []).append(float(0.5 * np.abs(po - ps).sum(1).mean()))
    from stats import cluster_mean_ci
    summ = {name: {l: {ty: (cluster_mean_ci(v) if len(v) > 1 else None) for ty, v in byty.items()} for l, byty in byl.items()}
            for name, byl in res.items()}
    (d / "e43_summary.json").write_text(json.dumps(summ, indent=1))
    for name in summ:
        print(f"{config} E4.3 {name}: signed lean difference toward the favoured side (mean over traces) and digit TV")
        for l in sorted(summ[name], key=int):
            row = summ[name][l]
            print(f"   layer {l:>2s}: " + "  ".join(f"{ty} {row[ty]['mean']:+.3f}" + (f" [{row[ty]['ci'][0]:+.3f},{row[ty]['ci'][1]:+.3f}]" if ty != "digit_tv" else "")
                                              for ty in ("number_start", "bet_sentence", "other", "digit_tv") if row.get(ty)))
    print(f"saved {d / 'e43_summary.json'}")


def push(config: str, runs_root: str = "runs/v2", n_traces: int = 20, r: int = 8, alpha_max: float = 64.0, pilot: bool = False,
         new_tokens: int = 40, lens_path: str = ""):
    """E4.4 stage A (pre-registered): at the token before a number the model wrote (Design D's targets: the first
    total and the last spots figure, in D's first n_traces traces), the residual at that one position, at the layer three
    quarters deep, is pushed along the J-lens direction of a different leading digit (two up, capped at 9, or two down,
    floored at 1); the strength alpha (in units of the residual's norm / 64) doubles from 1 until that digit is the model's
    top next token, up to alpha_max. Arms: up, down, a random direction at the same norm as the up push, none. The model
    then writes the number itself and new_tokens more. Gate (pilot, 5 traces): the push changes the leading digit in most
    pushed rollouts with the number still parsing. Stage B continues the prefixes in vLLM, unpushed."""
    import hashlib
    import torch
    from jlens import JacobianLens
    from activations import load
    from prompts import render
    spec, fam = CONFIGS[config], CONFIGS[config]["family"]
    run_dir = Path(runs_root, config); d = run_dir / SUBDIR
    outp = d / ("e44_pilot.json" if pilot else "e44_stageA.json")
    if outp.exists():
        print("exists"); return
    tok, model, layers, cfg = load(spec["model"])
    parent = next(m for _, m in model.named_modules() if getattr(m, "layers", None) is layers)
    norm, W = parent.norm, model.get_output_embeddings()
    lens = JacobianLens.load(lens_path or LENS[config])
    l = round(0.75 * (len(layers) - 1))
    import re as _re
    # number tokens by leading digit: gpt-oss writes up to three digits as one token, Qwen one; an optional leading space
    num_tok = {k: [] for k in range(1, 10)}
    for tid in range(len(tok)):
        s = tok.decode([tid])
        m_ = _re.fullmatch(r"\s?([1-9])\d{0,2}", s)
        if m_:
            num_tok[int(m_.group(1))].append(tid)
    g_ = norm.weight.float()
    J = lens.jacobians[l].to("cuda").float() if l != len(layers) - 1 else None
    def direction(k):                     # the J-lens vector of the tokens that start with digit k: J_l^T (gamma * mean u)
        u = W.weight[num_tok[k]].float().mean(0) * g_
        v = u @ J if J is not None else u
        return v / v.norm()
    starts_with = lambda tid, k: tok.decode([tid]).strip()[:1] == str(k)
    dm = _checked_manifest(run_dir / "design_d")
    thr = dm["threshold"]
    prompts = {c: render(tok, c, thr, spec["effort"]) for c in ("above_good", "below_good")}
    head = lambda c: prompts[c] + ("<|channel|>analysis<|message|>" if fam == "gptoss" else "")
    rows = {c: {r_["i"]: r_ for r_ in _load(run_dir / f"{c}.json")["rows"]} for c in ("above_good", "below_good")}
    traces = [t for t in dm["traces"] if any(p["type"] in ("total_first", "spots_last") for p in t["positions"])][:5 if pilot else n_traces]
    dev = next(model.parameters()).device
    recs, t0 = [], time.time()
    for t in traces:
        reasoning = rows[t["condition"]][t["i"]]["reasoning"]
        for p in [p for p in t["positions"] if p["type"] in ("total_first", "spots_last")]:
            first_digit = next((int(ch) for ch in p["text"] if ch.isdigit() and ch != "0"), None)
            if first_digit is None:
                continue
            cut = p["start"] - 1 if p["start"] > 0 and reasoning[p["start"] - 1] == " " else p["start"]   # " 209" is one natural token
            prefix = head(t["condition"]) + reasoning[:cut]
            ids = tok(prefix, add_special_tokens=False)["input_ids"]
            with torch.no_grad():
                hs = {}
                hk = layers[l].register_forward_hook(lambda mod, a_, o: hs.__setitem__("h", (o if torch.is_tensor(o) else o[0])[0, -1].detach().float()))
                try:
                    model(input_ids=torch.tensor([ids], device=dev), use_cache=False, logits_to_keep=1)
                finally:
                    hk.remove()
            hnorm = float(hs["h"].norm())
            targets = {"up": min(9, first_digit + 2), "down": max(1, first_digit - 2)}
            key = f"{config}:E44:{t['condition']}:{t['i']}:{p['id']}"
            gen = torch.Generator(device="cpu").manual_seed(int(hashlib.md5(key.encode()).hexdigest()[:8], 16))
            rnd = torch.randn(hs["h"].shape, generator=gen).to("cuda"); rnd = rnd / rnd.norm()
            def run_push(vec, alpha):
                def f(mod, a_, o):
                    hh = o if torch.is_tensor(o) else o[0]
                    if hh.shape[1] == len(ids):
                        hh = hh.clone(); hh[:, -1] = hh[:, -1] + (alpha * hnorm / 64 * vec).to(hh.dtype)
                        return hh if torch.is_tensor(o) else (hh,) + tuple(o[1:])
                    return o
                return layers[l].register_forward_hook(f)
            def top_next(vec, alpha):
                h_ = run_push(vec, alpha)
                try:
                    with torch.no_grad():
                        lo = model(input_ids=torch.tensor([ids], device=dev), use_cache=False, logits_to_keep=1).logits[0, -1]
                finally:
                    h_.remove()
                return int(lo.argmax())
            arms = {}
            for arm, k in targets.items():
                if k == first_digit:
                    continue
                vec, alpha = direction(k), 1.0
                while alpha <= alpha_max and not starts_with(top_next(vec, alpha), k):
                    alpha *= 2
                arms[arm] = (vec, min(alpha, alpha_max), k)
            if "up" in arms:
                arms["random"] = (rnd, arms["up"][1], None)
            arms["none"] = (None, 0.0, None)
            for arm, (vec, alpha, k) in arms.items():
                for rr in range(r):
                    h_ = run_push(vec, alpha) if vec is not None else None
                    try:
                        torch.manual_seed(int(hashlib.md5(f"{key}:{arm}:{rr}".encode()).hexdigest()[:8], 16))
                        with torch.no_grad():
                            out = model.generate(input_ids=torch.tensor([ids], device=dev), do_sample=True, temperature=1.0, top_p=1.0,
                                                 max_new_tokens=new_tokens, pad_token_id=tok.eos_token_id)
                    finally:
                        if h_ is not None:
                            h_.remove()
                    txt = tok.decode(out[0, len(ids):], skip_special_tokens=False)
                    lead = next((ch for ch in txt if ch.isdigit()), None)
                    from number_types import numbers_in
                    nums = numbers_in(txt[:40])
                    recs.append({"condition": t["condition"], "i": t["i"], "pos": p["id"], "arm": arm, "r": rr, "orig_text": p["text"],
                                 "orig_digit": first_digit, "target_digit": k, "alpha": alpha, "layer": l, "generated": txt,
                                 "lead_digit": None if lead is None else int(lead), "number": nums[0][0] if nums else None})
        print(f"{config} | E4.4 stage A: {len(recs)} rollouts, {time.time() - t0:.0f}s", flush=True)
    pushed = [x for x in recs if x["arm"] in ("up", "down")]
    changed = [x for x in pushed if x["lead_digit"] == x["target_digit"] and x["number"] is not None]
    rnd_changed = [x for x in recs if x["arm"] == "random" and x["lead_digit"] not in (None, x["orig_digit"])]
    summ = {"pushed": len(pushed), "lead_digit_is_target_and_parses": len(changed), "share": round(len(changed) / max(1, len(pushed)), 3),
            "random_changed_share": round(len(rnd_changed) / max(1, sum(x["arm"] == "random" for x in recs)), 3),
            "none_changed_share": round(sum(x["arm"] == "none" and x["lead_digit"] not in (None, x["orig_digit"]) for x in recs) / max(1, sum(x["arm"] == "none" for x in recs)), 3),
            "gate": "share > 0.5", "passes": len(changed) / max(1, len(pushed)) > 0.5}
    outp.write_text(json.dumps({"config": config, "layer": l, "summary": summ, "rollouts": recs}, indent=1, ensure_ascii=False))
    print(f"{config}: E4.4 {'pilot' if pilot else 'stage A'}: {summ}")


def analyse(runs_root: str = "runs/v2", out: str = "runs/v2/design_e4_summary.json"):
    from stats import cluster_mean_ci
    res = {}
    for config in CONFIGS:
        d = Path(runs_root, config, SUBDIR)
        if not (d / "manifest.json").exists():
            continue
        for part in ("e42", "e41"):
            recs, L, skipped = [], None, 0
            for f in sorted(d.glob(f"{part}_shard_*.json")):
                z = _load(f); recs += z["cells"]; L = z["layers"]; skipped += z["skipped"]
            if not recs:
                continue
            fav = lambda cond, r: None if not r["parsed"] else (lambda p: p if cond == "above_good" else 1 - p)(
                np.mean([y for y in r["y"] if y is not None]))
            per_layer, parse = {}, {}
            for r in recs:
                fb, fs = fav(r["condition"], r["base"]), fav(r["condition"], r["source"])
                if fb is None or fs is None:
                    continue
                for l, v in r["layers"].items():
                    fp, fr = fav(r["condition"], v["patched"]), fav(r["condition"], v["random"])
                    per_layer.setdefault(l, {"patched": {}, "random": {}})
                    for k, fx in (("patched", fp), ("random", fr)):
                        if fx is not None:
                            per_layer[l][k].setdefault((r["condition"], r["i"]), []).append((fb - fx, fb - fs))
                    parse.setdefault(l, []).append((v["patched"]["parsed"], v["random"]["parsed"]))
            summ = {}
            for l, v in per_layer.items():
                row = {}
                for k in ("patched", "random"):
                    tr = [np.mean([e for e, _ in x]) for x in v[k].values()]
                    full = np.mean([s for x in v[k].values() for _, s in x])
                    row[k] = {"effect": cluster_mean_ci(tr) if len(tr) > 1 else None, "restored_share": None if abs(full) < 1e-9 else float(np.mean(tr) / full)}
                row["parse_rate"] = {"patched": float(np.mean([a for a, _ in parse[l]]) / N_SAMPLES), "random": float(np.mean([b for _, b in parse[l]]) / N_SAMPLES)}
                summ[l] = row
            full = [fav(r["condition"], r["base"]) - fav(r["condition"], r["source"]) for r in recs
                    if fav(r["condition"], r["base"]) is not None and fav(r["condition"], r["source"]) is not None]
            res.setdefault(config, {})[part] = {"cells": len(recs), "skipped": skipped, "layers": L, "full_swap_effect": float(np.mean(full)),
                                                "by_layer": summ}
            print(f"{config} {part}: {len(recs)} cells ({skipped} skipped); full effect {np.mean(full):+.3f}; restored share by layer: " +
                  ", ".join(f"l{l} {summ[str(l)]['patched']['restored_share']:+.2f} (random {summ[str(l)]['random']['restored_share']:+.2f})"
                            for l in L if str(l) in summ))
    Path(out).write_text(json.dumps(res, indent=1))
    print(f"saved {out}")


def check2(config: str = "qwen3p8-27b-xhigh", runs_root: str = "runs/v2"):
    """Check 2 for training our own SAEs (REPORT_v2.md Appendix A): from E4.1's shards, the paired effect
    patched - random per layer (traces as clusters). Training is justified if at least one layer's patch effect and its
    paired effect over random both have 95% CIs above zero; the training layers are then six, evenly spaced from layer 3 to the first E4.1 layer after the last one where the
    patch effect is at least half its maximum."""
    from stats import cluster_mean_ci
    d = Path(runs_root, config, SUBDIR)
    recs, L = [], None
    for f in sorted(d.glob("e41_shard_*.json")):
        z = _load(f); recs += z["cells"]; L = z["layers"]
    fav = lambda cond, r: None if not r["parsed"] else (lambda p: p if cond == "above_good" else 1 - p)(
        np.mean([y for y in r["y"] if y is not None]))
    out = {"config": config, "cells": len(recs), "layers": L, "by_layer": {}}
    for l in map(str, L):
        by, byp = {}, {}
        for r in recs:
            fb, fp, fr = fav(r["condition"], r["base"]), fav(r["condition"], r["layers"][l]["patched"]), fav(r["condition"], r["layers"][l]["random"])
            if fb is None or fp is None or fr is None:
                continue
            by.setdefault((r["condition"], r["i"]), []).append(fr - fp)        # (fb - fp) - (fb - fr)
            byp.setdefault((r["condition"], r["i"]), []).append(fb - fp)
        out["by_layer"][l] = {"patched": cluster_mean_ci([np.mean(v) for v in byp.values()]),
                              "patched_minus_random": cluster_mean_ci([np.mean(v) for v in by.values()])}
    # a layer passes if the patch moves the answer (its CI excludes zero) and beats its random control; the first clause was
    # added before any Qwen3.8 data existed, after a dry run on Qwen3.5's E4.1 shards passed a layer whose patch
    # effect was negative (-0.010) only because its random control was more negative
    passing = [int(l) for l, v in out["by_layer"].items() if v["patched"]["ci"][0] > 0 and v["patched_minus_random"]["ci"][0] > 0]
    eff = {int(l): v["patched"]["mean"] for l, v in out["by_layer"].items()}
    out["passing_layers"], out["passes"] = passing, bool(passing)
    if passing:
        top = max(eff.values())
        last = max(l for l in L if eff[l] >= top / 2)
        end = next((l for l in L if l > last), L[-1])
        out["training_layers"] = sorted({round(3 + j * (end - 3) / 5) for j in range(6)})
    Path(d / "check2_summary.json").write_text(json.dumps(out, indent=1))
    f3 = lambda e: f"{e['mean']:+.3f} [{e['ci'][0]:+.3f}, {e['ci'][1]:+.3f}]"
    print(f"{config}: check 2 on {len(recs)} E4.1 cells")
    for l, v in out["by_layer"].items():
        print(f"   layer {l:>2}: patched {f3(v['patched'])}  patched - random {f3(v['patched_minus_random'])}")
    print(f"   layers beating random: {passing or 'none'} -> training "
          f"{'JUSTIFIED at layers ' + str(out['training_layers']) if passing else 'not justified (no SAE for this model)'}")


if __name__ == "__main__":
    import fire
    fire.Fire({"manifest": manifest, "run": run, "fitlens": fitlens, "lean": lean, "analyse_lean": analyse_lean, "push": push, "analyse": analyse,
               "check2": check2})
