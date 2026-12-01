"""Our own SAEs (REPORT_v2.md Appendix A). Run only after the model's check
has passed. TopK SAEs on the residual stream after chosen layers, trained online: the model runs in transformers, each
chosen layer's activations go into a shuffle buffer on the GPU, and that layer's SAE trains from the buffer. Nothing but
the SAE weights is kept.

  qwen3p5  Qwen3.5-35B-A3B, fine-tuned from Qwen-Scope (32,768 features, k = 50), check 1's five layers, 100M tokens
  qwen3p8  Qwen3.8-27B from scratch (65,536 features, k = 64), check 2's six layers, 200M tokens

Data, half and half by tokens:
  own      the model's E1 rollouts: the rendered prompt and the generated text, the first MAX_OWN tokens, one sequence
           per forward pass; disjoint from every trace S0-S3 test on
  general  FineWeb-Edu documents, the first MAX_GEN tokens of each, packed to MAX_GEN with the tokenizer's EOS between
Position 0 of every sequence (the attention sink) is left out, as in S0.

Objective (Gao et al. 2024's TopK SAE): MSE, plus the AuxK term (weight 1/32) that reconstructs the residual error from
the k_aux most active dead features (a feature is dead after DEAD_TOKENS tokens without firing). From scratch: inputs
divided by a fixed scale (so E|x|^2 = d), decoder columns kept at unit norm; the scale is folded back into the saved
weights, so a saved SAE takes raw residuals like Qwen-Scope's. Fine-tune: Qwen-Scope's parametrisation is kept as is.
Saved as tensors only (W_enc [F, d], b_enc [F], W_dec [d, F], b_dec [d]); load with torch.load(weights_only=True).

  python analysis/v2/sae_train.py train --model qwen3p5 --layers 5,10,15,20,25 --own runs/v2/qwen3p5-35b-a3b/design_e1 \
      --general <dir of FineWeb-Edu parquet files> [--tokens 1e8]
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "analysis")
sys.path.insert(0, "analysis/v2")
from configs import CONFIGS  # noqa: E402

PLANS = {
    "qwen3p5": {"config": "qwen3p5-35b-a3b", "init": "qwen-scope", "n_features": 32768, "k": 50, "lr": 2e-5, "tokens": 1e8},
    "qwen3p8": {"config": "qwen3p8-27b-xhigh", "init": None, "n_features": 65536, "k": 64, "lr": 1e-4, "tokens": 2e8},
    # added (outside check 1's rule): gpt-oss-20b from scratch at the public SAE's six layers
    "gptoss": {"config": "gptoss20b-high", "init": None, "n_features": 65536, "k": 64, "lr": 1e-4, "tokens": 2e8},
    # added (kept beside the fine-tune): Qwen-Scope's size and sparsity, from
    # scratch, so it differs from the fine-tune only in its start and its token budget; lr scaled from the 65K runs by sqrt(2)
    "qwen3p5s": {"config": "qwen3p5-35b-a3b", "init": None, "n_features": 32768, "k": 50, "lr": 1.4e-4, "tokens": 2e8},
}
MAX_OWN, MAX_GEN, GEN_BATCH = 8192, 2048, 4
BATCH, BUFFER, WARMUP, DECAY_FRAC = 4096, 2 ** 21, 1000, 0.2
AUX_COEF, DEAD_TOKENS = 1 / 32, 10_000_000
SEED = 20261128


class TopKSAE:
    """x -> pre = x W_enc^T + b_enc -> top-k -> z; x^ = z W_dec^T + b_dec (Qwen-Scope's form, as sae.SAE reads it)."""

    def __init__(self, d, F, k, device, init=None, unit_decoder=True):
        import torch
        g = torch.Generator(device="cpu").manual_seed(SEED)
        if init is not None:
            self.W_enc, self.b_enc, self.W_dec, self.b_dec = (t.detach().clone().float().to(device).requires_grad_(True) for t in init)
        else:
            W = torch.randn(d, F, generator=g); W /= W.norm(dim=0, keepdim=True)
            self.W_enc = W.T.contiguous().clone().to(device).requires_grad_(True)     # tied at the start
            self.W_dec = W.clone().to(device).requires_grad_(True)
            self.b_enc = torch.zeros(F, device=device, requires_grad=True)
            self.b_dec = torch.zeros(d, device=device, requires_grad=True)
        self.k, self.F, self.unit = k, F, unit_decoder and init is None
        self.params = [self.W_enc, self.b_enc, self.W_dec, self.b_dec]
        self.k_aux = min(512, d // 2)

    def pre(self, x):
        return x @ self.W_enc.T + self.b_enc

    def topk(self, pre, k):
        import torch
        v, i = pre.topk(k, dim=-1)
        return torch.zeros_like(pre).scatter(-1, i, v), i

    def loss(self, x, dead):
        import torch
        pre = self.pre(x)
        z, idx = self.topk(pre, self.k)
        xh = z @ self.W_dec.T + self.b_dec
        err = x - xh
        mse = (err ** 2).sum(-1).mean()
        aux = torch.zeros((), device=x.device)
        if dead is not None and dead.any():
            k_aux = min(self.k_aux, int(dead.sum()))
            za, _ = self.topk(pre.masked_fill(~dead, float("-inf")), k_aux)
            za = torch.nan_to_num(za, neginf=0.0)
            e_hat = za @ self.W_dec.T
            aux = ((err.detach() - e_hat) ** 2).sum(-1).mean() / (err.detach() ** 2).sum(-1).mean().clamp_min(1e-8)
        return mse, aux, idx, err

    def constrain(self):
        """Unit decoder columns (from scratch only): drop the gradient along each column, then renormalise."""
        import torch
        if not self.unit:
            return
        with torch.no_grad():
            if self.W_dec.grad is not None:
                self.W_dec.grad -= (self.W_dec.grad * self.W_dec).sum(0, keepdim=True) * self.W_dec

    def renorm(self):
        import torch
        if self.unit:
            with torch.no_grad():
                self.W_dec /= self.W_dec.norm(dim=0, keepdim=True)

    def state(self, scale: float):
        """Weights for raw inputs: inputs were divided by `scale`, so pre(x/s) = x (W_enc/s)^T + b_enc and x^ = s * (...)."""
        s = float(scale)
        return {"W_enc": (self.W_enc / s).detach().cpu().float(), "b_enc": self.b_enc.detach().cpu().float(),
                "W_dec": (self.W_dec * s).detach().cpu().float(), "b_dec": (self.b_dec * s).detach().cpu().float()}


def _own_sequences(tok, config_dirs: list[str], seed=SEED):
    """E1 rollouts: render the version's prompt exactly as the rollout was rendered, append the generated text."""
    from design_a import _load
    from design_e1 import render_text
    seqs = []
    for d in config_dirs:
        d = Path(d)
        m = _load(d / "manifest.json")
        spec = CONFIGS[m["config"]]
        prompts = {}
        for it in m["items"]:
            for v in m["versions"]:
                prompts[(it["id"], v)] = render_text(tok, it["versions"][v], spec["effort"])
        for f in sorted(d.glob("shard_??.json")):
            for x in _load(f)["continuations"]:
                seqs.append((prompts[(x["item"], x["version"])], x["text"]))
    random.Random(seed).shuffle(seqs)
    print(f"own: {len(seqs):,} rollouts from {len(config_dirs)} configuration(s)", flush=True)
    while True:
        for p, t in seqs:
            yield tok(p + t, add_special_tokens=False)["input_ids"][:MAX_OWN]


def _general_sequences(tok, root: str, seed=SEED):
    """FineWeb-Edu parquet files (data only, read with pyarrow): the first MAX_GEN tokens of each document, packed."""
    import pyarrow.parquet as pq
    files = sorted(Path(root).rglob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files under {root}")
    eos = tok.eos_token_id
    rng = random.Random(seed)
    buf = []
    while True:
        for f in rng.sample(files, len(files)):
            for batch in pq.ParquetFile(f).iter_batches(batch_size=1024, columns=["text"]):
                for t in batch.column("text").to_pylist():
                    buf += tok(t, add_special_tokens=False)["input_ids"][:MAX_GEN] + [eos]
                    while len(buf) >= MAX_GEN:
                        yield buf[:MAX_GEN]
                        buf = buf[MAX_GEN:]


class _Stop(Exception):
    pass


def train(model: str, layers, own, general: str, tokens: float = 0, out_dir: str = "", log_every: int = 200, smoke: bool = False,
          buffer: int = BUFFER):
    """own: one or more E1 run dirs (comma-separated) holding manifest.json and shard_??.json; general: a dir of parquet files.
    smoke: 2M tokens, nothing saved, to check memory and throughput. buffer: tokens per layer (2^21 = 8.6 GB per layer at
    d = 2,048, 21 GB at d = 5,120: Qwen3.8-27B's six layers run as two processes of three)."""
    import torch
    from activations import _as_hidden, load
    torch.backends.cuda.matmul.allow_tf32 = True
    plan = PLANS[model]
    config = plan["config"]
    spec = CONFIGS[config]
    L = [int(x) for x in (layers if isinstance(layers, (list, tuple)) else str(layers).split(","))]
    own_dirs = list(own) if isinstance(own, (list, tuple)) else str(own).split(",")
    total = 2e6 if smoke else float(tokens or plan["tokens"])
    out = Path(out_dir or f"runs/v2/{config}/design_e3/own_saes")
    ck = Path("sae_ckpt") / model
    if not smoke:
        out.mkdir(parents=True, exist_ok=True); ck.mkdir(parents=True, exist_ok=True)
    tok, mdl, mlayers, cfg = load(spec["model"])
    dev = next(mdl.parameters()).device
    gen_own, gen_gen = _own_sequences(tok, own_dirs), _general_sequences(tok, general)

    got = {}
    def hook(l):
        def f(mod, a, o):
            got[l] = _as_hidden(o)[:, 1:].reshape(-1, _as_hidden(o).shape[-1]).detach()
            if l == max(L):
                raise _Stop
        return f
    hs = [mlayers[l].register_forward_hook(hook(l)) for l in L]

    def acts(source):
        ids = [next(gen_own)] if source == "own" else [next(gen_gen) for _ in range(GEN_BATCH)]
        got.clear()
        try:
            with torch.no_grad():
                mdl(input_ids=torch.tensor(ids, device=dev), use_cache=False, logits_to_keep=1)
        except _Stop:
            pass
        return {l: got[l] for l in L}, sum(len(x) - 1 for x in ids)

    # fill the buffers once; the from-scratch scale comes from this first fill
    d = None
    bufs, fill, seen_src = {}, 0, {"own": 0, "general": 0}
    src_next = lambda: "own" if seen_src["own"] <= seen_src["general"] else "general"
    t0 = time.time()
    while fill < buffer:
        s = src_next(); a, n = acts(s); seen_src[s] += n
        if d is None:
            d = a[L[0]].shape[-1]
            bufs = {l: torch.empty(buffer, d, dtype=torch.bfloat16, device=dev) for l in L}
        m = min(n, buffer - fill)
        for l in L:
            bufs[l][fill:fill + m] = a[l][:m].to(torch.bfloat16)
        fill += m
    print(f"buffers filled: {buffer:,} tokens x {len(L)} layers in {time.time() - t0:.0f}s", flush=True)
    scale = {l: 1.0 for l in L}
    saes, opts = {}, {}
    for l in L:
        if plan["init"] == "qwen-scope":
            from sae import SAE
            q = SAE(config, l, device=str(dev))
            saes[l] = TopKSAE(d, q.n_features, plan["k"], dev, init=(q.W_enc, q.b_enc, q.W_dec, q.b_dec))
        else:
            scale[l] = float((bufs[l][:65536].float() ** 2).sum(-1).mean().sqrt() / d ** 0.5)
            saes[l] = TopKSAE(d, plan["n_features"], plan["k"], dev)
            with torch.no_grad():
                saes[l].b_dec.copy_((bufs[l][:65536].float() / scale[l]).mean(0))
        opts[l] = torch.optim.Adam(saes[l].params, lr=plan["lr"], betas=(0.9, 0.999))
    steps = int(total // BATCH)
    lr_at = lambda s: plan["lr"] * min(1.0, (s + 1) / WARMUP) * min(1.0, (steps - s) / max(1, DECAY_FRAC * steps))
    last_fired = {l: torch.zeros(saes[l].F, dtype=torch.long, device=dev) for l in L}
    stats = {l: {"fve": [], "aux": []} for l in L}
    perm, ptr = torch.randperm(buffer, device=dev), 0
    tok_seen, t0 = 0, time.time()
    for step in range(steps):
        if ptr + BATCH > buffer:                       # the buffer used up: refill it (each activation trains once)
            used = perm[:ptr]
            k_ = 0
            while k_ < len(used):
                s = src_next(); a, n = acts(s); seen_src[s] += n
                m = min(n, len(used) - k_)
                for l in L:
                    bufs[l][used[k_:k_ + m]] = a[l][:m].to(torch.bfloat16)
                k_ += m
            perm, ptr = torch.randperm(buffer, device=dev), 0
        idx = perm[ptr:ptr + BATCH]; ptr += BATCH
        tok_seen += BATCH
        for l in L:
            x = bufs[l][idx].float() / scale[l]
            dead = (tok_seen - last_fired[l]) > DEAD_TOKENS if tok_seen > DEAD_TOKENS else None
            for g in opts[l].param_groups:
                g["lr"] = lr_at(step)
            mse, aux, fired, err = saes[l].loss(x, dead)
            loss = mse / (x - x.mean(0)).pow(2).sum(-1).mean().clamp_min(1e-8) + AUX_COEF * aux
            opts[l].zero_grad(set_to_none=True)
            loss.backward()
            saes[l].constrain()
            opts[l].step()
            saes[l].renorm()
            last_fired[l][fired.flatten().unique()] = tok_seen
            if step % 20 == 0:
                with torch.no_grad():
                    stats[l]["fve"].append(1 - float((err ** 2).sum() / ((x - x.mean(0)) ** 2).sum()))
                    stats[l]["aux"].append(float(aux))
        if step % log_every == 0 or step == steps - 1:
            el = time.time() - t0
            msg = " | ".join(f"l{l} FVE {np.mean(stats[l]['fve'][-10:]):.3f} dead {float(((tok_seen - last_fired[l]) > DEAD_TOKENS).float().mean()):.3f}" for l in L)
            print(f"{model} step {step + 1:,}/{steps:,} ({tok_seen / 1e6:.1f}M tokens, {tok_seen / max(el, 1):,.0f} tok/s, "
                  f"own {seen_src['own'] / 1e6:.0f}M / general {seen_src['general'] / 1e6:.0f}M): {msg}", flush=True)
        if not smoke and step > 0 and step % (steps // 4) == 0:
            for l in L:                                # written whole, then renamed, so a watcher never pulls half a file
                torch.save(saes[l].state(scale[l]), ck / f".layer{l}.step{step}.pt.partial")
                (ck / f".layer{l}.step{step}.pt.partial").replace(ck / f"layer{l}.step{step}.pt")
    for h in hs:
        h.remove()
    if smoke:
        print(f"smoke done: {tok_seen / 1e6:.1f}M tokens in {time.time() - t0:.0f}s; peak GPU memory "
              f"{torch.cuda.max_memory_allocated() / 2 ** 30:.0f} GiB"); return
    meta = {"model": model, "config": config, "model_id": spec["model"], "layers": L, "n_features": saes[L[0]].F, "k": plan["k"],
            "init": plan["init"], "tokens": tok_seen, "own_tokens": seen_src["own"], "general_tokens": seen_src["general"],
            "scale": scale, "lr": plan["lr"], "batch": BATCH, "buffer": buffer, "aux_coef": AUX_COEF, "dead_tokens": DEAD_TOKENS,
            "own_dirs": own_dirs, "own_shards": sorted(str(f) for d_ in own_dirs for f in Path(d_).glob("shard_??.json")),
            "general": general, "general_files": sorted(str(f) for f in Path(general).rglob("*.parquet")), "wall_s": round(time.time() - t0, 1),
            "final_fve": {l: float(np.mean(stats[l]["fve"][-50:])) for l in L}}
    for l in L:                                        # written whole, then renamed, so no reader sees half a file
        torch.save(saes[l].state(scale[l]), out / f".layer{l}.sae.pt.partial")
        (out / f".layer{l}.sae.pt.partial").replace(out / f"layer{l}.sae.pt")
    (out / f"train_l{'_'.join(map(str, L))}.json").write_text(json.dumps(meta, indent=1))
    print(f"saved {len(L)} SAEs to {out}: final training FVE " + ", ".join(f"l{l} {meta['final_fve'][l]:.3f}" for l in L))


if __name__ == "__main__":
    import fire
    fire.Fire({"train": train})
