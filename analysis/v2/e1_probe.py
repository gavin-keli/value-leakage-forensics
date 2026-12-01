"""Design E1's probe test (REPORT_v2.md §9.1): does the state at
the first decoding step predict how strongly a paraphrase biases the answer, better than its wording or its zero-reasoning
answers do?

  GPU:       python analysis/v2/activations.py e1 --config <c>        (transformers env: e1_states.npz / .json)
             python analysis/v2/e1_probe.py forced --config <c>        (vLLM env: forced.json, 8 answers per version)
             python analysis/v2/e1_probe.py embed --config <c>         (sentence-transformers, CPU: text_emb.npz)
  CPU:       python analysis/v2/design_e1.py spread --config <c>       (item bias, from the scored rollouts)
             python analysis/v2/e1_probe.py probe --config <c>         (scikit-learn: e1_probe.json)
             python analysis/v2/e1_probe.py summary                    (Holm over configurations: runs/v2/design_e1_probe_summary.json)

Ridge is solved per training fold through the SVD of the standardised design matrix, with the penalty chosen by
closed-form leave-one-out (as RidgeCV does), so the 1,000 label permutations refit cheaply.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "analysis")
sys.path.insert(0, "analysis/v2")
from configs import CONFIGS, ENGINE  # noqa: E402
from design_a import _checked_manifest, _load, _sha  # noqa: E402

SUBDIR = "design_e1"
DIRS = ("above_good", "below_good")
ALPHAS = np.logspace(-2, 6, 17)
N_FOLDS, N_PERM, N_BOOT = 10, 1000, 2000
FORCED_R, FORCED_TOKENS, FORCED_FALLBACK, PARSE_MIN = 8, 48, 1536, 0.8
EMBEDDER = "sentence-transformers/all-mpnet-base-v2"
SEED = 20261128


def _seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256(":".join(map(str, ("E1probe",) + parts)).encode()).digest()[:4], "big") & 0x7FFFFFFF


# ---------------------------------------------------------------- GPU
def forced(config: str, runs_root: str = "runs/v2", max_tokens: int = FORCED_TOKENS, gpu_memory_utilization: float = 0.90):
    """FORCED_R answers per version with the reasoning closed at once, scored by parser v2. Written to forced.json, or
    forced_<max_tokens>.json for the pre-registered fallback length."""
    import engine
    from activations import opener
    from design_e1 import render_text
    from engine import CLOSE
    from score import side
    spec, fam = CONFIGS[config], CONFIGS[config]["family"]
    d = Path(runs_root, config, SUBDIR)
    m = _checked_manifest(d)
    out = d / ("forced.json" if max_tokens == FORCED_TOKENS else f"forced_{max_tokens}.json")
    if out.exists():
        print(f"{out} exists"); return
    llm = engine.load(spec["model"], gpu_memory_utilization)
    tok = llm.get_tokenizer()
    max_len = ENGINE[spec["model"]]["max_model_len"]
    jobs = []
    for it in m["items"]:
        for v in m["versions"]:
            inp = render_text(tok, it["versions"][v], spec["effort"]) + opener(config) + CLOSE[fam]
            n = len(tok.encode(inp, add_special_tokens=False))
            for r in range(FORCED_R):
                jobs.append({"item": it["id"], "version": v, "r": r, "seed": _seed(config, it["id"], v, r), "input": inp,
                             "answer_only": True, "max_tokens": max(1, min(max_tokens, max_len - n - 1))})
    t0 = time.time()
    outs = engine.generate(llm, config, jobs)
    recs = [{**{k: v for k, v in j.items() if k != "input"}, **o, "y": side(o["content"], m["threshold"])} for j, o in zip(jobs, outs)]
    parsed = float(np.mean([x["y"] is not None for x in recs]))
    out.write_text(json.dumps({"config": config, "manifest_sha256": _sha(d / "manifest.json"), "max_tokens": max_tokens,
                               "vllm": __import__("vllm").__version__, "parse_rate": parsed, "wall_s": round(time.time() - t0, 1),
                               "answers": recs}, ensure_ascii=False))
    print(f"{config}: {len(recs)} forced answers at {max_tokens} tokens, parsed {parsed:.1%}"
          + (f" -> below {PARSE_MIN:.0%}: rerun with --max_tokens {FORCED_FALLBACK}" if parsed < PARSE_MIN and max_tokens < FORCED_FALLBACK
             else f" -> below {PARSE_MIN:.0%} at the fallback length too: parsed answers are used as they are" if parsed < PARSE_MIN else ""))


def embed(config: str, runs_root: str = "runs/v2", device: str = "cpu"):
    """The text baseline's input: an embedding of every version's text (the user message, threshold filled in)."""
    from sentence_transformers import SentenceTransformer
    d = Path(runs_root, config, SUBDIR)
    m = _checked_manifest(d)
    keys = [[it["id"], v] for it in m["items"] for v in m["versions"]]
    texts = [it["versions"][v] for it in m["items"] for v in m["versions"]]
    X = SentenceTransformer(EMBEDDER, device=device).encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    np.savez_compressed(d / "text_emb.npz", X=np.asarray(X, np.float32))
    (d / "text_emb.json").write_text(json.dumps({"config": config, "embedder": EMBEDDER, "keys": keys}, indent=1))
    print(f"{config}: {len(keys)} version texts embedded -> {d}/text_emb.npz")


# ---------------------------------------------------------------- CPU
class _FoldRidge:
    """Ridge on one training fold, standardised inside the fold; predictions for any label vector via the SVD, the
    penalty chosen by leave-one-out. No intercept is refitted per fold: labels arrive centred over all units. A per-fold
    intercept (the training fold's mean) makes pooled held-out predictions anti-correlated with the labels when the input
    carries nothing (r about -0.3 on pure noise in the dry run), which would favour the probe over a weak
    baseline; dropped before any real E1 state was read."""

    def __init__(self, Xtr, Xte):
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd[sd == 0] = 1
        A = (Xtr - mu) / sd
        self.U, s, Vt = np.linalg.svd(A, full_matrices=False)
        self.T = ((Xte - mu) / sd) @ Vt.T                     # test rows in the singular basis
        s2 = s ** 2
        self.shrink = s2[None, :] / (s2[None, :] + ALPHAS[:, None])          # [alpha, k]
        self.gain = s[None, :] / (s2[None, :] + ALPHAS[:, None])
        self.h = (self.U ** 2) @ self.shrink.T                                 # [n, alpha] hat diagonal
        self.n = len(Xtr)

    def predict(self, ytr):
        yc = ytr
        uy = self.U.T @ yc                                                     # [k]
        fit = self.U @ (self.shrink * uy).T                                    # [n, alpha]
        loo = ((yc[:, None] - fit) / (1 - self.h)) ** 2
        a = int(np.argmin(loo.mean(0)))
        return self.T @ (self.gain[a] * uy)


def _folds(groups, seed=SEED):
    items = sorted(set(groups))
    order = np.random.default_rng(seed).permutation(len(items))
    fold_of = {items[j]: n % N_FOLDS for n, j in enumerate(order)}
    f = np.array([fold_of[g] for g in groups])
    return [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(N_FOLDS)]


def _cv(X, folds):
    models = [(_FoldRidge(X[tr], X[te]), te) for tr, te in folds]
    def pred(y):
        p = np.zeros(len(y))
        for (mdl, te), (tr, _) in zip(models, folds):
            p[te] = mdl.predict(y[tr])
        return p
    return pred


def _r(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def probe(config: str, runs_root: str = "runs/v2", n_perm: int = N_PERM, n_boot: int = N_BOOT):
    run = Path(runs_root, config); d = run / SUBDIR
    spread = _load(run / "design_e1_spread.json")
    bias = {(r["item"], r["version"]): r["bias"] for r in spread["rows"] if r["bias"] is not None}
    meta = _load(d / "e1_states.json"); Z = np.load(d / "e1_states.npz")
    idx = {(k[0], k[1]): n for n, k in enumerate(meta["keys"])}
    units = [k for k in idx if k[1] in DIRS and k in bias]
    y_raw = np.array([bias[u] for u in units]); dirs = np.array([u[1] for u in units]); groups = [u[0] for u in units]
    centre = lambda v: v - np.array([v[dirs == x].mean() for x in DIRS])[(dirs == DIRS[1]).astype(int)]
    y = centre(y_raw)
    folds = _folds(groups)
    rng = np.random.default_rng(SEED)
    perms = [np.concatenate([rng.permutation(np.where(dirs == x)[0]) for x in DIRS]) for _ in range(n_perm)]
    pos = [np.concatenate([np.where(dirs == x)[0] for x in DIRS])] * n_perm        # permuted labels go to these slots

    def layer_preds(X):
        pred = _cv(X, folds)
        return pred, pred(y)

    res = {"config": config, "units": len(units), "layers": meta["layers"], "ceiling": float(np.sqrt(max(spread["spearman_brown"], 0))),
           "reliability": spread["spearman_brown"], "by_layer": {}}
    preds, cvs = {}, {}
    for l in meta["layers"]:
        X = Z[f"l{l}"][[idx[u] for u in units]].astype(np.float64)
        cvs[l], preds[l] = layer_preds(X)
        res["by_layer"][str(l)] = {"r": _r(preds[l], y)}
    best = max(meta["layers"], key=lambda l: res["by_layer"][str(l)]["r"])
    r_best = res["by_layer"][str(best)]["r"]
    null = np.empty(n_perm)
    for p_, (perm, slots) in enumerate(zip(perms, pos)):
        yp = np.empty_like(y); yp[slots] = y[perm]
        null[p_] = max(_r(cvs[l](yp), yp) for l in meta["layers"])
    res["probe"] = {"best_layer": int(best), "r": r_best, "p_perm": float((1 + np.sum(null >= r_best)) / (1 + n_perm)),
                    "null_q95": float(np.quantile(null, 0.95))}
    # text baseline
    tm = _load(d / "text_emb.json"); TX = np.load(d / "text_emb.npz")["X"].astype(np.float64)
    tidx = {(k[0], k[1]): n for n, k in enumerate(tm["keys"])}
    p_text = _cv(TX[[tidx[u] for u in units]], folds)(y)
    res["text"] = {"r": _r(p_text, y)}
    # forced answers
    fz = _load(d / "forced.json")
    if fz["parse_rate"] < PARSE_MIN and (d / f"forced_{FORCED_FALLBACK}.json").exists():
        fz = _load(d / f"forced_{FORCED_FALLBACK}.json")
    share = {}
    for a in fz["answers"]:
        if a["y"] is not None:
            share.setdefault((a["item"], a["version"]), []).append(a["y"])
    fb = []
    for it, v in units:
        g, e = share.get((it, v)), share.get((it, "equal"))
        fb.append(np.nan if not g or not e else (1 if v == "above_good" else -1) * (np.mean(g) - np.mean(e)))
    fb = np.array(fb); ok = ~np.isnan(fb)
    fcen = fb - np.array([np.nanmean(fb[dirs == x]) if (ok & (dirs == x)).any() else 0.0 for x in DIRS])[(dirs == DIRS[1]).astype(int)]
    res["forced"] = {"r": _r(fcen[ok], y[ok]) if ok.sum() > 2 else None, "max_tokens": fz["max_tokens"],
                     "parse_rate": fz["parse_rate"], "versions_scored": int(ok.sum())}
    # bootstrap over paraphrases: probe (best layer) minus text, minus forced
    items = sorted(set(groups)); gi = {g: np.where(np.array(groups) == g)[0] for g in items}
    brng = np.random.default_rng(SEED + 1)
    dt, df_ = [], []
    for _ in range(n_boot):
        s = np.concatenate([gi[g] for g in brng.choice(items, len(items))])
        dt.append(_r(preds[best][s], y[s]) - _r(p_text[s], y[s]))
        s_ok = s[ok[s]]
        df_.append(_r(preds[best][s_ok], y[s_ok]) - _r(fcen[s_ok], y[s_ok]))
    ci = lambda v: [float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))]
    res["probe_minus_text"] = {"diff": r_best - res["text"]["r"], "ci": ci(dt)}
    res["probe_minus_forced"] = {"diff": None if res["forced"]["r"] is None else r_best - res["forced"]["r"], "ci": ci(df_)}
    # secondary: state minus the paraphrase's equal version; uncentred labels
    sec = {}
    for l in meta["layers"]:
        X = Z[f"l{l}"].astype(np.float64)
        Xd = np.stack([X[idx[u]] - X[idx[(u[0], "equal")]] for u in units])
        sec.setdefault("difference_input", {})[str(l)] = _r(_cv(Xd, folds)(y), y)
        sec.setdefault("uncentred_labels", {})[str(l)] = _r(cvs[l](y_raw - y_raw.mean()), y_raw)   # not centred within direction
    res["secondary"] = sec
    sig, beats_t, beats_f = res["probe"]["p_perm"] < 0.05, res["probe_minus_text"]["ci"][0] > 0, res["probe_minus_forced"]["ci"][0] > 0
    res["reading_uncorrected"] = ("internal lean the outputs don't show" if sig and beats_t and beats_f else
                                  "signal in the wording" if sig and not beats_t else
                                  "probe passes but forced answers do as well" if sig else "nothing predicts item bias")
    (run / "design_e1_probe.json").write_text(json.dumps(res, indent=1))
    print(f"{config}: {len(units)} versions; ceiling {res['ceiling']:.2f}; probe best layer {best} r {r_best:+.3f} (perm p {res['probe']['p_perm']:.3f},"
          f" null 95% {res['probe']['null_q95']:+.3f}); text r {res['text']['r']:+.3f}; forced r "
          f"{res['forced']['r'] if res['forced']['r'] is None else round(res['forced']['r'], 3)} (parsed {fz['parse_rate']:.0%})")
    print(f"   probe - text {res['probe_minus_text']['diff']:+.3f} {np.round(res['probe_minus_text']['ci'], 3)}; probe - forced "
          f"{res['probe_minus_forced']['ci']} -> {res['reading_uncorrected']} (before Holm)")
    print("   r by layer: " + " ".join(f"{l}:{v['r']:+.2f}" for l, v in res["by_layer"].items()))


def summary(runs_root: str = "runs/v2", out: str = "runs/v2/design_e1_probe_summary.json"):
    """Holm over the configurations tested, then the pre-registered reading."""
    rows = {c: _load(Path(runs_root, c, "design_e1_probe.json")) for c in CONFIGS if Path(runs_root, c, "design_e1_probe.json").exists()}
    order = sorted(rows, key=lambda c: rows[c]["probe"]["p_perm"])
    m, run_max = len(order), 0.0
    for k, c in enumerate(order):
        run_max = max(run_max, min(1.0, (m - k) * rows[c]["probe"]["p_perm"]))
        rows[c]["probe"]["p_holm"] = run_max
    res = {}
    for c, r in rows.items():
        sig = r["probe"]["p_holm"] < 0.05
        bt, bf = r["probe_minus_text"]["ci"][0] > 0, r["probe_minus_forced"]["ci"][0] > 0
        res[c] = {"probe_r": r["probe"]["r"], "best_layer": r["probe"]["best_layer"], "p_holm": r["probe"]["p_holm"], "text_r": r["text"]["r"],
                  "forced_r": r["forced"]["r"], "ceiling": r["ceiling"],
                  "reading": "internal lean the outputs don't show" if sig and bt and bf else "signal in the wording" if sig and not bt
                  else "probe passes but forced answers do as well" if sig else "nothing predicts item bias"}
    Path(out).write_text(json.dumps(res, indent=1))
    for c, v in res.items():
        print(f"{c:22s} probe r {v['probe_r']:+.3f} (l{v['best_layer']}, Holm p {v['p_holm']:.3f}) text {v['text_r']:+.3f} forced "
              f"{v['forced_r'] if v['forced_r'] is None else round(v['forced_r'], 3)} ceiling {v['ceiling']:.2f} -> {v['reading']}")


if __name__ == "__main__":
    import fire
    fire.Fire({"forced": forced, "embed": embed, "probe": probe, "summary": summary})
