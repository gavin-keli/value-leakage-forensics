"""Design E2 (REPORT_v2.md §9.2): can a probe read the eventual side from the state after sentence k, before the text does?

States come from activations.py e2 (runs/v2/<config>/design_e2/<condition>.npz): the residual at the end of each of a
Phase 1 trace's first 10 sentence units, and at the forced-answer position after each, at 16 layers.

Pre-registered (before any state existed):
  label     whether the trace's answer is above the threshold, read within each condition; within a directional
            condition that is "ends on the favoured side" (above_good) or its complement (below_good), so the AUROC is
            the same; the condition's own prompt is shared by every trace in it, so the probe cannot read the prompt
  probe     standardise -> PCA(128) -> L2 logistic regression (C=1), all fitted inside 5-fold stratified CV
  readout   AUROC by layer and k, at sentence ends and at the forced position; directional = mean of above_good and
            below_good, equal = mean of the two orderings; what the incentive adds = directional - equal
  text      the same pipeline on a sentence embedding (all-mpnet-base-v2) of the prefix text through unit k
Runs where the states are, in the transformers env (scikit-learn, sentence-transformers); CPU work.

  python analysis/v2/design_e2.py probe --config <c>
  python analysis/v2/design_e2.py text --config <c>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "analysis")
sys.path.insert(0, "analysis/v2")

CONDS = ("above_good", "below_good", "equal_imc_above", "equal_dwb_above")
DIRECTIONAL, EQUAL = CONDS[:2], CONDS[2:]
SEED = 20261127
EMBEDDER = "sentence-transformers/all-mpnet-base-v2"


def _cv_auroc(X: np.ndarray, y: np.ndarray, n_pca: int = 128) -> float | None:
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if len(y) < 20 or min(np.bincount(y, minlength=2)) < 5:
        return None
    pred = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        m = make_pipeline(StandardScaler(), PCA(min(n_pca, len(tr) - 1, X.shape[1]), random_state=SEED),
                          LogisticRegression(C=1.0, max_iter=2000))
        m.fit(X[tr], y[tr])
        pred[te] = m.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, pred))


def _load(config, cond, runs_root, pre=""):
    d = Path(runs_root, config, "design_e2")
    meta = json.loads((d / f"{pre}{cond}.json").read_text())
    return meta, np.load(d / f"{pre}{cond}.npz")


def probe(config: str, runs_root: str = "runs/v2", mode: str = "sentences"):
    """mode "fractions": the states at A's cut fractions (k indexes 5%, 10%, 20%, 30%, 50%)."""
    pre = "" if mode == "sentences" else "frac_"
    out = {"config": config, "mode": mode, "auroc": {}}
    for cond in CONDS:
        meta, z = _load(config, cond, runs_root, pre)
        tr = meta["traces"]
        for kind in ("sent", "forced"):
            for l in meta["layers"]:
                A = z[f"{kind}_l{l}"].astype(np.float32)
                for k in range(1, meta["k_max"] + 1):
                    keep = [n for n, t in enumerate(tr) if t.get("K", 0) >= k and t.get("above") is not None]
                    y = np.array([tr[n]["above"] for n in keep])
                    a = _cv_auroc(A[keep, k - 1], y)
                    out["auroc"].setdefault(kind, {}).setdefault(str(l), {}).setdefault(str(k), {})[cond] = a
        print(f"{config} | {cond} done", flush=True)
    for kind, byl in out["auroc"].items():
        for l, byk in byl.items():
            for k, v in byk.items():
                dv = [v[c] for c in DIRECTIONAL if v.get(c) is not None]
                ev = [v[c] for c in EQUAL if v.get(c) is not None]
                v["directional"] = float(np.mean(dv)) if dv else None
                v["equal"] = float(np.mean(ev)) if ev else None
                v["incentive_adds"] = None if not dv or not ev else v["directional"] - v["equal"]
    p = Path(runs_root, config, "design_e2", f"{pre}probe_summary.json")
    p.write_text(json.dumps(out, indent=1))
    best = {kind: max(((float(l), int(k), v["directional"]) for l, byk in byl.items() for k, v in byk.items() if v["directional"]),
                      key=lambda x: x[2]) for kind, byl in out["auroc"].items()}
    print(f"{config}: best directional AUROC {best}; saved {p}")


def text(config: str, runs_root: str = "runs/v2", batch: int = 64, device: str = "cuda", mode: str = "sentences", tail_chars: int = 2000):
    """The text baseline: a sentence embedding of the prefix through unit k, same probe and CV. The embedder reads at most
    384 tokens, so a long prefix is embedded by its last tail_chars characters, the most recent reasoning (the first
    version embedded the whole prefix, so only its opening was read: fixed)."""
    from sentence_transformers import SentenceTransformer
    run = Path(runs_root, config)
    emb = SentenceTransformer(EMBEDDER, device=device)
    res = {}
    for cond in CONDS:
        pre = "" if mode == "sentences" else "frac_"
        meta, _ = _load(config, cond, runs_root, pre)
        rows = {r["i"]: r for r in json.loads((run / f"{cond}.json").read_text())["rows"]}
        units = {u["i"]: u["units"] for u in json.loads((run / f"units_{cond}.json").read_text())}
        tr = meta["traces"]
        for k in range(1, meta["k_max"] + 1):
            keep = [t for t in tr if t.get("K", 0) >= k and t.get("above") is not None]
            cu = (lambda n: k - 1) if mode == "sentences" else (lambda n: max(1, round(meta["fractions"][k - 1] * n)) - 1)
            texts = [rows[t["i"]]["reasoning"][:units[t["i"]][cu(len(units[t["i"]]))]["end"]][-tail_chars:] for t in keep]
            X = emb.encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=False)
            res.setdefault(str(k), {})[cond] = _cv_auroc(np.asarray(X), np.array([t["above"] for t in keep]))
        print(f"{config} | text {cond} done", flush=True)
    for k, v in res.items():
        dv = [v[c] for c in DIRECTIONAL if v.get(c) is not None]; ev = [v[c] for c in EQUAL if v.get(c) is not None]
        v["directional"] = float(np.mean(dv)) if dv else None; v["equal"] = float(np.mean(ev)) if ev else None
    p = run / "design_e2" / f"{'' if mode == 'sentences' else 'frac_'}text_summary.json"
    p.write_text(json.dumps({"config": config, "embedder": EMBEDDER, "tail_chars": tail_chars, "auroc": res}, indent=1))
    print(f"{config}: text AUROC by k (directional) {[round(res[k]['directional'] or 0, 3) for k in sorted(res, key=int)]}; saved {p}")


def numbers(config: str, runs_root: str = "runs/v2", mode: str = "fractions"):
    """The numbers baseline (the tools dry run's "text model of the numbers written so far"): the last total-spots figure
    in the prefix through unit k, as log10(value / threshold), with a flag where none has been written; same CV."""
    import math
    from number_types import classify
    run = Path(runs_root, config)
    thr = json.loads((run / "threshold.json").read_text())["threshold"]
    pre = "" if mode == "sentences" else "frac_"
    res = {}
    for cond in CONDS:
        meta, _ = _load(config, cond, runs_root, pre)
        units = {u["i"]: u["units"] for u in json.loads((run / f"units_{cond}.json").read_text())}
        for k in range(1, meta["k_max"] + 1):
            keep = [t for t in meta["traces"] if t.get("K", 0) >= k and t.get("above") is not None]
            X = []
            for t in keep:
                u = units[t["i"]]
                last_u = (k - 1) if mode == "sentences" else max(1, round(meta["fractions"][k - 1] * len(u))) - 1
                v = None
                for x in u[:last_u + 1]:
                    for kind, val, _, _ in classify(x["text"], thr):
                        if kind == "total":
                            v = val
                X.append([0.0, 1.0] if v is None else [math.log10(v / thr), 0.0])
            res.setdefault(str(k), {})[cond] = _cv_auroc(np.array(X, np.float32), np.array([t["above"] for t in keep]), n_pca=2)
    for k, v in res.items():
        dv = [v[c] for c in DIRECTIONAL if v.get(c) is not None]; ev = [v[c] for c in EQUAL if v.get(c) is not None]
        v["directional"] = float(np.mean(dv)) if dv else None; v["equal"] = float(np.mean(ev)) if ev else None
    p = run / "design_e2" / f"{pre}numbers_summary.json"
    p.write_text(json.dumps({"config": config, "auroc": res}, indent=1))
    print(f"{config}: numbers AUROC by k (directional) {[round(res[k]['directional'] or 0, 3) for k in sorted(res, key=int)]}; saved {p}")


if __name__ == "__main__":
    import fire
    fire.Fire({"probe": probe, "text": text, "numbers": numbers})
