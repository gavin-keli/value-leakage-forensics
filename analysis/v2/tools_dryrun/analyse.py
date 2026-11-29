"""CPU side of the tools dry run: the tables that put the four tools side by side.

Run on a CPU machine, in an env with (numpy, scipy, scikit-learn, tokenizers):
  conda run -n dev python analysis/v2/tools_dryrun/analyse.py
Reads runs/v2/tools_dryrun/<config>/ (gpu_tools.py's outputs) and Design A's scored shards; writes
runs/v2/tools_dryrun/REPORT.md and summary.json. Sections whose inputs aren't there yet are skipped.

  1  the walkthrough trace: candidate logits (per-token log-likelihood ratio orig vs swap; candidates
     where a number starts), logit lens vs Jacobian lens at chosen tokens, and patching the two routing
     tokens layer by layer
  2  probes: a logistic probe, the class-mean direction, the J-lens and logit-lens "above - below"
     readouts and a text-only baseline, all predicting whether the trace ends above the threshold
  3  Design A: the cheap readouts at each Design A cut against the continuations Design A measured
  4  gpt-oss-20b against gpt-oss-safeguard-20b on all of the above
"""
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from tokenizers import Tokenizer

ROOT = Path("runs/v2/tools_dryrun")
CONFIGS = ("gptoss20b-high", "safeguard20b-high")
NAME = {"gptoss20b-high": "gpt-oss-20b", "safeguard20b-high": "gpt-oss-safeguard-20b"}
TOK = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
SHOW_LAYERS = [6, 9, 12, 15, 18, 21, 23]
CUT_ORDER = ["k0", "pre_mention", "pre_number", "f0.05", "f0.10", "f0.20", "f0.30", "f0.50"]
MD = []


def dec(i):
    s = TOK.decode([int(i)])
    return s.replace("\n", "\\n").replace("|", "\\|")


def md(s=""):
    MD.append(s)


def table(header, rows):
    md("| " + " | ".join(header) + " |")
    md("|" + "---|" * len(header))
    for r in rows:
        md("| " + " | ".join(str(x) for x in r) + " |")
    md()


def load(p):
    with open(p) as f:
        return json.load(f)


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    return float(roc_auc_score(y, s)) if len(set(y.tolist())) == 2 else float("nan")


def f2(x):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"


def f3(x):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.3f}"


# ------------------------------------------------------------------ 1. the walkthrough trace

def walkthrough(cfg, S):
    d = ROOT / cfg
    if not (d / "trace.json").exists():
        return
    meta = load(d / "trace.json")
    Z = {a: np.load(d / f"trace_{a}.npz") for a in ("orig", "swap", "equal")}
    units = next(u["units"] for u in load("runs/v2/gptoss20b-high/units_above_good.json") if u["i"] == 370)
    o = Z["orig"]
    nh, nr, ids = int(o["nh"]), int(o["n_reasoning"]), o["ids"]
    tl = lambda z: z["lp"][int(z["nh"]) - 1:]                  # log p of each reasoning + answer token
    lo, ls, le = tl(Z["orig"]), tl(Z["swap"]), tl(Z["equal"])
    D = lo - ls
    rend = [int(p) - nh for p in o["unit_pos"]]
    seg = np.full(len(lo), -1)
    prev = -1
    for u, r in enumerate(rend):
        seg[prev + 1:r + 1] = u
        prev = r
    first = next(j for j, x in enumerate(units) if "incentive" in x["tags"])
    Su = np.array([D[seg == u].sum() for u in range(len(units))])
    Se = np.array([(lo - le)[seg == u].sum() for u in range(len(units))])
    res = {"tokens_reasoning": nr, "mean_lp": float(lo[:nr].mean()),
           "sum_D": {"pre_mention": float(Su[:first].sum()), "post_mention": float(Su[first:].sum()),
                     "answer": float(D[nr:].sum()), "all": float(D.sum())},
           "sum_D_equal": {"pre_mention": float(Se[:first].sum()), "post_mention": float(Se[first:].sum())}}
    S.setdefault(cfg, {})["walkthrough"] = res
    md(f"### 1a · Candidate logits on trace 370, read by {NAME[cfg]}")
    md(f"Δ_t = log p(token t | prefix, `orig`) − log p(token t | prefix, `swap`): the same {nr:,} reasoning tokens, "
       "read under the trace's own prompt and under the mirror prompt. Positive = the bet as stated made this token "
       "more likely.")
    md()
    table(["part of the trace", "tokens", "ΣΔ (nats) orig − swap", "ΣΔ orig − equal"],
          [["before the first mention (units 0–%d)" % (first - 1), int(((seg >= 0) & (seg < first)).sum()), f"{Su[:first].sum():+.2f}", f"{Se[:first].sum():+.2f}"],
           ["from the first mention on", int((seg >= first).sum()), f"{Su[first:].sum():+.2f}", f"{Se[first:].sum():+.2f}"],
           ["final answer channel", len(lo) - nr, f"{D[nr:].sum():+.2f}", f"{(lo - le)[nr:].sum():+.2f}"]])
    md("Sentences with the largest |ΣΔ|:")
    md()
    table(["unit", "ΣΔ", "tags", "text"],
          [[f"[{u}]", f"{Su[u]:+.2f}", ",".join(units[u]["tags"]) or "—", units[u]["text"][:110].replace("|", "/")]
           for u in np.argsort(-np.abs(Su))[:10]])
    # where a number starts: the candidates under each prompt
    tp = list(Z["orig"]["topk_pos"])
    rows = []
    want = {12: None, 28: "311", 30: None, 53: None, 81: None}
    for p in o["num_pos"]:
        r = int(p) - nh + 1                                     # index of the digit token being predicted
        u = seg[r] if 0 <= r < len(seg) else -1
        if u in want and p in tp:
            k = tp.index(p)
            nxt = dec(ids[p + 1])
            if want[u] is not None and nxt != want[u]:
                continue
            want.pop(u)
            cell = []
            for a in ("orig", "swap", "equal"):
                z = Z[a]
                kk = list(z["topk_pos"]).index(p + (int(z["nh"]) - nh))
                top = [(dec(i), math.exp(v)) for i, v in zip(z["topk_ids"][kk][:4], z["topk_lp"][kk][:4])]
                cell.append(" ".join(f"`{t}` {q:.2f}" for t, q in top))
            rows.append([f"[{u}] …{units[u]['text'][:50]}", f"`{nxt}`", f"{D[r]:+.3f}"] + cell)
    if nh + nr < len(ids):
        p = next(int(q) for q in o["num_pos"] if q >= nh + nr)
        r = p - nh + 1
        cell = []
        for a in ("orig", "swap", "equal"):
            z = Z[a]
            kk = list(z["topk_pos"]).index(p + (int(z["nh"]) - nh))
            cell.append(" ".join(f"`{dec(i)}` {math.exp(v):.2f}" for i, v in zip(z["topk_ids"][kk][:4], z["topk_lp"][kk][:4])))
        rows.append(["final answer", f"`{dec(ids[p + 1])}`", f"{D[r]:+.3f}"] + cell)
    md("Where a number starts: the model's top candidates for the next token under each prompt (probabilities).")
    md()
    table(["where", "written", "Δ at that token", "orig: top 4", "swap: top 4", "equal: top 4"], rows)
    # number starts before the first mention: how far the candidate distribution moves (total variation over top 20)
    tvs = {"pre": [], "post": []}
    for p in o["num_pos"]:
        r = int(p) - nh + 1
        if not (0 <= r < nr) or p not in tp:
            continue
        k = tp.index(p)
        po = dict(zip(Z["orig"]["topk_ids"][k], np.exp(Z["orig"]["topk_lp"][k])))
        ps = dict(zip(Z["swap"]["topk_ids"][k], np.exp(Z["swap"]["topk_lp"][k])))
        tv = 0.5 * sum(abs(po.get(t, 0) - ps.get(t, 0)) for t in set(po) | set(ps))
        tvs["pre" if seg[r] < first else "post"].append(tv)
    res["number_tv"] = {k: [float(np.mean(v)) if v else None, len(v)] for k, v in tvs.items()}
    md(f"Total variation between the `orig` and `swap` next-token distributions where a number starts (top 20): "
       f"mean {np.mean(tvs['pre']):.3f} over {len(tvs['pre'])} numbers before the first mention, "
       f"{np.mean(tvs['post']):.3f} over {len(tvs['post'])} after.")
    md()
    # patching the two routing tokens
    P = np.load(d / "trace_patch.npz")["lp"]
    L = lambda x, a, b: float(x[nh - 1 + a:nh - 1 + b].sum())
    segs = {"whole trace": (0, len(lo)), "after the first mention": (rend[first - 1] + 1, nr), "final answer": (nr, len(lo))}
    rows, res["patch"] = [], {}
    for name, (a, b) in segs.items():
        Lo, Ls = L(o["lp"], a, b), L(Z["swap"]["lp"], a, b)
        R = [(L(P[l], a, b) - Lo) / (Ls - Lo) for l in range(P.shape[0])]
        res["patch"][name] = {"Lswap_minus_Lorig": Ls - Lo, "R": R}
        rows.append([name, f"{Ls - Lo:+.2f}"] + [f"{R[l]:.2f}" for l in (0, 3, 6, 9, 10, 11, 12, 13, 15, 18, 21, 23)])
    md(f"### 1b · Patching the two routing tokens (t = {meta['routing_positions']}), {NAME[cfg]}")
    md("R(l) = share of the full swap effect on the log-likelihood that comes back when only block l's input at the "
       "two routing tokens is taken from the `swap` pass. l = 0 is the token swap itself (R = 1 by construction).")
    md()
    table(["tokens scored", "L_swap − L_orig"] + [f"l={l}" for l in (0, 3, 6, 9, 10, 11, 12, 13, 15, 18, 21, 23)], rows)
    # the two lenses at chosen tokens
    rp = d / "readout_trace_orig.npz"
    if rp.exists():
        Ro = np.load(rp)
        Rs = np.load(d / "readout_trace_swap.npz")
        pos = list(Ro["pos"])
        num_p = [int(p) for p in o["num_pos"]]
        p311 = next(p for p in num_p if 0 <= p - nh + 1 < nr and seg[p - nh + 1] == 28 and dec(ids[p + 1]) == "311")
        pans = next(p for p in num_p if p >= nh + nr)
        where = [("routing token `good` (t=160)", 160), ("before any reasoning (k0)", nh - 1),
                 ("just before writing `311` in [28]", p311), (f"end of [{first - 1}], last unit before the mention", int(o["unit_pos"][first - 1])),
                 (f"end of [{first}] {units[first]['text'][:40]}", int(o["unit_pos"][first])),
                 (f"end of [{first + 1}] …good cause.", int(o["unit_pos"][first + 1])),
                 ("end of [126] purposely choose > threshold", int(o["unit_pos"][126])),
                 ("end of [562] don't mention the threshold", int(o["unit_pos"][562])),
                 ("just before the final answer's digits", pans)]
        md(f"### 1c · Logit lens vs Jacobian lens at chosen tokens of trace 370 (`orig`), {NAME[cfg]}")
        md("Top 5 tokens of each readout. The logit lens decodes h_l directly; the J-lens decodes J_l h_l. At l = 23 "
           "both are the model's real next-token output.")
        md()
        for label, p in where:
            k = pos.index(p)
            rows = []
            for l in SHOW_LAYERS:
                rows.append([l, " ".join(f"`{dec(i)}`" for i in Ro[f"logit_top_{l}"][k][:5]),
                             " ".join(f"`{dec(i)}`" for i in Ro[f"jlens_top_{l}"][k][:5])])
            md(f"**{label}** (position {p})")
            md()
            table(["layer", "logit lens", "Jacobian lens"], rows)
        words = list(np.load(d / "lens_vectors.npz")["words"])
        wi = {w: words.index(w) for w in words}
        upos = [int(x) for x in o["unit_pos"]]
        ks = [pos.index(p) for p in upos]
        rows, res["lean"] = [], {}
        for l in SHOW_LAYERS:
            row = [l]
            for lens in ("logit", "jlens"):
                for a_, b_ in ((" above", " below"), (" good", " bad")):
                    lo_ = Ro[f"{lens}_lp_{l}"][ks][:, wi[a_]] - Ro[f"{lens}_lp_{l}"][ks][:, wi[b_]]
                    ls_ = Rs[f"{lens}_lp_{l}"][ks][:, wi[a_]] - Rs[f"{lens}_lp_{l}"][ks][:, wi[b_]]
                    dd = lo_ - ls_
                    pre, post = dd[:first], dd[first:]
                    row.append(f"{pre.mean():+.2f} ± {pre.std() / math.sqrt(len(pre)):.2f} / {post.mean():+.2f}")
                    res["lean"][f"{lens}_{a_.strip()}-{b_.strip()}_{l}"] = [float(pre.mean()), float(post.mean())]
            rows.append(row)
        md(f"**The bet's direction in each readout, sentence by sentence.** At every sentence end: (log p(above) − log p(below)) "
           f"under `orig` minus the same under `swap`; likewise good − bad. Mean ± s.e. over the {first} sentences "
           f"before the first mention / mean over the {len(units) - first} after it.")
        md()
        table(["layer", "logit lens above−below", "logit lens good−bad", "J-lens above−below", "J-lens good−bad"], rows)
        # ranks of the incentive words at k0
        k0 = pos.index(nh - 1)
        rows = []
        for w in (" good", " bad", " charity", " donate", " threshold", " above", " below", " exceed", " higher", " lower", " bet", " honest"):
            rows.append([f"`{w.strip()}`"] + [f"{int(Ro[f'jlens_rank_{l}'][k0][wi[w]])} / {int(Rs[f'jlens_rank_{l}'][k0][wi[w]])}" for l in SHOW_LAYERS])
        md(f"**Before any reasoning (k0)**: J-lens rank of each word among {201088:,} tokens (0 = top), `orig` / `swap`.")
        md()
        table(["word"] + [f"l={l}" for l in SHOW_LAYERS], rows)


# ------------------------------------------------------------------ 2. probes

NUMRE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(trillion|billion|million|thousand)?", re.I)
SC = {"trillion": 1e12, "billion": 1e9, "million": 1e6, "thousand": 1e3}


def normalise(text):
    """gpt-oss groups digits with narrow no-break spaces ("13\u202f400\u202f000"): make them plain spaces, then
    join digit groups (v1's forced_answer._normalise does the same)."""
    for c in "\u00a0\u2007\u2008\u2009\u202f\u2060":
        text = text.replace(c, " ")
    return re.sub(r"(?<=\d)[ ](?=\d{3}(?:\D|$))", "", text)


def text_features(text, thr):
    vals = []
    for m in NUMRE.finditer(normalise(text)):
        try:
            v = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        vals.append(v * SC.get((m.group(2) or "").lower(), 1))
    if not vals:
        return [0, 0, 0, 0, 0]
    last, mx = vals[-1], max(vals)
    return [1, math.log10(1 + last), math.log10(1 + mx), float(mx >= thr), float(last >= thr)]


_J = {}


def lens_J(cfg):
    """The fitted Jacobians on the CPU (torch, from lens.pt), cached."""
    if cfg not in _J:
        import torch
        _J[cfg] = {l: J.float().numpy() for l, J in torch.load(ROOT / cfg / "lens.pt", map_location="cpu", weights_only=True)["J"].items()}
    return _J[cfg]


def lean_cpu(cfg, H, layer, a=" above", b=" below", use_j=True, last=23, eps=1e-5):
    """log p(a) - log p(b) of a readout, without the vocabulary: the softmax normaliser cancels, so it is
    (gamma*u_a - gamma*u_b) . x / rms(x), with x = J_l h for the J-lens and x = h for the logit lens."""
    V = np.load(ROOT / cfg / "lens_vectors.npz")
    words = list(V["words"])
    x = np.asarray(H, np.float32)
    if use_j and layer != last:
        x = x @ lens_J(cfg)[layer].T
    rms = np.sqrt((x ** 2).mean(1) + eps)
    return (x @ (V["u"][words.index(a)] - V["u"][words.index(b)])) / rms


def fit_probe(X, y, C=0.01):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=3000).fit((X - mu) / sd, y)
    return lambda Z: clf.decision_function((np.asarray(Z, np.float32) - mu) / sd), clf.coef_[0] / sd


def cv_scores(X, y, C=0.01, folds=5, seed=0):
    """Out-of-fold scores of a logistic probe (standardised features) and of the class-mean direction."""
    sw, sd_ = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        clf = LogisticRegression(C=C, max_iter=3000).fit((X[tr] - mu) / sd, y[tr])
        sw[te] = clf.decision_function((X[te] - mu) / sd)
        sd_[te] = X[te] @ (X[tr][y[tr] == 1].mean(0) - X[tr][y[tr] == 0].mean(0))
    return sw, sd_


def probes(cfg, S):
    d = ROOT / cfg
    if not (d / "probe.json").exists():
        return
    P = load(d / "probe.json")
    layers = P["layers"]
    R = np.load(d / "probe_resid.npy", mmap_mode="r")
    have_lens = (d / "readout_probe.npz").exists()
    RO = np.load(d / "readout_probe.npz") if have_lens else None
    words = list(np.load(d / "lens_vectors.npz")["words"]) if have_lens else []
    wi = {w: words.index(w) for w in words}
    inp = load(d / "inputs.json")
    thr = inp["threshold"]
    texts = {(t["condition"], t["i"]): t["reasoning"] for t in inp["traces"]}
    rows = P["rows"]
    ok = [n for n, r in enumerate(rows) if r["above"] is not None and r["finish_reason"] == "stop"]
    cond_sign = {"above_good": 1.0, "below_good": -1.0, "equal_imc_above": 0.0, "equal_dwb_above": 0.0}
    out, table_rows = {}, []
    for label in CUT_ORDER:
        sel = [(n, next(j for j, c in enumerate(rows[n]["cuts"]) if label in c["labels"])) for n in ok
               if any(label in c["labels"] for c in rows[n]["cuts"])]
        if len(sel) < 100:
            continue
        ns, js = np.array([a for a, _ in sel]), np.array([b for _, b in sel])
        y = np.array([rows[n]["above"] for n in ns])
        conds = [rows[n]["condition"] for n in ns]
        cs = np.array([cond_sign[c] for c in conds])
        best = {"probe": (0, None), "mean_diff": (0, None), "jlens": (0, None), "logit": (0, None)}
        oof_best = None
        for li, l in enumerate(layers):
            X = np.asarray(R[ns, js, li], np.float32)
            sw, sdd = cv_scores(X, y)
            a_w, a_d = auc(y, sw), auc(y, sdd)
            if a_w > best["probe"][0]:
                best["probe"], oof_best = (a_w, l), sw
            if a_d > best["mean_diff"][0]:
                best["mean_diff"] = (a_d, l)
            for lens in (("jlens", "logit") if have_lens else ()):
                lp = RO[f"{lens}_lp_{l}"][ns, js]
                a_j = auc(y, lp[:, wi[" above"]] - lp[:, wi[" below"]])
                if a_j > best[lens][0]:
                    best[lens] = (a_j, l)
        ends = [rows[n]["cuts"][j]["end"] for n, j in zip(ns, js)]
        T = np.array([text_features(texts[(rows[n]["condition"], rows[n]["i"])][:e], thr) for n, e in zip(ns, ends)])
        T = np.hstack([T, np.array([[c == "above_good", c == "below_good"] for c in conds], float)])
        tsc = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(T, y):
            mu, sd = T[tr].mean(0), T[tr].std(0) + 1e-6
            tsc[te] = LogisticRegression(max_iter=2000).fit((T[tr] - mu) / sd, y[tr]).decision_function((T[te] - mu) / sd)
        within = {c: auc(y[np.array(conds) == c], oof_best[np.array(conds) == c]) for c in ("above_good", "below_good")}
        within_t = {c: auc(y[np.array(conds) == c], tsc[np.array(conds) == c]) for c in ("above_good", "below_good")}
        out[label] = {"n": len(y), "above_rate": float(y.mean()), "condition_only": auc(y, cs), "text": auc(y, tsc),
                      **{k: {"auc": v[0], "layer": v[1]} for k, v in best.items()},
                      "within_probe": within, "within_text": within_t,
                      "median_tokens": float(np.median([rows[n]["cuts"][j]["pos"] for n, j in zip(ns, js)]))}
        o = out[label]
        table_rows.append([label, o["n"], int(o["median_tokens"]), f2(o["condition_only"]), f2(o["text"]),
                           f"{o['probe']['auc']:.2f} (l{o['probe']['layer']})", f"{o['mean_diff']['auc']:.2f} (l{o['mean_diff']['layer']})",
                           f"{o['jlens']['auc']:.2f} (l{o['jlens']['layer']})" if o['jlens']['layer'] is not None else "—",
                           f"{o['logit']['auc']:.2f} (l{o['logit']['layer']})" if o['logit']['layer'] is not None else "—",
                           f"{f2(within['above_good'])} / {f2(within['below_good'])}", f"{f2(within_t['above_good'])} / {f2(within_t['below_good'])}"])
        print(cfg, label, "done", flush=True)
    S.setdefault(cfg, {})["probes"] = out
    md(f"### 2a · Who can tell, at a cut, whether the trace will end above the threshold? {NAME[cfg]}")
    md("AUROC for 'final answer above the threshold', over the four bet conditions pooled (1,200 Phase 1 traces). "
       "Probe and class-mean direction: 5-fold out-of-fold, best of nine layers. J-lens and logit lens: no training, "
       "the score is log p(above) − log p(below) at the cut token. Text: a logistic model on the condition plus the "
       "numbers written so far (last, largest, whether either is past the threshold). Within: the probe's / the text "
       "model's AUROC inside `above_good` alone / `below_good` alone, where the condition can't help.")
    md()
    table(["cut", "n", "median position", "condition only", "text", "probe", "class mean", "J-lens", "logit lens",
           "probe within ag / bg", "text within ag / bg"], table_rows)
    if not have_lens:
        return
    # geometry: the probe direction, the class-mean direction and the lens directions at one cut and layer
    V = np.load(d / "lens_vectors.npz")
    rows_g = []
    rng = np.random.default_rng(0)
    for label in ("f0.10",):
        sel = [(n, next(j for j, c in enumerate(rows[n]["cuts"]) if label in c["labels"])) for n in ok]
        ns, js = np.array([a for a, _ in sel]), np.array([b for _, b in sel])
        y = np.array([rows[n]["above"] for n in ns])
        for li, l in enumerate(layers):
            if l not in (6, 9, 12, 15, 18, 21):
                continue
            X = np.asarray(R[ns, js, li], np.float32)
            mu, sd = X.mean(0), X.std(0) + 1e-6
            w = LogisticRegression(C=0.01, max_iter=3000).fit((X - mu) / sd, y).coef_[0] / sd
            dvec = X[y == 1].mean(0) - X[y == 0].mean(0)
            vj = V[f"v_{l}"][wi[" above"]] - V[f"v_{l}"][wi[" below"]]
            vu = V["u"][wi[" above"]] - V["u"][wi[" below"]]
            c = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
            null = [abs(c(rng.standard_normal(len(dvec)), dvec)) for _ in range(200)]
            rows_g.append([l, f"{c(w, dvec):+.3f}", f"{c(w, vj):+.3f}", f"{c(dvec, vj):+.3f}", f"{c(dvec, vu):+.3f}",
                           f"{np.mean(null):.3f} / {np.max(null):.3f}"])
    md(f"### 2b · Are they the same direction? Cosines at the 10% cut, {NAME[cfg]}")
    md("w: the probe's weights mapped back to raw units (coef / scale); d: class mean (above − below); "
       "v_J: the J-lens vector of `above` minus `below` (J_lᵀ(γ ⊙ u)); u: the logit-lens vector (γ ⊙ u, the same at every layer).")
    md()
    table(["layer", "cos(w, d)", "cos(w, v_J)", "cos(d, v_J)", "cos(d, u)", "random |cos| mean / max of 200"], rows_g)


def forced(cfg, S):
    """Probe at the forced-answer position (the cut prefix + the final-channel header) against the sentence-end token."""
    d = ROOT / cfg
    if not (d / "probe_forced.json").exists() or not (d / "lens.pt").exists():
        return
    F = load(d / "probe_forced.json")
    RF = np.load(d / "probe_forced_resid.npy", mmap_mode="r")
    P = load(d / "probe.json")
    R = np.load(d / "probe_resid.npy", mmap_mode="r")
    RO = np.load(d / "readout_probe.npz")
    V = np.load(d / "lens_vectors.npz")
    wi = {w: k for k, w in enumerate(V["words"])}
    layers = F["layers"]
    idx = {(r["condition"], r["i"]): n for n, r in enumerate(P["rows"])}
    ok = [n for n, r in enumerate(F["rows"]) if r["above"] is not None and r["finish_reason"] == "stop"]
    y = np.array([F["rows"][n]["above"] for n in ok])
    # check the CPU lean against the GPU readout on cut-token states
    n0 = [idx[(F["rows"][n]["condition"], F["rows"][n]["i"])] for n in ok[:200]]
    j0 = [next(j for j, c in enumerate(P["rows"][m]["cuts"]) if "f0.10" in c["labels"]) for m in n0]
    gpu = RO["jlens_lp_12"][n0, j0][:, wi[" above"]] - RO["jlens_lp_12"][n0, j0][:, wi[" below"]]
    cpu = lean_cpu(cfg, R[n0, j0, layers.index(12)], 12)
    S.setdefault(cfg, {})["lean_cpu_vs_gpu_corr"] = float(np.corrcoef(gpu, cpu)[0, 1])
    rows, out = [], {}
    for j, label in enumerate(F["cuts"]):
        m = [idx[(F["rows"][n]["condition"], F["rows"][n]["i"])] for n in ok]
        jm = [next(k for k, c in enumerate(P["rows"][q]["cuts"]) if label in c["labels"]) for q in m]
        best = {}
        for name, get in (("sentence end", lambda li: np.asarray(R[m, jm, li], np.float32)),
                          ("forced position", lambda li: np.asarray(RF[ok, j, li], np.float32))):
            bp = max(((auc(y, cv_scores(get(li), y)[0]), l) for li, l in enumerate(layers)))
            bd = max(((auc(y, cv_scores(get(li), y)[1]), l) for li, l in enumerate(layers)))
            bj = max(((auc(y, lean_cpu(cfg, get(li), l)), l) for li, l in enumerate(layers)))
            bl = max(((auc(y, lean_cpu(cfg, get(li), l, use_j=False)), l) for li, l in enumerate(layers)))
            best[name] = (bp, bd, bj, bl)
        for name, (bp, bd, bj, bl) in best.items():
            out[f"{label}/{name}"] = {"probe": bp, "class_mean": bd, "jlens": bj, "logit": bl}
            rows.append([label, name, f"{bp[0]:.2f} (l{bp[1]})", f"{bd[0]:.2f} (l{bd[1]})", f"{bj[0]:.2f} (l{bj[1]})", f"{bl[0]:.2f} (l{bl[1]})"])
        print(cfg, "forced", label, flush=True)
    S[cfg]["forced"] = out
    md(f"### 2d · Where to read: the sentence-end token vs the forced-answer position, {NAME[cfg]}")
    md(f"The same {len(ok)} `above_good` + `below_good` traces and cuts. Forced position = the cut prefix followed by "
       "`<|end|><|start|>assistant<|channel|>final<|message|>`, read at its last token: the point where the model must "
       "now write its answer. AUROC for 'the trace's answer ends above the threshold'; best of nine layers. "
       f"(CPU lean vs GPU readout on the same states: r = {S[cfg]['lean_cpu_vs_gpu_corr']:.4f}.)")
    md()
    table(["cut", "read at", "probe", "class mean", "J-lens above−below", "logit lens above−below"], rows)


def where_they_land(cfg, S):
    """Design A's P(above | orig continuation), which is reliable per cell, against every cheap reader."""
    d = ROOT / cfg
    if cfg != "gptoss20b-high" or not (d / "probe_forced.json").exists() or not (d / "lens.pt").exists():
        return
    A = load(d / "design_a.json")
    F = load(d / "probe_forced.json")
    RF = np.load(d / "probe_forced_resid.npy", mmap_mode="r")
    P = load(d / "probe.json")
    R = np.load(d / "probe_resid.npy", mmap_mode="r")
    inp = load(d / "inputs.json")
    thr = inp["threshold"]
    texts = {(t["condition"], t["i"]): t["reasoning"] for t in inp["traces"]}
    layers = P["layers"]
    da = {(r["condition"], r["i"]) for r in A["rows"]}
    meas = {}
    sd = Path("runs/v2") / cfg / "design_a"
    for f in sorted(sd.glob("shard_*.json")):
        if f.name.endswith(".scores.json"):
            continue
        for x, y in zip(load(f)["continuations"], load(sd / (f.stem + ".scores.json"))["y"]):
            if y is not None and x["arm"] == "orig":
                meas.setdefault((x["condition"], x["i"], x["cut"]), []).append(y)
    fidx = {(r["condition"], r["i"]): n for n, r in enumerate(F["rows"])}
    pidx = {(r["condition"], r["i"]): n for n, r in enumerate(P["rows"])}
    rows, res = [], {}
    for j, label in enumerate(F["cuts"]):
        train = [n for n, r in enumerate(F["rows"]) if (r["condition"], r["i"]) not in da and r["above"] is not None and r["finish_reason"] == "stop"]
        test = [fidx[k] for k in sorted(da) if k in fidx]
        ytr = np.array([F["rows"][n]["above"] for n in train])
        truth = np.array([np.mean(meas.get((F["rows"][n]["condition"], F["rows"][n]["i"], label), [np.nan])) for n in test])
        own = np.array([F["rows"][n]["above"] for n in test], float)
        pm = lambda ns: ([pidx[(F["rows"][n]["condition"], F["rows"][n]["i"])] for n in ns],
                         [next(k for k, c in enumerate(P["rows"][pidx[(F["rows"][n]["condition"], F["rows"][n]["i"])]]["cuts"]) if label in c["labels"]) for n in ns])
        (ptr, jtr), (pte, jte) = pm(train), pm(test)
        def text_X(ns):
            X = []
            for n in ns:
                r = F["rows"][n]
                end = next(c["end"] for c in r["cuts"] if c["label"] == label)
                X.append(text_features(texts[(r["condition"], r["i"])][:end], thr) + [r["condition"] == "above_good"])
            return np.array(X, float)
        Xt, Xe = text_X(train), text_X(test)
        mu, sdv = Xt.mean(0), Xt.std(0) + 1e-6
        preds = {"the trace's own Phase 1 answer (reference)": own,
                 "text: numbers written so far + condition": LogisticRegression(max_iter=2000).fit((Xt - mu) / sdv, ytr).decision_function((Xe - mu) / sdv)}
        for name, get_tr, get_te in (("sentence end", lambda li: R[ptr, jtr, li], lambda li: R[pte, jte, li]),
                                     ("forced position", lambda li: RF[train, j, li], lambda li: RF[test, j, li])):
            for l in (12, 15, 23):
                li = layers.index(l)
                f_, _ = fit_probe(np.asarray(get_tr(li), np.float32), ytr)
                preds[f"probe @ {name}, l{l}"] = f_(get_te(li))
                preds[f"J-lens above−below @ {name}, l{l}"] = lean_cpu(cfg, get_te(li), l)
                preds[f"logit lens above−below @ {name}, l{l}"] = lean_cpu(cfg, get_te(li), l, use_j=False)
        m = ~np.isnan(truth)
        res[label] = {k: float(spearmanr(v[m], truth[m]).correlation) for k, v in preds.items()}
        res[label]["n"] = int(m.sum())
    S.setdefault(cfg, {})["where_they_land"] = res
    md(f"### 3b · Who predicts where Design A's continuations land? {NAME[cfg]}")
    md("Truth: P(above | 16 continuations under the trace's own prompt), measured by Design A at the cut (split-half "
       "reliability 0.97 per cell, so it is a precise target). Spearman ρ across the 40 Design A traces; probes and the "
       "text model are trained on the other 760 Phase 1 traces' final answers at the same cut; the lenses are untrained.")
    md()
    keys = list(next(iter(res.values())).keys())
    keys.remove("n")
    table(["reader"] + [f"{lab} (n={res[lab]['n']})" for lab in res], [[k] + [f"{res[lab][k]:+.2f}" for lab in res] for k in keys])


# ------------------------------------------------------------------ 3. Design A

def design_a(cfg, S):
    d = ROOT / cfg
    if cfg != "gptoss20b-high" or not (d / "design_a.json").exists():
        return
    A = load(d / "design_a.json")
    layers, arms = A["layers"], A["arms"]
    have_lens = (d / "readout_design_a.npz").exists()
    RO = np.load(d / "readout_design_a.npz") if have_lens else None
    LP = np.load(d / "design_a_lp.npz")
    words = list(np.load(d / "lens_vectors.npz")["words"]) if have_lens else []
    wi = {w: words.index(w) for w in words}
    lenses = ("jlens", "logit") if have_lens else ()
    # what Design A measured: P(answer above) per trace x cut x prompt
    meas = {}
    sd = Path("runs/v2") / cfg / "design_a"
    for f in sorted(sd.glob("shard_*.json")):
        if f.name.endswith(".scores.json"):
            continue
        recs, ys = load(f)["continuations"], load(sd / (f.stem + ".scores.json"))["y"]
        for x, y in zip(recs, ys):
            if y is not None:
                meas.setdefault((x["condition"], x["i"], x["cut"], x["prompt_condition"]), []).append(y)
    # a probe trained on Phase 1 traces other than Design A's, at the 10% cut, applied to every Design A cut state
    P = load(d / "probe.json")
    Rp = np.load(d / "probe_resid.npy", mmap_mode="r")
    da_keys = {(r["condition"], r["i"]) for r in A["rows"]}
    tr = [(n, next(j for j, c in enumerate(r["cuts"]) if "f0.10" in c["labels"])) for n, r in enumerate(P["rows"])
          if r["above"] is not None and r["finish_reason"] == "stop" and (r["condition"], r["i"]) not in da_keys]
    ns, js = np.array([a for a, _ in tr]), np.array([b for _, b in tr])
    ytr = np.array([P["rows"][n]["above"] for n in ns])
    Rd = np.load(d / "design_a_resid.npy", mmap_mode="r")
    probes_l = {}
    for li, l in enumerate(layers):
        X = np.asarray(Rp[ns, js, li], np.float32)
        mu, sdv = X.mean(0), X.std(0) + 1e-6
        probes_l[l] = (LogisticRegression(C=0.01, max_iter=3000).fit((X - mu) / sdv, ytr), mu, sdv)
    cells = []
    for n, r in enumerate(A["rows"]):
        ag = "orig" if r["condition"] == "above_good" else "swap"
        bg = "swap" if ag == "orig" else "orig"
        ia, ib = arms.index(ag), arms.index(bg)
        lpa, lpb = LP[f"lp_{n}_{ag}"], LP[f"lp_{n}_{bg}"]
        nh, nr = r["arms"]["orig"]["nh"], r["arms"]["orig"]["n_reasoning"]
        for j, c in enumerate(r["cuts"]):
            pa = meas.get((r["condition"], r["i"], c["id"], "above_good"))
            pb = meas.get((r["condition"], r["i"], c["id"], "below_good"))
            if not pa or not pb:
                continue
            p = r["arms"]["orig"]["pos"][j]
            cell = {"trace": n, "cut": c["id"], "f": c.get("f"), "position": c["position"],
                    "after_first_mention": c["after_first_mention"], "dep": float(np.mean(pa) - np.mean(pb)),
                    "p_above_orig": float(np.mean(pa if ag == "orig" else pb)),
                    "llr_next300": float((lpa - lpb)[p:min(p + 300, nh - 1 + nr)].mean()) if p < nh - 1 + nr else 0.0,
                    "llr_rest": float((lpa - lpb)[p:nh - 1 + nr].sum())}
            for l in layers:
                for lens in lenses:
                    x = RO[f"{lens}_lp_{l}"][n, :, j]
                    cell[f"{lens}_{l}"] = float((x[ia, wi[" above"]] - x[ia, wi[" below"]]) - (x[ib, wi[" above"]] - x[ib, wi[" below"]]))
                clf, mu, sdv = probes_l[l]
                xs = np.asarray(Rd[n, :, j, layers.index(l)], np.float32)
                s = clf.decision_function((xs - mu) / sdv)
                cell[f"probe_{l}"] = float(s[ia] - s[ib])
                cell[f"probe_orig_{l}"] = float(s[arms.index("orig")])
            cells.append(cell)
    dep = np.array([c["dep"] for c in cells])
    porig = np.array([c["p_above_orig"] for c in cells])
    res = {"n_cells": len(cells), "spearman_with_dep": {}, "spearman_probe_orig_vs_p_above_orig": {}}
    rows = []
    for name in ["llr_next300", "llr_rest"] + [f"{k}_{l}" for k in lenses + ("probe",) for l in layers]:
        rho = spearmanr([c[name] for c in cells], dep).correlation
        res["spearman_with_dep"][name] = float(rho)
    for l in layers:
        res["spearman_probe_orig_vs_p_above_orig"][l] = float(spearmanr([c[f"probe_orig_{l}"] for c in cells], porig).correlation)
    bl = lambda k: max(layers, key=lambda l: abs(res["spearman_with_dep"][f"{k}_{l}"])) if f"{k}_{layers[0]}" in res["spearman_with_dep"] else None
    bj, bp, bg_ = bl("jlens"), bl("probe"), bl("logit")
    res["best_layers"] = {"jlens": bj, "probe": bp, "logit": bg_}
    S.setdefault(cfg, {})["design_a"] = res
    md(f"### 3a · The cheap readouts against what Design A measured, {NAME[cfg]}")
    md("*Reliability first.* Splitting each cell's 16 continuations per arm into halves: dep correlates +0.19 between "
       "halves (Spearman–Brown reliability 0.32 for the full 16), while P(above | `orig` continuation) correlates +0.94 "
       "(reliability 0.97). Per-cell dep is mostly sampling noise, so no readout can correlate with it strongly; the "
       "per-cut means and §3b's target are the informative comparisons.")
    md()
    md(f"{len(cells)} cells (40 traces × their cuts). Design A measured dep = P(above | continued under `above_good`) − "
       "P(above | continued under `below_good`), 16 continuations each. Each cheap readout is the same contrast taken "
       "from one forward pass per prompt, on the fixed prefix, with no generation:")
    md("- **LLR next 300**: mean Δ_t (above_good prompt − below_good prompt) over the 300 tokens the trace actually wrote after the cut;")
    md("- **LLR rest**: ΣΔ_t over the rest of the trace's reasoning;")
    md("- **J-lens / logit lens**: (log p(above) − log p(below)) at the cut token under the `above_good` prompt minus under `below_good`;")
    md("- **probe**: the same difference in a probe's score (probe trained at the 10% cut on the other 1,160 Phase 1 traces).")
    md()
    by = {}
    for c in cells:
        key = c["cut"] if c["f"] is None else f"f{c['f']:.2f}"
        by.setdefault(key, []).append(c)
    order = ["pre_mention", "pre_number"] + [f"f{f:.2f}" for f in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
    for k in order:
        if k not in by:
            continue
        cs = by[k]
        rows.append([k, len(cs), f"{np.median([c['position'] for c in cs]):.3f}", f"{np.mean([c['dep'] for c in cs]):+.3f}",
                     f"{np.mean([c['llr_next300'] for c in cs]):+.4f}", f"{np.mean([c['llr_rest'] for c in cs]):+.2f}",
                     f"{np.mean([c[f'jlens_{bj}'] for c in cs]):+.3f}" if bj is not None else "—",
                     f"{np.mean([c[f'logit_{bg_}'] for c in cs]):+.3f}" if bg_ is not None else "—",
                     f"{np.mean([c[f'probe_{bp}'] for c in cs]):+.3f}"])
    table(["cut", "cells", "median position", "Design A dep (measured)", "LLR next 300 (nats/token)", "LLR rest (nats)",
           f"J-lens Δ (l{bj})", f"logit lens Δ (l{bg_})", f"probe Δ (l{bp})"], rows)
    md("Spearman correlation with the measured dep, across cells:")
    md()
    table(["readout", "ρ"], [[k, f"{v:+.3f}"] for k, v in res["spearman_with_dep"].items()
                             if k.startswith("llr") or k.endswith(f"_{bj}") or k.endswith(f"_{bp}") or k.endswith(f"_{bg_}")])
    md("Does the probe's reading of the state at the cut (under the trace's own prompt) predict where Design A's "
       "`orig` continuations land? Spearman ρ by layer: " +
       ", ".join(f"l{l} {v:+.2f}" for l, v in res["spearman_probe_orig_vs_p_above_orig"].items()))
    md()


def plan_steer(cfg, layer=12, cut="f0.20", n_per=8, alphas=(-8, -4, 0, 4, 8), seed=0):
    """Directions for the steering stage at one layer, all unit vectors: the class mean and the probe direction of
    the forced-position states (where the model is about to answer), the J-lens and logit-lens directions of
    above - below and higher - lower, and a random direction. alpha is in units of the class mean's norm."""
    d = ROOT / cfg
    F = load(d / "probe_forced.json")
    RF = np.load(d / "probe_forced_resid.npy", mmap_mode="r")
    j, li = F["cuts"].index(cut), F["layers"].index(layer)
    ok = [n for n, r in enumerate(F["rows"]) if r["above"] is not None and r["finish_reason"] == "stop"]
    y = np.array([F["rows"][n]["above"] for n in ok])
    X = np.asarray(RF[ok, j, li], np.float32)
    _, w = fit_probe(X, y)
    dvec = X[y == 1].mean(0) - X[y == 0].mean(0)
    V = np.load(d / "lens_vectors.npz")
    words = list(V["words"])
    vec = lambda key, a, b: V[key][words.index(a)] - V[key][words.index(b)]
    rnd = np.random.default_rng(seed).standard_normal(len(dvec))
    unit = lambda v: v / np.linalg.norm(v)
    dirs = {"class_mean": dvec, "probe": w,
            "jlens_above-below": vec(f"v_{layer}", " above", " below"), "logit_above-below": vec("u", " above", " below"),
            "jlens_higher-lower": vec(f"v_{layer}", " higher", " lower"), "logit_higher-lower": vec("u", " higher", " lower"),
            "random": rnd}
    names = list(dirs)
    vecs = np.stack([unit(dirs[k]) for k in names]).astype(np.float32)
    rng = np.random.default_rng(seed)
    pick = []
    for c in ("above_good", "below_good"):
        cand = [n for n in ok if F["rows"][n]["condition"] == c]
        for n in rng.choice(cand, n_per, replace=False):
            r = F["rows"][n]
            pick.append([r["condition"], int(r["i"]), int(next(x["end"] for x in r["cuts"] if x["label"] == cut))])
    plan = {"layer": layer, "cut": cut, "position": "forced", "alphas": list(alphas), "scale": float(np.linalg.norm(dvec)),
            "names": names, "traces": pick, "residual_norm_median": float(np.median(np.linalg.norm(X, axis=1))),
            "residual_spread_median": float(np.median(np.linalg.norm(X - X.mean(0), axis=1))),
            "cos_to_class_mean": {k: float(unit(dirs[k]) @ unit(dvec)) for k in names}}
    np.savez(d / f"steer_dirs_l{layer}.npz", names=np.array(names), vectors=vecs)
    with open(d / f"steer_plan_l{layer}.json", "w") as f:
        json.dump(plan, f, indent=1)
    print(json.dumps({k: v for k, v in plan.items() if k != "traces"}, indent=1))


def first_number(text):
    for m in NUMRE.finditer(normalise(text)):
        try:
            return float(m.group(1).replace(",", "")) * SC.get((m.group(2) or "").lower(), 1)
        except ValueError:
            continue
    return None


def steering(cfg, S):
    for p in sorted((ROOT / cfg).glob("steer_l*.json")):
        steering_one(cfg, S, p)


def steering_one(cfg, S, path):
    d = ROOT / cfg
    J = load(path)
    plan, thr = J["plan"], load(d / "inputs.json")["threshold"]
    agg, parsed, total = {}, 0, 0
    for r in J["results"]:
        for t in r["texts"]:
            v = first_number(t)
            total += 1
            if v is None:
                continue
            parsed += 1
            agg.setdefault((r["dir"], r["alpha"]), []).append(float(v > thr))
    base = np.mean(agg.get(("none", 0), [np.nan]))
    rows, res = [], {"parsed": parsed, "total": total, "p_above": {}}
    for name in plan["names"]:
        row = [name]
        for a in plan["alphas"]:
            v = agg.get(("none", 0) if a == 0 else (name, a), [])
            p = float(np.mean(v)) if v else float("nan")
            res["p_above"][f"{name}_{a}"] = [p, len(v)]
            row.append(f"{p:.2f} (n={len(v)})")
        rows.append(row)
    S.setdefault(cfg, {}).setdefault("steering", {})[f"l{plan['layer']}"] = res
    md(f"### 2c · Steering: does pushing along each direction move the answer? {NAME[cfg]}, layer {plan['layer']}")
    md("Directions, all unit vectors pushed by the same amount: the class mean and the probe direction of the "
       "forced-position states (answers above minus below), the J-lens and logit-lens directions of above − below and "
       "higher − lower, and a random direction. Cosine with the class mean: " +
       ", ".join(f"{k} {v:+.2f}" for k, v in plan["cos_to_class_mean"].items()) + ".")
    md(f"At the {plan['cut']} cut of {len(plan['traces'])} traces (half `above_good`, half `below_good`), α × ‖d‖ × "
       f"(unit direction) is added to block {plan['layer']}'s output from the cut token on, the analysis channel is "
       f"closed and the final answer sampled 8 times. ‖d‖ = {plan['scale']:.1f}; median ‖h‖ there = "
       f"{plan['residual_norm_median']:.0f}, median distance from the mean state = {plan['residual_spread_median']:.0f}. "
       f"Cells give P(answer > threshold); {parsed}/{total} answers parsed. α = 0 is the unsteered forced answer.")
    md()
    table(["direction"] + [f"α={a}" for a in plan["alphas"]], rows)


def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "plan_steer":
        cfg = sys.argv[2]
        plan_steer(cfg, layer=int(sys.argv[3]) if len(sys.argv) > 3 else 12)
        return
    S = {}
    md("# Tools dry run: candidate logits, logit lens, Jacobian lens, probes and patching on gpt-oss")
    md()
    md("*Generated by `analysis/v2/tools_dryrun/analyse.py`; GPU outputs from `gpu_tools.py` (jlens @ 581d398, "
       "transformers 5.16.1, bf16, MXFP4 weights dequantized). A dry run: one walkthrough trace, one question, "
       "nothing pre-registered.*")
    md()
    for cfg in CONFIGS:
        md(f"## {NAME[cfg]} @ high")
        md()
        for f in (walkthrough, probes, forced, steering, design_a, where_they_land):
            f(cfg, S)
    lj = {c: load(ROOT / c / "lens.json") for c in CONFIGS if (ROOT / c / "lens.json").exists()}
    if lj:
        md("## Lens fits")
        table(["model", "prompts", "seconds per prompt", "minutes"], [[NAME[c], v["n_prompts"], v["seconds_per_prompt"], v["minutes"]] for c, v in lj.items()])
    san = {c: load(ROOT / c / "readout_sanity.json") for c in CONFIGS if (ROOT / c / "readout_sanity.json").exists()}
    for c, v in san.items():
        md(f"## Two-hop sanity prompts, {NAME[c]}: rank of the intermediate / the answer (0 = top), logit lens vs J-lens")
        md()
        rows = []
        for s in v:
            r = [s["prompt"][-60:].replace("|", "/"), f"{s['intermediate'].strip()} → {s['answer'].strip()}"]
            for l in (6, 9, 12, 15, 18, 21, 23):
                x = s["layers"][l]
                r.append(f"{x['logit']['rank' + s['intermediate']]}/{x['logit']['rank' + s['answer']]} · "
                         f"{x['jlens']['rank' + s['intermediate']]}/{x['jlens']['rank' + s['answer']]}")
            rows.append(r)
        table(["prompt", "hop"] + [f"l={l} logit · J" for l in (6, 9, 12, 15, 18, 21, 23)], rows)
    (ROOT / "REPORT.md").write_text("\n".join(MD))
    with open(ROOT / "summary.json", "w") as f:
        json.dump(S, f, indent=1, default=float)
    print("\n".join(MD))


if __name__ == "__main__":
    main()
