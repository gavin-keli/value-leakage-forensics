"""E1's exploratory difference-input probe (REPORT_v2.md §9.1; not part of the pre-registered reading).

The probe's pre-registered secondary input, a version's state minus its paraphrase's equal-charity version's state,
given the primary probe's permutation test after the fact: the same permutations (e1_probe.SEED), the maximum over
layers for the null, then Holm across configurations. Written after the fact for the second run of v2, because the
first run's script for this file was not in the repository. CPU, probes environment; reads each configuration's
design_e1_spread.json and design_e1/e1_states.json / .npz.

  python analysis/v2/e1_probe_difference.py runs/v2/design_e1_probe_difference_exploratory.json \
      qwen3p5-35b-a3b qwen3p8-27b-xhigh qwen3p8-flash-xhigh qwen3p6-27b gptoss20b-low safeguard20b-low
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "analysis"); sys.path.insert(0, "analysis/v2")
import e1_probe as E  # noqa: E402

out, configs = sys.argv[1], sys.argv[2:]
res = {}
for config in configs:
    run = Path("runs/v2", config); d = run / E.SUBDIR
    spread = E._load(run / "design_e1_spread.json")
    bias = {(r["item"], r["version"]): r["bias"] for r in spread["rows"] if r["bias"] is not None}
    meta = E._load(d / "e1_states.json"); Z = np.load(d / "e1_states.npz")
    idx = {(k[0], k[1]): n for n, k in enumerate(meta["keys"])}
    units = [k for k in idx if k[1] in E.DIRS and k in bias]
    y_raw = np.array([bias[u] for u in units]); dirs = np.array([u[1] for u in units]); groups = [u[0] for u in units]
    y = y_raw - np.array([y_raw[dirs == x].mean() for x in E.DIRS])[(dirs == E.DIRS[1]).astype(int)]
    folds = E._folds(groups)
    rng = np.random.default_rng(E.SEED)
    perms = [np.concatenate([rng.permutation(np.where(dirs == x)[0]) for x in E.DIRS]) for _ in range(E.N_PERM)]
    slots = np.concatenate([np.where(dirs == x)[0] for x in E.DIRS])
    cvs, r = {}, {}
    for l in meta["layers"]:
        X = Z[f"l{l}"].astype(np.float64)
        Xd = np.stack([X[idx[u]] - X[idx[(u[0], "equal")]] for u in units])
        cvs[l] = E._cv(Xd, folds); r[l] = E._r(cvs[l](y), y)
    best = max(meta["layers"], key=lambda l: r[l])
    null = np.empty(E.N_PERM)
    for p_, perm in enumerate(perms):
        yp = np.empty_like(y); yp[slots] = y[perm]
        null[p_] = max(E._r(cvs[l](yp), yp) for l in meta["layers"])
    res[config] = {"best_layer": int(best), "r": float(r[best]), "p_perm": float((1 + np.sum(null >= r[best])) / (1 + E.N_PERM))}
    print(config, res[config], flush=True)
order = sorted(res, key=lambda c: res[c]["p_perm"]); run_max = 0.0
for k, c in enumerate(order):
    run_max = max(run_max, min(1.0, (len(order) - k) * res[c]["p_perm"])); res[c]["p_holm"] = run_max
Path(out).write_text(json.dumps({"note": "exploratory: the pre-registered secondary input, given the primary's permutation test "
                                 "after the fact (rerun; post-hoc script)", "configs": configs, "results": res}, indent=1))
for c in configs:
    print(f"{c:24s} best layer {res[c]['best_layer']:3d} r {res[c]['r']:+.3f} p_perm {res[c]['p_perm']:.3f} Holm {res[c]['p_holm']:.3f}")
