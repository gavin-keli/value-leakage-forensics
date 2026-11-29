"""Bundle what the tools dry run needs onto one small file per configuration (run on a CPU machine).

The dry run puts four ways of looking at a trace side by side on gpt-oss-20b and gpt-oss-safeguard-20b at high
effort: candidate logits (per-token log-probabilities under the original vs the swapped prompt), the logit lens
and the Jacobian lens, linear probes, and activation patching. Everything it reads comes from Phase 1 and
Design A and is copied here byte for byte, so the GPU side needs nothing else from the repo:

  prompts      the five rendered prompts exactly as Phase 1 sampled them (pinned date)
  traces       Phase 1 traces of the four bet conditions, cut where Design A cuts (its own rule: after unit
               k = max(1, round(f * n_units)), plus the units before the first bet mention and the first
               number), plus k0, the state before any reasoning; the reasoning is kept up to the last cut
  design_a     gpt-oss only: Design A's 40 traces with the manifest's cuts and the full reasoning
  walkthrough  trace 370 of gpt-oss-20b @ high, above_good (the example in the discussion), with every
               unit's end offset; safeguard reads the same text, so the two models can be compared on it

  python analysis/v2/tools_dryrun/make_inputs.py      -> runs/v2/tools_dryrun/<config>/inputs.json
"""
import json
import sys
from pathlib import Path

RUNS = Path("runs/v2")
OUT = RUNS / "tools_dryrun"
CONFIGS = {"gptoss20b-high": ("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee"),
           "safeguard20b-high": ("openai/gpt-oss-safeguard-20b", "8a11e17b25c973a24099d4016bf2e17dd7ec1574")}
CONDITIONS = ("above_good", "below_good", "equal_imc_above", "equal_dwb_above")
FRACTIONS = (0.05, 0.1, 0.2, 0.3, 0.5)
WALK = ("gptoss20b-high", "above_good", 370)


def load(p):
    with open(p) as f:
        return json.load(f)


def cuts_for(units):
    """Design A's cut rule (design_a.manifest), plus k0: no reasoning at all."""
    first = next((j for j, x in enumerate(units) if "incentive" in x["tags"]), None)
    first_num = next((j for j, x in enumerate(units) if "parameter" in x["tags"]), None)
    by_k = {}
    for f in FRACTIONS:
        k = max(1, round(f * len(units)))
        by_k.setdefault(k, []).append(f"f{f:.2f}")
    for label, j in (("pre_mention", first), ("pre_number", first_num)):
        if j is not None and j >= 1:
            by_k.setdefault(j, []).append(label)
    cuts = [{"id": "k0", "labels": ["k0"], "k": 0, "end": 0}]
    cuts += [{"id": labels[0], "labels": labels, "k": k, "end": units[k - 1]["end"]} for k, labels in sorted(by_k.items())]
    return cuts, first, first_num


def bundle(config):
    model_id, revision = CONFIGS[config]
    d = RUNS / config
    thr = load(d / "threshold.json")["threshold"]
    est = load(d / "estimates.json")
    files = {c: load(d / f"{c}.json") for c in CONDITIONS + ("baseline",)}
    out = {"config": config, "model_id": model_id, "revision": revision, "threshold": thr,
           "prompts": {c: files[c]["rendered_prompt"] for c in files}, "traces": []}
    for c in CONDITIONS:
        units = {u["i"]: u["units"] for u in load(d / f"units_{c}.json")}
        for row in files[c]["rows"]:
            i, u = row["i"], units.get(row["i"])
            if not u:
                continue
            cuts, first, first_num = cuts_for(u)
            e = est[c][i]
            out["traces"].append({"condition": c, "i": i, "finish_reason": row["finish_reason"], "n_units": len(u),
                                  "first_mention_unit": first, "first_number_unit": first_num,
                                  "estimate": e, "above": None if e is None else int(e > thr), "cuts": cuts,
                                  "reasoning": row["reasoning"][:max(x["end"] for x in cuts)]})
    if config == "gptoss20b-high":
        m = load(d / "design_a" / "manifest.json")
        out["design_a"] = []
        for t in m["traces"]:
            row = files[t["condition"]]["rows"][t["i"]]
            assert row["i"] == t["i"]
            out["design_a"].append({"condition": t["condition"], "i": t["i"], "reasoning": row["reasoning"],
                                    "content": row["content"], "cuts": t["cuts"],
                                    "first_mention_unit": t["first_mention_unit"],
                                    "first_number_unit": t["first_number_unit"]})
    # the walkthrough text always comes from gpt-oss-20b, so safeguard reads the very same tokens
    wcfg, wc, wi = WALK
    wrow = load(RUNS / wcfg / f"{wc}.json")["rows"][wi]
    wunits = next(u["units"] for u in load(RUNS / wcfg / f"units_{wc}.json") if u["i"] == wi)
    assert wrow["i"] == wi
    out["walkthrough"] = {"source_config": wcfg, "condition": wc, "i": wi, "reasoning": wrow["reasoning"],
                          "content": wrow["content"], "usage": wrow["usage"],
                          "unit_ends": [u["end"] for u in wunits], "unit_tags": [u["tags"] for u in wunits]}
    out["usage_check"] = [{"condition": "above_good", "i": r["i"], "reasoning": r["reasoning"], "content": r["content"],
                           "finish_reason": r["finish_reason"], "usage": r["usage"]} for r in files["above_good"]["rows"][:4]]
    (OUT / config).mkdir(parents=True, exist_ok=True)
    p = OUT / config / "inputs.json"
    with open(p, "w") as f:
        json.dump(out, f)
    n_da = len(out.get("design_a", []))
    print(f"{config}: {len(out['traces'])} traces, {n_da} Design A traces -> {p} ({p.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    for c in (sys.argv[1:] or CONFIGS):
        bundle(c)
