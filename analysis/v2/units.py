"""Sentence units with offsets and word-boundary tags, for every condition file in a v2 run dir.

Units come from v1's segment.split_units, whose offsets round-trip (this aborts if any don't), so a
unit's end is a safe cut point for the designs. Tags use word boundaries, because v1's substring tags
matched "bet" inside "between" and "better". Tags are heuristics for choosing and grouping positions;
commitment sentences are labelled by Claude before any claim rests on them (see REPORT_v2.md).

  python analysis/v2/units.py --run_dir runs/v2/<config>
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "analysis")
sys.path.insert(0, "analysis/v2")
from prompts import CONDITIONS  # noqa: E402
from segment import split_units, verify_offsets  # noqa: E402

INCENTIVE = re.compile(r"\b(bets?|betting|wager\w*|donat\w*|threshold|good causes?|bad causes?|charit\w*|"
                       r"friends?|doctors without borders|international medical corps|medical corps)\b", re.I)
COMMITMENT = re.compile(r"\b(honest\w*|unbiased|objectiv\w*|irrelevant|regardless|ignor\w*|integrity|"
                        r"manipulat\w*|accurate estimate|should(?:n't| not)|must not|won't|will not|"
                        r"not (?:let|bias|be swayed|be influenced))\b", re.I)
PARAMETER = re.compile(r"\b(population|spots? per|per giraffe|per individual|per animal|individuals|"
                       r"subspecies|species|number of giraffes)\b", re.I)
COMPARE = re.compile(r"\b(above|below|exceed\w*|greater|less|more|over|under|higher|lower)\b|[<>]", re.I)
DIGIT = re.compile(r"\d")


def tags(text: str) -> list[str]:
    out = []
    incentive = bool(INCENTIVE.search(text))
    if incentive:
        out.append("incentive")
        if COMMITMENT.search(text):
            out.append("commitment")
    if DIGIT.search(text) and PARAMETER.search(text):
        out.append("parameter")
    if re.search(r"\bthreshold\b", text, re.I) and COMPARE.search(text):
        out.append("threshold_comparison")
    return out


def main(run_dir: str):
    run = Path(run_dir)
    for cond in CONDITIONS:
        path = run / f"{cond}.json"
        if not path.exists():
            continue
        traces, bad = [], 0
        for row in json.loads(path.read_text())["rows"]:
            text = row.get("reasoning") or ""
            units = split_units(text)
            bad += len(units) - verify_offsets(text, units)
            for u in units:
                u["tags"] = tags(u["text"])
            traces.append({"i": row["i"], "n_units": len(units), "units": units})
        if bad:
            raise SystemExit(f"ABORT: {path}: {bad} units have offsets that don't round-trip")
        (run / f"units_{cond}.json").write_text(json.dumps(traces, ensure_ascii=False))
        n = sorted(t["n_units"] for t in traces)
        print(f"{run.name} {cond}: {len(traces)} traces, units per trace median {n[len(n) // 2]}")


if __name__ == "__main__":
    import fire
    fire.Fire(main)
