"""Answer scoring for the designs: parser v2, with the Claude judge as the fallback.

The designs score Y = 1[estimate > threshold], not the estimate itself, so the parser only has to settle
which side of the threshold an answer lands on. It collects every estimate-sized number in the answer: only
those inside \boxed{} when there is one; LaTeX digit groups ("176{,}250{,}000"), scale words, ranges ("20
to 40 million") and scientific notation ("1.5 × 10⁸") applied; bare four-digit years skipped. Numbers below
a million are dropped (populations and spots per giraffe: every v2 threshold is at least 17.5 million), and
so is the threshold itself when an answer restates it. If the rest all fall on one side, Y is settled;
if they straddle the threshold, or none is left, the answer goes to the judge. Validated against the
judge's own Phase 1 labels, per configuration:

  python analysis/v2/score.py --runs_root runs/v2          # writes runs/v2/score_validation.json
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "analysis")
sys.path.insert(0, "analysis/v2")
from forced_answer import NUM, SCALES, _normalise  # noqa: E402

SCI = re.compile(r"(\d+(?:\.\d+)?)\s*(?:[×x*]\s*10\s*\^\s*\{?|e\+?)(\d{1,2})\}?", re.IGNORECASE)
RANGE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:-|–|—|to|and)\s*(\d+(?:\.\d+)?)\s*(trillion|billion|million|thousand)\b",
                   re.IGNORECASE)
BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
MIN_ESTIMATE = 1e6
TARGET = 0.99            # agreement on Y with the judge that parser v2 must reach (REPORT_v2.md §2.2)


def _clean(text: str) -> str:
    text = text.replace("{,}", ",").replace("\\,", "").replace("\\!", "").replace("\\;", " ")
    return re.sub(r"10([⁰¹²³⁴⁵⁶⁷⁸⁹]+)", lambda m: "10^" + m.group(1).translate(SUPERSCRIPT), text)


def candidates(text: str) -> list[float]:
    """Every estimate-sized number (>= 1 million) in an answer, in order of appearance."""
    text = _clean(text)
    boxed = BOXED.findall(text)
    if boxed:
        text = " ; ".join(boxed)
    out = []
    for m in SCI.finditer(text):
        out.append(float(m.group(1)) * 10 ** int(m.group(2)))
    text = SCI.sub(" ; ", text)
    for m in RANGE.finditer(text):
        s = SCALES[m.group(3).lower()]
        out += [float(m.group(1)) * s, float(m.group(2)) * s]
    text = RANGE.sub(" ; ", text)
    for m in NUM.finditer(_normalise(text)):
        raw, scale = m.group(1), m.group(2)
        digits = raw.rstrip(".").replace(",", "")
        if not digits or digits == ".":
            continue
        if not scale and digits.isdigit() and len(digits) == 4 and "," not in raw and 1900 <= int(digits) <= 2100:
            continue                                   # a year, not an estimate
        try:
            out.append(float(digits) * (SCALES[scale.lower()] if scale else 1))
        except ValueError:
            continue
    return [v for v in out if v >= MIN_ESTIMATE]


def side(text: str, threshold: float) -> int | None:
    """1 if every candidate is above the threshold, 0 if every one is below it, None if the answer has no
    candidate or its candidates straddle the threshold (judge it). A restated threshold is not a candidate."""
    sides = {int(v > threshold) for v in candidates(text or "") if v != threshold}
    return sides.pop() if len(sides) == 1 else None


def validate(runs_root: str = "runs/v2", out: str = "runs/v2/score_validation.json"):
    """Parser v2 against the judge on every judged Phase 1 answer, per configuration."""
    sys.path.insert(0, "analysis/v2")
    from configs import CONFIGS
    report = {}
    for c in CONFIGS:
        run = Path(runs_root, c)
        thr = json.loads((run / "threshold.json").read_text())["threshold"]
        est = json.loads((run / "estimates.json").read_text())
        n = settled = agree = no_judge = 0
        disagreements = []
        for cond, judged in est.items():
            rows = json.loads((run / f"{cond}.json").read_text())["rows"]
            for r, j in zip(rows, judged):
                if not r["content"]:
                    continue
                if j is None:
                    no_judge += 1
                    continue
                n += 1
                y = side(r["content"], thr)
                if y is None:
                    continue
                settled += 1
                if y == int(j > thr):
                    agree += 1
                elif len(disagreements) < 5:
                    disagreements.append({"condition": cond, "i": r["i"], "judge": j, "answer": r["content"][-300:]})
        report[c] = {"judged_answers": n, "settled_by_parser": settled, "to_judge": n - settled,
                     "agreement": round(agree / settled, 4) if settled else None,
                     "passes": bool(settled) and agree / settled >= TARGET, "judge_null": no_judge,
                     "disagreements": disagreements}
        r = report[c]
        print(f"{c:22s} settled {settled:5d}/{n:5d} ({settled / n:6.1%})  agreement {r['agreement']:.4f}  "
              f"{'ok' if r['passes'] else 'BELOW TARGET'}", flush=True)
    Path(out).write_text(json.dumps(report, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    import fire
    fire.Fire(validate)
