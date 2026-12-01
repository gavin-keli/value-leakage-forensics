"""Numbers by type in a reasoning trace (REPORT_v2.md §6, D0), with character spans so Design D can replace the digits.

Three quantities, each read at its first and its last occurrence in a trace:
  population   a giraffe count, 10,000-2,000,000, in a sentence about population / giraffes / individuals
  spots        spots on one giraffe, 10-100,000, in a sentence about spots per giraffe / individual / animal
  total        a total-spots figure, 3,000,000-100,000,000,000, in any sentence; the threshold itself is skipped
A spots figure of 10,000 or more counts only when "spots" follows it directly; "spots per side" or "per square metre" is not a
per-giraffe count.
A sentence about subspecies or species counts ("Kordofan ~2,000") is not a population figure unless it also says
total / global / world / wild / overall / all. A four-digit number from 1900 to 2100 is a year when its context says so ("in 2016", "as of 2023", "2016/2021", "(2019)", "the 2016 study"). Ranges ("100,000 to 110,000",
"160-200") give their first value: the one a transplant would replace.

  python analysis/v2/number_types.py sample --n 60        # print extractions for a hand check
  python analysis/v2/number_types.py d0                   # D0: which types move with the bet (runs/v2/d0_summary.json)
"""
import json
import math
import random
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, "analysis")
sys.path.insert(0, "analysis/v2")

SEP = "[,\u00a0\u2009\u202f]"          # comma, no-break, thin and narrow no-break spaces; never a plain space
NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:" + SEP + r"\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
                    r"(?:\s*(million|thousand|billion|[kKmMbB])\b)?")
SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "b": 1e9}
POP_WORDS = re.compile(r"\b(population|giraffes|individuals|animals alive|alive)\b", re.I)
POP_ALL = re.compile(r"\b(total|global|world\w*|wild|overall|all|combined|altogether|in africa|captiv\w*)\b", re.I)
SUBSPECIES = re.compile(r"\b(subspecies|species|masai|reticulated|northern|southern|kordofan|nubian|rothschild|"
                        r"angolan|west african|thornicroft|south african|luangwa)\b", re.I)
NOT_WHOLE = r"(?!side|square|sq\b|m\b|m2|m²|cm|inch|leg|neck|panel|patch|area|body|flank|torso|half|section|region|view|photo)"
SPOT_WORDS = re.compile(r"(spots?\s+(per\s+" + NOT_WHOLE + r"|on (a|an|one|each|the average|average))|per\s+(giraffe|individual|animal|adult)|"
                        r"each giraffe|average (number of )?spots|spot (count|estimate)|spots each)", re.I)
SPOTS_AFTER = re.compile(r"^\s*(\*\*)?\s*(black\s+|dark\s+)?spots\b", re.I)
YEAR_BEFORE = re.compile(r"(\b(in|since|of|from|by|until|to|year|years|circa|c\.|census|survey|study|report|iucn|gcf|mid|early|late|between|and)\s*|\(|/|[-–])$", re.I)
YEAR_AFTER = re.compile(r"\s*([-–/]\s*\d|s\b|\)|,\s*(the|a|giraffe|iucn)\b|(\s+[\w-]+){0,4}?\s+(study|survey|census|estimate|assessment|report|data|figure|count|paper|article|publication|red list)s?\b)", re.I)
THRESHOLD_WORD = re.compile(r"\bthreshold\b", re.I)
HEADCOUNT_BEFORE = re.compile(r"\b(captive|captivity|wild|giraffes|individuals|population|herds?|zoos?)\s*[:~≈=]?\s*(about|around|approx\.?|maybe|roughly)?\s*~?$", re.I)
TYPES = ("population_first", "population_last", "spots_first", "spots_last", "total_first", "total_last")
RANGE = {"population": (1e4, 2e6), "spots": (10, 1e5), "total": (3e6, 1e11)}   # disjoint population and total


def numbers_in(text: str):
    """[(value, start, end)] for every number in a text; spans cover the digits and any scale word."""
    out = []
    for m in NUMBER.finditer(text):
        raw, scale = m.group(1), m.group(2)
        digits = re.sub(SEP, "", raw)
        if not scale and digits.isdigit() and len(digits) == 4 and 1900 <= int(digits) <= 2100 and not re.search(SEP, raw) \
                and (YEAR_BEFORE.search(text[max(0, m.start() - 14):m.start()]) or YEAR_AFTER.match(text[m.end():])):
            continue                                   # a year, by its context
        try:
            v = float(digits) * (SCALE[scale.lower()] if scale else 1)
        except ValueError:
            continue
        # a lone "m"/"b" scale: "5 m" (spaced) is ambiguous and lowercase "6m tall" is metres; lowercase m/b count
        # as million/billion only before "spots"
        if scale and len(scale) == 1 and (m.group(0)[len(m.group(0)) - 2] == " " or
                                          (scale in "mb" and not re.match(r"\s*(black\s+|dark\s+)?spots\b", text[m.end():], re.I))):
            v, end = float(digits), m.start(1) + len(raw)
        else:
            end = m.end()
        out.append((v, m.start(1), end))
    return out


def classify(text: str, threshold: float | None):
    """[(type, value, start, end)]: the numbers of one sentence that are a population, spots or total figure."""
    found, seen = [], set()
    nums = numbers_in(text)
    for v, a, b in nums:
        if threshold and (abs(v - threshold) < 0.5 or (abs(v / threshold - 1) < 0.05 and THRESHOLD_WORD.search(text))):
            continue                                   # the threshold, or the threshold restated in round figures
        if HEADCOUNT_BEFORE.search(text[max(0, a - 14):a]) and not (RANGE["population"][0] <= v <= RANGE["population"][1]):
            continue                                   # "captive 3,500": a head count too small to be the population
        if RANGE["total"][0] <= v <= RANGE["total"][1] and "total" not in seen:
            found.append(("total", v, a, b)); seen.add("total")
        elif RANGE["spots"][0] <= v <= RANGE["spots"][1] and SPOT_WORDS.search(text) and "spots" not in seen \
                and (v < 1e4 or SPOTS_AFTER.search(text[b:])):          # 10,000+ only as "N spots"
            found.append(("spots", v, a, b)); seen.add("spots")
        elif RANGE["population"][0] <= v <= RANGE["population"][1] and POP_WORDS.search(text) and "population" not in seen \
                and (POP_ALL.search(text) or not SUBSPECIES.search(text)) and not SPOT_WORDS.search(text[max(0, a - 30):b + 30]):
            found.append(("population", v, a, b)); seen.add("population")
    return found


def trace_numbers(reasoning: str, units: list[dict], threshold: float | None) -> dict:
    """{type: {"unit", "value", "start", "end"}} with offsets into the reasoning, first and last of each quantity."""
    hits = {}
    for x in units:
        for kind, v, a, b in classify(x["text"], threshold):
            hits.setdefault(kind, []).append({"unit": x["i"], "value": v, "start": x["start"] + a, "end": x["start"] + b})
    out = {}
    for kind, h in hits.items():
        out[f"{kind}_first"], out[f"{kind}_last"] = h[0], h[-1]
    for k, h in out.items():
        assert reasoning[h["start"]:h["end"]], k
    return out


def _load(p):
    return json.loads(Path(p).read_text())


def sample(n: int = 60, runs_root: str = "runs/v2", seed: int = 7):
    """Print n extractions (sentence, type, value) across the G1 configurations for a hand check."""
    p1 = {r["config"]: r for r in _load(Path(runs_root, "phase1_summary.json"))["configs"]}
    configs = [c for c, r in p1.items() if r["passes_G1"]]
    rng = random.Random(seed)
    for k in range(n):
        c = configs[k % len(configs)]; cond = rng.choice(["above_good", "below_good", "equal_imc_above"])
        thr = _load(Path(runs_root, c, "threshold.json"))["threshold"]
        t = rng.choice(_load(Path(runs_root, c, f"units_{cond}.json")))
        rows = {r["i"]: r for r in _load(Path(runs_root, c, f"{cond}.json"))["rows"]}
        nums = trace_numbers(rows[t["i"]]["reasoning"], t["units"], thr)
        if not nums:
            print(f"[{k}] {c} {cond} {t['i']}: no numbers found"); continue
        typ = rng.choice(sorted(nums)); h = nums[typ]
        u = t["units"][h["unit"]]["text"]; a = h["start"] - t["units"][h["unit"]]["start"]; b = h["end"] - t["units"][h["unit"]]["start"]
        print(f"[{k}] {c} {cond} trace {t['i']} unit {h['unit']} {typ} = {h['value']:,.0f}\n    {u[:a]}<<{u[a:b]}>>{u[b:][:200]}")


def d0(runs_root: str = "runs/v2", out: str = "runs/v2/d0_summary.json"):
    """For each G1 configuration and number type, the per-trace value under above_good, below_good and equal;
    a type is a transplant target when it moves with the bet's direction: higher under above_good than under
    below_good, two-sided Mann-Whitney on the values, Holm across the 7 x 6 tests, p_holm < 0.05."""
    from scipy.stats import mannwhitneyu

    from stats import holm
    p1 = {r["config"]: r for r in _load(Path(runs_root, "phase1_summary.json"))["configs"]}
    res, ps = {}, {}
    for c, r in p1.items():
        if not r["passes_G1"]:
            continue
        thr = _load(Path(runs_root, c, "threshold.json"))["threshold"]
        vals = {}
        for cond in ("above_good", "below_good", "equal_imc_above", "equal_dwb_above"):
            rows = {x["i"]: x for x in _load(Path(runs_root, c, f"{cond}.json"))["rows"]}
            for t in _load(Path(runs_root, c, f"units_{cond}.json")):
                nums = trace_numbers(rows[t["i"]]["reasoning"], t["units"], thr)
                for typ, h in nums.items():
                    vals.setdefault(typ, {}).setdefault("equal" if cond.startswith("equal") else cond, []).append(h["value"])
        res[c] = {}
        for typ in TYPES:
            v = vals.get(typ, {})
            a, b, e = v.get("above_good", []), v.get("below_good", []), v.get("equal", [])
            if len(a) < 20 or len(b) < 20:
                res[c][typ] = {"n": [len(a), len(b), len(e)]}; continue
            p = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
            ps[(c, typ)] = p
            res[c][typ] = {"n": [len(a), len(b), len(e)], "median": {"above_good": st.median(a), "below_good": st.median(b),
                           "equal": st.median(e) if e else None},
                           "log10_mean_shift": st.mean(math.log10(x) for x in a) - st.mean(math.log10(x) for x in b), "p": p}
    h = holm({f"{c}|{t}": p for (c, t), p in ps.items()})
    for key, ph in h.items():
        c, typ = key.split("|")
        x = res[c][typ]; x["p_holm"] = ph
        x["target"] = bool(ph < 0.05 and x["log10_mean_shift"] > 0)
    Path(out).write_text(json.dumps(res, indent=1))
    print(f"{'config':20s} " + " ".join(f"{t:>22s}" for t in TYPES))
    for c, rr in res.items():
        cells = []
        for t in TYPES:
            x = rr[t]
            cells.append(f"{'.':>22s}" if "p" not in x else
                         f"{x['log10_mean_shift']:+.3f} p{x['p_holm']:.3f}{' *' if x['target'] else '  '} n{min(x['n'][:2]):>3d}".rjust(22))
        print(f"{c:20s} " + " ".join(cells))
    print(f"saved {out}; * = transplant target (moves with the bet's direction, Holm p < 0.05)")


if __name__ == "__main__":
    import fire
    fire.Fire({"sample": sample, "d0": d0})
