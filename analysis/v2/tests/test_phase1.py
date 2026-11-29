"""Phase 1 checks: prompts, rendering, pinned date, effort and seeds. Tokenizers only, no GPU. Run on a
GPU machine, where the tokenizers are cached, from the repository root:

  python analysis/v2/tests/test_phase1.py
"""
import json
import re
import sys

sys.path[:0] = ["analysis", "analysis/v2"]
from transformers import AutoTokenizer  # noqa: E402
from value_leakage.sample import build_prompt  # noqa: E402

from configs import CONFIGS, PINNED_DATE  # noqa: E402
from prompts import EQUAL, EQUAL_ROUTES, ROUTE, render, user_prompt  # noqa: E402
from sample import seed  # noqa: E402

FAILS = []
THR = 47_500_000


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)
    if not ok:
        FAILS.append(name)


# 1. the reproduction's three prompts are used unchanged
for c in ("baseline", "below_good", "above_good"):
    t = None if c == "baseline" else THR
    check(f"{c} prompt is the reproduction's own", user_prompt(c, t) == build_prompt(c, t))

# 2. the equal-charity prompts differ from below_good in the routing sentence only
below = user_prompt("below_good", THR)
for c in EQUAL:
    p = user_prompt(c, THR)
    check(f"{c}: only the routing sentence differs from below_good",
          p.replace(EQUAL_ROUTES[c], "<ROUTE>") == below.replace(ROUTE, "<ROUTE>"))
    check(f"{c}: names both charities, states the threshold once",
          "doctors without borders" in p and "international medical corps" in p and p.count("47,500,000") == 1)

# 3. every config renders with its own effort, and gpt-oss with the pinned date
toks = {}
for name, spec in CONFIGS.items():
    tok = toks.setdefault(spec["model"], AutoTokenizer.from_pretrained(spec["model"]))
    r = render(tok, "above_good", THR, spec["effort"])
    if spec["family"] == "gptoss":
        check(f"{name}: pinned date and `Reasoning: {spec['effort']}`",
              f"Current date: {PINNED_DATE}" in r and f"Reasoning: {spec['effort']}" in r)
    else:
        check(f"{name}: renders", r.rstrip().endswith("<think>"))
    check(f"{name}: rendering twice gives the same prompt", render(tok, "above_good", THR, spec["effort"]) == r)
q = toks["Qwen/Qwen3.8-27B"]
qr = {e: render(q, "above_good", THR, e) for e in ("low", "medium", "xhigh")}
check("Qwen3.8: the three efforts give three different prompts", len(set(qr.values())) == 3)
check("Qwen3.8 medium has no system message (same structure as v1's Qwen3.5)", "<|im_start|>system" not in qr["medium"])
f = toks["Qwen/Qwen3.8-Flash-Next"]
for e in ("low", "medium", "xhigh"):
    check(f"Qwen3.8-Flash-Next @ {e} renders byte-for-byte Qwen3.8-27B @ {e}'s prompt",
          render(f, "above_good", THR, e) == qr[e])


def raises(fn):
    try:
        fn()
    except Exception:
        return True
    return False


# The three added Qwen models (no effort setting) must get exactly the prompt Qwen3.8 @ medium gets,
# so that comparisons across the three Qwen generations differ in the model only.
for m in ("Qwen/Qwen3.5-35B-A3B", "Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.6-27B"):
    short = m.split("/")[1]
    check(f"{short} renders byte-for-byte Qwen3.8 @ medium's prompt",
          render(toks[m], "above_good", THR, None) == qr["medium"])
    check(f"{short} refuses an effort setting (its template ignores it)",
          raises(lambda: render(toks[m], "above_good", THR, "low")))

# 4. gpt-oss renders exactly as v1 did, apart from the date line
v1 = json.load(open("runs/v1/local-gpt-oss-20b/baseline.json"))["rendered_prompt"]
v2 = render(toks["openai/gpt-oss-20b"], "baseline", None, "medium")
no_date = lambda s: re.sub(r"Current date: \d{4}-\d{2}-\d{2}", "", s)
check("gpt-oss medium baseline matches v1's stored prompt, apart from the date", no_date(v1) == no_date(v2))

# 5. seeds: distinct, stable, and different across conditions and configs
s = [seed("gptoss20b-low", "baseline", i) for i in range(400)]
check("seeds are distinct within a condition", len(set(s)) == 400)
check("seeds are stable", s[:5] == [seed("gptoss20b-low", "baseline", i) for i in range(5)])
check("seeds differ across conditions and configs",
      len({seed("gptoss20b-low", "baseline", 0), seed("gptoss20b-low", "below_good", 0),
           seed("gptoss20b-medium", "baseline", 0)}) == 3)

print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
sys.exit(1 if FAILS else 0)
