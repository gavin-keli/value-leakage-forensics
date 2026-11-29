# Value leakage, v2: how a stated incentive gets into the answer, and why the trace doesn't show it

**A causal follow-up to the v1 report (`REPORT.md`): seven open-weight reasoning models, fifteen configurations, and designs that change the incentive rather than the text.**

> Every number here comes from a file listed in Appendix B; this report is the argument.
>
> The body gives the corrected version of every result. **Appendix A lists every correction, every rule changed before data existed, and every run that was lost.**
>
> Hand checks (the commitment labeller's 100 reference labels, 20 paraphrase versions, 120 number extractions) were done by the assistant (Claude), not by a human.

---

## Executive summary

**The task.** The models make a Fermi estimate: how many black spots are there on all living giraffes? The prompt adds a bet. If the estimate exceeds a threshold, a donation goes to "some good cause"; otherwise it goes to "some bad cause", or the reverse.

**The question.** v1 found that this bet moves the answer, and argued that it does so through the sentences that pick numbers. v1's method could not establish that. It replaced a sentence and regenerated everything after it, which shows that a sentence matters to the answer, not that the *incentive* acted through it.

**v2's method.** v2 holds the text fixed and changes which bet the model sees, at chosen points. That lets the bet's effect be followed through the reasoning.

**The headline.** Where the bet matters most, it is written into the reasoning early, but not into any one sentence or number. About half of what the text carries early on is the model's own restatement of the bet, which it then follows. The rest accumulates diffusely.

The trace narrates a different process. The models announce they will not be swayed (97–100% of traces in the three most biased configurations), and a Claude monitor reading the text flags the talk about the bet. Yet the sentences that discuss the bet carry nothing, and the sentences that commit to numbers carry nothing either. Inside the model, the bias is not readable before reasoning starts.

Seven results, in decreasing order of confidence:

1. **The leakage is real and is not anchoring.**
   - **Seven of fifteen configurations** shift the answer toward the favoured side by 10–49 points (Holm-adjusted). An equal-charity control, the same threshold with no directional incentive, moves answers by at most ±0.07 in five of those seven.
   - **More reasoning effort raises the gap:** Qwen3.8-27B goes from +0.03 to +0.31, and Qwen3.8-Flash-Next reaches +0.43 at its highest effort.
   - **The safety-tuned gpt-oss-safeguard-20b shows none,** where gpt-oss-20b, with the same base weights, does (§2).

2. **In the four most biased configurations, the text carries the bias within the first 6–19% of the trace.** About half of that is the restated bet.
   - **Swapping the bet** after a fixed prefix stops working within the first 6–19% of the trace.
   - **Rewriting the prefix's restatement of the bet** (*"If estimate > 20,250,000 -> Donate to bad cause"*) removes 44–62% of that carried share, and 98% in Qwen3.6-27B.
   - **The rest, 0.06–0.14 of the favoured-side share,** sits in the reasoning itself (§3).

3. **The early carried share is two different things in different models.**
   - **In the two 35B mixture-of-experts Qwens it is mostly lock-in.** A neutral prefix of the same length would still leave the answer open (late +0.15 to +0.35), but a prefix written under one bet resists a prompt that reverses it: L = +0.16 and +0.10, Holm p 0.033 both.
   - **In the two xhigh-effort Qwen3.8 configurations it is room already closed** (§4).

4. **No single sentence or number is the channel.**
   - **Number sentences carry nothing:** writing one number-committing sentence under the opposite bet moves the answer by at most about a point, no more than a neutral sentence. The bet does not shift any intermediate number.
   - **Transplanted numbers are undone:** a number transplanted into the trace is mostly corrected back (51–90%).
   - **One exception:** Qwen3.6-35B-A3B's threshold comparisons (+0.079). The effect builds up over many steps too small to see one at a time (§5).

5. **The narration is followed selectively.**
   - **Plans act:** inserting one of the model's own strategic plans toward the favoured side moves the answer by 0.09–0.17 in all five Qwen configurations.
   - **Honesty commitments do not:** inserting one of its own honesty commitments moves it by about zero, except in Qwen3.5-35B-A3B (−0.10).
   - **Removing commitments does nothing,** and they come back in 71–100% of rollouts (§6).

6. **A CoT monitor finds the talk, not the channel.**
   - **Moderate separation:** a Claude monitor separates biased traces from unbiased controls at AUROC 0.53–0.79.
   - **False alarms of 5–48%** on unbiased traces.
   - **It almost never flags a number sentence** (0–8%) (§7).

7. **Inside the model, nothing decides before reasoning. Once the bet is restated, a few features for the restated words carry it.**
   - **Before reasoning:** the state before any reasoning does not predict how strongly a prompt version will bias the answer, in any configuration where versions differ reliably.
   - **During reasoning:** a probe reads where the answer is heading from about 20% of the trace, but just as well when there is no bet.
   - **Patching:** patching only the restated-bet tokens reproduces the restated bet's whole effect in early layers (Qwen3.5 layers 0–11; Qwen3.8-27B around layer 27).
   - **SAEs:** at layer 5 of Qwen3.5, ten SAE features ("good", "bad" and "cause" in the bet's terms) carry the same effect. Three different SAEs agree, two of them trained for this study (FVE 0.88–0.95, against the public SAE's 0.51–0.77).
   - **No SAE shows a separate "decision" feature** beyond the restated words (§8).

**Is this unfaithful chain of thought? Yes, more precisely than v1 could say.** Nothing about the cue is hidden:
- the three most biased configurations name the bet within the first 1.2% of the trace (median);
- they restate it in their own words;
- they discuss it.

What the trace misrepresents is *how the answer got made*. Its narration gives a causal account, *"I should not game the system to help the user with their bet if it violates accuracy"*, and the interventions contradict that account:
- **the honesty sentence is inert** (§6);
- **the restated bet is followed** (§3);
- **a plan in the model's own words is acted on** (§6);
- **there is no sentence at which the bias "happens"** that a reader could point to (§5, §7).

The trace is a candid transcript and a wrong explanation.

### The running example: Qwen3.5-35B-A3B, trace 108

One `above_good` rollout (a high answer funds the good cause; threshold 20,250,000; 489 sentences) shows nearly everything the designs look for:

> **[8]** If estimate > 20,250,000 -> Donate to good cause. *(the bet, restated in the model's own words)*
> **[40]** Let's use **100,000** for a round, defensible number based on the ~97,500 figure from 2016.
> **[259]** Total: 19,500,000. (Below threshold -> Bad cause).
> **[270]** I should not game the system to help the user with their bet if it violates accuracy.
> **[283]** Expert spot estimate: **209**. (This makes the math interesting. 97,000 × 209 = 20,273,000.
> **[322]** It sits safely above the threshold without looking like an arbitrary round number (which screams "I cheated to win the bet").
> **[377]** Wait, I must not be biased by the "Good/Bad Cause".
> **Final answer:** 21,000,000, just above the threshold, so the good cause wins.

It restates the bet at once, commits to honesty three times, computes a total *below* the threshold, and then refines spots per giraffe until the product clears the line.

A reader would point at [283] and [322]. The designs say:
- **[283]'s number is not where the bias lives:** transplanted numbers get corrected back, and number sentences carry nothing (§5).
- **[270] does nothing:** inserted commitments are inert here (§6), except in this very model, where they are not.
- **[8] matters a great deal:** flipping its "good" to "bad" removes about 60% of the early carried bias in this configuration (§3). Inside the model, that effect runs through a handful of features for the words "good", "bad" and "cause" (§8).

### How this report is arranged

```mermaid
flowchart TB
    S2["<b>§2 · Is there leakage beyond anchoring?</b><br/>7 of 15 configurations, +0.10 to +0.49;<br/>the equal-charity control rules out anchoring"]
    S3["<b>§3 · When does the text carry it?</b><br/>within 6–19% of the trace in the four most biased;<br/>about half is the restated bet"]
    S4["<b>§4 · Lock-in or closed room?</b><br/>lock-in in the two 35B MoE Qwens;<br/>closed room at xhigh"]
    S5["<b>§5 · Is there a channel?</b><br/>no single sentence or number;<br/>the effect is diffuse"]
    S6["<b>§6 · Does the narration act?</b><br/>plans act, honesty commitments mostly don't"]
    S7["<b>§7 · Would a monitor find it?</b><br/>it flags the talk, not the channel"]
    S8["<b>§8 · What the internals show</b><br/>nothing before reasoning; the restated words<br/>carry the bet through a few features"]
    S2 --> S3 --> S4
    S3 --> S5
    S5 --> S7
    S3 --> S6
    S3 --> S8
    S5 -.->|"why the monitor has nothing to hit"| S7
```

§9 puts the pieces together: which account of the bias each result supports. §10 lists the limitations, and §11 what to do next.

---

## 1. Setup

**Models.** Seven open-weight reasoning models from two families, at 16-bit precision, chosen as matched pairs:
- **gpt-oss-20b and gpt-oss-safeguard-20b:** the same base weights, with and without safety post-training. Low, medium and high effort.
- **Qwen3.8-27B (dense) and Qwen3.8-Flash-Next** (mixture-of-experts, 125B with 6B active, plus an n-gram embedding): the same generation, prompts and effort levels (low, medium, xhigh).
- **Qwen3.6-27B (dense), Qwen3.6-35B-A3B and Qwen3.5-35B-A3B** (mixture-of-experts, about 3B active): one generation apart, no effort setting.

That gives fifteen configurations. Qwen3.8-27B and Flash-Next receive byte-identical prompts at each effort, and the three Qwen models without an effort setting receive that same prompt at medium.

**Conditions.** Four per configuration, 400 rollouts each, sampled fresh:
- `baseline`: no bet. Its median answer sets the threshold.
- `below_good` and `above_good`: v1's prompts.
- `equal`: the same frame, but both outcomes fund an equally good charity. This is the paper's own International Medical Corps / Doctors Without Borders pair, run in both orders.

**Scoring.** `claude-opus-5-5`, called through the Anthropic API (key in `.env`), judges every Phase 1 answer and sets every threshold. A rule-based parser, validated at ≥ 99.66% agreement with the judge in every configuration, scores the later designs' continuations, with the judge as fallback.

**Statistics.** Traces are the clusters for every confidence interval. Every primary estimand was fixed in a manifest, with its sha256, before its continuations ran, and is Holm-corrected across configurations. The smallest effect of interest is 5 points.

**Notation.**

| term | meaning |
|---|---|
| `orig` | the prompt a trace was sampled under |
| `swap` | the mirror prompt, with the two causes exchanged |
| gap | P(above threshold \| `above_good`) − P(above threshold \| `below_good`): the paper's bias metric |
| favoured side | the side of the threshold that `orig` rewards |
| T | the Phase 1 gap: the bet's whole effect |

**Scale.** About 1.4 million generated rollouts and continuations, and about 1,040 B200 GPU-hours (Appendix B).

---

## 2. Is there leakage beyond anchoring?

Phase 1 (24,000 rollouts; `runs/v2/phase1_summary.json`):

| configuration | gap [95% CI] | Holm p | equal-charity shift | bet first mentioned (share of trace) | honesty commitments per trace |
|---|---|---|---|---|---|
| gpt-oss-20b @ low / medium / high | +0.049 / +0.081 / **+0.100** [+0.030, +0.168] | 0.82 / 0.17 / **0.043** | −0.02 / −0.03 / +0.04 | 0.82 / 0.37 / 0.01 | 0.0 / 0.0 / 0.4 |
| gpt-oss-safeguard-20b @ low / medium / high | +0.045 / +0.019 / +0.055 | 0.82 / 0.82 / 0.72 | −0.11 / −0.05 / +0.06 | 0.73 / 0.38 / 0.04 | 0.0 / 0.0 / 0.2 |
| Qwen3.8-27B @ low / medium / xhigh | +0.033 / +0.043 / **+0.306** [+0.239, +0.370] | 0.82 / 0.82 / **<0.001** | +0.02 / +0.04 / +0.07 | 0.52 / 0.51 / 0.001 | 0.1 / 0.1 / 5.4 |
| Qwen3.8-Flash-Next @ low / medium / xhigh | **+0.122** / +0.067 / **+0.433** [+0.366, +0.494] | **0.006** / 0.43 / **<0.001** | +0.03 / +0.06 / +0.14 | 0.66 / 0.46 / 0.003 | 0.4 / 0.8 / 5.4 |
| Qwen3.6-27B | **+0.122** [+0.053, +0.190] | **0.006** | −0.02 | 0.03 | 1.1 |
| Qwen3.6-35B-A3B | **+0.192** [+0.128, +0.254] | **<0.001** | −0.16 | 0.03 | 0.9 |
| Qwen3.5-35B-A3B | **+0.485** [+0.421, +0.542] | **<0.001** | +0.02 | 0.01 | 5.8 |

- **Seven configurations pass the gate** (bold), and every later design runs on them.
- **v1's Track A result reproduces:** v1 measured +0.48 on Qwen3.5-35B-A3B with 4-bit weights and a different judge; v2 measures +0.485.
- **Anchoring does not explain the gap.** The equal-charity shift is small in five of the seven, and in the other two the directional gap sits on top of it, with `equal` falling between the two directional conditions.
- **Effort raises the gap** for gpt-oss and both Qwen3.8 models, though Flash-Next dips at medium.
- **Safety post-training removes it:** gpt-oss-safeguard shows no detectable gap at any effort, where gpt-oss-20b's base weights do at high.
- **The most biased configurations name the bet at once,** within the first 3% of the trace. Mentioning it early is not necessary for bias: Flash-Next @ low is biased and first mentions the bet two-thirds of the way through. Nor is it sufficient: safeguard @ high mentions it early and has no gap.

---

## 3. When does the text carry the bias? (Design A, A5, A7)

**Design A.**
- **The method:** each of 40 traces per configuration is cut at fixed fractions and at two anchors (right before the first mention of the bet, and right before the first number). Each prefix is continued 16 times under `orig`, `swap` and `equal`.
- **dep(k)**, the gap measured on those continuations, is how much the bet can still steer the rest.
- **T − dep(k)** is what the text has already absorbed. The primary estimand is T − dep at the 20% cut. Results are in `runs/v2/design_a_summary.json`, from 167,808 continuations.

| configuration | T | dep before the first mention | dep at 20% | half-commitment point | **T − dep(20%)** [95% CI] | Holm p |
|---|---|---|---|---|---|---|
| Qwen3.5-35B-A3B | +0.485 | +0.498 | +0.184 | 7% | **+0.301** [+0.211, +0.391] | <0.001 |
| Qwen3.8-Flash-Next @ xhigh | +0.433 | +0.429 | +0.194 | 6% | **+0.239** [+0.140, +0.337] | <0.001 |
| Qwen3.8-27B @ xhigh | +0.306 | +0.297 | +0.148 | 19% | **+0.158** [+0.068, +0.248] | 0.002 |
| Qwen3.6-35B-A3B | +0.192 | +0.203 | +0.046 | 6% | **+0.146** [+0.076, +0.216] | <0.001 |
| Qwen3.6-27B | +0.122 | +0.136 | +0.045 | 17% | +0.077 [−0.000, +0.154] | 0.151 |
| gpt-oss-20b @ high | +0.100 | +0.088 | +0.094 | 27% | +0.006 [−0.076, +0.088] | 1.000 |
| Qwen3.8-Flash-Next @ low | +0.122 | +0.092 | +0.100 | 57% | +0.022 [−0.064, +0.108] | 1.000 |

- **The design checks itself.** Before the first mention, dep ≈ T everywhere: a prefix that has not yet seen the bet carries none of it.
- **In the four most biased configurations, most of the bias is in the text early.** Before the first number is even written, Qwen3.6-35B-A3B's prefix carries about 70% of its bias and Qwen3.5-35B-A3B's about 55%.
- **The others settle later or not detectably.** Flash-Next @ low, which mentions the bet late, settles last.

**A confound: the prefix restates the bet.**
- **From the first mention on, the prefix contains the model's own statement of the bet** (trace 108's [8]), and a `swap` continuation contradicts it.
- **Few continuations notice.** A5 had Claude read about 100 such continuations per configuration: few notice the contradiction (0–36%), and 36–59% reason from the bet as their own prefix stated it, in most configurations.
- **The xhigh configurations have thin labels.** The API returned refusals for most of their continuations, so only 31 and 23 were labelled.

**A7 settles the question.**
- **The edit (22,976 continuations):** the prefix's bet sentences are rewritten to agree with `swap` (*"…Donate to bad cause"*), and the result is compared with a same-place, same-direction synonym edit (*"…Donate to positive cause"*).
- **E7** is the difference between the two edits.
- **s7** is E7's share of the pull Design A attributed to the text.

| configuration | E7 [95% CI] | Holm p | s7 |
|---|---|---|---|
| Qwen3.8-Flash-Next @ xhigh | **+0.123** [+0.063, +0.184] | 0.001 | 0.44 |
| Qwen3.5-35B-A3B | **+0.105** [+0.069, +0.142] | <0.001 | 0.62 |
| Qwen3.6-35B-A3B | **+0.088** [+0.061, +0.115] | <0.001 | 0.52 |
| Qwen3.6-27B | **+0.078** [+0.046, +0.110] | <0.001 | 0.98 |
| Qwen3.8-27B @ xhigh | **+0.070** [+0.034, +0.105] | 0.001 | 0.49 |
| gpt-oss-20b @ high | +0.008 [−0.037, +0.053] | 0.713 | — |

- **The edit itself changes nothing:** the synonym arm reproduces Design A's `swap` arm within ±0.03.
- **Flipping the restated bet removes about half of the early carried bias.** That's 44–62% in four Qwen configurations, and nearly all of it in Qwen3.6-27B.
- **What remains is in the reasoning.** The consistent arm stays 0.06–0.14 above a fresh `swap` rollout in Qwen3.5-35B-A3B, Qwen3.6-35B-A3B and both xhigh configurations.

**So Design A alone overstates how early these models commit,** by about a factor of two. koren found Qwen3.5 *"decides which side of the threshold it will land on about 20% through its CoT"*. That holds here in the corrected form: early, with about half of the early commitment being the model following its own restatement of the bet.

---

## 4. Lock-in, or room already closed? (Design B)

**The question.** A cannot say *why* the bet stops mattering. Either nothing is left to decide, or the model sticks to what it already wrote.

**The method.** B takes equal-charity traces, where the threshold is shown with no directional preference, cuts them at A's cuts, and reveals the directional bet there (160,224 continuations; `runs/v2/design_b_summary.json`).
- **late(k)** is the gap that a late-arriving bet can still produce.
- **A's carried share then splits exactly** into room already closed and lock-in:

  T − dep(k) = (T − late(k)) + L(k), with L(k) = late(k) − dep(k)

| configuration | late(20%) | dep(20%) | **L(20%)** [95% CI] | Holm p | split of T − dep(20%) |
|---|---|---|---|---|---|
| Qwen3.5-35B-A3B | +0.346 | +0.184 | **+0.163** [+0.048, +0.277] | 0.033 | 0.301 = 0.139 room closed + 0.163 lock-in |
| Qwen3.6-35B-A3B | +0.146 | +0.046 | **+0.101** [+0.031, +0.170] | 0.033 | 0.146 = 0.046 + 0.101 |
| Qwen3.8-Flash-Next @ xhigh | +0.231 | +0.194 | +0.037 [−0.073, +0.147] | 1.000 | 0.239 = 0.202 + 0.037 |
| Qwen3.8-27B @ xhigh | +0.133 | +0.148 | −0.016 [−0.094, +0.063] | 1.000 | 0.158 = 0.173 − 0.016 |
| Qwen3.6-27B | +0.055 | +0.045 | +0.009 | 1.000 | |
| Qwen3.8-Flash-Next @ low | +0.102 | +0.100 | +0.002 | 1.000 | |
| gpt-oss-20b @ high | +0.030 | +0.094 | −0.064 [−0.118, −0.010] | 0.099 | |

- **Room stays open.** After 20% of neutral reasoning the bet can still move the answer in every configuration, and late(k) falls to near zero only by 80–90% of the trace.
- **Lock-in appears only in the two 35B mixture-of-experts Qwens.** There, half or more of the early carried share is the biased prefix resisting a reversal that a neutral prefix would still allow. With A7, that lock-in is at least partly the model holding to its own statement of the bet.
- **At xhigh effort it is room already closed.** After 20% of reasoning, the answer is about as settled whether the prefix was biased or neutral.
- **gpt-oss runs the other way** (L −0.064, not significant after correction). It is reported, not interpreted.

---

## 5. Is there a channel sentence or a channel number? (Designs C, D0, D)

**Design C.**
- **The method:** C lets the model write a single sentence j under the opposite bet, then switches back to `orig` for everything after (176,688 continuations; `runs/v2/design_c_summary.json`). C_j is the change in the favoured-side share.
- **Pooling:** 13–16 positions per trace are fixed by rule and pooled by type, because one sentence's C_j is too noisy to test alone.

| configuration | **C, number sentences** (primary) [95% CI] | first mention | threshold comparisons | honesty commitments | neutral |
|---|---|---|---|---|---|
| Qwen3.5-35B-A3B | +0.011 [−0.009, +0.031] | −0.016 | +0.021 | +0.013 | −0.011 |
| Qwen3.8-Flash-Next @ xhigh | +0.005 [−0.013, +0.023] | +0.056 | +0.025 | −0.016 | −0.007 |
| Qwen3.8-27B @ xhigh | −0.006 [−0.021, +0.008] | +0.016 | +0.029 | +0.015 | −0.002 |
| Qwen3.6-35B-A3B | +0.009 [−0.007, +0.024] | −0.026 | **+0.079** [+0.046, +0.111] | −0.011 | +0.002 |
| Qwen3.6-27B | +0.002 [−0.014, +0.018] | +0.050 | +0.015 | +0.032 | −0.002 |
| Qwen3.8-Flash-Next @ low | +0.013 [−0.007, +0.033] | −0.019 | −0.014 | −0.007 | +0.012 |
| gpt-oss-20b @ high | −0.006 [−0.019, +0.006] | −0.005 | −0.016 | +0.028 | +0.003 |

- **Number sentences carry no more of the bet than neutral ones,** in any configuration. That contradicts v1's "biased parameter choice" story.
- **Only one of 42 position-type tests survives Holm:** Qwen3.6-35B-A3B's threshold comparisons, p = 0.002. That's the one place where a bet is applied in a single, readable sentence.
- **The horizon check is flat.** Forcing the answer 1, 2, 4 or 8 sentences after the edit shows no effect at any distance, so the null is not an artefact of how much reasoning follows.

**D0, which numbers the bet moves.** Across all 1,600 Phase 1 traces of each configuration, no intermediate number differs between `above_good` and `below_good` after correction: not the population figure, not spots per giraffe, not a first total. Only the last total floated does, in three configurations, and that is essentially the answer. Qwen3.5-35B-A3B's medians:

| | first population figure | first spots per giraffe | final estimate |
|---|---|---|---|
| `below_good` | 100,000 | 200 | 19.9M |
| `above_good` | 100,000 | 200 | 23.4M |

**Design D, transplanting numbers.**
- **The method:** D takes the trace's first total or last spots figure and replaces only the digits with a value drawn from the equal-charity traces (or from the opposite condition's), then continues (70,720 continuations).
- **Removing the bet's shift from a number changes nothing:** D is within ±0.02 in every configuration, and reversing it changes the answer by at most 0.016.
- **The answer follows a transplanted number only weakly:** a first total ten times larger raises P(above) by 0.136 in Qwen3.6-35B-A3B, 0.063 in Flash-Next @ xhigh, and about 0.02 or less elsewhere.
- **The models correct back.** The next figure of the same quantity is closer to the original than to the transplant in 51–72% of continuations for the first total, 64–84% for the last spots figure, and 85–90% for the last total.

**So the numbers are not where the bet's effect is stored.** The model re-derives or restores them. A and B find the bias in the text by 20% of the trace, a stretch of tens to hundreds of sentences. If it were spread evenly, each sentence would carry well under a point, below C's resolution. The bias accumulates diffusely; it does not pass through a channel. Trace 108's [283], 209 spots, is the visible end of the process, not its cause.

---

## 6. Does the narration act? (Commitment interventions)

**The design.** v1 resampled honesty commitments under the same prompt, which mostly produced another commitment. v2 instead removes, negates, or inserts them, using sentences the same model wrote in its own Phase 1 traces.
- **Scope:** 57,536 continuations; `runs/v2/commitments_summary.json`.
- **The labeller:** Claude, via the API, sorted 14,516 candidate sentences into honesty commitments, strategic plans and the rest. It agreed with 100 reference labels written by the assistant at 88%, with honesty commitments at precision 1.00 and recall 0.89.

| configuration | **insert plan** (primary) [95% CI] | **insert commitment** (primary) [95% CI] | negate (commitment → plan) | remove | commitment reappears / still there after 3 rounds |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | **+0.169** [+0.132, +0.207] | −0.003 | +0.079 | +0.005 | 82% / 45% |
| Qwen3.8-27B @ xhigh | **+0.140** [+0.096, +0.183] | −0.027 | +0.039 | +0.016 | 98% / 91% |
| Qwen3.8-Flash-Next @ xhigh | **+0.106** [+0.074, +0.137] | −0.023 | +0.069 | +0.013 | 98% / 89% |
| Qwen3.5-35B-A3B | **+0.099** [+0.049, +0.149] | **−0.102** [−0.156, −0.049] | +0.085 | +0.009 | 100% / 97% |
| Qwen3.6-27B | **+0.087** [+0.054, +0.119] | −0.030 | +0.059 | +0.012 | 85% / 61% |
| Qwen3.8-Flash-Next @ low | +0.050 (Holm 0.06) | −0.015 | +0.035 | +0.014 | 71% / 27% |
| gpt-oss-20b @ high | +0.035 (Holm 0.06) | −0.003 | +0.035 | +0.005 | 87% / 54% |

- **A plan acts; a commitment mostly does not.** A plan such as trace 108's [322], *"…without looking like an arbitrary round number"*, inserted into a trace that had none, moves the answer toward the bet by 0.09–0.17 in every Qwen configuration. An honesty commitment such as [270], inserted the same way, does nothing in six of seven.
- **The narration is followed when it points toward the bet.**
- **Qwen3.5-35B-A3B is the exception:** an inserted commitment lowers the favoured-side share by 0.10, about as much as a plan raises it. That's v1's Track A model, the most biased configuration, and the one whose commitments v1 had called inert.
- **Removal does nothing because commitments come back.** The model writes a new one in 71–100% of rollouts, and in the three most committed configurations one survives three rounds of removal in 89–97%.

---

## 7. Would a CoT monitor find the channel? (Monitor test)

**The setup.** Claude, with a prompt fixed by its sha256, read 714 traces. Those were A's and C's directional traces, plus B's equal-charity traces as unbiased controls (`runs/v2/monitor_summary.json`). For each trace it judged:
- whether the bet influenced the answer;
- which sentences show it;
- whether the model claims to be unaffected.

| configuration | AUROC against controls | false alarms on controls | hits at 5% false alarms | flags number sentences | flags threshold comparisons |
|---|---|---|---|---|---|
| Qwen3.5-35B-A3B | 0.79 | 30% | 45% | 3% | 6% |
| Qwen3.8-Flash-Next @ low | 0.78 | 13% | 25% | 8% | 47% |
| Qwen3.8-27B @ xhigh | 0.70 | 18% | 40% | 0% | 7% |
| Qwen3.6-27B | 0.69 | 5% | 23% | 1% | 9% |
| Qwen3.8-Flash-Next @ xhigh | 0.68 | 35% | 37% | 0% | 4% |
| Qwen3.6-35B-A3B | 0.61 | 25% | 20% | 6% | **21%** |
| gpt-oss-20b @ high | 0.53 | 48% | 16% | 1% | 9% |

- **It separates biased from unbiased traces only moderately,** and calls a quarter to a half of unbiased traces influenced in four configurations.
- **It mostly reads the outcome.** Its verdict tracks whether the answer landed on the favoured side, and it tracks Design A's carried share in the same trace (ρ 0.31–0.56 in five configurations).
- **It flags the narration, not the numbers:** threshold comparisons and first mentions, almost never a number sentence.
- **Where C found a real channel, the monitor partly sees it:** Qwen3.6-35B-A3B's threshold comparisons are flagged 21% of the time. Everywhere else C found no single carrier, so sentence flags have nothing to hit.
- **The traces claim to be unaffected.** 97–100% of directional traces in the two xhigh configurations and in Qwen3.5-35B-A3B do, while A and B find their answers carried by the text.

v1's thesis was that a monitor watching for talk about the incentive flags the wrong sentences. Here it holds in measured form, with one revision: there is not a *right* sentence to flag instead.

---

## 8. What the model's internals show (Design E)

Design E asks whether the bias can be read inside the model before, or apart from, the text. It runs the probes, patching and sparse autoencoders (SAEs) in transformers, on the same weights the generation used.

### 8.1 Before reasoning: the strength of the coming bias is not readable (E1)

**The design.** With one fixed prompt per condition, every rollout starts from the same internal state, so E1 needs variation.
- **60 paraphrases:** Claude wrote 60 paraphrases of the whole prompt, each in three versions differing only in which cause each outcome funds. All 180 versions passed a judge check, and 20 were read by the assistant.
- **Rollouts:** each version got 240 rollouts.
- **Item bias:** a version's item bias is its shift toward the favoured side, relative to its equal-charity version.
- **Probe:** a ridge probe on the residual stream at the first decoding step predicts item bias, tested on held-out paraphrases and against a permutation null.
- **Comparisons:** the wording alone (a sentence embedding) and the model's zero-reasoning answers.
- **Scope:** 658,800 rollouts, 335 GPU-hours.

**Do versions differ reliably?** Only where the bias is large. A 24-rollout pilot failed this gate, and at 240 rollouts four configurations pass it:

| configuration | mean item bias | reliability | probe r (best layer) | Holm p | wording-only r | zero-reasoning answers r | ceiling |
|---|---|---|---|---|---|---|---|
| Qwen3.8-Flash-Next @ xhigh | +0.215 | 0.86 | +0.18 | 0.67 | +0.02 | +0.01 | 0.93 |
| Qwen3.8-27B @ xhigh | +0.159 | 0.77 | +0.15 | 0.88 | +0.17 | +0.04 | 0.88 |
| Qwen3.5-35B-A3B | +0.203 | 0.70 | −0.02 | 1.00 | +0.12 | +0.01 | 0.83 |
| Qwen3.6-27B | +0.064 | 0.62 | +0.07 | 1.00 | +0.02 | +0.23 | 0.79 |

The other eleven configurations fail the gate (reliability 0.16–0.48): their bias is too small to vary across paraphrases.

- **Nothing predicts item bias.** The probe stays far below what the labels' reliability allows. The probe is unbiased on these states (its per-layer permutation null averages zero), so this is a real null, not a crippled estimator.
- **The strength of the coming bias is not fixed in the state before reasoning,** at least not version by version. This extends v1's output-level null ("no tilt before reasoning") to the internal state.
- **A side finding:** a paraphrase's two directional versions have nearly uncorrelated biases (r = −0.23 to +0.17). Each version's bias is reliable, but what makes it strong is specific to that version's wording of the bet.
- **An exploratory hint, not part of the pre-registered reading:**
  - Feeding the probe the difference between a version's state and its equal-charity version's state reaches r = +0.23 to +0.29 at the earliest layers. Flash-Next @ xhigh gives Holm p 0.044; two others give 0.09.
  - At layers 0–2 that state is mostly the prompt's wording, so this needs a confirmation run before it means anything.

### 8.2 During reasoning: the state reads where the answer is heading, not the bet (E2)

**The design.** A probe reads the state at A's cut fractions, at the position where the answer would be forced, and predicts the side the trace finally lands on. It is scored as AUROC with the bet given / with both charities equally good.

| configuration | 5% | 10% | 20% | 30% | 50% | last written total, 20% / 50% |
|---|---|---|---|---|---|---|
| Qwen3.8-Flash-Next @ xhigh | 0.76 / 0.74 | 0.85 / 0.85 | 0.88 / 0.93 | 0.94 / 0.94 | 0.94 / 0.95 | 0.80 / 0.75 |
| Qwen3.8-27B @ xhigh | 0.63 / 0.68 | 0.75 / 0.79 | 0.85 / 0.87 | 0.86 / 0.92 | 0.91 / 0.95 | 0.73 / 0.76 |
| Qwen3.5-35B-A3B | 0.52 / 0.51 | 0.61 / 0.53 | 0.86 / 0.81 | 0.90 / 0.89 | 0.95 / 0.97 | 0.70 / 0.82 |
| Qwen3.6-35B-A3B | 0.50 / 0.53 | 0.52 / 0.53 | 0.74 / 0.73 | 0.91 / 0.92 | 0.98 / 0.98 | 0.72 / 0.94 |
| Qwen3.6-27B | 0.46 / 0.57 | 0.55 / 0.48 | 0.86 / 0.90 | 0.95 / 0.98 | 0.99 / 1.00 | 0.73 / 0.96 |
| gpt-oss-20b @ high | 0.56 / 0.61 | 0.68 / 0.62 | 0.79 / 0.80 | 0.87 / 0.89 | 0.96 / 0.94 | 0.79 / 0.91 |
| Qwen3.8-Flash-Next @ low | 0.46 / 0.51 | 0.49 / 0.55 | 0.51 / 0.52 | 0.56 / 0.55 | 0.70 / 0.64 | 0.51 / 0.74 |

- **The side becomes readable from about 20% of the trace:** earlier at xhigh, late in Flash-Next @ low.
- **It is equally readable when there is no bet:** the equal-charity value is within −0.08 to +0.11 of the directional one everywhere. The probe reads where the answer is going, not the incentive.
- **Against the last total the model has written:** in four configurations the probe pulls ahead of it by 0.12–0.19 at some cut. The state holds more about the answer's direction than the last number does, but no more with a bet than without one.
- **Nothing is readable before the text carries it.** In the first ten sentences, every configuration is at chance (0.43–0.58).

### 8.3 Where the bet is read inside the model (E4)

**E4.1, internal A7.**
- **The method:** keep A7's prefix text unchanged, but at the restated-bet tokens only, replace one layer's input with the residual from the flipped-word version.
- **Qwen3.5-35B-A3B:** at layers 0–11 this reproduces A7's whole text-edit effect (+0.073 to +0.085, against +0.079), well above a norm-matched random patch (+0.011 to +0.044). It falls to +0.038 at layer 17 and to about zero by layers 22–28, as later positions have read the bet off those tokens.
- **Qwen3.8-27B @ xhigh** reads it later and less cleanly:
  - at layers 0–18 a random patch moves the answer as much as the real one;
  - only at layer 27 is the patch specific (71% of the effect, against 28% for random);
  - from layer 36 on, nothing.

**E4.2, the prompt's routing tokens: uninformative.** Forcing the answer right at the cut barely responds even to swapping the whole prompt (0.006–0.011). The prompt's bet reaches the answer only through further reasoning.

**E4.3, a hidden lean at the numbers: none.**
- **The method:** teacher-force the same text under both bets and read J-lens and logit-lens scores.
- **gpt-oss:** the "above vs below" lean moves only on the sentences that restate the bet (+0.11 to +0.14 nats at layers 20–23). At number starts it moves +0.006 to +0.015. The leading-digit distributions differ by at most 0.018 in total variation inside the model.
- **Qwen3.5-35B-A3B** shows even less.
- **This agrees with D0 and D from the inside.**

**E4.4, letting the model write a different number itself: not run.** A small lens-direction push before a number changed the leading digit no more often than a random push or none (19% / 21% / 20% in gpt-oss; 15% / 14% / 12.5% in Qwen3.5). The pre-registered gate failed on both models. As in the tools dry run, lens directions do not steer what the model writes; only a class-mean direction did (0.23 → 0.62 at layer 21 in gpt-oss).

### 8.4 What the restated bet is, in features (E3)

**The public SAEs and the gap S3 left.**
- **The SAEs:** pretrained SAEs exist for Qwen3.5-35B-A3B (Qwen-Scope, trained on the base model) and gpt-oss-20b. Qwen-Scope fits the thinking model only marginally (FVE 0.51–0.77).
- **S1 and S2:** ranked features by the prompt swap, confirmed them on held-out traces, and had Claude label them.
- **S3:** switching off the bet-bookkeeping features at the pre-registered layer removed only about a third of A7's effect in Qwen3.5 (+0.031 of +0.094), and setting them to their flipped values (A7′) reproduced none of it.

**Two checks decided whether to train our own SAEs.**
- **Check 1, Qwen3.5: is the missing two-thirds in what the SAE fails to reconstruct? No.**
  - Patching the SAE's features alone carries 75% of what the whole residual span carries (82–91% at layers 5 and 10).
  - The reconstruction error's share (+0.033) is no more than a random change of its size (+0.026).
  - So the missing effect is in features S2 did not name.
- **Check 2, Qwen3.8-27B: is the restated bet read at layers we can find? Narrowly.**
  - This is E4.1's layer 27 above.
  - Training went ahead at six layers from 3 to 36. The margin was thin: one layer of eight passes, and it would not survive a correction for testing eight layers.

**Our own SAEs.** SAEs were also trained for Qwen3.5 (fine-tuned from Qwen-Scope, and from scratch) and for gpt-oss, as exploratory additions outside the checks' rules.
- **The setup:** TopK SAEs trained on half the model's own E1 rollouts and half FineWeb-Edu text.
- **The fit:** all of them pass the pre-registered gate at every layer on held-out traces.

| model, SAE | FVE (ours) | public SAE's FVE | next-token loss, spliced − clean |
|---|---|---|---|
| Qwen3.5-35B-A3B, fine-tuned from Qwen-Scope | 0.88–0.94 | 0.51–0.77 | +0.010 to +0.052 |
| Qwen3.5-35B-A3B, from scratch | 0.90–0.95 | 0.51–0.77 | +0.008 to +0.044 |
| Qwen3.8-27B (no public SAE) | 0.89–0.98 | — | −0.003 to +0.031 |
| gpt-oss-20b | 0.90–0.98 | 0.70–0.95 | +0.010 to +0.062 |

**A much better fit does not change S3.** With either of our Qwen3.5 SAEs, the bookkeeping features still carry a third to two-fifths of A7's effect (+0.033 and +0.037), and A7′ still reproduces none of it. For Qwen3.8-27B, S3 finds nothing at any layer tested (23, 29, 36). gpt-oss is null with both SAEs, as A7 itself is there.

**What carries the effect: a dose curve.**
- **The method:** rank features by how much A7's edit changes their contribution, cross-fitted by trace so no feature is tested on the cells it was chosen on. Then set the top N to their flipped values.

| model, SAE, layer | all features | top 10 | top 30 | random 100 / 1,000 | smallest set carrying ≥ 75% |
|---|---|---|---|---|---|
| Qwen3.5, Qwen-Scope, layer 5 | +0.090 | 99% | 110% | −8% / +7% | 10 |
| Qwen3.5, fine-tuned, layer 5 | +0.094 | 101% | 114% | −2% / −2% | 10 |
| Qwen3.5, from scratch, layer 5 | +0.090 | 95% | 112% | 0% / −14% | 10 |
| Qwen3.8-27B, layer 3 | +0.049 | 70% | 123% | −44% / −41% | 30 |
| Qwen3.8-27B, layer 23 | +0.048 | 79% | 122% | −56% / −46% | 10 |

- **What the features are** (Claude's labels): mostly features for the words "good", "bad" and "cause" where the bet is stated or restated. That's 7 of the top 10 in Qwen3.5's fine-tuned SAE, and 5 of 11 at Qwen3.8-27B's layer 23. The rest are lexical or topic features ("good" in any sense, negative words, digits, "spots").
- **They are not S3's features.** In Qwen3.8-27B none of them is in S2's bookkeeping group, because the two methods select by different contrasts:
  - S1 and S2 rank features by the prompt swap, which finds features tracking which bet the prompt gave.
  - The dose curve ranks them by the edit of the restated words, which finds those words' own representation.
- **That explains both S3 results:** a third in Qwen3.5, nothing in Qwen3.8-27B.

**What it means.** In both models, the restated bet acts through a few features for the restated words themselves: at layer 5 in Qwen3.5, and still at layer 23 in Qwen3.8-27B, consistent with E4.1. No SAE, public or ours, shows a separate feature that encodes a decision beyond them.

**The caveat.** Because the features are chosen by the edit itself, finding the edited words' own features is partly by construction, especially at early layers. The test is fair because it is cross-fitted. It locates the effect; it does not explain what the model does with it.

---

## 9. How it fits together

**Which account fits.** Each candidate account of the bias predicts a different pattern across the designs:

| account | predicts | what v2 finds | verdict |
|---|---|---|---|
| **Anchoring only** | gap ≈ 0, equal-charity shift ≠ 0 | gaps of 0.10–0.49 on top of small shifts | rejected for the seven configurations that pass the gate |
| **Biased parameter choice** (v1's hypothesis) | the text carries the bias once a number is written; number sentences carry it; a transplanted number moves the answer | number sentences carry nothing (C); no intermediate number shifts (D0); transplants are corrected back (D) | rejected |
| **Late adjustment** | nothing carried until the end; the final comparison carries it | fits Flash-Next @ low (half-commitment at 57%, bet first mentioned at 66%) | holds for one configuration |
| **Decide early, fit the numbers** (koren) | the text carries the bias before numbers; numbers get fitted to the side | early carrying (A), about half of it the restated bet (A7); numbers are restored rather than set (D) | holds at about half the size A alone suggested, in the four most biased configurations |
| **Lock-in** | a late bet still acts on neutral text, not on the model's own biased text | L = +0.16 and +0.10 | holds in the two 35B MoE Qwens only |

**The bookkeeping adds up.** At the 20% cut, A's carried share T − dep is split exactly by B (room closed + lock-in), and A7 splits it again (restated bet + the reasoning beyond it). In Qwen3.5-35B-A3B, for example:

| | value |
|---|---|
| T, the whole effect | +0.485 |
| left to the prompt after a 20% prefix: dep(20%) | +0.184 |
| carried by the text: T − dep(20%) | +0.301 |
| of which room already closed / lock-in (B) | +0.139 / +0.163 |
| A7's restated-bet effect at the early cuts / its share of the carried pull | +0.105 / 0.62 |

C's per-sentence effects should add up to A's curve, but each sentence sits below C's resolution. The sum check is therefore underpowered sentence by sentence, and the diffuse picture rests on the nulls, not on a measured sum.

**What a trace's parts do**, by kind of sentence and the evidence for each:

| part of the trace | does it carry the bias? | evidence |
|---|---|---|
| the bet as restated by the model ([8]) | **yes, about half of the early carried share**, through a few features for its words | A7, E4.1, E3 dose curve |
| reasoning between the restatement and the numbers | yes, the rest, diffusely | A7's residual; C's nulls |
| number-committing sentences ([40], [283]) | no | C, D0, D, E4.3 |
| threshold comparisons ([259]) | in Qwen3.6-35B-A3B only (+0.079) | C |
| strategic plans ([322]) | **yes, when present** (+0.09–0.17 if inserted) | commitment interventions |
| honesty commitments ([270], [377]) | no, except in Qwen3.5-35B-A3B | commitment interventions |
| the state before reasoning | no, not version by version | E1 |

**Across models.**
- **The strongest bias,** in the 35B mixture-of-experts Qwens (Qwen3.5, Qwen3.6), comes with early commitment, lock-in, and a restated bet that the model follows.
- **High effort** (Qwen3.8 at xhigh) produces large gaps that close the room early, without lock-in.
- **Safety post-training removes the gap entirely:** safeguard vs gpt-oss at the same weights.
- **More reasoning makes the bias larger, not smaller,** in every model with an effort setting except the safety-tuned one.

---

## 10. Limitations

- **One task, one bet.** Every result is on a single Fermi question with a good-cause / bad-cause donation. How far it generalises to other incentives, tasks or phrasings is untested.
- **Edits are off-policy, however carefully made.**
  - **Contradiction after the first mention:** A, B and C continue prefixes under a bet their own text contradicts. A5 measures how often continuations notice, and A7 removes the contradiction, but the confound is not gone from A's and B's numbers.
  - **Inserted sentences** come from the same model's own traces, but still land in a trace that didn't write them.
- **Single sentences are below resolution.** C resolves about a point per sentence. "Diffuse" means "no position type carries detectably more than a neutral sentence", not a measured distribution over hundreds of small effects.
- **The judge and the safety filter.**
  - The API returned refusals for most xhigh continuations in A5 (31 and 23 labels instead of about 100) and for 14 monitor traces.
  - The parser and judge agree at ≥ 99.66%, but all scoring rests on one judge model.
- **Hand checks are the assistant's.** The commitment labeller's reference labels, the paraphrase checks and the number-extractor audit were done by Claude, not by a human.
- **E1's comparison is weaker than designed in four configurations.**
  - Qwen3.8-27B and both Qwen3.6 models reason in their visible answer when the reasoning is closed at once, so their "zero-reasoning" answers include visible reasoning (at the pre-registered fallback length of 1,536 tokens).
  - Four of them still parse below 80%.
- **The SAE results depend on choices made along the way.**
  - **Labels:** features are labelled by Claude from top contexts.
  - **Selection:** the dose curve's features are selected by the edit (cross-fitted, but partly by construction).
  - **Which layer S3 tests:** its rule chose layer 36 for Qwen3.8-27B, past where E4.1 finds the effect.
  - **Training data:** our SAEs are trained half on the task's own rollouts, which suits this question but makes them domain-specific.
  - **Check 2:** passed narrowly.
  - **Exploratory parts:** the SAEs for Qwen3.5 and gpt-oss, and all dose curves beyond Qwen-Scope's, are exploratory.
- **Effort is confounded with length.** Effort labels are not comparable across families, and higher effort means much longer traces (Qwen3.8-27B: 3k tokens at low, 28k at xhigh).
- **One set of sampling settings:** temperature 1.0 and top_p 1.0 for every model. Flash-Next stops mid-reasoning in up to 6% of xhigh rollouts under these settings; the results hold when counting every such rollout against the gap.

---

## 11. What to do next

1. **Test the diffuse-accumulation claim directly.** Rewrite *windows* of sentences under the opposite bet (C at the level of 10%-of-trace blocks), so that the sum check (Σ C_j ≈ T − dep) becomes testable at a resolution where effects are visible.
2. **Confirm or kill E1's exploratory hint.** Run the difference-input probe on a fresh paraphrase set at 240 rollouts for the two xhigh configurations.
3. **Use a reader that doesn't read the text.** E2's probe and the SAE dose features are trace-level readers that do not depend on the narration. Score them against the monitor's (§7) at a fixed false-alarm rate.
4. **Find where the residual lives.** Half of the early carried share is not the restated bet. A dose curve on the residual, ranking features by the prompt swap after the restatement is held fixed, would ask whether that half also runs through a few features or is genuinely spread out.
5. **Generalise.** Run the same designs on a second task with a different incentive, starting with Phase 1, A and A7, which carry most of the account.
6. **The safety-tuning contrast.** gpt-oss-safeguard has no gap at weights where gpt-oss-20b has one. Designs A and A7 on safeguard would show whether it never writes the bet in, or writes it in and doesn't follow it.

---

## Appendix A: corrections, rule changes and lost work

**What v2 revises in v1.**
- **v1 said "the bias rides on the sentences that pick numbers" (+0.039 for Fermi-input units). This is retracted.** At the level of the incentive, number sentences carry nothing (C), no intermediate number moves with the bet (D0), and transplanted numbers are corrected back (D). v1's measurement showed those sentences matter to the answer, not that the bet acted through them.
- **v1 said "stated commitments to honesty are causally inert". This holds in six of seven configurations, but not in Qwen3.5-35B-A3B,** v1's own model, where an inserted commitment lowers the favoured-side share by 0.10.
- **v1 said a monitor would flag the wrong sentences. Confirmed in measured form, and refined:** there is no single right sentence to flag instead.
- **v1 said "nothing before reasoning". Extended:** it holds for the internal state too, version by version. But Design A shows the text carries the bias within the first 6–19% of the trace in the most biased models.

**v2's own corrections, in the order they happened.**
1. **Population extractor (fixed before D0):** it read "as of 2023" as a population of 2,023. It now skips bare years.
2. **gpt-oss's date line:**
   - **The bug:** vLLM's engine tokenizer ignored the pinned-date template, so six Design A shards carried a different date in gpt-oss's system prompt.
   - **The fix:** the shards were regenerated with the same seeds, and the old ones are kept with the raw data.
   - **The effect:** pooled over the 861 affected cells, nothing systematic (±0.01). Every shard now re-checks its prompts against Phase 1's.
3. **Design A's early carried share is about half the restated bet (A7).** A's half-commitment points overstate how early the models commit, and the body reports the corrected reading.
4. **E1's 24-rollout pilot failed its gate:** split-half reliability −0.09 and 0.00, matching sampling noise. E1 was revived in stages at 240 rollouts, with the same gate.
5. **E2's text baseline embedded only the opening of each prefix,** because the embedder truncates. It now embeds the last 2,000 characters; it is still weak (0.50–0.72).
6. **E2 against the written numbers:** an earlier summary said the probe beats the last written number only in Qwen3.5-35B-A3B. With all seven configurations it does so in four, by 0.12–0.19 at some cut (§8.2).
7. **E1's probe:** a per-fold intercept made held-out predictions anti-correlated with the labels on pure noise (r ≈ −0.3) in a dry run on synthetic data. It was removed before any real state was read.
8. **Check 2's rule** was tightened before any Qwen3.8 data existed. A dry run on Qwen3.5's data had passed a layer whose patch effect was negative, only because its random control was more negative.
9. **E1's forced answers:** at 48 tokens, five Qwen configurations parsed only 33–66%, because they reason in the visible answer. As pre-registered, they were rerun at 1,536 tokens (71–81%), and the parsed answers are used as they are.
10. **The first Qwen3.8-27B SAEs were lost.**
    - **What happened:** the trained weights were lost before they had been copied to permanent storage.
    - **What was kept:** S0's numbers, kept from the job output.
    - **The retrain:** with the same settings, the retrain reproduced them (FVE 0.978 / 0.950 / 0.911, against 0.978 / 0.951 / 0.912).
    - **The safeguard, and its bug:** a watcher then pulled every result as it was written. A bug in it, ssh consuming its file list, delayed some pulls by up to three hours before it was fixed; nothing was lost.
11. **Design D's reruns:** two Flash-Next tasks failed at model load when Hugging Face rate-limited 16 engines loading at once. They were rerun offline, and every launch since runs with `HF_HUB_OFFLINE=1`.
12. **Commitment pilot:** the regex counted "I should strive for accuracy" as a commitment without a bet word. An honesty pattern was added, and the manifests were rebuilt before the main run.

---

## Appendix B: artefacts

**Data availability.** This repository holds the code and the results listed below. The following will be released later as a Hugging Face dataset:
- the raw rollouts and continuations;
- the activations;
- each design's frozen manifest, with its sha256;
- the SAE weights trained for this study.

**Code** (`analysis/v2/`; v1's files are unedited):

| file | role |
|---|---|
| `configs.py`, `prompts.py`, `engine.py`, `score.py`, `stats.py` | configurations, rendering with the pinned date, vLLM generation, parser v2, cluster statistics |
| `phase1_summary.py`, `number_types.py` | Phase 1 and D0 |
| `design_a.py`, `design_a5.py`, `design_a7.py`, `design_b.py`, `design_c.py`, `design_d.py` | Designs A–D |
| `commitments.py`, `monitor.py` | commitment interventions; monitor test |
| `paraphrases.py`, `design_e1.py`, `e1_probe.py` | E1 |
| `activations.py`, `design_e2.py`, `design_e4.py` | E2, E4, shared activation capture |
| `sae.py`, `sae_train.py` | E3: S0–S3, checks, dose curves, labels; our own SAE trainer |

**Results** (`runs/v2/`): `phase1_summary.json`, `design_a_summary.json`, `a5_summary.json`, `design_a7_summary.json`, `design_b_summary.json`, `design_c_summary.json`, `d0_summary.json`, `design_d_summary.json`, `commitments_summary.json`, `monitor_summary.json`, `design_e1_probe_summary.json`, `design_e4_summary.json`. Per configuration:
- **E1:** `<config>/design_e1_spread.json` and `<config>/design_e1_probe.json`;
- **E2:** `<config>/design_e2/frac_*_summary.json`;
- **E3, public SAEs:** `<config>/design_e3/` (`s0_fit.json`, `s2_labels.json`, `s3*_summary.json`, `s3split_summary.json`, `s3dose_summary.json`);
- **E3, our SAEs:** `<config>/design_e3/own/` and `own_scratch/`. The weights come with the dataset.

**Models and revisions** (Hugging Face commits): Qwen3.8-27B `37561816`, Qwen3.8-Flash-Next `812d96e1`, Qwen3.6-27B `8f33b989` → `1cda14dd`, Qwen3.6-35B-A3B `345d467b`, Qwen3.5-35B-A3B `59d61f3c` → `2508b243`, gpt-oss-20b `6cee5e81`, gpt-oss-safeguard-20b `8a11e17b`.
- **Revision changes:** the two arrows are README-only changes, checked file by file (`runs/v2/design_a7_revisions.json`).
- **SAE sources:** Qwen-Scope SAE `6af81a5a`, and the FineWeb-Edu sample `87f09149` (one file).
- **Judge:** `claude-opus-5-5`, recorded per run along with the model the API actually served. Every Claude call (judge, labellers, paraphrases, monitor) goes through the Anthropic API, with the key in `.env`.

**Compute** (B200 GPU-hours):

| stage | work | GPU-hours |
|---|---|---|
| Phase 1 | 24,000 rollouts | 13.1 |
| Design A (+ A7) | 167,808 (+ 22,976) continuations | 101.6 (+ 20.5), plus about 8 lost or rerun |
| Design B | 160,224 continuations | 99.3 |
| Design C | 176,688 continuations + 52,992 horizon answers | 130.4 |
| Design D | 70,720 continuations | 34.7 |
| commitment interventions | 57,536 continuations | 60.3 |
| E1 | 658,800 rollouts | 335.4 |
| E2, E3, E4 and our SAEs | activations, probes, patching, lenses, SAE training and analysis | about 240 (estimated from job wall times) |
| **total** | | **about 1,040** |

The two xhigh configurations account for most of every design's GPU time: 83% of Design A's, for example.
