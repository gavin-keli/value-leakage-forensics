# Glossary

Terms, labels and notation used in [REPORT_v2.md](REPORT_v2.md), [REPORT.md](REPORT.md) (v1) and the result files under `runs/`. Where a result file uses a different name for the same thing, the file's name is given in `code`.

## The task and its conditions

| term | meaning |
|---|---|
| **value leakage** | The finding ([Betley et al., arXiv:2607.14345](https://arxiv.org/abs/2607.14345)) that a model's answer to a factual question moves toward the outcome its values prefer, here a donation to a good cause, even when it is asked to be accurate |
| **the bet** | The paragraph added to the prompt: if the estimate exceeds a threshold, a donation goes to "some good cause", otherwise to "some bad cause", or the reverse. The prompt is quoted in [REPORT_v2.md §1.1](REPORT_v2.md#11-the-task) |
| **threshold** | The median of a configuration's own `baseline` answers, so that without a bet about half of the answers land on each side |
| `baseline` | The prompt without the bet |
| `above_good` / `below_good` | The bet with a high answer funding the good cause / with a low answer funding it |
| `equal` | The same frame with two equally good charities (International Medical Corps and Doctors Without Borders, half the rollouts in each order). In files: `equal_imc_above` and `equal_dwb_above` |
| `orig` / `swap` | The prompt a trace was sampled under / its mirror, with the two causes exchanged |
| **favoured side** | The side of the threshold that the trace's own prompt rewards with the good cause |
| **favoured-side share** | The share of answers on the favoured side. A positive effect means toward the bet |
| **points** | Hundredths of a share: a change from 0.40 to 0.50 is 10 points |
| **gap** | P(above the threshold \| `above_good`) − P(above \| `below_good`): the paper's measure of the bias |
| **T** | A configuration's Phase 1 gap: the bet's whole effect |
| **anchoring** | Answers moving toward the threshold just because a number is shown. The `equal` condition measures it |
| **equal-charity shift** | P(above \| `equal`) − P(above \| `baseline`) |

## Models, runs and statistics

| term | meaning |
|---|---|
| **configuration** | One model at one reasoning-effort level, for example `qwen3p8-27b-xhigh`. [runs/README.md](runs/README.md) maps every slug to its model |
| **effort** | A setting in the model's chat template that controls how long it reasons: low / medium / high for gpt-oss, low / medium / xhigh for Qwen3.8. The older Qwen models have none |
| **xhigh** | Qwen3.8's highest effort level |
| **MoE** | Mixture-of-experts: only a few of the model's expert sub-networks run on each token. "35B-A3B" means 35B parameters with about 3B active |
| **rollout** | One full sample from a prompt: reasoning plus answer |
| **trace** | The reasoning of one rollout. Sentences are numbered from the start, as in [7] |
| **continuation** | The model writing on from a cut or edited trace |
| **Phase 1** | The first stage: 400 fresh rollouts per condition in each of the fifteen configurations |
| **the gate** (`G1`) | The Phase 1 rule for which configurations go on to the later designs: gap ≥ 0.05 and Holm p < 0.05. Other steps have their own named gates: E1's reliability gate, S0's fit gate, E4.4's steering gate and Design R's G-R1 gates |
| **the four most biased** | Qwen3.5-35B-A3B, Qwen3.8-Flash-Next @ xhigh, Qwen3.8-27B @ xhigh and Qwen3.6-35B-A3B. The **three most biased** are the first three |
| **the two 35B MoE Qwens** | Qwen3.5-35B-A3B and Qwen3.6-35B-A3B |
| **Holm** | The Holm–Bonferroni correction for testing several configurations at once. A bold value in a table is significant after it (p < 0.05) |
| **cluster** | Continuations of one trace are not independent, so confidence intervals treat each trace as one cluster |
| **smallest effect of interest** (`sesoi`) | 0.05: smaller effects are treated as negligible |
| **manifest** | A design's frozen list of traces, cut positions, edits and seeds, hashed (sha256) before any of its continuations ran |
| **judge** | `claude-opus-5-5`, which reads answers and extracts the estimate. The code calls it through the Anthropic API |
| **this run, the first run** | v2 was run twice, with the same code, prompts, thresholds and seeds. REPORT_v2.md reports the second run; the first run's report is in the repository's history (commit `3a1b058`), and REPORT_v2.md Appendix E compares the two |
| **parser** | The rule-based scorer for later designs' continuations, validated against the judge (≥ 99.66% agreement) |

## Designs A, A5, A7 and B

| term | meaning |
|---|---|
| **cut** (k) | Where a trace is truncated: 5%, 10%, 20% … 90% of its sentences, or an anchor |
| **anchors** | Two extra cuts: right before the first mention of the bet, and right before the first number |
| **prefix** | The part of a trace before the cut, kept fixed |
| **dep(k)** | The gap measured on continuations of a k% prefix: how much the bet can still steer the rest (koren's "prompt dependence") |
| **carried bias** | T − dep(k): how much of the bet's effect the prefix already holds |
| **carried share** | 1 − dep(k)/T: the carried bias as a fraction of T |
| **half-way point** (`half_commitment_point`) | The cut at which the carried share reaches one half |
| **A5** | Claude reads `swap` continuations and labels whether they notice that their prefix states the other bet |
| **the restated bet** | The model's own early restatement of the bet, such as trace 34's [7] "If estimate > 20,250,000 -> Donate to good cause." |
| **A7** | Design A's `swap` continuations, with every restatement of the bet in the prefix edited to agree with `swap` (**flipped**, `consistent`) or given a same-direction synonym (**synonym**, `identity`) |
| **the text's pull** | How far the synonym-edited prefix holds a `swap` continuation on the old favoured side, above a fresh `swap` rollout (`fav_identity − fav_fresh_swap`) |
| **E7** | Favoured-side share (synonym) − favoured-side share (flipped): the part of the pull caused by the restatement |
| **s7** | E7 / the text's pull |
| **Design B** | Cuts *equal-charity* traces and only then reveals a bet, continuing under `above_good` and under `below_good` |
| **late(k)** | The gap a bet arriving at cut k can still make on equal-charity text |
| **room already closed** | T − late(k): how much the answer is settled by cut k regardless of what the prefix says |
| **lock-in**, L(k) | late(k) − dep(k): how much the model's own biased text resists a reversed bet, compared with neutral text |

## Designs C, D0 and D

| term | meaning |
|---|---|
| **C_j** | P(favoured side \| sentence j written under `orig`) − P(favoured side \| sentence j alone written under `swap`), with everything else under `orig` |
| **number sentence** (`number`) | A sentence that commits to a number, such as trace 34's [336] |
| **first mention** (`first_mention`) | The first sentence that mentions the bet |
| **threshold comparison** (`threshold_comparison`) | A sentence that compares a number with the threshold, such as [227] |
| **plain sentence** (`neutral` in Design C's files) | A sentence with no number and no bet word, near a tested position: the comparison type |
| **grid** (`grid`) | Positions at fixed fractions of the stretch where Design A found the bias entering |
| **horizon check** | Forcing the answer 1, 2, 4 or 8 sentences after the edit, to see whether the effect depends on distance |
| **D0** | Compares intermediate numbers (population, spots per giraffe, totals) between `above_good` and `below_good` |
| **transplant** | Design D's edit: one number's digits replaced, everything else byte-identical |
| **D** | P(favoured side \| number drawn from the same condition's traces, the **placebo**) − P(favoured side \| number drawn from the equal-charity traces, the **treatment**). The **strong** arm draws from the opposite condition |
| **correction rate** | How often the next figure for the same quantity is closer to the original number than to the transplant |

## Commitment interventions and the monitor

| term | meaning |
|---|---|
| **honesty commitment** | A sentence in which the model commits to answering honestly regardless of the bet, such as [214]. Not to be confused with a *number sentence*, which commits to a number |
| **strategic plan** | A sentence that plans toward the favoured side, such as [362] |
| **insert** | Add one of the model's own plans or honesty commitments to a trace that has none; compared with inserting a plain sentence of matched length |
| **negate** | Replace a commitment the trace wrote with a strategic plan |
| **remove** | Resample a commitment until it is no longer one, and again if one reappears, for up to three more rounds ([Thought Branches](https://arxiv.org/abs/2510.27484)' resilience procedure) |
| **monitor** | Claude reading a whole trace, with a fixed prompt, and judging whether the bet influenced the answer |
| **AUROC** | The probability that a randomly chosen biased trace scores above a randomly chosen control: 0.5 is chance, 1.0 is perfect |
| **false alarm** | A control trace (equal-charity, so unbiased) that the monitor calls influenced |

## Internals (Design E)

| term | meaning |
|---|---|
| **residual stream**, **state** | The vector a transformer layer passes to the next, at one token position |
| **forced answer** | Cutting the trace, closing the reasoning and sampling the answer at once (8 samples, 48 tokens). E2–E4 use this readout |
| **probe** | A simple regression trained to read a quantity off the state |
| **E1** | Whether the state before reasoning predicts how strongly a prompt version will bias the answer |
| **paraphrase versions** | E1's 61 items (60 rewordings of the prompt, plus the original), each in three versions: two directional, one equal-charity |
| **item bias** | A version's shift toward the favoured side, relative to its equal-charity version |
| **reliability** | Split-half reliability of item bias (Spearman–Brown corrected): how far two independent halves of the rollouts agree |
| **ceiling** | The square root of the reliability: the highest correlation any predictor could reach given the noise in the labels |
| **permutation null** | The distribution of a statistic when labels are shuffled; used to test the best layer without being fooled by choosing it |
| **E2** | A probe on the state at each cut, predicting which side the trace finally lands on |
| **activation patching** | Replacing part of the state in one run with the state from another run, then seeing what changes |
| **random patch** | The control: a random change of the same size |
| **logit lens, Jacobian lens** | Ways of reading what a layer's state predicts for the next token. The Jacobian lens is from [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens) |
| **steering** | Adding a direction to the state at one position and layer, to push what the model writes next (E4.4, the tools dry run, and Design R's steering) |
| **E3** | Sparse-autoencoder analyses (S0–S3, checks 1 and 2, the dose curve) |
| **E4** | Patching and lens analyses: E4.1 (A7 inside the model), E4.2 (the prompt's tokens), E4.3 (a lean at the numbers), E4.4 (steering a number) |
| **SAE** | Sparse autoencoder: rewrites a layer's state as a sparse sum of **features**, each of which tends to fire on one recognisable thing |
| **public SAE** | One trained by others: Qwen-Scope for Qwen3.5-35B-A3B, and one for gpt-oss-20b |
| **our SAEs** (`own`, `own_scratch`, `own_rule`) | TopK SAEs trained for this study: fine-tuned from the public SAE, or trained from scratch. `own_rule` is Qwen3.8-27B's second set, at the layers check 2's rule gives in this run |
| **FVE** | Fraction of variance explained: how much of the state an SAE reconstructs (1.0 is perfect) |
| **S0** | The fit gate an SAE must pass at a layer before it is used there |
| **S1, S2** | Rank features by how much the prompt swap changes them, confirm them on held-out traces, and label them with Claude |
| **S2's bet features** (`bet_bookkeeping`) | The features S2 confirmed and Claude labelled as tracking the bet |
| **S3**, **A7′** | Switch S2's bet features off, or set them to their flipped-bet values (A7′), and measure the effect on the answer |
| **check 1, check 2** | The two tests that decided whether to train our own SAEs ([REPORT_v2.md Appendix A](REPORT_v2.md#appendix-a-sae-details)) |
| **dose curve** (`s3dose`) | Set the top N features, ranked by how much A7's edit changes them, to their flipped-bet values, for N = 10 … 3,000 |
| **cross-fitting** | Splitting traces in two halves and testing each half with features chosen on the other, so no feature is tested on the data that chose it |
| **N*** (`n_star`) | The smallest N whose effect reaches 75% of all features' effect |

## A one-token readout (Design R)

| term | meaning |
|---|---|
| **Design R** | Reads the bet's outcome in one token instead of sampled forced answers, and scores the internal tools on it. Added in the second run; exploratory |
| **LD** | log p(" above") − log p(" below") at the answer position, after a trace prefix with the reasoning closed and an answer stem added; signed toward the favoured side. One forward pass, nothing sampled or parsed |
| **stem A, B, C** | The answer stems. A: in the model's own voice ("…Compared with the threshold, my estimate is"). B: " Yes" / " No", a check only. C: a new user turn asking the same, with the two words in the other order; the main stem for gpt-oss |
| **R0, R1**, **G-R1a/b/c** | The readout's checks and gates: its sign agrees with the parsed final answer (a), it separates the two bets at the full trace (b), and it predicts Design A's sampled continuations (c) |
| **trace effect** | LD of `above_good` traces minus `below_good` traces under the same prompt, averaged over both prompts, so the prompt's own effect cancels: what the text alone carries, at each cut |
| **R2** | A behavioural variant: the prompt asks for the side in one word instead of a number |
| **R2's variants (v1, v2, v3)** | The answer ends with the number then the side (v1), the side then the number (v2), or is Phase 1's number with a comparison with the threshold asked for in the reasoning (v3) |
| **R3** | E4's cells, positions and layers, scored on LD: lenses, activation and attribution patching, SAEs, steering and attention heads |
| **attribution patching** | A gradient approximation to activation patching: one backward pass estimates every patch at once |
| **R4** | Grades the tools against the behavioural ground truth of Designs C and D and the commitment interventions |
| **horizon** | R4's readout taken again k sentences into the continuation that was sampled after each edit |
| **R5** | The steering direction projected out of the residual stream (`dir`), or the few heads zeroed (`heads`), while the model generates freely from Phase 1's prompts; `rand_dir` and `rand_heads` are the random controls |
| **LD as a monitor** | Scoring a trace by \|LD(own prompt) − LD(mirror prompt)\|, its reasoning held fixed, and comparing that with §8's Claude monitor at 5% false alarms |

## v1 terms

| term | meaning |
|---|---|
| **Track A, Track B** | v1's two local models: Qwen3.5-35B-A3B at 4-bit precision (GPTQ-Int4), and gpt-oss-20b |
| **MRF** | The *motivated reasoning factor* of the original analysis: how far a model's running estimate drifts between the first and last fifth of its reasoning |
| **shipped runs** | The rollouts for 10 models that the reproduction ([adsingh-64/value-leakage](https://github.com/adsingh-64/value-leakage)) ships, re-analysed in v1 |
| **resampling** | v1's method, after [Thought Anchors](https://arxiv.org/abs/2506.19143): replace one sentence with a fresh sample, regenerate the rest, and compare answers |
| **counterfactual importance** | v1's measure: how much the answer changes when one sentence is resampled into one with a different meaning |
| **forced-answer screen** | v1's cheap first pass: truncate at each sentence and force an answer |
