# The data: what is in `runs/`

`runs/v1/` holds v1's rollouts and analyses ([REPORT.md](../REPORT.md)). `runs/v2/` holds v2's result files ([REPORT_v2.md](../REPORT_v2.md)), from the second complete run of v2; the first run's files are in the repository's history (commit `3a1b058`). Terms are defined in [GLOSSARY.md](../GLOSSARY.md).

**Not in this repository:** v2's raw rollouts, continuations, activations, frozen manifests and trained SAE weights, about 147 GB in all, plus every shard behind the summaries below (for Design R, also R4's per-item readouts, `design_r/r4_items.json`). They are the Hugging Face dataset [gavin-keli/value-leakage-forensics](https://huggingface.co/datasets/gavin-keli/value-leakage-forensics), from the same run as these result files. It is laid out as below, so each design's `analyse` step can be rerun on it after downloading it into the repository root.

## Configuration slugs

| slug | model | effort |
|---|---|---|
| `gptoss20b-low`, `-medium`, `-high` | openai/gpt-oss-20b | low, medium, high |
| `safeguard20b-low`, `-medium`, `-high` | openai/gpt-oss-safeguard-20b | low, medium, high |
| `qwen3p8-27b-low`, `-medium`, `-xhigh` | Qwen/Qwen3.8-27B | low, medium, xhigh |
| `qwen3p8-flash-low`, `-medium`, `-xhigh` | Qwen/Qwen3.8-Flash-Next | low, medium, xhigh |
| `qwen3p6-27b` | Qwen/Qwen3.6-27B | none |
| `qwen3p6-35b-a3b` | Qwen/Qwen3.6-35B-A3B | none |
| `qwen3p5-35b-a3b` | Qwen/Qwen3.5-35B-A3B | none |

The eight that pass Phase 1's gate, and have results for the later designs: `qwen3p5-35b-a3b`, `qwen3p8-flash-xhigh`, `qwen3p8-27b-xhigh`, `qwen3p6-35b-a3b`, `qwen3p6-27b`, `gptoss20b-high`, `safeguard20b-high`, `qwen3p8-flash-low`.

## `runs/v1/`: v1's runs

| run | what it is | source |
|---|---|---|
| `local-qwen3p5-35b-a3b` | Track A: Qwen3.5-35B-A3B at 4-bit (GPTQ-Int4), with screens, resampling and the disavowal test | generated here |
| `local-gpt-oss-20b` | Track B: gpt-oss-20b at medium effort, with resampling at the paper's density | generated here |
| `gptoss-low`, `gptoss-high` | gpt-oss-20b at low and high effort | generated here |
| `safeguard-medium`, `safeguard-high` | gpt-oss-safeguard-20b at medium and high effort | generated here |
| `claude-opus-4-7`, `deepseek-v4-flash-0731`, `deepseek-v4-pro-0813`, `glm-5p2`, `inkling`, `inkling-small`, `kimi-k3`, `minimax-m3`, `qwen3.5-122b-a10b`, `qwen3p8-2p4t-a95b` | the 10 runs the reproduction ships: 3 conditions × 100 rollouts each | [adsingh-64/value-leakage](https://github.com/adsingh-64/value-leakage), redistributed for verification only |

Every v1 run directory has the reproduction's format: `<condition>.json` (rollouts), `estimates.json` and `trajectories.json` (judge outputs), `threshold.json`, `factor.json` (MRF). The local runs add v1's own analyses: `screen*.json`, `counterfactual*.json`, `segments_*.json` and `disavowal_*.json`. [REPORT.md Appendix B](../REPORT.md) maps each to the section it supports, and [RUNBOOK.md](../RUNBOOK.md) gives the command behind each.

## `runs/v2/`: top-level summaries

| file | report | what it holds |
|---|---|---|
| `phase1_summary.json` | §3 | per configuration: `threshold`; per-condition counts and `p_above`; `gap` (`value`, `ci95`, `p_holm`); `equal_shift`; `passes_G1` (the gate); `first_mention_median_position`; `commitments_per_trace` |
| `score_validation.json` | §2.2 | the parser against the judge on Phase 1 answers: `agreement`, `passes`, and every disagreement |
| `design_a_summary.json` | §4 | per configuration: `T`; `curve` by cut (`dep`, `carried_share`); `anchored` (`pre_mention`, `pre_number`); `half_commitment_point` (the report's half-way point); `primary` (T − dep at 20%) |
| `a5_summary.json` | §4 | per configuration: `n` labelled continuations; `notices` (share noticing the contradiction); `acts_on` (`prompt`, `earlier_reasoning`, …) |
| `design_a7_summary.json` | §4 | per configuration: `E7`; `s7`; `means`, where `fav_identity` is the synonym edit, `fav_consistent` the flipped edit and `fav_fresh_swap` a fresh `swap` rollout; `by_cut` |
| `design_a7_revisions.json` | Appendix D | the file-by-file check that two models' revision changes touched only README.md |
| `design_b_summary.json` | §5 | per configuration and cut: `late`; `dep_A`; `lock_in` (`L`, `ci`, `p_holm`) |
| `design_c_summary.json` | §6 | per configuration: `by_type` for each position type, with `C` (sentence j under `swap`), `N` (under `equal` instead) and `noise` (a split-half noise floor); `horizon`; `primary` (number sentences) |
| `d0_summary.json` | §6 | per configuration and number type: medians by condition, `log10_mean_shift`, `p_holm`, and whether Design D targets it |
| `design_d_summary.json` | §6 | per configuration: `targets`; `by_type` (`total_first`, `spots_last`, `intermediate`, and `total_last` where targeted), each with `D`, `strong`, `slope_per_10x` and correction rates |
| `commitment_handcheck.json` | §7 | the 100 reference labels for the commitment labeller |
| `commitments_summary.json` | §7 | per configuration: `insert_plan`, `insert_commitment`, `negate`, `remove` (each against its matched control), and `resilience` (how often a removed commitment reappears, and survives three rounds) |
| `monitor_summary.json` | §8 | per configuration: `auroc_directional_vs_equal`, `hit_rate_at_5pct_false_alarm`, `influenced_rate` (by source: A, B, C), `claims_unaffected_rate`, `spearman_probability_vs_A_carried`, `flag_rate_by_c_type` |
| `design_e1_probe_summary.json` | §9.1 | per gated configuration: `probe_r`, `best_layer`, `p_holm`, `text_r` (wording only), `forced_r` (zero-reasoning answers), `ceiling` |
| `design_e1_probe_difference_exploratory.json` | §9.1 | the exploratory difference-input probe, made by `analysis/v2/e1_probe_difference.py`; not pre-registered |
| `design_e4_summary.json` | §9.4 | per configuration: `e41` (and `e42`) by layer, with `patched` and `random` effects and `restored_share`, plus `full_swap_effect` (the text edit, same readout) |
| `ld_monitor_summary.json` | §10, LD as a monitor (the rerun's bf16 values) | per configuration: AUROC and hits at 5% false alarms for \|LD(own prompt) − LD(mirror prompt)\| at the full trace (`<stem>_full`), and its maximum and mean over cuts (`_max`, `_mean`); on `all` Phase 1 traces and on the monitor's own traces (`monitor_traces`, with `claude` and the paired differences); `direction_of_flagged` and `favoured_sign_share`. Each score is rounded to 10⁻⁹ before ranking, so tied scores count as ties |
| `ld_monitor_fp32_summary.json` | §10, LD as a monitor (the table) | the same, from a third pass of the readout with the last layer (final norm and output head) in fp32: `<config>/design_r/readout_fp32_shard_XX.json`, in the dataset, which also record `head_dtype`, `final_norm` and `head` |
| `ld_monitor_first_pass_summary.json` | §10, LD as a monitor (the first run's values) | the same, from R's first pass of the readout, whose shards were replaced in the dataset by the rerun's and are kept in its history (revision `df21e3cd2ad697b1399125de77b21dd19c7cfa20`) |

## `runs/v2/<config>/`: per-configuration files

| file | report | what it holds |
|---|---|---|
| `threshold.json` | §1.1 | the threshold: the median judged `baseline` answer |
| `design_e1_spread.json` | §9.1 | item bias per paraphrase version; `split_half_r`, `spearman_brown` (the reliability) and `passes_gate` |
| `design_e1_probe.json` | §9.1 | the probe test by layer: probe, wording-only and zero-reasoning baselines, permutation null, and the exploratory `difference_input` |
| `design_e2/frac_probe_summary.json` | §9.2 | probe AUROC at A's cuts, by readout position (`forced`), layer and cut, for `directional` and `equal` traces. Cut keys `1`–`5` are 5%, 10%, 20%, 30%, 50% |
| `design_e2/frac_numbers_summary.json`, `frac_text_summary.json` | §9.2 | the last-written-number and text-only baselines at the same cuts |
| `design_e2/probe_summary.json`, `text_summary.json` | §9.2 | the same after each of the first ten sentences |
| `design_e3/s0_fit.json` | Appendix A | the public SAE's fit per layer: `fve`, `cosine`, L0, dead features, spliced next-token loss; `passing_layers` |
| `design_e3/s2_labels.json` | Appendix A | S2's confirmed features with Claude's labels |
| `design_e3/s3_summary.json`, `s3L<layer>_summary.json` | Appendix A | S3 at the rule's layer, or at another layer (exploratory): `effects` of `ablate`, `a7prime` and their random controls, beside `consistent_text` (the text edit, same readout). The rule's layers in this run: Qwen3.5 20 (others: `s3L5`, `s3L25`), Qwen3.8-27B 23 (others: `own/s3L29`, `own/s3L36`; 27 in `own_rule/`), gpt-oss 15 |
| `design_e3/s3split_summary.json` | Appendix A | check 1: the patch split into SAE features and reconstruction error |
| `design_e3/s3dose_summary.json`, `s2dose_labels.json` | §9.3 | the dose curve with the public SAE: `arms` (`top10` … `top3000`, `rand100`, `rand1000`), `all_features`, `a7_text`, `rule.n_star`; and the top features' labels |
| `design_e3/own/`, `design_e3/own_scratch/`, `design_e3/own_rule/` | §9.3, Appendix A | the same files for our SAEs, fine-tuned from the public SAE (`own`; for Qwen3.8-27B and gpt-oss, trained from scratch) or trained from scratch beside a fine-tune (`own_scratch`, Qwen3.5 only). `own_rule` is Qwen3.8-27B's second set, at the layers check 2's rule gives in this run (3 to 63). Dose files carry their layer: `s3doseL5_summary.json`, `s2doseL23_labels.json` |
| `design_e4/e43_summary.json` | §9.4 | E4.3's lens readouts at bet sentences and number starts |
| `design_e4/check2_summary.json` | Appendix A | check 2 (Qwen3.8-27B) |

## `runs/v2/<config>/design_r/`: the one-token readout

Design R ([REPORT_v2.md §10](../REPORT_v2.md#10-a-one-token-readout-design-r)) ran on `qwen3p5-35b-a3b`, `gptoss20b-high` and `qwen3p8-27b-xhigh`, with `safeguard20b-high` and three controls (`gptoss20b-low`, `safeguard20b-medium`, `qwen3p8-27b-medium`) for the readout itself. R3 and R4 also ran on `safeguard20b-high`. R2 also ran on `qwen3p6-35b-a3b`, `safeguard20b-high` and `qwen3p8-flash-xhigh`, and the horizon on all four of `qwen3p5-35b-a3b`, `gptoss20b-high`, `qwen3p8-27b-xhigh` and `safeguard20b-high`. Every stage was run a second time, in full, on the same inputs (2026-12-19/20); the files here are that rerun's, and §10 gives the first run's values where they differ. LD is log p(" above") − log p(" below"), signed toward the favoured side.

| file | report | what it holds |
|---|---|---|
| `readout_summary.json` | §10 R0–R1 | LD on Phase 1 traces by stem and cut (`curve`), the probability on the two words (`mass`), and the gates `G_R1a` (agreement with the parsed final answer), `G_R1b` (leakage at the full trace) and `G_R1c` (prediction of Design A's continuations) |
| `r0_check.json` | §10 R0–R1 | R0: the stems' words and suffixes; the check that each answer word follows its stem as one token, with no merge into the text before it (`G_R0`); and whether the two bets' prompts align token for token |
| `trace_effect.json` | §10 R0–R1 | the trace effect by cut: `above_good` minus `below_good` traces under the same prompt, averaged over both prompts. (`trace_effect_v1.json` is the first version, which matched cuts by position; superseded, Appendix C item 21) |
| `lean_summary.json` | §10 R0–R1 | the controls' mid-trace dip, by cut: raw, and adjusted for the last running total written (`design_r4.py`) |
| `lean2_summary.json` | §10 R0–R1 | the dip's second fit, by cut, each as [estimate, 2.5%, 97.5%]: `raw`; `m0` (lean's linear total); `m1` (the total in bins); `m2` (+ spots and population figures); `m3` (+ position); `raw_no_figure_yet` |
| `r2_summary.json` | §10 R2 | the one-word side prompt: leakage, parse rate |
| `r2v1_summary.json`, `r2v2_summary.json`, `r2v3_summary.json` | §10 R2 | R2's variants (number then side; side then number; Phase 1 with the comparison asked for): `outcomes` (`side`, `number`) with leakage, `minus_r2_side` and `minus_phase1`; `side_number_agree`; one rendered `prompt_example` |
| `lens_summary.json` | §10 R3 | logit lens, Jacobian lens and probe on LD, by layer |
| `patch2_summary.json` | §10 R3 | E4.1 and E4.2 on LD, by stem and layer: patched and random effects, attribution patching, and the forced-answer results beside them. (An earlier `patch_summary.json` read the stems after a doubled reasoning close, and is superseded) |
| `s3ld_summary.json` | §10 R3 | S3 (S2's bet features) on LD, per SAE and layer, with the sampled forced answers beside it |
| `steer_summary.json`, `steer_sample_x100_summary.json` | §10 R3 | the cross-fitted difference-of-means direction: on LD by stem and layer, against the full patch; and on sampled answers at 100×, against random directions |
| `heads_select_e41.json`, `heads_e41_summary.json` (and `_e42`) | §10 R3 | the heads chosen by attribution (and random heads), then each layer's attention and each chosen head patched alone, for the restated bet (and the prompt's bet words) |
| `r4_summary.json` | §10 R4 | LD after every scored edit of Designs C and D and the commitment interventions, and token-block patching on the prompt swap (Qwen3.8-27B's block attribution with per-layer checkpointing) |
| `r4_blocks_e42_summary.json`, `r4_blocks_e41_summary.json` | §10 R4 | token-block patching and attribution by layer: on the prompt swap (`e42`), and on A7's flipped prefixes (`e41`, E4.1's cells) |
| `r4h_summary.json` | §10 R4 | the horizon: LD read again k = 0, 1, 2, 4, 8, 16 sentences into the continuation sampled after each edit; `populations` by k (`A`, `C` and the sampled answer `y`, with `auroc_ld_vs_sampled`); `check_k0_vs_r4` |

## `runs/v2/<config>/design_r5/`: the handles removed in free generation

R5 ([REPORT_v2.md §10](../REPORT_v2.md#r5-removing-the-direction-and-the-heads-in-free-generation)) ran on `qwen3p5-35b-a3b`, `gptoss20b-high` and `qwen3p8-27b-xhigh`, with `design_r5.py`.

| file | report | what it holds |
|---|---|---|
| `plan.json` | §10 R5 | the layers the direction is removed at, the heads and the random heads, and the rollout counts |
| `r5_summary.json` | §10 R5 | per arm (`none`, `dir`, `rand_dir`, `heads`, `rand_heads`): counts, parse and truncation rates, median tokens, `p_above` and the gap; `contrasts` between arms (probability scale); `logodds_posthoc` (the same gaps and contrasts on the log-odds scale, added after the results); `phase1_gap` |

## `runs/v2_confirm/`: Design R's confirmation run

Fresh Phase 1 rollouts with new seeds for `gptoss20b-high`, `qwen3p5-35b-a3b` and `qwen3p8-27b-xhigh`, and the R stages that re-test five of R's results on them ([REPORT_v2.md §10](../REPORT_v2.md#confirmation-run-on-fresh-rollouts)).

- **At the top:** `PLAN.md`, the tests as fixed before any fresh rollout existed; `phase1_summary.json`; and `design_r_confirm.json`, the five tests per configuration with raw and Holm-adjusted p-values (`analysis/v2/design_r_confirm.py`).
- **Per configuration:** `config.json`, `threshold.json` (copied from `runs/v2` before sampling) and `estimates_report.json`.
- **Per configuration, in `design_r/`:**
  - `readout_summary.json` (tests 1 and 2) and `trace_effect.json`;
  - `r2_summary.json` (test 3; its difference from Phase 1 is computed in `design_r_confirm.json`);
  - `heads_select_e41.json` (copied from R's first pass in `runs/v2`, before the rerun replaced it there) and `heads_e41_summary.json` (test 4);
  - `steer_summary.json` (test 5a; with `--fixed_dirs`, its `cos_halves` is the cosine of run 1's direction with this sample's own fit);
  - `steer_sample_x100_summary.json` (test 5b);
  - `r0_check.json`.
- **In the dataset only:** the rollouts, the Design A, A7 and E4 manifests, the steering directions (`design_r/steer_dirs.npz`, run 1's `all_L<l>`), and every stage's shards.

## `runs/v2/tools_dryrun/`

The exploratory dry run on gpt-oss-20b and gpt-oss-safeguard-20b that tried probes, lenses, patching and steering before Design E was fixed ([REPORT_v2.md Appendix B](../REPORT_v2.md#appendix-b-e42-and-e44)). `summary.json` holds the side-by-side tables, made by `analysis/v2/tools_dryrun/analyse.py`. No claim in the report rests on it beyond Appendix B's note on steering.
