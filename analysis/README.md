# `analysis/`: v1's scripts

The 45 scripts behind [REPORT.md](../REPORT.md) (v1). v2's scripts are in [`v2/`](v2/README.md).

- **How to run them:** [RUNBOOK.md](../RUNBOOK.md) gives each experiment's exact command, in dependency order, and the check that recomputes a committed result.
- **Environment:** run from the repository root, with `pip install -r requirements.txt`.
- **Load-bearing scripts:** marked ★. A claim in REPORT.md rests on their output; the rest are planners, merge utilities, checks and inspection helpers.

## Sampling, prompts and judging

| script | what it does |
|---|---|
| ★ `local_gen.py` | local vLLM sampling, writing the reproduction's run-dir format, with the raw reasoning split out per model family |
| `run_conditions.py` | samples both bet conditions in one model load |
| `judge_and_threshold.py` | judges a run directory with the reproduction's own judges, and sets the threshold |
| `capture_test.py` | checks that the reasoning section can be captured offline with our own splitter |
| `show_prompt.py`, `show_full_prompts.py`, `raw_dump.py` | print the exact rendered prompts and raw decodes |
| `effort_probe.py`, `qwen_thinking_probe.py` | what a reasoning-effort setting changes in the prompt; what Qwen3.5 exposes instead |

## Segmentation and position plans

| script | what it does |
|---|---|
| ★ `segment.py` | splits a trace into sentence units with character offsets and tags; aborts if the offsets do not round-trip |
| `plan_positions.py` | freezes the resampling position plan before any result is inspected |
| `plan_exhaustive.py`, `plan_disavowal.py`, `plan_diff.py`, `trim_plan.py` | exhaustive, targeted, incremental and budget-trimmed plans |
| `trace_costs.py` | how expensive each candidate trace is to resample |
| `positions_*.json` | the frozen plans; a-priori and exploratory ledgers are kept separate |

## The two instruments

| script | what it does |
|---|---|
| `forced_answer.py` | the forced answer before any reasoning (the "tilt before reasoning" check) |
| ★ `screen.py` | the forced-answer screen across truncation positions |
| `analyze_screen.py` | analyses the screen and nominates positions |
| ★ `resample.py` | counterfactual importance after [Thought Anchors](https://arxiv.org/abs/2506.19143): resample one unit and regenerate everything after it |
| `analyze_counterfactual.py` | distributions by tag and position, and the disavowal comparison |
| `merge_counterfactual.py`, `merge_all.py` | merge result files and their position plans |
| ★ `horizon_curve.py` | how counterfactual importance depends on the reasoning remaining after the cut |

## Disavowals and reasoning effort

| script | what it does |
|---|---|
| `disavowal_counts.py` | how much disavowal material each model has, per condition |
| ★ `disavowal_test.py` | disavowal units against matched neighbouring controls |
| ★ `effort_experiment.py` | what changes in gpt-oss's behaviour when its reasoning effort changes |
| ★ `effort_mechanism.py` | what `Reasoning: low` and `high` do at a matched context |

## Re-analysis of the shipped runs, and checks

| script | what it does |
|---|---|
| ★ `forensics.py` | MRF with bootstrap intervals and label-permutation tests, for every run (`forensics.json`) |
| ★ `fingerprints.py` | whether the resampling result leaves a signature in the shipped runs (`fingerprints.json`) |
| ★ `retry_nulls.py` | re-judges rollouts whose trajectory came back null, and reports recovery |
| `null_rates.py`, `verify_judge.py`, `diagnose_rows.py` | judge null rates, completed judge calls, and offline row diagnosis |
| ★ `validate_parser.py` | the regex answer parser against the Claude estimate judge (`parser_validation.json`) |
| `check_k1.py`, `check_qwen_k1.py` | whether two forced-answer medians are real outputs or parse artefacts |
| `verify_table.py` | recomputes REPORT.md's §1 model table from the artefacts |
| `cost_estimate.py`, `cost_new_runs.py` | API cost estimates from measured sizes |

## Inspection helpers

| script | what it does |
|---|---|
| `compare_registers.py` | how each model handles the first time it engages the bet |
| `example_dump.py`, `show_units.py` | one rollout as sentences; how a model talks about the incentive |
| `show_judge.py` | exactly what the judge is given and returns, for one rollout |
| `show_detail.py` | one model's row of `forensics.json`, printed in full |

## Outputs kept here

`forensics.json`, `fingerprints.json`, `horizon_curve.json` and `parser_validation.json`, plus `pre_retry/`: the shipped runs' metrics before the judge repair. [REPORT.md Appendix B](../REPORT.md) maps each to its section.
