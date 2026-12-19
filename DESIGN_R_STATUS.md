# Design R: status and what is left to run (2026-12-19)

Design R and its follow-ups are described in [REPORT_v2.md §10](REPORT_v2.md#10-a-one-token-readout-design-r). This note records what has run, what has raw data but no analysis yet, and what has not run, so the work can be resumed. Raw outputs are in the Hugging Face dataset [gavin-keli/value-leakage-forensics](https://huggingface.co/datasets/gavin-keli/value-leakage-forensics), laid out as `runs/`; summaries are in this repository. Everything here is exploratory.

## Done and in the report

- **R0–R4** on Qwen3.5-35B-A3B, gpt-oss-20b @ high and Qwen3.8-27B @ xhigh; R0–R1 also on gpt-oss-safeguard-20b @ high and the three controls.
- **R2** on six configurations, and **R2's variants** v1–v3 on the three configurations of R3–R5.
- **The horizon** on Qwen3.8-27B @ xhigh.
- **R5** on the three configurations (`runs/v2/<config>/design_r5/`).
- **LD as a monitor** (`runs/v2/ld_monitor_summary.json`) and **the dip's second fit** (`design_r/lean2_summary.json`).
- **Attribution with activation checkpointing** for Qwen3.8-27B's heads, on all 103 cells (`heads_attr_e41_ckpt_shard_00`–`03`, in the dataset). The heads patched in R3 were selected on the 32 cells the first pass fitted; the two rankings share the top two heads and 25 of the top 32, so the selection was not redone.

## Raw data only, not yet analysed

- **gpt-oss-safeguard-20b @ high, R3** (2026-12-19): steering (`steer_shard_00`–`03`, `steer_dirs.npz`), head attribution and head patching on E4.1 cells (`heads_attr_e41_shard_00`–`03`, `heads_patch_e41_shard_00`–`03`), patching on E4.1 cells (`patch2_e41_shard_00`–`01`) and the sampled steering check at layers 12 and 15 (`steer_sample_x100_shard_00`–`06`). Summaries are in this repository (`steer_summary.json`, `heads_select_e41.json`, `heads_e41_summary.json`, `steer_sample_x100_summary.json`) but are not yet in the report. As in gpt-oss-20b, a few heads of layer 17 carry much of the restated bet (17.34 and 17.35 each about 35% of the full swap on stem A). The sampled check is uninformative: the text edit itself does not move safeguard's sampled answers significantly (+0.029 [−0.014, +0.072]).
- **gpt-oss-safeguard-20b @ high, R4 edits** (`r4_edits_shard_00`). Its analysis (`design_r4.py analyse`) waits for the token blocks.

## Not run yet

**1. The confirmation run** (`runs/v2_confirm/`). Fresh Phase 1 rollouts, thresholds, the Design A, A7 and E4 manifests, the head selections and the steering directions are in place (the rollouts and manifests in the dataset). Every R stage on them remains, with `--runs_root runs/v2_confirm` throughout:

| stage | Qwen3.8-27B @ xhigh | Qwen3.5-35B-A3B | gpt-oss-20b @ high |
|---|---|---|---|
| `design_r.py readout` (R1) | shards 0–11 of 12 | 0–11 of 12 | 0–6 of 7 |
| `design_r.py r2_sample --seed_base 20261218` (R2) | shards 1–5 of 6 (shard 0 is done) | one job | one job |
| `design_r.py heads --part e41 --stage attr` | 0–3 of 4 | 0–3 of 4 | 0–3 of 4 |
| `design_r.py heads --part e41 --stage patch` | 0–3 of 4 | 0–3 of 4 | 0–3 of 4 |
| `design_r.py steer --fixed_dirs` | 0–7 of 8 | 0–7 of 8 | 0–6 of 7 |
| `design_r.py steer_sample --layers <l,l>` | `32,40`, 0–7 of 8 | `20,25`, 0–6 of 7 | `12,15`, 0–6 of 7 |

The heads' patch stage reads `design_r/heads_select_e41.json`, which is copied from `runs/v2`, so it does not wait for the attribution. `readout` resumes from its `.partial.json` file if one exists. After the GPU stages, on CPU: `r2_score`/`r2_analyse`, `analyse`, `trace_effect`, `analyse_heads`, `analyse_steer` and `analyse_steer_sample`, each with `--runs_root runs/v2_confirm`. The tests are those listed under "The plan" in §10's confirmation-run subsection.

**2. R3 and R4 on gpt-oss-safeguard-20b @ high.** R0–R2 are done, and R3's steering, heads and E4.1 patching have raw data (above). Left: `design_r.py patch --part e42` (shards 0–6 of 7), `design_r4.py blocks` (0–1 of 2) and the horizon edits (`design_r4.py edits --items r4h_items.json --out_prefix r4h_edits --sort_jobs`, one shard). These were running when this note was written and are not in the dataset; rerun them if their outputs are not recovered. Then `analyse_patch`, `design_r4.py analyse` and `analyse_horizon`.

**3. Token-block patching on A7's flipped prefixes (E4.1 cells)**, with per-layer checkpointing: `design_r4.py blocks --part e41 --ckpt` on Qwen3.8-27B @ xhigh (shards 0–3 of 4), Qwen3.5-35B-A3B (0–3 of 4) and gpt-oss-20b @ high (0–1 of 2); then `analyse_blocks --part e41`. And Qwen3.8-27B's E4.2 block attribution, which ran out of memory before: `design_r4.py blocks --config qwen3p8-27b-xhigh --ckpt --attr_only` (0–3 of 4), then `analyse_blocks --part e42`.

**4. The rest of the horizon:** `design_r4.py edits --items r4h_items.json --out_prefix r4h_edits --sort_jobs` on Qwen3.5-35B-A3B, shard 1 of 2 (shard 0 is in the dataset), and on gpt-oss-20b @ high, shard 0 of 1 (running when this note was written, not in the dataset); then `analyse_horizon` for each.

## How to resume

The GPU steps use the `vl-gpu` environment ([REPRODUCE_v2.md](REPRODUCE_v2.md)) and the pinned model revisions (`analysis/v2/download_pinned.py`). Download the dataset into the repository root so that each step finds its inputs under `runs/`, then run the stages above, one GPU per job. The order used so far puts the longest jobs first: the confirmation run's readouts, then its other stages, then safeguard, then token-block patching.
