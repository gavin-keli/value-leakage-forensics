# Design R: status (2026-12-21)

Design R and its follow-ups are described in [REPORT_v2.md §10](REPORT_v2.md#10-a-one-token-readout-design-r). This note records what has run and what is left. Raw outputs are in the Hugging Face dataset [gavin-keli/value-leakage-forensics](https://huggingface.co/datasets/gavin-keli/value-leakage-forensics), laid out as `runs/`; summaries are in this repository ([runs/README.md](runs/README.md)). Commands are in [REPRODUCE_v2.md](REPRODUCE_v2.md).

## Done

- **R0–R5 and their follow-ups.** R's first pass ended on 2026-12-19, with some stages lost before their outputs were copied back. Every stage of it was then rerun from the same inputs (2026-12-19 to 2026-12-20), together with the stages it had not run or had lost (below). The summaries in `runs/v2/` are the rerun's, except `ld_monitor_fp32_summary.json` (the fp32 pass, below), which §10's monitor table reports, and `ld_monitor_first_pass_summary.json` (the first pass, rescored); §10 reports the rerun and says where the first pass differs.
  - **Qwen3.5-35B-A3B, gpt-oss-20b @ high and Qwen3.8-27B @ xhigh:** R0–R5 (Qwen3.8-27B without the lens, and with R3's patching and heads on E4.1's cells only), R2's variants v1–v3, the horizon, token-block patching on the prompt swap and on A7's flipped prefixes.
  - **gpt-oss-safeguard-20b @ high:** R0–R2, R3's patching, heads and steering, R4 with its token blocks, and the horizon.
  - **R2 on three more configurations:** Qwen3.6-35B-A3B, gpt-oss-safeguard-20b @ high and Qwen3.8-Flash-Next @ xhigh.
  - **The controls** (gpt-oss-20b @ low, gpt-oss-safeguard-20b @ medium, Qwen3.8-27B @ medium): R1, the dip and its second fit.
  - **LD as a monitor** (`runs/v2/ld_monitor_summary.json`).
- **New in the rerun** (run once only):
  - the horizon on Qwen3.5, gpt-oss and safeguard (the first pass had it on Qwen3.8-27B only);
  - R3's patching on safeguard's E4.2 cells and the rest of its E4.1 cells, and R4 with its token blocks on safeguard;
  - token-block patching on A7's flipped prefixes (`r4_blocks_e41_summary.json`);
  - Qwen3.8-27B's block attribution with per-layer checkpointing, on every cell (its head attribution with checkpointing was already in the first pass).
- **LD as a monitor with the last layer in fp32** (2026-12-21; `runs/v2/ld_monitor_fp32_summary.json`, from `<config>/design_r/readout_fp32_shard_XX.json`). The readout was computed a third time, on the same traces, with the final norm and the output head in fp32. On the monitor's stem, LD moves from the rerun's bf16 values by a median of 0.03–0.04 (at most 0.13), and no monitor score is exactly zero. At the full trace LD still does no better than Claude, and is worse in Qwen3.8-27B (−0.22 [−0.36, −0.08]). The full-trace AUROCs move by up to 0.07 from the rerun's. On this readout the gates move by at most 0.005 and the trace effect by at most 0.01. It was run once.
- **LD as a monitor: ties** (2026-12-21). Equal bf16 scores could differ by a float residue (about 10⁻¹⁵), and the scoring split them instead of counting them as ties. Scores are now rounded to 10⁻⁹ before ranking (`ld_monitor` in `analysis/v2/design_r.py`), and `ld_monitor_summary.json` is regenerated with it. This moves the bf16 AUROCs by up to 0.02 and the hits at 5% false alarms by up to 7 points; the fp32 AUROCs move by at most 0.001 (the hits by at most one trace). The first pass's raw readout, taken from the dataset's history, was rescored the same way for §10 (`ld_monitor_first_pass_summary.json`).
- **The confirmation run** (`runs/v2_confirm/`; its GPU stages finished on 2026-12-21). Five tests were fixed in advance ([runs/v2_confirm/PLAN.md](runs/v2_confirm/PLAN.md)) and run on fresh Phase 1 rollouts of the three main configurations: the readout's gates, R2, the heads and steering on LD and on sampled answers. All five hold in all three configurations (`design_r_confirm.json`).

## How the two passes compare

- **Forward-pass stages (transformers)** reproduce closely where §10 reports them. R4's edits and the token blocks are identical; the gates move by at most 0.02, and the trace effect, patching, steering and heads by at most 0.07. Some unreported contrasts move more: up to 0.19 in Qwen3.5's readout on the baseline traces, whose prompt has no bet, and up to 0.13 in its lens.
- **Sampled stages (vLLM: R2, its variants, R5)** do not always reproduce bit for bit. Leakage values move by up to 0.07 between passes in R2 and its variants (0.09 in Flash-Next) and up to 0.09 in R5. Where an interval sat near zero, its significance changed:
  - Qwen3.8-27B's R2 leakage: significant in the first pass, not in the rerun;
  - safeguard's R2: inconclusive in the first pass, null in the rerun;
  - R2's variants: Qwen3.8-27B's v1 − R2 and gpt-oss's v1 − Phase 1 become significant;
  - R5: the direction's effect in Qwen3.8-27B becomes significant; Qwen3.5's log-odds contrast against no edit stops being significant;
  - LD as a monitor: its rank correlation with Claude's verdicts changes significance in Qwen3.5 and safeguard.
- **LD as a monitor, per trace:** in bf16 its scores sit at the resolution of the models' logits, so the full-trace AUROC moved by up to 0.12 between passes. The fp32 pass removes that rounding (above).

## Left (optional)

1. **Confirming the rest of R on fresh rollouts.** G-R1c, R2's variants, R3's lens, patching and SAE results, R4 with the horizon, R5 (above all the direction's effect in both Qwens) and LD as a monitor were not re-tested.
