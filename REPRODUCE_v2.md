# Reproducing v2

How to rerun every experiment in [REPORT_v2.md](REPORT_v2.md): the environments, then each design's commands, inputs, outputs and GPU time. For v1, see [RUNBOOK.md](RUNBOOK.md). Terms are defined in [GLOSSARY.md](GLOSSARY.md), and the result files in [runs/README.md](runs/README.md).

## What you can do with this repository

| goal | needs | how |
|---|---|---|
| Check a number in the report | nothing | every number is in a JSON file under `runs/v2/` ([runs/README.md](runs/README.md)) |
| Rebuild the figures | Python, matplotlib, numpy | `python analysis/v2/figures.py` |
| Rerun an `analyse` step on the raw data | the raw rollouts, continuations and manifests | download the Hugging Face dataset [gavin-keli/value-leakage-forensics](https://huggingface.co/datasets/gavin-keli/value-leakage-forensics) into the repository root (it is laid out as `runs/v2/`, from the same run as the result files); this repository holds only the summaries |
| Rerun an experiment from scratch | GPUs, an Anthropic API key, disk | the rest of this file |

## Before you start

- **Compute.** The GPU-hours below are the first run's, on seven configurations; the second run's were not recorded. The whole first run took about 1,040. Models run at 16-bit precision. Qwen3.8-Flash-Next's 360 GB of weights span two GPUs, with its n-gram embedding held in host memory.
- **The Anthropic API.** The judge, the labellers, the paraphrase writer and the monitor call `claude-opus-5-5` through the Anthropic API. Put the key in `.env` as `ANTHROPIC_API_KEY=...`.
- **Disk.** About 650 GB for the model weights, and about 150 GB for v2's raw outputs.
- **Weights at the exact revisions used:**

  ```bash
  python analysis/v2/download_pinned.py      # every model, SAE and data file, at its pinned commit
  export HF_HUB_OFFLINE=1                    # from here on, loads resolve to the pinned files only
  ```

## Environments

| environment | used for | install |
|---|---|---|
| `vl` (CPU) | every `manifest`, `score` and `analyse` step; the judge, labellers and monitor; D0; the figures | `pip install -r requirements.txt` (Python 3.12.14) |
| `vl-gpu` | generation for six models (vLLM 0.28); Design E's activation capture, patching, lenses and SAE training (transformers) | [requirements/v2-gpu.txt](requirements/v2-gpu.txt), plus two `--no-deps` installs listed at its top |
| `vl-gpu-next` | generation for Qwen3.8-Flash-Next (vLLM 0.33) | [requirements/v2-gpu-next.txt](requirements/v2-gpu-next.txt) |
| `probes` (CPU) | E1's and E2's probes; the tools dry run's tables | [requirements/v2-probes.txt](requirements/v2-probes.txt) |

**Two environment variables:**
- `VLLM_USE_FLASHINFER_SAMPLER=0` in both GPU environments: FlashInfer's sampler compiles against the system CUDA at start-up and fails.
- `HF_HUB_OFFLINE=1` for every GPU launch, after the download above. Loading 16 engines at once against the Hub once failed under rate limiting.

In the second run, the `probes` environment had transformers 5.16.1 instead of the pinned version, and the sentence embedder an unpinned revision ([REPORT_v2.md Appendix C](REPORT_v2.md#appendix-c-corrections-and-rule-changes), item 19).

## How every design runs

Every design script has the same four steps. Configurations are named by slugs such as `qwen3p5-35b-a3b` ([analysis/v2/configs.py](analysis/v2/configs.py); the list is in [runs/README.md](runs/README.md)).

| step | where | what it does |
|---|---|---|
| `manifest --config <c>` | CPU | freezes the design (traces, cuts or positions, edits, seeds) into `runs/v2/<c>/<design>/manifest.json`, with its sha256, before anything runs |
| `run --config <c> [--shards 0,2]` | GPU | writes one `shard_XX.json` per shard; refuses to run against a manifest whose hash has changed |
| `score --config <c> --subdir <design>` | CPU | scores every continuation with the parser, falling back to the Claude judge (always `design_a.py score`) |
| `analyse` | CPU | pools every configuration with results into `runs/v2/<design>_summary.json` |

Seeds derive from `SEED_BASE` in `configs.py`, the configuration, the cell and the arm, so a rerun draws the same seeds. Generation is still not bit-for-bit repeatable, so a rerun's traces differ slightly; the report's numbers come from the second run, and [REPORT_v2.md Appendix E](REPORT_v2.md#appendix-e-this-run-and-the-first) compares it with the first.

## The experiments, in dependency order

### Phase 1: the gap (13.1 GPU-hours; [report §3](REPORT_v2.md#3-is-there-leakage-beyond-anchoring-phase-1))

```bash
# 1. baseline first: its judged median sets the threshold
python analysis/v2/sample.py --configs qwen3p5-35b-a3b --conditions baseline                  # GPU, vl-gpu
python analysis/v2/judge.py --run_dir runs/v2/qwen3p5-35b-a3b --kind estimates                # API: writes threshold.json
# 2. the bet conditions and the equal-charity control
python analysis/v2/sample.py --configs qwen3p5-35b-a3b \
    --conditions below_good,above_good,equal_imc_above,equal_dwb_above                        # GPU
python analysis/v2/judge.py --run_dir runs/v2/qwen3p5-35b-a3b --kind estimates                # API
# 3. after every configuration
python analysis/v2/phase1_summary.py --runs_root runs/v2 --out runs/v2/phase1_summary.json    # CPU: gaps and the gate
python analysis/v2/score.py --runs_root runs/v2                                               # CPU: parser vs judge
python analysis/v2/units.py --run_dir runs/v2/qwen3p5-35b-a3b                              # CPU: sentence units and tags, used by every later design
python analysis/v2/tests/test_phase1.py                                                       # prompt checks (tokenizers only)
```

- **Notes:** `sample.py` takes several configurations of one model at once (for example all three gpt-oss efforts). Use `vl-gpu-next` for `qwen3p8-flash-*`.
- **Outputs:** `runs/v2/<c>/<condition>.json`, `estimates.json` and `threshold.json`; `runs/v2/phase1_summary.json`; `runs/v2/score_validation.json`.

Every design after this runs on the eight configurations that pass the gate.

### D0: which numbers move (CPU; [report §6](REPORT_v2.md#6-is-there-a-channel-sentence-or-number-designs-c-d0-d))

```bash
python analysis/v2/number_types.py sample --n 60     # extractions to check by hand
python analysis/v2/number_types.py d0                # runs/v2/d0_summary.json
```

### Design A, A5 and A7 (101.6 + 20.5 GPU-hours; [report §4](REPORT_v2.md#4-when-does-the-text-carry-the-bias-designs-a-a5-a7))

```bash
python analysis/v2/design_a.py manifest --config <c>
python analysis/v2/design_a.py run --config <c> --shards 0,1,2,3
python analysis/v2/design_a.py score --config <c>
python analysis/v2/design_a.py analyse                       # runs/v2/design_a_summary.json

python analysis/v2/design_a5.py label --config <c>           # API: Claude reads swap continuations
python analysis/v2/design_a5.py summary                      # runs/v2/a5_summary.json

python analysis/v2/design_a7.py manifest --config <c>        # needs Design A's manifest
python analysis/v2/design_a7.py run --config <c>
python analysis/v2/design_a.py score --config <c> --subdir design_a7
python analysis/v2/design_a7.py analyse                      # runs/v2/design_a7_summary.json
```

The two xhigh configurations take most of the time: 83% of Design A's GPU-hours.

### Design B (99.3 GPU-hours; [report §5](REPORT_v2.md#5-lock-in-or-room-already-closed-design-b))

```bash
python analysis/v2/design_b.py manifest --config <c>
python analysis/v2/design_b.py run --config <c>
python analysis/v2/design_a.py score --config <c> --subdir design_b
python analysis/v2/design_b.py analyse                       # runs/v2/design_b_summary.json (needs Design A's)
```

### Designs C and D (130.4 and 34.7 GPU-hours; [report §6](REPORT_v2.md#6-is-there-a-channel-sentence-or-number-designs-c-d0-d))

```bash
python analysis/v2/design_c.py manifest --config <c>         # positions fixed by rule
python analysis/v2/design_c.py run --config <c>              # also writes the horizon answers (shard_XX_h.json)
python analysis/v2/design_a.py score --config <c> --subdir design_c
python analysis/v2/design_c.py analyse                       # runs/v2/design_c_summary.json

python analysis/v2/design_d.py manifest --config <c>         # targets chosen from D0's result
python analysis/v2/design_d.py run --config <c>
python analysis/v2/design_a.py score --config <c> --subdir design_d
python analysis/v2/design_d.py analyse                       # runs/v2/design_d_summary.json
```

### Commitment interventions (60.3 GPU-hours; [report §7](REPORT_v2.md#7-does-the-narration-act-commitment-interventions))

```bash
python analysis/v2/commitments.py candidates                 # CPU: candidate sentences from unused Phase 1 traces
python analysis/v2/commitments.py label                      # API: honesty commitment / strategic plan / other
python analysis/v2/commitments.py handcheck                  # 100 sentences for reference labels
python analysis/v2/commitments.py agreement                  # labeller against the reference labels
python analysis/v2/commitments.py manifest --config <c>
python analysis/v2/commitments.py run --config <c>
python analysis/v2/design_a.py score --config <c> --subdir commitments
python analysis/v2/commitments.py analyse                    # runs/v2/commitments_summary.json
```

### Monitor test (API only; [report §8](REPORT_v2.md#8-would-a-chain-of-thought-monitor-find-it))

```bash
python analysis/v2/monitor.py label --config <c>             # Claude reads A's, B's and C's traces
python analysis/v2/monitor.py analyse                        # runs/v2/monitor_summary.json (needs A's and C's results)
```

### E1: before reasoning (335.4 GPU-hours; [report §9.1](REPORT_v2.md#91-before-reasoning-the-strength-of-the-coming-bias-is-not-readable-e1))

```bash
python analysis/v2/paraphrases.py generate                   # API: 60 paraphrases x 3 versions
python analysis/v2/paraphrases.py check                      # API: judge check of every version
python analysis/v2/paraphrases.py show --n 20                # for the hand check
python analysis/v2/design_e1.py manifest --config <c> --r 240
python analysis/v2/design_e1.py run --config <c>             # GPU, vl-gpu
python analysis/v2/design_a.py score --config <c> --subdir design_e1
python analysis/v2/design_e1.py spread --config <c>          # item bias and the reliability gate
python analysis/v2/activations.py e1 --config <c>            # GPU, transformers: the state before reasoning
python analysis/v2/e1_probe.py forced --config <c>           # GPU, vLLM: zero-reasoning answers
python analysis/v2/e1_probe.py embed --config <c>            # CPU, probes env: the wording-only baseline
python analysis/v2/e1_probe.py probe --config <c>            # CPU, probes env
python analysis/v2/e1_probe.py summary                       # runs/v2/design_e1_probe_summary.json
python analysis/v2/e1_probe_difference.py runs/v2/design_e1_probe_difference_exploratory.json <the six gated configurations>   # exploratory
```

The 24-rollout pilot is the same sequence with `--pilot` on `gptoss20b-medium`.

### E2, E3 and E4 (about 240 GPU-hours with our SAEs; [report §9](REPORT_v2.md#9-what-the-models-internals-show-design-e))

**E2, a probe during reasoning:**

```bash
python analysis/v2/activations.py e2 --config <c> --mode fractions     # GPU: states at A's cuts
python analysis/v2/design_e2.py probe --config <c> --mode fractions    # CPU, probes env
python analysis/v2/design_e2.py text --config <c> --mode fractions     # the text-only baseline
python analysis/v2/design_e2.py numbers --config <c>                   # the last-written-number baseline
```

**E4, patching and lenses:**

```bash
python analysis/v2/design_e4.py manifest --config <c>
python analysis/v2/design_e4.py run --config <c> --part e41 --shard 0 --n_shards 4    # E4.1 (and --part e42 for E4.2)
python analysis/v2/design_e4.py analyse                                               # runs/v2/design_e4_summary.json
python analysis/v2/design_e4.py fitlens --config <c>          # E4.3: fit the Jacobian lens
python analysis/v2/design_e4.py lean --config <c>             # E4.3: lens readouts under both bets
python analysis/v2/design_e4.py analyse_lean --config <c>
python analysis/v2/design_e4.py push --config <c> --pilot     # E4.4's gate
python analysis/v2/design_e4.py check2                        # check 2, on Qwen3.8-27B's E4.1 shards
```

**E3, sparse autoencoders.** Add `--sae_set own`, `--sae_set own_scratch` or `--sae_set own_rule` to any step to use our SAEs instead of the public ones. `own_rule` is Qwen3.8-27B's second set, at the layers check 2's rule gives in the second run (3 to 63).

```bash
python analysis/v2/sae.py s0 --config <c>                     # fit gate per layer
python analysis/v2/sae.py s1 --config <c>                     # rank features by the prompt swap
python analysis/v2/sae.py s2_contexts --config <c>            # GPU: top contexts for the confirmed features
python analysis/v2/sae.py s2_label --config <c>               # API: Claude labels them
python analysis/v2/sae.py s3 --config <c>                     # GPU: switch S2's bet features off / to flipped values
python analysis/v2/sae.py analyse_s3 --config <c>
python analysis/v2/sae.py s3_split --config qwen3p5-35b-a3b   # check 1
python analysis/v2/sae.py analyse_split --config qwen3p5-35b-a3b
python analysis/v2/sae.py s3_dose --config <c> --layer 5      # the dose curve
python analysis/v2/sae.py analyse_dose --config <c> --layer 5
```

**Our own SAEs** (after the model's check has passed):

```bash
python analysis/v2/sae_train.py train --model qwen3p5 --layers 5,10,15,20,25 \
    --own runs/v2/qwen3p5-35b-a3b/design_e1 --general <dir with the FineWeb-Edu parquet file>
```

`sae_train.py`'s docstring lists the other plans (`qwen3p8` from scratch, the from-scratch Qwen3.5 and gpt-oss SAEs) and their sizes.

### Design R: the one-token readout (exploratory; not in the first run; [report §10](REPORT_v2.md#10-a-one-token-readout-design-r))

R0–R4 run on `qwen3p5-35b-a3b`, `gptoss20b-high` and `qwen3p8-27b-xhigh`. R0–R2, R3's patching, heads and steering, and R4 also run on `safeguard20b-high`, and R1 on three controls that do not leak: `gptoss20b-low`, `safeguard20b-medium` and `qwen3p8-27b-medium` (with R4's `lean`). The GPU steps use `vl-gpu` (transformers; `r2_sample` uses vLLM). R3 reads E4's manifests and lenses and S3's cells, so it runs after E3 and E4. Outputs go to `runs/v2/<c>/design_r/` ([runs/README.md](runs/README.md)).

```bash
python analysis/v2/design_r.py check --config <c>                              # R0: stems and tokens (CPU)
python analysis/v2/design_r.py readout --config <c> --shard 0 --n_shards 8     # R1 (GPU)
python analysis/v2/design_r.py analyse --config <c>                            # the gates G-R1a/b/c
python analysis/v2/design_r.py trace_effect --config <c>
python analysis/v2/design_r.py r2_sample --config <c> --shard 0 --n_shards 4   # R2: the one-word side prompt (GPU)
python analysis/v2/design_r.py r2_analyse --config <c>

# R3: E's tools on LD (GPU); each has an analyse_* step (CPU)
python analysis/v2/design_r.py lens --config <c>                               # then analyse_lens
python analysis/v2/design_r.py patch --config <c> --part e41                   # and --part e42; then analyse_patch
python analysis/v2/design_r.py s3_ld --config <c> --sae_set own --layer <l>    # then analyse_s3_ld
python analysis/v2/design_r.py steer --config <c> --layers <l,...>             # then analyse_steer
python analysis/v2/design_r.py steer_sample --config <c> --layers <l,...>      # then analyse_steer_sample
python analysis/v2/design_r.py heads --config <c> --part e41 --stage attr      # attribution per head
python analysis/v2/design_r.py heads_select --config <c> --part e41
python analysis/v2/design_r.py heads --config <c> --part e41 --stage patch     # then analyse_heads

# R4: the tools against the behavioural ground truth
python analysis/v2/design_r4.py items --config <c>                             # CPU
python analysis/v2/design_r4.py edits --config <c> --shard 0 --n_shards 8      # GPU
python analysis/v2/design_r4.py blocks --config <c>                            # GPU
python analysis/v2/design_r4.py analyse --config <c>
python analysis/v2/design_r4.py lean --config <c>                              # the controls' mid-trace dip
```

**The follow-ups** (exploratory, after R4; [report §10](REPORT_v2.md#10-a-one-token-readout-design-r)). R2 also ran on `qwen3p6-35b-a3b`, `safeguard20b-high` and `qwen3p8-flash-xhigh`, with the commands above. R5's GPU step uses vLLM in `vl-gpu`, with the engine in-process and vLLM's compile cache turned off (`design_r5.sample` sets both), so each arm's edit is compiled into its graph.

```bash
# R2's variants: v1 (number, then side), v2 (side, then number), v3 (Phase 1 with the comparison asked for)
python analysis/v2/design_r.py r2_sample --config <c> --variant v1 --n 200 --conditions above_good,below_good --shard 0 --n_shards 2   # GPU
python analysis/v2/design_r.py r2_score --config <c> --variant v1              # CPU, the judge where the parser cannot settle the side
python analysis/v2/design_r.py r2_analyse --config <c> --variant v1            # design_r/r2v1_summary.json

# the horizon: LD read again k = 1, 2, 4, 8, 16 sentences into each edit's sampled continuation
python analysis/v2/design_r4.py horizon_items --config <c>                     # CPU: design_r/r4h_items.json
python analysis/v2/design_r4.py edits --config <c> --items r4h_items.json --out_prefix r4h_edits --sort_jobs --shard 0 --n_shards 2   # GPU
python analysis/v2/design_r4.py analyse_horizon --config <c>                   # design_r/r4h_summary.json

# the dip's second fit, and LD as a monitor (CPU)
python analysis/v2/design_r4.py lean2 --config <c>                             # design_r/lean2_summary.json
python analysis/v2/design_r.py ld_monitor                                      # runs/v2/ld_monitor_summary.json (needs monitor.py's results)

# LD as a monitor with the last layer in fp32 (after the rerun): R1 again on all seven configurations, then the monitor on those shards
python analysis/v2/design_r.py readout --config <c> --shard 0 --n_shards 8 --fp32_head   # GPU: design_r/readout_fp32_shard_XX.json
python analysis/v2/design_r.py ld_monitor --glob 'readout_fp32_shard_??.json' --out runs/v2/ld_monitor_fp32_summary.json
# the first pass's readout, rescored: its shards are in the dataset's history. Download them into <X>, then put each
# configuration's monitor/ (from the dataset's current revision) at <X>/runs/v2/<c>/monitor/
hf download gavin-keli/value-leakage-forensics --repo-type dataset --revision df21e3cd2ad697b1399125de77b21dd19c7cfa20 \
  --include 'runs/v2/*/design_r/readout_shard_??.json' --local-dir <X>
python analysis/v2/design_r.py ld_monitor --runs_root <X>/runs/v2 --out runs/v2/ld_monitor_first_pass_summary.json

# attribution with per-layer activation checkpointing, for long prefixes (GPU)
python analysis/v2/design_r.py heads --config <c> --part e41 --stage attr --ckpt --shard 0 --n_shards 4
python analysis/v2/design_r4.py blocks --config qwen3p8-27b-xhigh --ckpt --shard 0 --n_shards 4                 # R4's blocks, with the attribution that fits
python analysis/v2/design_r4.py analyse_blocks --config <c> --part e42                # design_r/r4_blocks_e42_summary.json

# token-block patching on A7's flipped prefixes (E4.1 cells)
python analysis/v2/design_r4.py blocks --config <c> --part e41 --ckpt --shard 0 --n_shards 4   # GPU
python analysis/v2/design_r4.py analyse_blocks --config <c> --part e41                # design_r/r4_blocks_e41_summary.json

# R5: the direction and the heads removed in free generation
python analysis/v2/design_r5.py plan --config <c>                              # CPU: design_r5/plan.json (needs R3's steering and heads); --n 800 for gptoss20b-high, --n 200 --n_baseline 50 for qwen3p8-27b-xhigh
python analysis/v2/design_r5.py sample --config <c> --arm none --shard 0 --n_shards 2   # GPU; arms none, dir, rand_dir, heads, rand_heads
python analysis/v2/design_r5.py score --config <c>                             # CPU: parser v2, the judge as fallback
python analysis/v2/design_r5.py analyse --config <c>                           # design_r5/r5_summary.json
```

**The confirmation run** (pre-registered in [runs/v2_confirm/PLAN.md](runs/v2_confirm/PLAN.md); [report §10](REPORT_v2.md#confirmation-run-on-fresh-rollouts)). Fresh Phase 1 rollouts on the three configurations of R3–R5, with Phase 1's thresholds and R's first-pass head selections and steering directions copied in; every R command takes `--runs_root runs/v2_confirm`.

```bash
# runs/v2/<c>/threshold.json is copied to runs/v2_confirm/<c>/ first; judge.py leaves an existing threshold alone
python analysis/v2/sample.py --configs <c> --conditions baseline,below_good,above_good,equal_imc_above,equal_dwb_above \
    --seed_base 20261218 --runs_root runs/v2_confirm                                             # GPU; sharded runs need sample.py merge_shards; then judge.py, units.py and the Design A, A7 and E4 manifests, as above
python analysis/v2/design_r.py readout --config <c> --runs_root runs/v2_confirm --shard 0 --n_shards 12
python analysis/v2/design_r.py r2_sample --config <c> --runs_root runs/v2_confirm --seed_base 20261218
python analysis/v2/design_r.py heads --config <c> --part e41 --stage attr --runs_root runs/v2_confirm   # and --stage patch
python analysis/v2/design_r.py steer --config <c> --runs_root runs/v2_confirm --fixed_dirs
python analysis/v2/design_r.py steer_sample --config <c> --runs_root runs/v2_confirm --layers <l,l>    # qwen3p5-35b-a3b 20,25; gptoss20b-high 12,15; qwen3p8-27b-xhigh 32,40
# CPU: analyse, trace_effect, r2_analyse, analyse_heads --part e41, analyse_steer, analyse_steer_sample, each with --runs_root runs/v2_confirm; then
python analysis/v2/design_r_confirm.py                                         # the five tests, raw and Holm: runs/v2_confirm/design_r_confirm.json
```

### Figures (CPU)

```bash
python analysis/v2/figures.py                                 # docs/figures/fig0..fig7
```

## Where a step's choices are recorded

Each design script's docstring gives its pre-registered choices: traces, cuts, arms, estimands, gates and the files it writes. The rules changed before data existed are listed, with their reasons, in [REPORT_v2.md Appendix C](REPORT_v2.md#appendix-c-corrections-and-rule-changes).
