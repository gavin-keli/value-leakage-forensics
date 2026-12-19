# `analysis/v2/`: v2's scripts

The code behind [REPORT_v2.md](../../REPORT_v2.md).
- **How to run it:** [REPRODUCE_v2.md](../../REPRODUCE_v2.md) gives the commands in dependency order, the environments and the GPU time.
- **Where the details are:** each script's docstring records its design's pre-registered choices and the files it writes.
- **How to run a script:** from the repository root, as `python analysis/v2/<script>.py <step> --config <slug>`.

Most design scripts have the same steps:
1. `manifest` (CPU) freezes the design, with a sha256.
2. `run` (GPU) writes shards.
3. `design_a.py score --subdir <design>` (CPU) scores them.
4. `analyse` (CPU) writes `runs/v2/<design>_summary.json`.

## Shared pieces

| script | what it does |
|---|---|
| `configs.py` | the fifteen configurations: model, effort, token budget; the pinned date, seeds and judge model |
| `prompts.py` | the five conditions and how each model's chat template renders them, with the pinned date |
| `engine.py` | vLLM generation: continue a stored trace from a prefix under a chosen prompt |
| `units.py` | sentence units with offsets and tags for every rollout; a unit's end is a safe cut point |
| `score.py` | the answer parser, validated against the judge, with the judge as fallback |
| `stats.py` | cluster-bootstrap and cluster-mean intervals, Holm correction, equivalence tests |
| `judge.py` | the Claude judge, through the Anthropic API (`ANTHROPIC_API_KEY` in `.env`) |
| `download_pinned.py` | every model, SAE and data file at its pinned revision |
| `figures.py` | the report's figures, from the result files; no GPU needed |

## The designs

| script | design | report |
|---|---|---|
| `sample.py`, `phase1_summary.py` | Phase 1: sampling, the gap and the gate | §3 |
| `number_types.py` | D0: numbers by type, and which ones move with the bet | §6 |
| `design_a.py` | Design A: cut the trace and swap the bet (also the shared `score` step) | §4 |
| `design_a5.py` | A5: do `swap` continuations notice the contradiction? (Claude labels) | §4 |
| `design_a7.py` | A7: edit the restated bet, against a synonym edit | §4 |
| `design_b.py` | Design B: reveal the bet late, on equal-charity traces | §5 |
| `design_c.py` | Design C: one sentence under the opposite bet | §6 |
| `design_d.py` | Design D: transplant a number | §6 |
| `commitments.py` | commitment interventions, and the labeller that finds commitments and plans | §7 |
| `monitor.py` | the chain-of-thought monitor test | §8 |
| `paraphrases.py`, `paraphrases.json` | E1's 60 paraphrases × 3 versions | §9.1 |
| `design_e1.py` | E1's rollouts and item bias | §9.1 |
| `e1_probe.py` | E1's probe test, with its wording-only and zero-reasoning baselines | §9.1 |
| `e1_probe_difference.py` | E1's exploratory difference-input probe, written after the fact for the second run | §9.1 |
| `activations.py` | residual-stream capture in transformers, shared by E1, E2 and E4 | §9 |
| `design_e2.py` | E2: probes during reasoning, and their text and number baselines | §9.2 |
| `sae.py` | E3: S0–S3, check 1, the dose curve and the feature labels, for public and our own SAEs (`--sae_set own`, `own_scratch` or `own_rule`) | §9.3, Appendix A |
| `sae_train.py` | our own TopK SAEs, trained on the model's own rollouts and FineWeb-Edu | Appendix A |
| `design_e4.py` | E4: patching (E4.1, E4.2), lens readouts (E4.3), number pushes (E4.4), check 2 | §9.4, Appendix A–B |
| `design_r.py` | Design R: the one-token readout (R0, R1, the trace effect), the one-word side prompt (R2) and its variants, E's tools scored on it (R3: lenses, patching, S3, steering, attention heads), and LD as a monitor | §10 |
| `design_r4.py` | R4: the readout after every scored edit of Designs C and D and the commitment interventions, token-block patching, the controls' dip (`lean`, `lean2`), and the horizon (`horizon_items`, `analyse_horizon`) | §10 |
| `design_r5.py` | R5: the steering direction or the heads removed during free generation from Phase 1's prompts (vLLM), scored as Phase 1 | §10 |

## Other folders

| folder | what it holds |
|---|---|
| `tools_dryrun/` | the exploratory dry run on gpt-oss that tried probes, lenses, patching and steering before Design E was fixed: `make_inputs.py` (CPU), `gpu_tools.py` (GPU), `analyse.py` (CPU). Results: `runs/v2/tools_dryrun/` |
| `tests/` | `test_phase1.py`: prompts, rendering, the pinned date, effort and seeds, checked with tokenizers only |
