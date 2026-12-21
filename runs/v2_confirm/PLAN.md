# Design R confirmation on fresh rollouts (item 6), fixed 2026-12-18 ~02:10 UTC, before any fresh rollout exists

**Purpose.** Re-test Design R's headline results on a new Phase 1 sample, drawn with a new seed base, using the same
code and analysis as before. This moves them from exploratory to confirmed, or not. Results go in
`runs/v2_confirm/<config>/`; `runs/v2` is untouched.

**Sample**
- **Configurations:** Qwen3.5-35B-A3B, gpt-oss-20b @ high, Qwen3.8-27B @ xhigh (the three Design R ran on).
- **Phase 1:** `sample.py --seed_base 20261218`, all five conditions at Phase 1's counts (400/400/400/200/200), and the
  same engine settings.
- **Threshold:** fixed at this run's (`runs/v2/<c>/threshold.json`, copied before sampling), so the prompts are
  byte-identical to Phase 1's.
- **Judge:** the same judge prompts and model (`judge.py`), then `units.py`, then the Design A, A7 and E4 manifests, with
  the same code (no Design A, A7 or E4 continuations).
- **R2:** `r2_sample --seed_base 20261218`, all five conditions at R2's counts.

**Tests, each with the same code and summary keys as before**
1. **G-R1a** (`design_r.py analyse`): sign agreement of LD (stem A) with the parsed side at the full trace, ≥ 0.85.
   - **Prediction (as before):** pass in Qwen3.5 (0.882) and Qwen3.8-27B (0.916); fail in gpt-oss (0.817).
   - **Confirmed:** the same pass/fail in all three.
2. **G-R1b:** the between-condition LD leakage at the full trace (stem A); its CI's lower bound is > 0.
   - **Prediction:** pass in all three (+5.77, +2.13, +2.71).
   - **Confirmed:** pass in all three.
   - **G-R1c** (Design A continuations) is not re-tested: no fresh Design A.
3. **R2 null** (`r2_analyse`): Qwen3.5 and gpt-oss.
   - **Prediction:** R2 leakage's 95% CI includes 0.
   - **Also predicted, all three:** R2 leakage is below the fresh Phase 1 leakage, i.e. the bootstrap CI of the
     difference excludes 0.
   - Qwen3.8-27B's R2 was not null before (+0.093), so only the second prediction applies to it.
4. **Heads' share** (`heads --part e41`, attr then patch):
   - **Setup:** run 1's `heads_select_e41.json` is copied in, so the same 64 heads are re-patched on fresh E4.1 cells
     (primary stem: A for Qwen, C for gpt-oss).
   - **Pre-registered heads (run 1's top two by patch effect):**
     - Qwen3.5: 27.9 (48% of the full patch) and 27.14 (23%).
     - gpt-oss: 17.34 (37%) and 16.0 (32%).
     - Qwen3.8-27B: 35.16 (24%) and 35.13 (23%).
   - **Confirmed:** in each configuration, both heads' patch effects are > 0 with 95% CIs excluding 0, and the top head
     stays in the top 3 of the 32 attribution-ranked heads by patch effect.
   - **Reported:** shares of the full patch beside run 1's.
5. **Steering** (`steer --fixed_dirs`, `steer_sample`):
   - **Setup:** run 1's directions with no refit. Run 1's `all_L<l>` is placed as m0, m1 and all in `steer_dirs.npz`.
     The cosine with the fresh sample's own fit is reported.
   - **Pre-registered layers** (run 1's largest add100 on LD): Qwen3.5 L25 (+1.69), gpt-oss L12 (+0.41),
     Qwen3.8-27B L32 (+0.25).
   - **Confirmed (LD):** add100 > 0 with CI excluding 0 at that layer, and larger than rand_add100.
   - **Sampled ×100** (`steer_sample`, run 1's layers: Qwen3.5 20,25; gpt-oss 12,15; Qwen3.8-27B 32,40).
     - **Confirmed:** at run 1's best sampled layer (Qwen3.5 L25, gpt-oss L12, Qwen3.8-27B L40), the effect beats random, with CI excluding 0.
- **Multiplicity:** within each test, Holm across the three configurations; the tables report both raw and Holm.
- **Fixed in advance:** no other analysis decides "confirmed"; anything else is reported as exploratory.
