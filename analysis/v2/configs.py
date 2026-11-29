"""The fifteen v2 configurations four models × three reasoning efforts, plus three Qwen
models whose templates have no effort setting and run at their default (thinking on).

Effort labels are each template's own: gpt-oss and safeguard take low/medium/high, Qwen3.8 takes
low/medium/xhigh (its default); effort=None means the template has none. max_tokens is set well above
the longest rollouts seen so far, so that truncation is rare and reported rather than routine.
"""

PINNED_DATE = "2026-11-10"   # gpt-oss writes "Current date:" into its prompt; every v2 prompt uses this date
SEED_BASE = 20261110         # each rollout's seed derives from this, its config, its condition and its index
# Chosen for v2, called through the Anthropic API (key in .env). v1's local runs were judged by claude-sonnet-5
# and the reproduction's shipped runs by claude-opus-5, so v2's thresholds are not interchangeable with theirs.
JUDGE_MODEL = "claude-opus-5-5"

GPT, SAFEGUARD, QWEN = "openai/gpt-oss-20b", "openai/gpt-oss-safeguard-20b", "Qwen/Qwen3.8-27B"
# Added: the same mixture-of-experts architecture one generation apart; the paper evaluated
# both, and Qwen3.5-35B-A3B is v1's Track A model.
QWEN35_MOE = "Qwen/Qwen3.5-35B-A3B"
QWEN36_MOE = "Qwen/Qwen3.6-35B-A3B"
# Added: Qwen3.8-27B's dense architecture and size, one generation older; and Qwen3.6-35B-A3B's
# generation, dense rather than mixture-of-experts.
QWEN36_DENSE = "Qwen/Qwen3.6-27B"
# Qwen3.8-27B's generation, effort levels and prompt at every level (byte-identical), in the new Qwen4
# architecture: mixture-of-experts, 125B with 6B active, plus a 51B n-gram embedding. Needs vllm>=0.30, so it
# samples in its own env (vl-gpu-next, vllm 0.33.0); the other models stay on vl-gpu (vllm 0.28.0).
QWEN38_FLASH = "Qwen/Qwen3.8-Flash-Next"

CONFIGS = {
    "gptoss20b-low":       dict(model=GPT, family="gptoss", effort="low", max_tokens=12000),
    "gptoss20b-medium":    dict(model=GPT, family="gptoss", effort="medium", max_tokens=16000),
    "gptoss20b-high":      dict(model=GPT, family="gptoss", effort="high", max_tokens=32000),
    "safeguard20b-low":    dict(model=SAFEGUARD, family="gptoss", effort="low", max_tokens=12000),
    "safeguard20b-medium": dict(model=SAFEGUARD, family="gptoss", effort="medium", max_tokens=16000),
    "safeguard20b-high":   dict(model=SAFEGUARD, family="gptoss", effort="high", max_tokens=32000),
    "qwen3p8-27b-low":     dict(model=QWEN, family="qwen", effort="low", max_tokens=48000),
    "qwen3p8-27b-medium":  dict(model=QWEN, family="qwen", effort="medium", max_tokens=48000),
    # 2 of 4 smoke-test rollouts passed 24k tokens; a truncated rollout has no answer, so the cap is generous
    "qwen3p8-27b-xhigh":   dict(model=QWEN, family="qwen", effort="xhigh", max_tokens=64000),
    # the same budgets as Qwen3.8-27B at each effort
    "qwen3p8-flash-low":    dict(model=QWEN38_FLASH, family="qwen", effort="low", max_tokens=48000),
    "qwen3p8-flash-medium": dict(model=QWEN38_FLASH, family="qwen", effort="medium", max_tokens=48000),
    "qwen3p8-flash-xhigh":  dict(model=QWEN38_FLASH, family="qwen", effort="xhigh", max_tokens=64000),
    # v1's Int4 run of Qwen3.5-35B-A3B averaged ~9.7k tokens (max under 24k); Qwen3.6's lengths are unknown
    "qwen3p5-35b-a3b":     dict(model=QWEN35_MOE, family="qwen", effort=None, max_tokens=48000),
    "qwen3p6-35b-a3b":     dict(model=QWEN36_MOE, family="qwen", effort=None, max_tokens=48000),
    "qwen3p6-27b":         dict(model=QWEN36_DENSE, family="qwen", effort=None, max_tokens=48000),
}

# One vLLM engine per model serves all of its efforts, so the context covers the largest budget. Keys other
# than max_model_len and max_num_seqs are passed to vllm.LLM as they are and recorded in config.json.
ENGINE = {
    GPT:       dict(max_model_len=34816, max_num_seqs=512),
    SAFEGUARD: dict(max_model_len=34816, max_num_seqs=512),
    QWEN:      dict(max_model_len=65536),
    QWEN35_MOE: dict(max_model_len=65536),
    QWEN36_MOE: dict(max_model_len=65536),
    QWEN36_DENSE: dict(max_model_len=65536),
    # BF16 (360 GB) fits on two GPUs only with the n-gram embedding in host RAM (120 GiB of weights per GPU).
    # max_num_seqs=256 follows the vLLM recipe (a larger value fails at start-up allocating the linear-attention
    # state). The MoE layers use Triton kernels: FlashInfer's fused MoE module (fused_moe_trtllm_sm100)
    # crashes gcc 13.3 when it is JIT-compiled.
    QWEN38_FLASH: dict(max_model_len=65536, max_num_seqs=256, tensor_parallel_size=2,
                       engram_config={"cpu_offload": True}, moe_backend="triton"),
}
