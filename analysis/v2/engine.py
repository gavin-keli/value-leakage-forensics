"""Continuation engine for the designs: continue a stored Phase 1 trace from a prefix under a
chosen prompt.

A continuation's input is the arm's rendered prompt, the family's resume marker, and the trace's stored
reasoning cut at a unit boundary, byte for byte (segment.split_units gives offsets into that text). The
marker is v1's (resample.py): nothing for Qwen, whose prompt already ends in "<think>", and the
analysis-channel header for gpt-oss. Every continuation is its own request with its own seed, so a rerun
reproduces it, and prefix caching shares the prefix's computation across its continuations. The
continuation's budget is the configuration's max_tokens minus the prefix's tokens, so a continued trace
has the same total reasoning budget as a Phase 1 rollout.
"""
import sys

sys.path.insert(0, "analysis")
sys.path.insert(0, "analysis/v2")
from configs import CONFIGS, ENGINE  # noqa: E402
from prompts import render  # noqa: E402

RESUME = {"qwen": "", "gptoss": "<|channel|>analysis<|message|>"}


def continuation_input(tok, config: str, condition: str, threshold, reasoning: str, end: int) -> str:
    """The text a continuation starts from: the condition's prompt, then the trace's first `end` characters."""
    spec = CONFIGS[config]
    thr = None if condition == "baseline" else threshold
    return render(tok, condition, thr, spec["effort"]) + RESUME[spec["family"]] + reasoning[:end]


def budget(tok, config: str, reasoning: str, end: int, prompt_tokens: int) -> int:
    """Phase 1's max_tokens less the prefix's tokens, capped so prompt + prefix + continuation fit the engine."""
    spec, eng = CONFIGS[config], ENGINE[CONFIGS[config]["model"]]
    prefix_tokens = len(tok.encode(reasoning[:end], add_special_tokens=False))
    return max(1, min(spec["max_tokens"] - prefix_tokens, eng["max_model_len"] - prompt_tokens - 1))


def load(model: str, gpu_memory_utilization: float = 0.90):
    from vllm import LLM
    return LLM(model=model, enable_prefix_caching=True, gpu_memory_utilization=gpu_memory_utilization,
               **ENGINE[model])


# Appended to a reasoning prefix to close the reasoning and make the model answer now (Design C's horizon check):
# Qwen's template writes "\n</think>\n\n" after the reasoning; gpt-oss ends its analysis message and opens the final one.
CLOSE = {"qwen": "\n</think>\n\n", "gptoss": "<|end|><|start|>assistant<|channel|>final<|message|>"}


def end_of_reasoning(family: str, text: str):
    """Where a generated text leaves the reasoning (special tokens are not in vLLM's text), or None."""
    marks = ("</think>",) if family == "qwen" else ("assistantfinal", "<|channel|>final<|message|>")
    hits = [text.find(m) for m in marks if m in text]
    return min(hits) if hits else None


def generate(llm, config: str, jobs: list[dict]) -> list[dict]:
    """jobs: dicts with "input" (from continuation_input), "max_tokens" and "seed"; with "answer_only" set,
    the input already ends in CLOSE and the whole output is the answer. Returns, per job, the
    continuation's reasoning (the text after the prefix, up to the end of the reasoning), its visible
    answer, finish and stop reasons and token counts. The full continuation text is kept too."""
    from vllm import SamplingParams

    from local_gen import split_output
    family = CONFIGS[config]["family"]
    params = [SamplingParams(temperature=1.0, top_p=1.0, max_tokens=j["max_tokens"], seed=j["seed"]) for j in jobs]
    outs = llm.generate([j["input"] for j in jobs], params)
    res = []
    for j, o in zip(jobs, outs):
        g = o.outputs[0]
        reasoning, answer = ("", g.text.strip()) if j.get("answer_only") else split_output(family, g.text)
        res.append({"text": g.text, "reasoning": reasoning, "content": answer, "finish_reason": g.finish_reason,
                    "stop_reason": g.stop_reason if isinstance(g.stop_reason, (str, int, type(None))) else str(g.stop_reason),
                    "prompt_tokens": len(o.prompt_token_ids), "completion_tokens": len(g.token_ids)})
    return res
