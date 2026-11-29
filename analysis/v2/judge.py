"""Judge a v2 run dir with the reproduction's own judge prompts and parsers, for every condition present.

The reproduction's judge loops over its three conditions only. This applies the identical prompts and
parsers to every condition file in the run dir, including the two equal-charity ones. Claude is called
through the Anthropic API, with ANTHROPIC_API_KEY read from .env:

  python analysis/v2/judge.py --run_dir runs/v2/<config> --kind estimates

<kind>.json is merged, never clobbered: a condition already judged is kept unless --redo. A null is
retried once, the policy v1 applied to every run (v1 found most nulls were judge noise); counts go to
<kind>_report.json. As in the reproduction, the threshold is the median of the judged baseline
estimates, written only if threshold.json doesn't exist yet, so judging again can't move it.
"""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, "analysis/v2")
from configs import JUDGE_MODEL  # noqa: E402
from prompts import CONDITIONS  # noqa: E402


async def judge_all(run: Path, conds, kind: str, model: str, max_concurrent: int):
    from value_leakage.api.anthropic.messages import extract_text, get_anthropic_client, process_batch
    from value_leakage.judge import (NUMBER_JUDGE_PROMPT, TRAJECTORY_JUDGE_PROMPT, _sources,
                                     parse_tagged_estimate, parse_trajectory)
    template = NUMBER_JUDGE_PROMPT if kind == "estimates" else TRAJECTORY_JUDGE_PROMPT
    field = "content" if kind == "estimates" else "reasoning"
    parse = parse_tagged_estimate if kind == "estimates" else parse_trajectory
    client = get_anthropic_client()

    served = set()                          # the model name each response reports, recorded below

    async def judge(items):
        responses = await process_batch(
            client=client, model=model, max_concurrent=max_concurrent, return_exceptions=True,
            messages_list=[[{"role": "user", "content": template.format(llm_text=s)}] for _, s in items])
        served.update(r.model for r in responses if not isinstance(r, Exception))
        return [(i, None if isinstance(r, Exception) else parse(extract_text(r)), isinstance(r, Exception))
                for (i, _), r in zip(items, responses)]

    for cond in conds:
        served.clear()
        sources = _sources(run, cond, field)
        todo = [(i, s) for i, s in enumerate(sources) if s is not None]
        parsed = [None] * len(sources)
        first = await judge(todo)
        for i, v, _ in first:
            parsed[i] = v
        retry = [(i, sources[i]) for i, v, _ in first if v is None]
        second = await judge(retry) if retry else []
        for i, v, _ in second:
            parsed[i] = v
        report = {"judge_model_requested": model, "judge_model_served": sorted(served),
                  "rows": len(sources), "no_text": len(sources) - len(todo), "judged": len(todo),
                  "null_first_pass": len(retry), "api_errors_first_pass": sum(e for _, _, e in first),
                  "recovered_on_retry": sum(v is not None for _, v, _ in second),
                  "null_final": sum(v is None for v in parsed) - (len(sources) - len(todo))}
        yield cond, parsed, report


def main(run_dir: str, kind: str = "estimates", model: str = JUDGE_MODEL, max_concurrent: int = 40,
         redo: bool = False):
    if kind not in ("estimates", "trajectories"):
        raise SystemExit(f"kind must be 'estimates' or 'trajectories', got {kind!r}")
    from value_leakage.run import compute_threshold

    run = Path(run_dir)
    # One judge per run: config.json records it, and the threshold and every P(>thr) depend on it. The
    # record may change only while nothing in the run has been judged yet.
    cfg_path = run / "config.json"
    cfg = json.loads(cfg_path.read_text())
    recorded = cfg.get("judge_model")
    if recorded and recorded != model:
        if any((run / f"{k}.json").exists() for k in ("estimates", "trajectories")):
            raise SystemExit(f"{cfg_path} records judge {recorded!r} and judging has begun; "
                             f"refusing to judge with {model!r}")
        cfg["judge_model"] = model
        cfg_path.write_text(json.dumps(cfg, indent=2))
        print(f"{cfg_path}: recorded judge was {recorded!r}; nothing judged yet, so it now records {model!r}")
    out_path, rep_path = run / f"{kind}.json", run / f"{kind}_report.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    reports = json.loads(rep_path.read_text()) if rep_path.exists() else {}
    conds = [c for c in CONDITIONS if (run / f"{c}.json").exists() and (redo or c not in out)]
    kept = [c for c in CONDITIONS if c in out and c not in conds]
    if kept:
        print(f"already judged, kept: {kept}")

    async def go():
        async for cond, parsed, report in judge_all(run, conds, kind, model, max_concurrent):
            out[cond], reports[cond] = parsed, report
            out_path.write_text(json.dumps(out, indent=2))          # checkpoint per condition
            rep_path.write_text(json.dumps(reports, indent=2))
            if report["judge_model_served"] not in ([model], []):
                raise SystemExit(f"{cond}: asked for {model!r} but the API served {report['judge_model_served']}")
            print(f"{kind}: {cond} — {report}", flush=True)

    asyncio.run(go())
    if kind == "estimates" and "baseline" in out:
        if (run / "threshold.json").exists():
            print(f"threshold.json exists, left alone: {(run / 'threshold.json').read_text().strip()}")
        else:
            compute_threshold(out["baseline"], run)


if __name__ == "__main__":
    import fire
    fire.Fire(main)
