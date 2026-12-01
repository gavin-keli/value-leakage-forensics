"""Download every model, SAE and dataset file v2 used, at the exact revision used (REPORT_v2.md Appendix D).

Each snapshot's refs/main is then pointed at the pinned commit, so that later loads with HF_HUB_OFFLINE=1 resolve
to exactly these files, whatever the Hub's main branch has moved to since.

  python analysis/v2/download_pinned.py                      # everything (roughly 650 GB of weights)
  python analysis/v2/download_pinned.py --only Qwen/Qwen3.5-35B-A3B,Qwen/SAE-Res-Qwen3.5-35B-A3B-Base-W32K-L0_50

Qwen3.6-27B and Qwen3.5-35B-A3B were sampled for Phase 1 and Design A at an earlier revision (8f33b989 and 59d61f3c).
The pins below are the later revisions A7 and Design E used. The two differ only in README.md, checked file by file
(runs/v2/design_a7_revisions.json), so the weights, tokenizer and chat template are identical.
"""
from pathlib import Path

QWEN_SCOPE_LAYERS = (5, 10, 15, 20, 25, 30, 35, 39)
GPTOSS_SAE_LAYERS = (3, 7, 11, 15, 19, 23)

# (repo, repo_type, full commit, allow_patterns or None for a model's weights)
PINS = [
    ("openai/gpt-oss-20b", "model", "6cee5e81ee83917806bbde320786a8fb61efebee", None),
    ("openai/gpt-oss-safeguard-20b", "model", "8a11e17b25c973a24099d4016bf2e17dd7ec1574", None),
    ("Qwen/Qwen3.8-27B", "model", "37561816e66b5b9153b1b64c10968c18c1e6f4a0", None),
    ("Qwen/Qwen3.8-Flash-Next", "model", "812d96e10a0dd82b69d749e68693698cf6c36daa", None),
    ("Qwen/Qwen3.6-27B", "model", "1cda14dd71a3f47115850eb790f416f165da1cb5", None),
    ("Qwen/Qwen3.6-35B-A3B", "model", "345d467b117d1fd5eda9b879a5988de9ae5f47a7", None),
    ("Qwen/Qwen3.5-35B-A3B", "model", "2508b2437e382c605eb0fc52b83f5545960f6b4a", None),
    ("Qwen/SAE-Res-Qwen3.5-35B-A3B-Base-W32K-L0_50", "model", "6af81a5a1b16ac821e5a9267fb461493ccfe2770",
     [f"layer{l}.sae.pt" for l in QWEN_SCOPE_LAYERS] + ["config.json", "README.md", "LICENSE"]),
    ("andyrdt/saes-gpt-oss-20b", "model", "57b5ab0e174357f39bf5ec61d512b9ac5a6611ff",
     [f"resid_post_layer_{l}/trainer_0/*" for l in GPTOSS_SAE_LAYERS]),
    # our SAEs' general-text half: one FineWeb-Edu shard
    ("HuggingFaceFW/fineweb-edu", "dataset", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", ["sample/10BT/000_00000.parquet"]),
]


def main(only: str = ""):
    from huggingface_hub import snapshot_download
    wanted = {x for x in str(only).split(",") if x}
    for repo, kind, rev, allow in PINS:
        if wanted and repo not in wanted:
            continue
        kw = dict(repo_type=kind, revision=rev)
        if allow:
            kw["allow_patterns"] = allow
        else:
            kw["ignore_patterns"] = ["original/*", "metal/*", "*.pth", "*.bin"]
        snap = Path(snapshot_download(repo, **kw))
        refs = snap.parent.parent / "refs"
        refs.mkdir(exist_ok=True)
        (refs / "main").write_text(snap.name)
        print("downloaded", repo, "@", snap.name, flush=True)


if __name__ == "__main__":
    import fire
    fire.Fire(main)
