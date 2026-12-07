"""Audits prompt token counts across the registry using a real target tokenizer
(`tiktoken` o200k_base for OpenAI gpt-oss-20b, and optionally HuggingFace `Qwen/Qwen3-14B`
or `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` if cached/reachable).

Validates Constraint #4:
- Combined active prompt size >= 4,000 tokens
- No single prompt < 500 tokens
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import tiktoken

from registry import PromptRegistry


def _load_hf_tokenizer(repo_id: str):
    try:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        tok_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json")
        return Tokenizer.from_file(tok_path)
    except Exception:
        return None


def count_registry_tokens(
    hf_repo: str | None = None,
    include_all_versions: bool = False,
) -> dict[str, Any]:
    reg = PromptRegistry()
    enc_o200k = tiktoken.get_encoding("o200k_base")
    enc_cl100k = tiktoken.get_encoding("cl100k_base")
    hf_tok = _load_hf_tokenizer(hf_repo) if hf_repo else None

    entries = reg.list()
    if not include_all_versions:
        latest_ids = sorted({e.id for e in entries})
        selected = [reg.get(pid, version="latest").entry for pid in latest_ids]
    else:
        selected = entries

    rows: list[dict[str, Any]] = []
    for entry in selected:
        canonical_text = reg.canonical_prompt_text(entry.id, version=entry.version)
        o200k_tokens = len(enc_o200k.encode(canonical_text))
        cl100k_tokens = len(enc_cl100k.encode(canonical_text))
        hf_tokens = len(hf_tok.encode(canonical_text).ids) if hf_tok else None
        rows.append(
            {
                "id": entry.id,
                "version": entry.version,
                "task_type": entry.task_type,
                "chars": len(canonical_text),
                "o200k_base_tokens": o200k_tokens,
                "cl100k_base_tokens": cl100k_tokens,
                "hf_target_tokens": hf_tokens,
                "meets_min_500": o200k_tokens >= 500,
            }
        )

    total_o200k = sum(r["o200k_base_tokens"] for r in rows)
    total_cl100k = sum(r["cl100k_base_tokens"] for r in rows)
    total_hf = sum(r["hf_target_tokens"] for r in rows) if hf_tok else None

    return {
        "hf_repo": hf_repo if hf_tok else None,
        "include_all_versions": include_all_versions,
        "prompts": rows,
        "total_o200k_base_tokens": total_o200k,
        "total_cl100k_base_tokens": total_cl100k,
        "total_hf_target_tokens": total_hf,
        "meets_total_4000": total_o200k >= 4000,
        "all_above_500": all(r["meets_min_500"] for r in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Part B Prompt Registry token counts.")
    parser.add_argument(
        "--hf-tokenizer",
        default="Qwen/Qwen3-14B",
        help="Optional HuggingFace model ID to also count exact Qwen/DeepSeek tokenizer tokens.",
    )
    parser.add_argument(
        "--all-versions",
        action="store_true",
        help="List every stored version instead of latest active version per prompt.",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    args = parser.parse_args()

    summary = count_registry_tokens(
        hf_repo=args.hf_tokenizer,
        include_all_versions=args.all_versions,
    )
    if args.json:
        print(json.dumps(summary, indent=2))
        return

    print(f"{'Prompt ID':<24} {'Ver':<8} {'o200k_base':>10} {'cl100k':>8} {'HF target':>10} {'Min500'}")
    print("-" * 74)
    for r in summary["prompts"]:
        hf_str = str(r["hf_target_tokens"]) if r["hf_target_tokens"] is not None else "n/a"
        print(
            f"{r['id']:<24} {r['version']:<8} {r['o200k_base_tokens']:>10} "
            f"{r['cl100k_base_tokens']:>8} {hf_str:>10} {'OK' if r['meets_min_500'] else 'FAIL'}"
        )
    print("-" * 74)
    hf_total = (
        str(summary["total_hf_target_tokens"])
        if summary["total_hf_target_tokens"] is not None
        else "n/a"
    )
    print(
        f"{'TOTAL (active registry)':<33} {summary['total_o200k_base_tokens']:>10} "
        f"{summary['total_cl100k_base_tokens']:>8} {hf_total:>10}"
    )
    print(
        f"\nConstraint Check: >=4,000 total -> {summary['meets_total_4000']} | "
        f"all >=500 -> {summary['all_above_500']}"
    )
    if summary["hf_repo"]:
        print(f"HF Tokenizer Verified: {summary['hf_repo']}")


if __name__ == "__main__":
    main()
