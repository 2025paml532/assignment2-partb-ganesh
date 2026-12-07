"""One-command reproducible evaluation CLI for the Part B Prompt Registry.

Usage examples:
  python -m eval.evaluate --model qwen3-14b --prompt-version latest
  python -m eval.evaluate --model all --prompt kyc_risk_classifier --prompt-version 1.0.0
  python -m eval.evaluate --model qwen3-14b --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import tiktoken

from data.validate_golden_set import validate_golden_set
from eval.llm_client import OpenWeightClient
from eval.metrics import aggregate_prompt_metrics, score_case_prediction
from eval.repair import parse_and_validate
from registry import PromptRegistry


PROMPT_ORDER = [
    "kyc_extractor",
    "kyc_risk_classifier",
    "compliance_validator",
    "compliance_brief",
]


def _build_stage_input(prompt_id: str, case: dict[str, Any]) -> dict[str, Any]:
    cid = case["case_id"]
    exp = case["expected"]
    if prompt_id == "kyc_extractor":
        return {
            "case_id": cid,
            "submission_channel": case["submission_channel"],
            "raw_intake_text": case["raw_intake_text"],
        }
    if prompt_id == "kyc_risk_classifier":
        return {
            "case_id": cid,
            "extracted_profile": exp["kyc_extractor"],
            "analyst_remarks": case.get("analyst_remarks", ""),
        }
    if prompt_id == "compliance_validator":
        return {
            "case_id": cid,
            "extracted_profile": exp["kyc_extractor"],
            "risk_classification": exp["kyc_risk_classifier"],
        }
    if prompt_id == "compliance_brief":
        return {
            "case_id": cid,
            "extracted_profile": exp["kyc_extractor"],
            "risk_classification": exp["kyc_risk_classifier"],
            "validation_report": exp["compliance_validator"],
        }
    raise KeyError(f"Unknown prompt_id: {prompt_id}")


def evaluate_model_prompt(
    registry: PromptRegistry,
    client: OpenWeightClient,
    cases: list[dict[str, Any]],
    model_key: str,
    prompt_id: str,
    prompt_version: str,
    provider: str,
    seed: int,
    dry_run: bool,
    results_dir: Path,
) -> dict[str, Any]:
    enc = tiktoken.get_encoding("o200k_base")
    case_logs: list[dict[str, Any]] = []
    resolved_ver = (
        registry.latest_version(prompt_id) if prompt_version == "latest" else prompt_version
    )

    for case in cases:
        stage_input = _build_stage_input(prompt_id, case)
        messages, resolved = registry.render(
            prompt_id=prompt_id,
            input_data=stage_input,
            version=resolved_ver,
            model=model_key,
        )
        params = dict(resolved.effective_params)
        params["seed"] = seed
        expected_out = case["expected"][prompt_id]

        if dry_run:
            # Validates prompt rendering, exact prompt input tokens, and Pydantic schema contract
            # without calling an external LLM API (explicitly tagged dry_run=True).
            raw_text = json.dumps(expected_out, ensure_ascii=False)
            prompt_toks = sum(len(enc.encode(m["content"])) for m in messages)
            out_toks = len(enc.encode(raw_text))
            llm_meta = {
                "provider_used": "dry_run_schema_harness",
                "provider_model_id": f"{model_key} (DRY_RUN)",
                "latency_ms": 0.0,
                "input_tokens": prompt_toks,
                "output_tokens": out_toks,
                "estimated_cost_usd": 0.0,
            }
            reprompt_fn = None
        else:
            llm_resp = client.complete(
                model_key=model_key,
                messages=messages,
                params=params,
                variant_config=resolved.variant_config,
                provider=provider,
            )
            raw_text = llm_resp.content
            llm_meta = {
                "provider_used": llm_resp.provider_used,
                "provider_model_id": llm_resp.provider_model_id,
                "latency_ms": llm_resp.latency_ms,
                "input_tokens": llm_resp.input_tokens,
                "output_tokens": llm_resp.output_tokens,
                "estimated_cost_usd": llm_resp.estimated_cost_usd,
            }

            def reprompt_fn(err_msg: str) -> str:
                retry_msgs = messages + [
                    {"role": "assistant", "content": raw_text},
                    {
                        "role": "user",
                        "content": (
                            f"Your JSON failed Pydantic schema validation with error:\n{err_msg}\n"
                            "Return ONLY corrected valid JSON conforming strictly to the schema."
                        ),
                    },
                ]
                retry_resp = client.complete(
                    model_key=model_key,
                    messages=retry_msgs,
                    params=params,
                    variant_config=resolved.variant_config,
                    provider=provider,
                )
                return retry_resp.content

        parse_res = parse_and_validate(
            raw_text=raw_text,
            output_schema=resolved.output_model,
            reprompt_fn=reprompt_fn,
        )
        pred_dict = parse_res.parsed.model_dump(mode="json") if parse_res.parsed else None
        task_metrics = score_case_prediction(prompt_id, expected_out, pred_dict)

        case_logs.append(
            {
                "case_id": case["case_id"],
                "category": case["category"],
                "difficulty": case["difficulty"],
                "is_edge_or_adversarial": case["is_edge_or_adversarial"],
                "prompt_id": prompt_id,
                "prompt_version": resolved_ver,
                "model": model_key,
                "dry_run": dry_run,
                **llm_meta,
                "first_pass_valid": parse_res.first_pass_valid,
                "after_repair_valid": parse_res.after_repair_valid,
                "reasoning_tag_leakage": parse_res.reasoning_tag_leakage,
                "failure_category": parse_res.failure_category,
                "repair_steps": parse_res.repair_steps,
                "error_detail": parse_res.error_detail,
                "metrics": task_metrics,
                "raw_response": raw_text if not dry_run else "[DRY_RUN_GOLDEN_ECHO]",
            }
        )

    tag = "dryrun_" if dry_run else ""
    log_path = results_dir / f"{tag}{model_key}_{prompt_id}_v{resolved_ver}_cases.jsonl"
    with log_path.open("w", encoding="utf-8") as fh:
        for row in case_logs:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = aggregate_prompt_metrics(prompt_id, case_logs)
    return {
        "model": model_key,
        "prompt_id": prompt_id,
        "prompt_version": resolved_ver,
        "dry_run": dry_run,
        "log_file": str(log_path),
        **summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible Part B Prompt Registry Evaluator")
    parser.add_argument(
        "--model",
        default="qwen3-14b",
        help="Model key from models/config.yaml or 'all' for all 3 families.",
    )
    parser.add_argument(
        "--prompt",
        default="all",
        help="Prompt ID or 'all' to evaluate the 4-stage pipeline.",
    )
    parser.add_argument(
        "--prompt-version",
        default="latest",
        help="Semver version (e.g., 1.0.0, 2.0.0) or 'latest'.",
    )
    parser.add_argument(
        "--provider",
        default="auto",
        help="Inference backend: auto | openrouter | groq | together | huggingface | ollama.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate prompt rendering, tokenizer budgets, repair harness, and schemas offline (no live API calls).",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    results_dir = root / "eval" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    registry = PromptRegistry(root / "registry" / "prompts")
    client = OpenWeightClient(root / "models" / "config.yaml")
    cases = validate_golden_set(root / "data" / "golden_set.jsonl")

    models = client.list_allowed_models() if args.model == "all" else [args.model]
    prompts = PROMPT_ORDER if args.prompt == "all" else [args.prompt]

    summary_rows: list[dict[str, Any]] = []
    for model_key in models:
        for pid in prompts:
            res = evaluate_model_prompt(
                registry=registry,
                client=client,
                cases=cases,
                model_key=model_key,
                prompt_id=pid,
                prompt_version=args.prompt_version,
                provider=args.provider,
                seed=args.seed,
                dry_run=args.dry_run,
                results_dir=results_dir,
            )
            summary_rows.append(res)

    prefix = "dryrun_" if args.dry_run else ""
    csv_name = f"{prefix}summary_{args.model}_v{args.prompt_version}.csv"
    csv_path = results_dir / csv_name
    if summary_rows:
        fieldnames = sorted({k for row in summary_rows for k in row.keys()})
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)

    print(
        f"\n{'Model':<28} {'Prompt':<21} {'Ver':<6} {'1stPass':>8} {'Repair':>8} "
        f"{'Score':>7} {'p50ms':>8} {'InTok':>7} {'Mode'}"
    )
    print("-" * 110)
    for r in summary_rows:
        mode = "DRY-RUN" if r["dry_run"] else "LIVE"
        print(
            f"{r['model']:<28} {r['prompt_id']:<21} {r['prompt_version']:<6} "
            f"{r['first_pass_schema_valid_rate']:>8.2%} {r['after_repair_schema_valid_rate']:>8.2%} "
            f"{r['avg_primary_task_score']:>7.4f} {r['latency_p50_ms']:>8.1f} "
            f"{r['avg_input_tokens']:>7.1f} {mode}"
        )
    print(f"\nSaved summary CSV -> {csv_path}")


if __name__ == "__main__":
    main()
