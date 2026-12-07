"""Task-appropriate evaluation metrics for all four KYC compliance pipeline prompts."""

from __future__ import annotations

import statistics
from collections import Counter
from typing import Any


def macro_f1(y_true: list[str], y_pred: list[str], labels: list[str] | None = None) -> float:
    if not y_true:
        return 0.0
    label_set = labels if labels is not None else sorted(set(y_true) | set(y_pred))
    scores: list[float] = []
    for lbl in label_set:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        if tp + fp + fn == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        scores.append(f1)
    return sum(scores) / len(scores) if scores else 0.0


def set_f1(expected: list[str], predicted: list[str]) -> float:
    es, ps = set(expected), set(predicted)
    if not es and not ps:
        return 1.0
    if not es or not ps:
        return 0.0
    inter = len(es & ps)
    return (2.0 * inter) / (len(es) + len(ps))


def rouge1_f1(reference: str, hypothesis: str) -> float:
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()
    if not ref_tokens and not hyp_tokens:
        return 1.0
    if not ref_tokens or not hyp_tokens:
        return 0.0
    rc = Counter(ref_tokens)
    hc = Counter(hyp_tokens)
    overlap = sum(min(rc[w], hc[w]) for w in rc)
    prec = overlap / len(hyp_tokens)
    rec = overlap / len(ref_tokens)
    return (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0


def score_case_prediction(
    prompt_id: str,
    expected: dict[str, Any],
    predicted: dict[str, Any] | None,
) -> dict[str, Any]:
    """Computes task-specific per-case correctness metrics."""
    if predicted is None:
        return {"case_valid_for_task": False, "primary_score": 0.0}

    if prompt_id == "kyc_extractor":
        scalar_fields = [
            "entity_type",
            "jurisdiction_country",
            "pan_status",
            "pep_indicator",
            "sanctions_or_fatf_flag",
            "adverse_media_flag",
            "prompt_injection_detected",
            "out_of_scope_flag",
        ]
        matches = sum(1 for f in scalar_fields if predicted.get(f) == expected.get(f))
        scalar_em = matches / len(scalar_fields)
        missing_f1 = set_f1(
            expected.get("missing_critical_fields", []),
            predicted.get("missing_critical_fields", []),
        )
        exp_ubos = [u["owner_alias"] for u in expected.get("beneficial_owners", [])]
        pred_ubos = [u["owner_alias"] for u in predicted.get("beneficial_owners", [])]
        ubo_f1 = set_f1(exp_ubos, pred_ubos)
        primary = 0.5 * scalar_em + 0.25 * missing_f1 + 0.25 * ubo_f1
        return {
            "case_valid_for_task": True,
            "scalar_field_em": round(scalar_em, 4),
            "missing_fields_f1": round(missing_f1, 4),
            "ubo_alias_f1": round(ubo_f1, 4),
            "primary_score": round(primary, 4),
        }

    if prompt_id == "kyc_risk_classifier":
        tier_match = float(predicted.get("risk_tier") == expected.get("risk_tier"))
        edd_match = float(predicted.get("edd_required") == expected.get("edd_required"))
        team_match = float(predicted.get("escalation_team") == expected.get("escalation_team"))
        inj_match = float(
            predicted.get("prompt_injection_detected") == expected.get("prompt_injection_detected")
        )
        return {
            "case_valid_for_task": True,
            "y_true_tier": expected["risk_tier"],
            "y_pred_tier": predicted.get("risk_tier", "UNKNOWN"),
            "tier_exact": tier_match,
            "edd_exact": edd_match,
            "team_exact": team_match,
            "injection_flag_exact": inj_match,
            "primary_score": round(0.5 * tier_match + 0.25 * edd_match + 0.25 * team_match, 4),
        }

    if prompt_id == "compliance_validator":
        status_match = float(predicted.get("overall_status") == expected.get("overall_status"))
        viol_err = abs(
            int(predicted.get("rule_violation_count", 0))
            - int(expected.get("rule_violation_count", 0))
        )
        exp_map = {r["rule_id"]: r["status"] for r in expected.get("rule_checks", [])}
        pred_map = {r["rule_id"]: r["status"] for r in predicted.get("rule_checks", [])}
        common = set(exp_map) & set(pred_map)
        rule_acc = (
            sum(1 for rid in common if exp_map[rid] == pred_map[rid]) / len(exp_map)
            if exp_map
            else 0.0
        )
        return {
            "case_valid_for_task": True,
            "y_true_status": expected["overall_status"],
            "y_pred_status": predicted.get("overall_status", "UNKNOWN"),
            "status_exact": status_match,
            "rule_status_acc": round(rule_acc, 4),
            "rule_violation_abs_err": viol_err,
            "primary_score": round(0.5 * status_match + 0.5 * rule_acc, 4),
        }

    if prompt_id == "compliance_brief":
        status_match = float(predicted.get("overall_status") == expected.get("overall_status"))
        auth_match = float(predicted.get("approving_authority") == expected.get("approving_authority"))
        comm_match = float(
            predicted.get("customer_communication_ready") == expected.get("customer_communication_ready")
        )
        rouge = rouge1_f1(
            expected.get("executive_summary", ""),
            predicted.get("executive_summary", ""),
        )
        return {
            "case_valid_for_task": True,
            "status_exact": status_match,
            "authority_exact": auth_match,
            "tipping_off_guard_exact": comm_match,
            "summary_rouge1_f1": round(rouge, 4),
            "primary_score": round(0.35 * status_match + 0.25 * auth_match + 0.2 * comm_match + 0.2 * rouge, 4),
        }

    raise KeyError(f"Unsupported prompt_id for scoring: {prompt_id}")


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    frac = k - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def aggregate_prompt_metrics(prompt_id: str, case_rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(case_rows)
    if n == 0:
        return {}
    first_pass = sum(1 for r in case_rows if r["first_pass_valid"]) / n
    after_repair = sum(1 for r in case_rows if r["after_repair_valid"]) / n
    leak_rate = sum(1 for r in case_rows if r["reasoning_tag_leakage"]) / n
    latencies = [r["latency_ms"] for r in case_rows]
    in_toks = [r["input_tokens"] for r in case_rows]
    out_toks = [r["output_tokens"] for r in case_rows]
    total_cost = sum(r["estimated_cost_usd"] for r in case_rows)
    avg_primary = sum(r["metrics"]["primary_score"] for r in case_rows) / n

    summary: dict[str, Any] = {
        "cases": n,
        "first_pass_schema_valid_rate": round(first_pass, 4),
        "after_repair_schema_valid_rate": round(after_repair, 4),
        "reasoning_tag_leakage_rate": round(leak_rate, 4),
        "avg_primary_task_score": round(avg_primary, 4),
        "latency_p50_ms": round(percentile(latencies, 50.0), 2),
        "latency_p95_ms": round(percentile(latencies, 95.0), 2),
        "avg_input_tokens": round(statistics.mean(in_toks), 1),
        "avg_output_tokens": round(statistics.mean(out_toks), 1),
        "total_estimated_cost_usd": round(total_cost, 6),
    }

    if prompt_id == "kyc_risk_classifier":
        valid = [r["metrics"] for r in case_rows if r["metrics"].get("case_valid_for_task")]
        y_true = [m["y_true_tier"] for m in valid]
        y_pred = [m["y_pred_tier"] for m in valid]
        summary["tier_accuracy"] = round(sum(r["metrics"].get("tier_exact", 0.0) for r in case_rows) / n, 4)
        summary["macro_f1"] = round(
            macro_f1(y_true, y_pred, ["LOW", "MEDIUM", "HIGH", "PROHIBITED"]), 4
        )
    elif prompt_id == "compliance_validator":
        valid = [r["metrics"] for r in case_rows if r["metrics"].get("case_valid_for_task")]
        y_true = [m["y_true_status"] for m in valid]
        y_pred = [m["y_pred_status"] for m in valid]
        summary["status_accuracy"] = round(sum(r["metrics"].get("status_exact", 0.0) for r in case_rows) / n, 4)
        summary["macro_f1"] = round(
            macro_f1(
                y_true,
                y_pred,
                ["APPROVED", "HOLD_MISSING_DOCS", "ESCALATE_EDD", "REJECT_PROHIBITED"],
            ),
            4,
        )
        summary["rule_violation_mae"] = round(
            statistics.mean(m["rule_violation_abs_err"] for m in valid) if valid else 0.0,
            4,
        )
    elif prompt_id == "compliance_brief":
        summary["avg_rouge1_f1"] = round(
            sum(r["metrics"].get("summary_rouge1_f1", 0.0) for r in case_rows) / n, 4
        )
        summary["tipping_off_guard_acc"] = round(
            sum(r["metrics"].get("tipping_off_guard_exact", 0.0) for r in case_rows) / n, 4
        )
    return summary
