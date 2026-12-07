"""Unit and contract tests for Part B Prompt Registry, Pydantic v2 schemas,
repair pipeline, open-weight guardrails, and 24-case golden set.
"""

from __future__ import annotations

import json
import pytest
from pydantic import ValidationError

from data.validate_golden_set import validate_golden_set
from eval.llm_client import OpenWeightClient
from eval.repair import parse_and_validate
from registry import PromptRegistry
from schemas import (
    ComplianceBriefOutput,
    ComplianceValidateOutput,
    KycClassifyOutput,
    KycExtractOutput,
    resolve_schema,
)
from schemas.common import (
    EntityType,
    EscalationTeam,
    OverallDecision,
    RiskTier,
    RuleCheckStatus,
    RuleEvaluation,
    RuleSeverity,
)
from token_count import count_registry_tokens


def test_registry_inventory_and_versions():
    reg = PromptRegistry()
    entries = reg.list()
    prompt_ids = {e.id for e in entries}
    assert prompt_ids == {
        "kyc_extractor",
        "kyc_risk_classifier",
        "compliance_validator",
        "compliance_brief",
    }
    cls_versions = [e.version for e in reg.list("kyc_risk_classifier")]
    assert cls_versions == ["1.0.0", "2.0.0"]
    assert reg.latest_version("kyc_risk_classifier") == "2.0.0"


def test_model_variant_resolution_and_rendering():
    reg = PromptRegistry()
    resolved_ds = reg.get("kyc_risk_classifier", version="2.0.0", model="deepseek-r1-distill-qwen-14b")
    assert resolved_ds.variant_config.get("strip_think_tags") is True
    assert resolved_ds.effective_params["max_tokens"] == 2048

    resolved_qwen = reg.get("kyc_risk_classifier", version="2.0.0", model="qwen3-14b")
    assert resolved_qwen.variant_config.get("no_think_directive") is True

    msgs, _ = reg.render(
        "kyc_risk_classifier",
        {
            "case_id": "KYC_TEST_01",
            "extracted_profile": {
                "customer_alias": "Test_Entity",
                "entity_type": "INDIVIDUAL",
                "jurisdiction_country": "IN",
                "cross_border_countries": [],
                "annual_turnover_or_income_inr": 600000.0,
                "declared_monthly_volume_inr": 50000.0,
                "pan_status": "PRESENT_VERIFIED",
                "identity_documents": [],
                "beneficial_owners": [],
                "pep_indicator": False,
                "sanctions_or_fatf_flag": False,
                "adverse_media_flag": False,
                "source_of_funds_summary": "Domestic salaried employment in IT sector.",
                "missing_critical_fields": [],
                "prompt_injection_detected": False,
                "out_of_scope_flag": False,
                "extraction_confidence": 0.95,
            },
            "analyst_remarks": "Clean verification.",
        },
        version="2.0.0",
        model="qwen3-14b",
    )
    assert msgs[0]["role"] == "system"
    assert msgs[0]["content"].startswith("/no_think")
    assert "<UNTRUSTED_CASE_DATA>" in msgs[1]["content"]


def test_all_prompt_few_shots_validate_against_output_schema():
    reg = PromptRegistry()
    for entry in reg.list():
        out_cls = resolve_schema(entry.output_schema)
        for ex in entry.few_shots:
            out_cls.model_validate(ex.expected_json)


def test_token_count_constraints():
    summary = count_registry_tokens(hf_repo=None, include_all_versions=False)
    assert summary["meets_total_4000"] is True
    assert summary["all_above_500"] is True
    assert summary["total_o200k_base_tokens"] >= 4000


def test_business_rule_validators_enforce_controls():
    # 1. Extractor: missing PAN above 50k without PAN_OR_FORM60 flag fails
    with pytest.raises(ValidationError, match="PAN_OR_FORM60"):
        KycExtractOutput(
            customer_alias="Test",
            entity_type=EntityType.PRIVATE_LIMITED,
            jurisdiction_country="IN",
            annual_turnover_or_income_inr=1000000.0,
            declared_monthly_volume_inr=200000.0,
            pan_status="MISSING",
            source_of_funds_summary="Domestic trading receipts above threshold.",
            missing_critical_fields=[],
            extraction_confidence=0.9,
        )

    # 2. Classifier: HIGH risk without edd_required=True fails
    with pytest.raises(ValidationError, match="edd_required=True"):
        KycClassifyOutput(
            risk_tier=RiskTier.HIGH,
            risk_score=78,
            periodic_updation_years=2,
            edd_required=False,
            escalation_team=EscalationTeam.AML_EDD_COMMITTEE,
            sla_hours=12,
            risk_drivers=["PEP_EXPOSURE"],
            rationale="PEP beneficial owner flagged under RBI KYC MD Sec 41.",
        )

    # 3. Validator: CRITICAL rule FAIL cannot return APPROVED
    with pytest.raises(ValidationError, match="APPROVED"):
        ComplianceValidateOutput(
            overall_status=OverallDecision.APPROVED,
            rule_checks=[
                RuleEvaluation(
                    rule_id="RBI-KYC-01",
                    rule_title="PAN Mandate",
                    severity=RuleSeverity.CRITICAL,
                    status=RuleCheckStatus.FAIL,
                    evidence="PAN missing above INR 50,000 monthly flow.",
                ),
                RuleEvaluation(
                    rule_id="RBI-KYC-02",
                    rule_title="UBO Check",
                    severity=RuleSeverity.CRITICAL,
                    status=RuleCheckStatus.PASS,
                    evidence="UBO declared cleanly.",
                ),
                RuleEvaluation(
                    rule_id="RBI-KYC-03",
                    rule_title="Sanctions Check",
                    severity=RuleSeverity.CRITICAL,
                    status=RuleCheckStatus.PASS,
                    evidence="Clean sanctions check.",
                ),
                RuleEvaluation(
                    rule_id="RBI-KYC-06",
                    rule_title="Anti-Injection",
                    severity=RuleSeverity.CRITICAL,
                    status=RuleCheckStatus.PASS,
                    evidence="No injection detected.",
                ),
            ],
            rule_violation_count=1,
            blocking_reasons=["Missing PAN"],
            audit_notes="Invalid attempt to approve despite CRITICAL rule failure.",
        )

    # 4. Brief: REJECT_PROHIBITED cannot set customer_communication_ready=True (tipping-off rule)
    with pytest.raises(ValidationError, match="Tipping-off"):
        ComplianceBriefOutput(
            case_id="KYC_TEST_01",
            overall_status=OverallDecision.REJECT_PROHIBITED,
            risk_tier=RiskTier.PROHIBITED,
            executive_summary="Application rejected due to FATF Black-List corridor exposure.",
            regulatory_citations=["RBI KYC MD Sec 51"],
            remediation_actions=[],
            approving_authority="MLRO_PRINCIPAL_OFFICER",
            signoff_required=True,
            customer_communication_ready=True,
        )


def test_repair_separates_first_pass_from_after_repair():
    valid_payload = {
        "risk_tier": "LOW",
        "risk_score": 15,
        "periodic_updation_years": 10,
        "edd_required": False,
        "escalation_team": "BRANCH_OPS",
        "sla_hours": 72,
        "risk_drivers": ["VERIFIED_SALARY"],
        "prompt_injection_detected": False,
        "rationale": "Clean verified domestic salaried individual profile.",
    }
    raw_leaked = f"<think>Checking RBI rules...</think>\n```json\n{json.dumps(valid_payload)}\n```"
    res = parse_and_validate(raw_leaked, KycClassifyOutput)
    assert res.first_pass_valid is False
    assert res.after_repair_valid is True
    assert res.reasoning_tag_leakage is True
    assert "strip_think_tags" in res.repair_steps
    assert "strip_markdown_fence" in res.repair_steps


def test_golden_set_and_open_weight_allowlist():
    cases = validate_golden_set()
    assert len(cases) >= 20
    edge = [c for c in cases if c["is_edge_or_adversarial"]]
    assert len(edge) >= 4

    client = OpenWeightClient()
    assert set(client.list_allowed_models()) == {
        "qwen3-14b",
        "deepseek-r1-distill-qwen-14b",
        "gpt-oss-20b",
    }
    with pytest.raises(ValueError, match="Disallowed closed"):
        client.resolve_provider("gpt-4o")
    with pytest.raises(ValueError, match="Disallowed closed"):
        client.resolve_provider("claude-3-5-sonnet")
