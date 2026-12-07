"""Pydantic v2 I/O schemas for Prompt 4: compliance_brief."""

from typing import Literal
from pydantic import BaseModel, Field, model_validator

from schemas.common import OverallDecision, RemediationAction, RiskTier
from schemas.compliance_validator import ComplianceValidateOutput
from schemas.kyc_classifier import KycClassifyOutput
from schemas.kyc_extractor import KycExtractOutput


class ComplianceBriefInput(BaseModel):
    case_id: str = Field(pattern=r"^KYC[_-][A-Z0-9_-]{3,24}$")
    extracted_profile: KycExtractOutput
    risk_classification: KycClassifyOutput
    validation_report: ComplianceValidateOutput


class ComplianceBriefOutput(BaseModel):
    case_id: str = Field(pattern=r"^KYC[_-][A-Z0-9_-]{3,24}$")
    overall_status: OverallDecision
    risk_tier: RiskTier
    executive_summary: str = Field(min_length=40, max_length=600)
    regulatory_citations: list[str] = Field(min_length=1, max_length=10)
    remediation_actions: list[RemediationAction] = Field(default_factory=list)
    approving_authority: Literal[
        "BRANCH_COMPLIANCE_OFFICER",
        "REGIONAL_KYC_HEAD",
        "AML_EDD_COMMITTEE",
        "MLRO_PRINCIPAL_OFFICER",
    ]
    signoff_required: bool
    customer_communication_ready: bool

    @model_validator(mode="after")
    def enforce_signoff_governance(self) -> "ComplianceBriefOutput":
        """Business rule: ESCALATE_EDD and REJECT_PROHIBITED require MLRO or AML Committee
        authority, signoff_required=True, and actionable steps."""
        if self.overall_status in {OverallDecision.ESCALATE_EDD, OverallDecision.REJECT_PROHIBITED}:
            if self.approving_authority not in {"AML_EDD_COMMITTEE", "MLRO_PRINCIPAL_OFFICER"}:
                raise ValueError(
                    "ESCALATE_EDD / REJECT_PROHIBITED briefs require AML_EDD_COMMITTEE or "
                    "MLRO_PRINCIPAL_OFFICER as approving_authority."
                )
            if not self.signoff_required:
                raise ValueError("signoff_required must be True for ESCALATE_EDD / REJECT_PROHIBITED.")

        if self.overall_status == OverallDecision.HOLD_MISSING_DOCS and not self.remediation_actions:
            raise ValueError("HOLD_MISSING_DOCS brief must list at least one remediation action.")

        if self.overall_status == OverallDecision.REJECT_PROHIBITED and self.customer_communication_ready:
            raise ValueError(
                "Tipping-off prevention (PMLA Sec 12/Rule 7): customer_communication_ready must be False "
                "for REJECT_PROHIBITED / potential STR cases prior to MLRO clearance."
            )
        return self
