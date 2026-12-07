"""Pydantic v2 I/O schemas for Prompt 3: compliance_validator."""

from pydantic import BaseModel, Field, model_validator

from schemas.common import (
    OverallDecision,
    RuleCheckStatus,
    RuleEvaluation,
    RuleSeverity,
)
from schemas.kyc_classifier import KycClassifyOutput
from schemas.kyc_extractor import KycExtractOutput


class ComplianceValidateInput(BaseModel):
    case_id: str = Field(pattern=r"^KYC[_-][A-Z0-9_-]{3,24}$")
    extracted_profile: KycExtractOutput
    risk_classification: KycClassifyOutput


class ComplianceValidateOutput(BaseModel):
    overall_status: OverallDecision
    rule_checks: list[RuleEvaluation] = Field(min_length=4, max_length=16)
    rule_violation_count: int = Field(ge=0, le=16)
    blocking_reasons: list[str] = Field(default_factory=list)
    senior_management_signoff_required: bool = False
    str_filing_recommended: bool = False
    audit_notes: str = Field(min_length=25, max_length=700)

    @model_validator(mode="after")
    def enforce_validation_consistency(self) -> "ComplianceValidateOutput":
        """Business rule: Critical rule FAIL or >0 blocking violations cannot yield APPROVED,
        and rule_violation_count must match actual FAIL count."""
        actual_fails = sum(1 for rc in self.rule_checks if rc.status == RuleCheckStatus.FAIL)
        if self.rule_violation_count != actual_fails:
            raise ValueError(
                f"rule_violation_count ({self.rule_violation_count}) must equal exact count of "
                f"FAIL entries in rule_checks ({actual_fails})."
            )

        has_critical_fail = any(
            rc.severity == RuleSeverity.CRITICAL and rc.status == RuleCheckStatus.FAIL
            for rc in self.rule_checks
        )
        if has_critical_fail and self.overall_status == OverallDecision.APPROVED:
            raise ValueError(
                "Business rule violation: overall_status cannot be APPROVED when a CRITICAL rule FAILS."
            )

        if self.overall_status == OverallDecision.REJECT_PROHIBITED and not self.senior_management_signoff_required:
            raise ValueError(
                "Business rule violation: REJECT_PROHIBITED requires senior_management_signoff_required=True."
            )

        if self.overall_status != OverallDecision.APPROVED and not self.blocking_reasons:
            raise ValueError(
                "Non-APPROVED decisions must include at least one entry in blocking_reasons."
            )
        return self
