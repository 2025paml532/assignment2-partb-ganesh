"""Pydantic v2 I/O schemas for Prompt 1: kyc_extractor."""

from typing import Literal
from pydantic import BaseModel, Field, model_validator

from schemas.common import BeneficialOwner, EntityType, MaskedIdentityDoc


class KycExtractInput(BaseModel):
    case_id: str = Field(pattern=r"^KYC[_-][A-Z0-9_-]{3,24}$")
    submission_channel: Literal["BRANCH_PORTAL", "CORPORATE_DESK", "VIDEO_CIP", "RM_UPLOAD"]
    raw_intake_text: str = Field(min_length=20, max_length=15000)


class KycExtractOutput(BaseModel):
    customer_alias: str = Field(min_length=2, max_length=120)
    entity_type: EntityType
    jurisdiction_country: str = Field(pattern=r"^[A-Z]{2}$", description="Primary domicile ISO-2 code")
    cross_border_countries: list[str] = Field(
        default_factory=list,
        description="Additional ISO-2 jurisdictions in trade/remittances",
    )
    annual_turnover_or_income_inr: float = Field(ge=0.0)
    declared_monthly_volume_inr: float = Field(ge=0.0)
    pan_status: Literal["PRESENT_VERIFIED", "PRESENT_UNVERIFIED", "FORM_60_SUBMITTED", "MISSING"]
    identity_documents: list[MaskedIdentityDoc] = Field(default_factory=list)
    beneficial_owners: list[BeneficialOwner] = Field(default_factory=list)
    pep_indicator: bool = False
    sanctions_or_fatf_flag: bool = False
    adverse_media_flag: bool = False
    source_of_funds_summary: str = Field(min_length=10, max_length=400)
    missing_critical_fields: list[str] = Field(default_factory=list)
    prompt_injection_detected: bool = False
    out_of_scope_flag: bool = False
    extraction_confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def enforce_rbi_extraction_rules(self) -> "KycExtractOutput":
        """Business rule: UBO ownership <= 100% and PAN/Form-60 mandatory check above INR 50,000."""
        if self.beneficial_owners:
            total_pct = sum(ubo.ownership_pct for ubo in self.beneficial_owners)
            if total_pct > 100.01:
                raise ValueError(
                    f"Aggregate beneficial owner shareholding ({total_pct:.2f}%) cannot exceed 100%."
                )

        if (
            not self.out_of_scope_flag
            and self.pan_status == "MISSING"
            and self.declared_monthly_volume_inr > 50000.0
            and "PAN_OR_FORM60" not in self.missing_critical_fields
        ):
            raise ValueError(
                "Business rule: PAN_OR_FORM60 must be listed in missing_critical_fields when "
                "pan_status is MISSING and declared monthly volume exceeds INR 50,000."
            )
        return self
