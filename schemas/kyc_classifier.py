"""Pydantic v2 I/O schemas for Prompt 2: kyc_risk_classifier."""

from typing import Literal
from pydantic import BaseModel, Field, model_validator

from schemas.common import EscalationTeam, RiskTier
from schemas.kyc_extractor import KycExtractOutput


class KycClassifyInput(BaseModel):
    case_id: str = Field(pattern=r"^KYC[_-][A-Z0-9_-]{3,24}$")
    extracted_profile: KycExtractOutput
    analyst_remarks: str = Field(default="", max_length=3000)


class KycClassifyOutput(BaseModel):
    risk_tier: RiskTier
    risk_score: int = Field(ge=0, le=100)
    periodic_updation_years: Literal[0, 2, 8, 10]
    edd_required: bool
    escalation_team: EscalationTeam | None = None
    sla_hours: int = Field(ge=1, le=168)
    risk_drivers: list[str] = Field(min_length=1, max_length=10)
    prompt_injection_detected: bool = False
    rationale: str = Field(min_length=25, max_length=600)

    @model_validator(mode="after")
    def enforce_rbi_risk_escalation_rules(self) -> "KycClassifyOutput":
        """Business rule (RBI KYC Master Direction Sec 38 & 41):
        - HIGH/PROHIBITED risk mandates EDD=True, an escalation_team, SLA <= 24h (<=4h for PROHIBITED),
          and periodic_updation_years <= 2 (0 for PROHIBITED).
        - LOW risk must have periodic_updation_years == 10; MEDIUM must be <= 8.
        """
        if self.risk_tier in {RiskTier.HIGH, RiskTier.PROHIBITED}:
            if not self.edd_required:
                raise ValueError("HIGH and PROHIBITED customers must set edd_required=True.")
            if self.escalation_team is None:
                raise ValueError("HIGH and PROHIBITED customers must specify an escalation_team.")
            if self.sla_hours > 24:
                raise ValueError("HIGH and PROHIBITED risk cases must have sla_hours <= 24.")
            if self.periodic_updation_years not in (0, 2):
                raise ValueError("HIGH/PROHIBITED risk periodic_updation_years must be 2 or 0.")

        if self.risk_tier == RiskTier.PROHIBITED:
            if self.sla_hours > 4:
                raise ValueError("PROHIBITED cases must escalate within sla_hours <= 4.")
            if self.periodic_updation_years != 0:
                raise ValueError("PROHIBITED cases cannot have periodic updation > 0.")

        if self.risk_tier == RiskTier.LOW and self.periodic_updation_years != 10:
            raise ValueError("LOW risk customers under RBI MD Sec 38 require periodic_updation_years=10.")

        if self.risk_tier == RiskTier.MEDIUM and self.periodic_updation_years > 8:
            raise ValueError("MEDIUM risk customers under RBI MD Sec 38 require periodic_updation_years<=8.")

        return self
