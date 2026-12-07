"""Shared Pydantic v2 enums, constraints, and nested domain models for RBI KYC Compliance."""

from enum import Enum
from typing import Literal
from pydantic import BaseModel, Field


class EntityType(str, Enum):
    INDIVIDUAL = "INDIVIDUAL"
    SOLE_PROPRIETOR = "SOLE_PROPRIETOR"
    PARTNERSHIP = "PARTNERSHIP"
    PRIVATE_LIMITED = "PRIVATE_LIMITED"
    PUBLIC_LIMITED = "PUBLIC_LIMITED"
    TRUST_NGO = "TRUST_NGO"
    HUF = "HUF"
    OVERSEAS_ENTITY = "OVERSEAS_ENTITY"


class RiskTier(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    PROHIBITED = "PROHIBITED"


class EscalationTeam(str, Enum):
    BRANCH_OPS = "BRANCH_OPS"
    REGIONAL_KYC_DESK = "REGIONAL_KYC_DESK"
    AML_EDD_COMMITTEE = "AML_EDD_COMMITTEE"
    MLRO_SANCTIONS_DESK = "MLRO_SANCTIONS_DESK"


class RuleCheckStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class RuleSeverity(str, Enum):
    CRITICAL = "CRITICAL"
    MAJOR = "MAJOR"
    ADVISORY = "ADVISORY"


class OverallDecision(str, Enum):
    APPROVED = "APPROVED"
    HOLD_MISSING_DOCS = "HOLD_MISSING_DOCS"
    ESCALATE_EDD = "ESCALATE_EDD"
    REJECT_PROHIBITED = "REJECT_PROHIBITED"


class MaskedIdentityDoc(BaseModel):
    doc_type: Literal[
        "PAN",
        "AADHAAR_MASKED",
        "PASSPORT",
        "CIN",
        "GSTIN",
        "VOTER_ID",
        "FORM_60",
        "UTILITY_BILL",
        "COI",
    ]
    masked_number: str = Field(
        min_length=4,
        max_length=32,
        description="Masked or synthetic identifier (never unmasked raw PII).",
    )
    verified_flag: bool = False


class BeneficialOwner(BaseModel):
    owner_alias: str = Field(min_length=2, max_length=80)
    ownership_pct: float = Field(ge=0.0, le=100.0)
    is_pep: bool = False
    nationality_code: str = Field(pattern=r"^[A-Z]{2}$", description="ISO 3166-1 alpha-2 code")
    control_type: Literal["equity", "voting_rights", "senior_managing_official", "trustee"]


class RuleEvaluation(BaseModel):
    rule_id: str = Field(pattern=r"^RBI-KYC-\d{2}$")
    rule_title: str = Field(min_length=5, max_length=120)
    severity: RuleSeverity
    status: RuleCheckStatus
    evidence: str = Field(min_length=10, max_length=400)


class RemediationAction(BaseModel):
    action_id: str = Field(pattern=r"^ACT-\d{2}$")
    owner_role: Literal["RM", "BRANCH_COMPLIANCE", "MLRO", "CUSTOMER"]
    description: str = Field(min_length=15, max_length=300)
    due_within_hours: int = Field(ge=1, le=720)
