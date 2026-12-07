"""Schema registry helper mapping dotted schema paths to Pydantic v2 classes."""

from schemas.kyc_extractor import KycExtractInput, KycExtractOutput
from schemas.kyc_classifier import KycClassifyInput, KycClassifyOutput
from schemas.compliance_validator import ComplianceValidateInput, ComplianceValidateOutput
from schemas.compliance_brief import ComplianceBriefInput, ComplianceBriefOutput

SCHEMA_MAP = {
    "schemas.kyc_extractor.KycExtractInput": KycExtractInput,
    "schemas.kyc_extractor.KycExtractOutput": KycExtractOutput,
    "schemas.kyc_classifier.KycClassifyInput": KycClassifyInput,
    "schemas.kyc_classifier.KycClassifyOutput": KycClassifyOutput,
    "schemas.compliance_validator.ComplianceValidateInput": ComplianceValidateInput,
    "schemas.compliance_validator.ComplianceValidateOutput": ComplianceValidateOutput,
    "schemas.compliance_brief.ComplianceBriefInput": ComplianceBriefInput,
    "schemas.compliance_brief.ComplianceBriefOutput": ComplianceBriefOutput,
}


def resolve_schema(dotted_path: str):
    if dotted_path not in SCHEMA_MAP:
        raise KeyError(f"Unknown schema path: {dotted_path}")
    return SCHEMA_MAP[dotted_path]


__all__ = [
    "SCHEMA_MAP",
    "resolve_schema",
    "KycExtractInput",
    "KycExtractOutput",
    "KycClassifyInput",
    "KycClassifyOutput",
    "ComplianceValidateInput",
    "ComplianceValidateOutput",
    "ComplianceBriefInput",
    "ComplianceBriefOutput",
]
