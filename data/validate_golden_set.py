"""Validates every case in data/golden_set.jsonl against all 8 Pydantic v2 input/output schemas."""

from __future__ import annotations

import json
from pathlib import Path

from schemas import (
    ComplianceBriefInput,
    ComplianceBriefOutput,
    ComplianceValidateInput,
    ComplianceValidateOutput,
    KycClassifyInput,
    KycClassifyOutput,
    KycExtractInput,
    KycExtractOutput,
)


def validate_golden_set(path: str | Path | None = None) -> list[dict]:
    if path is None:
        path = Path(__file__).resolve().parent / "golden_set.jsonl"
    path = Path(path)
    cases: list[dict] = []
    seen_ids: set[str] = set()

    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        case = json.loads(line)
        cid = case["case_id"]
        if cid in seen_ids:
            raise ValueError(f"Duplicate case_id {cid} at line {idx}")
        seen_ids.add(cid)

        # Stage 1 I/O
        KycExtractInput(
            case_id=cid,
            submission_channel=case["submission_channel"],
            raw_intake_text=case["raw_intake_text"],
        )
        ext_out = KycExtractOutput.model_validate(case["expected"]["kyc_extractor"])

        # Stage 2 I/O
        KycClassifyInput(
            case_id=cid,
            extracted_profile=ext_out,
            analyst_remarks=case.get("analyst_remarks", ""),
        )
        cls_out = KycClassifyOutput.model_validate(case["expected"]["kyc_risk_classifier"])

        # Stage 3 I/O
        ComplianceValidateInput(
            case_id=cid,
            extracted_profile=ext_out,
            risk_classification=cls_out,
        )
        val_out = ComplianceValidateOutput.model_validate(case["expected"]["compliance_validator"])

        # Stage 4 I/O
        ComplianceBriefInput(
            case_id=cid,
            extracted_profile=ext_out,
            risk_classification=cls_out,
            validation_report=val_out,
        )
        ComplianceBriefOutput.model_validate(case["expected"]["compliance_brief"])

        cases.append(case)
    return cases


if __name__ == "__main__":
    loaded = validate_golden_set()
    edge_count = sum(1 for c in loaded if c.get("is_edge_or_adversarial"))
    print(f"Validated {len(loaded)} golden-set cases ({edge_count} edge/adversarial) across all 8 Pydantic schemas.")
