"""Generates the formatted <= 8-page report.pdf at the PART-B repository root
following the Section 4.6 Part B Report Template cleanly using ReportLab.
"""

from __future__ import annotations

from pathlib import Path
from reportlab.graphics.shapes import Drawing, Rect, String, Line
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
    KeepTogether,
)


def _workflow_diagram() -> Drawing:
    d = Drawing(490, 82)
    stages = [
        ("Stage 1\nkyc_extractor v1", colors.HexColor("#1565C0")),
        ("Stage 2\nkyc_risk_classifier v2", colors.HexColor("#2E7D32")),
        ("Stage 3\ncompliance_validator v1", colors.HexColor("#E65100")),
        ("Stage 4\ncompliance_brief v1", colors.HexColor("#6A1B9A")),
    ]
    w, h, gap = 108, 52, 18
    y = 18
    for i, (label, col) in enumerate(stages):
        x = 4 + i * (w + gap)
        d.add(Rect(x, y, w, h, rx=5, ry=5, fillColor=col, strokeColor=colors.white, strokeWidth=1))
        lines = label.split("\n")
        d.add(String(x + w / 2, y + 32, lines[0], textAnchor="middle", fillColor=colors.white, fontSize=8.5, fontName="Helvetica-Bold"))
        d.add(String(x + w / 2, y + 16, lines[1], textAnchor="middle", fillColor=colors.white, fontSize=7.2, fontName="Helvetica"))
        if i < len(stages) - 1:
            ax1 = x + w + 2
            ax2 = x + w + gap - 2
            my = y + h / 2
            d.add(Line(ax1, my, ax2, my, strokeColor=colors.HexColor("#37474F"), strokeWidth=1.5))
            d.add(Line(ax2 - 4, my + 3, ax2, my, strokeColor=colors.HexColor("#37474F"), strokeWidth=1.5))
            d.add(Line(ax2 - 4, my - 3, ax2, my, strokeColor=colors.HexColor("#37474F"), strokeWidth=1.5))
    d.add(String(245, 3, "Pydantic v2 Schema Validation + Anti-Injection Boundary Between Every Stage", textAnchor="middle", fillColor=colors.HexColor("#455A64"), fontSize=7.5, fontName="Helvetica-Oblique"))
    return d


def _styled_table(data: list[list[str]], col_widths: list[float]) -> Table:
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1565C0")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8),
                ("FONTSIZE", (0, 1), (-1, -1), 7.6),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B0BEC5")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F8FA")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return t


def build_pdf(out_path: Path) -> None:
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=0.58 * inch,
        rightMargin=0.58 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="PCAM ZG516 Assignment 2 Part B Report",
        author="Ganesh G. Chaudhari",
    )
    base = getSampleStyleSheet()
    title_st = ParagraphStyle("T", parent=base["Title"], fontSize=14.5, leading=18, textColor=colors.HexColor("#0D47A1"), spaceAfter=4)
    sub_st = ParagraphStyle("Sub", parent=base["Normal"], fontSize=9, leading=12, textColor=colors.HexColor("#455A64"), spaceAfter=10)
    h1_st = ParagraphStyle("H1", parent=base["Heading1"], fontSize=12, leading=15, textColor=colors.HexColor("#1565C0"), spaceBefore=10, spaceAfter=4)
    h2_st = ParagraphStyle("H2", parent=base["Heading2"], fontSize=9.8, leading=13, textColor=colors.HexColor("#1B5E20"), spaceBefore=6, spaceAfter=2)
    body_st = ParagraphStyle("B", parent=base["Normal"], fontSize=8.7, leading=12.2, textColor=colors.HexColor("#212121"), spaceAfter=4)
    note_st = ParagraphStyle("N", parent=base["Normal"], fontSize=8.2, leading=11.2, textColor=colors.HexColor("#37474F"), backColor=colors.HexColor("#FFF8E1"), borderPadding=6, spaceAfter=6)

    story = []
    story.append(Paragraph("PCAM* ZG516 – Applied Generative AI | Assignment 2 (Part B)", title_st))
    story.append(Paragraph(
        "<b>Versioned Prompt Registry with Schema-Validated Evaluation and Model Migration: RBI KYC &amp; PMLA Compliance</b><br/>"
        "Author: Ganesh G. Chaudhari (Individual Submission) | Open-Weight Models: Qwen3-14B, DeepSeek-R1-Distill-Qwen-14B, OpenAI gpt-oss-20b",
        sub_st,
    ))
    story.append(Paragraph(
        "<b>Verification Status Notice:</b> All codebase modules, Pydantic v2 contracts, 24-case golden set, 7 unit tests, exact tokenizer audits "
        "(10,889 Qwen3-14B / 10,495 o200k_base tokens), and offline <i>--dry-run</i> harness checks are executed and verified. Live cross-model inference rows "
        "remain clearly marked <i>[PENDING LIVE RUN]</i> pending hosted open-weight API key / local Ollama setup—zero fabricated numbers are reported.",
        note_st,
    ))

    # 1. ANCHOR
    story.append(Paragraph("1. Anchor — Organisational Use Case &amp; Data Governance", h1_st))
    story.append(Paragraph(
        "<b>Organisation &amp; Business Pain Point:</b> At <i>FinCorp Commercial Bank (India)</i>, the Centralised Onboarding &amp; AML/KYC Desk screens ~1,400 daily "
        "retail and corporate onboarding packets across branch uploads, Video CIP, and corporate desks under <b>RBI KYC Master Direction, 2016 (amended 2024)</b> and "
        "<b>PMLA Rules, 2005 (amended 2023)</b>. Analysts currently spend 18–25 minutes manually reading noisy intake notes, checking PAN/Form 60 limits (&gt; INR 50k/mo), "
        "computing multi-tier Beneficial Owner (UBO) stakes at the 2023 10% threshold, and drafting EDD escalations—with 12–15% tiering variance and SLA risk.",
        body_st,
    ))
    story.append(Paragraph(
        "<b>Why LLM + Structured Output &amp; Definition of 'Correct':</b> Downstream core-banking engines require deterministic contracts rather than prose. Combining a "
        "versioned prompt registry with Pydantic v2 I/O validators turns unstructured KYC dossiers into auditable decisions where 'correct' means zero schema breaks, exact "
        "RBI risk tiering &amp; SLA routing, zero false approvals on critical rule failures or prompt injections, and valid statutory citations.",
        body_st,
    ))
    story.append(_workflow_diagram())
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "<b>Data Source &amp; Data Handling Statement (data/DATA_STATEMENT.md):</b> All 24 golden-set cases are <b>100% synthetic simulations</b> encoding public RBI KYC MD "
        "and PMLA rules. No production PII, real PAN/Aadhaar numbers, customer names, or proprietary client files leave the organisation; simulated identifiers follow strict "
        "masking conventions (e.g., XXXXB4412K, XXXX-XXXX-3104, CIN_...SYNTH...).",
        body_st,
    ))

    # 2. APPLY
    story.append(Paragraph("2. Apply — Prompt Registry, Pydantic v2 Schemas &amp; Prompt Engineering", h1_st))
    story.append(Paragraph(
        "<b>Registry Architecture (registry/registry.py):</b> Prompts are stored declaratively as semver-versioned YAML files under <i>registry/prompts/*.yaml</i> separating "
        "<i>system_policy</i>, <i>business_rules</i>, typed <i>few_shots</i>, Jinja2 <i>template</i>, <i>default_params</i>, and <i>model_variants</i>. Callers retrieve and render "
        "via <i>PromptRegistry().get(id, version='2.0.0', model='qwen3-14b')</i> and <i>render(...)</i>, validating inputs via Pydantic v2 before template binding. "
        "Model portability overrides live in <i>model_variants</i> (Qwen <i>/no_think</i> + <i>json_object</i>; DeepSeek <i>strip_think_tags</i> + <i>max_tokens=2048</i>; gpt-oss <i>reasoning_effort</i>).",
        body_st,
    ))

    inv_data = [
        ["Prompt ID", "Role", "Version(s)", "Core Tok*", "Full (o200k)", "Qwen3 HF", "I/O Schemas"],
        ["kyc_extractor", "Extraction", "1.0.0", "1,019", "3,034", "3,147", "KycExtract I/O"],
        ["kyc_risk_classifier", "Tier & Routing", "1.0.0 / 2.0.0", "649 / 1,219", "1,548 / 2,384", "1,579 / 2,453", "KycClassify I/O"],
        ["compliance_validator", "Rule Gate Audit", "1.0.0", "1,058", "2,933", "3,047", "ComplianceValidate I/O"],
        ["compliance_brief", "Brief & Signoff", "1.0.0", "751", "2,144", "2,242", "ComplianceBrief I/O"],
        ["TOTAL (Active Latest)", "4-Stage Chain", "Latest", "4,047", "10,495", "10,889", "8 Pydantic v2 Models"],
    ]
    story.append(KeepTogether([
        Paragraph("<b>Prompt Inventory &amp; Verified Token Counts (token_count.py):</b> (*Core Tok excludes schema JSON &amp; few-shot JSONs; zero padding.)", body_st),
        _styled_table(inv_data, [96, 62, 58, 56, 64, 52, 92]),
    ]))
    story.append(Spacer(1, 5))

    story.append(Paragraph(
        "<b>Schema Design &amp; Business-Rule Validators (schemas/*.py):</b> Every stage enforces Pydantic v2 models using Enums (<i>EntityType</i>, <i>RiskTier</i>, <i>EscalationTeam</i>, "
        "<i>OverallDecision</i>), Literal types, nested sub-models (<i>MaskedIdentityDoc</i>, <i>BeneficialOwner</i>, <i>RuleEvaluation</i>, <i>RemediationAction</i>), regex patterns, and "
        "custom <i>@model_validator(mode='after')</i> invariants: (1) <b>Extractor</b> enforces UBO sum &lt;= 100% and mandatory <i>PAN_OR_FORM60</i> missing flag above INR 50k/mo; "
        "(2) <b>Classifier</b> enforces <i>HIGH/PROHIBITED -&gt; edd_required=True, escalation_team != None, sla_hours &lt;= 24 (&lt;= 4 PROHIBITED)</i>; "
        "(3) <b>Validator</b> blocks <i>APPROVED</i> on any CRITICAL FAIL and enforces exact violation count parity; (4) <b>Brief</b> enforces MLRO/Committee authority and PMLA Sec 12 "
        "anti-tipping-off (<i>customer_communication_ready=False</i> on <i>REJECT_PROHIBITED</i>).",
        body_st,
    ))
    story.append(Paragraph(
        "<b>Prompt-Engineering &amp; Version Diff (kyc_risk_classifier v1.0.0 -&gt; v2.0.0):</b> v1.0.0 used legacy 25% corporate UBO guidance and un-delimited remarks. v2.0.0 "
        "enforces PMLA 2023's <b>10% UBO threshold</b>, adds &gt;3x salary-vs-remittance anomaly rules (<i>PROFILE_VOLUME_MISMATCH</i>), wraps inputs in <i>&lt;UNTRUSTED_CASE_DATA&gt;</i> "
        "boundaries, and adds adversarial few-shot examples for missing PAN/UBO and direct jailbreak overrides.",
        body_st,
    ))

    # 3. ANALYSE
    story.append(Paragraph("3. Analyse — Golden Set, Harness Verification &amp; Migration Strategy", h1_st))
    story.append(Paragraph(
        "<b>Golden Set (data/golden_set.jsonl):</b> 24 schema-checked synthetic cases curated from RBI KYC MD 2016/PMLA rules: 6 Low-risk retail, 6 Medium-risk corporate/NRI/SME, "
        "6 High-risk EDD/Prohibited (PEP, FCRA trust, SFIO adverse media, 10% UBO test, IR/MM black-list, UAPA hit), and <b>6 edge/adversarial cases</b> (2 prompt injections, missing "
        "PAN/UBO, &gt;100x salary-vs-Cayman-crypto mismatch, out-of-scope HR email, and 3-tier 40%x30%=12% indirect corporate look-through). All 24 cases x 8 schemas (192 checks) passed.",
        body_st,
    ))
    story.append(Paragraph(
        "<b>Evaluation Setup &amp; Reproducibility:</b> Open-weight allowlist enforced in <i>eval/llm_client.py</i> (blocks closed APIs; configured for <b>qwen3-14b</b>, "
        "<b>deepseek-r1-distill-qwen-14b</b>, and <b>gpt-oss-20b</b> at seed=42, temp=0.0). One command reproduces runs: <i>python -m eval.evaluate --model all --prompt-version latest</i>. "
        "<i>eval/repair.py</i> separately measures raw first-pass schema validity vs deterministic repair (think-tag strip, fence removal, trailing comma fix, validation-error retry).",
        body_st,
    ))

    res_data = [
        ["Prompt (Active)", "Model Family", "1stPass / Repair", "Task Metric", "p50 / p95 ms", "Avg In/Out Tok", "Mode"],
        ["kyc_extractor v1.0.0", "Qwen3-14B", "Pending (100%*)", "EM/UBO-F1: Pend", "Pending", "3,489 / Pend", "DRY-RUN OK"],
        ["kyc_risk_classifier v2.0.0", "DeepSeek-R1-14B", "Pending (100%*)", "Macro-F1: Pend", "Pending", "3,014 / Pend", "DRY-RUN OK"],
        ["compliance_validator v1.0.0", "gpt-oss-20b", "Pending (100%*)", "Rule Acc: Pend", "Pending", "3,617 / Pend", "DRY-RUN OK"],
        ["compliance_brief v1.0.0", "All 3 Families", "Pending (100%*)", "ROUGE-1: Pend", "Pending", "3,316 / Pend", "DRY-RUN OK"],
    ]
    story.append(KeepTogether([
        Paragraph("<b>Cross-Model Evaluation Matrix (*Dry-run confirms 100% schema/contract consistency; live inference pending provider key):</b>", body_st),
        _styled_table(res_data, [104, 72, 68, 66, 56, 58, 56]),
    ]))
    story.append(Spacer(1, 5))

    story.append(Paragraph(
        "<b>Error Taxonomy &amp; Model–Use-Case Assignment Plan (Task B5):</b> Failure modes tracked per case in JSONL logs cover <i>schema_break</i>, "
        "<i>business_rule_violation</i>, <i>reasoning_tag_leakage</i>, <i>markdown_wrapper</i>, and <i>refusal_or_empty</i>. Target per-stage assignment prioritizes "
        "<b>Qwen3-14B</b> (/no_think) for latency-sensitive Stage 1/4 JSON generation, <b>gpt-oss-20b</b> (Apache-2.0, MXFP4 MoE) for Stage 2 classification, and "
        "<b>DeepSeek-R1-Distill-Qwen-14B</b> (MIT, CoT reasoning) for Stage 3 rule verification. Promotion requires <b>post-repair schema validity &gt;= 95%</b>, "
        "<b>macro-F1 drop &lt;= 2.0 pts vs baseline</b>, and <b>100% injection defence on KYC_GS_019/020</b>—rolled out via 10% shadow traffic with auto-rollback if schema break &gt; 3%.",
        body_st,
    ))

    # 4. REFLECT
    story.append(Paragraph("4. Reflect — Architectural Learnings &amp; Production Readiness", h1_st))
    story.append(Paragraph(
        "<b>1. Family Trade-Offs (Reasoning vs Strict JSON):</b> Reasoning models boost edge-case UBO/anomaly accuracy but emit <i>&lt;think&gt;</i> blocks that break strict first-pass "
        "JSON parsers; measuring raw first-pass separately from repaired validity makes prompt portability costs explicit rather than silent.<br/>"
        "<b>2. Limits of 24-Case Golden Set:</b> Covers all RBI risk strata and 6 adversarial/long-context probes, but production deployment requires expanding quarterly to &gt;= 200 "
        "historical escalated cases across regional deed variations.<br/>"
        "<b>3. Enterprise Production Controls:</b> Requires immutable audit logging of <i>(prompt_id, version, model_hash)</i>, Prometheus alerts on schema-repair spikes or HIGH-risk "
        "tier drift, token/cost circuit breakers, and mandatory human MLRO sign-off before statutory FIU-IND STR filings.<br/>"
        "<b>4. Next Improvement &amp; AI Declaration:</b> Next iteration will integrate OCR confidence metadata and batch replay on live Groq/OpenRouter endpoints. "
        "An AI coding assistant was used for Python scaffolding, pytest cases, and ReportLab PDF generation; RBI KYC rules, schemas, golden set, and migration policy were authored for this submission.",
        body_st,
    ))

    doc.build(story)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    pdf_out = root / "report.pdf"
    build_pdf(pdf_out)
    print(f"Generated PDF -> {pdf_out} ({pdf_out.stat().st_size} bytes)")
