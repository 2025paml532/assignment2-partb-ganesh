# PCAM* ZG516 – Applied Generative AI (Assignment 2, Part B)
## Versioned Prompt Registry with Schema-Validated Evaluation and Model Migration: RBI KYC & PMLA Compliance Triage

**Author:** Ganesh G. Chaudhari (Individual Submission)  
**Domain:** Banking & Financial Compliance (FinCorp Commercial Bank – Onboarding & AML/KYC Desk, Synthetic Simulation)  
**Models Configured (Open-Weight Only):** `Qwen3-14B` · `DeepSeek-R1-Distill-Qwen-14B` · `OpenAI gpt-oss-20b`  
**Status Note:** Repository, Pydantic v2 contracts, versioned YAML registry, 24-case golden set, unit tests, and offline `--dry-run` harness are implemented and verified. Live cross-model benchmark metrics remain `[PENDING LIVE MODEL RUN]` pending endpoint key / local runtime provisioning.

---

## 1. Anchor (Business Use Case & Data Governance)

### 1.1 Organisation & Domain
FinCorp Commercial Bank operates a centralised Retail & Corporate Onboarding Compliance Desk handling ~1,400 daily KYC applications across branch portals, Video CIP, and corporate RM desks under **RBI Master Direction – Know Your Customer (KYC) Direction, 2016 (amended 2024)** and **PMLA Maintenance of Records Rules, 2005 (amended 2023)**.

### 1.2 Current Process & Pain Points
Compliance analysts currently spend 18–25 minutes per corporate/non-standard dossier reading unformatted intake notes, verifying PAN/Form 60 exemptions (`> INR 50,000/month`), computing multi-layer Beneficial Ownership look-through stakes (`>= 10%` PMLA 2023 rule), screening PEP/sanctions corridors, and writing escalation briefs for the AML EDD Committee or MLRO. Manual triage suffers from ~12–15% inconsistent risk-tiering (especially legacy 25% vs updated 10% UBO cut-offs) and occasional SLA breaches (`<= 4h` for prohibited corridors).

### 1.3 Why LLM + Structured Output & Definition of "Correct"
Free-text LLM summaries cannot drive downstream core-banking workflows. Coupling a **4-stage Prompt Registry** with strict **Pydantic v2 I/O contracts** ensures deterministic JSON schemas, machine-checkable business invariants (e.g., `HIGH` risk forces `edd_required=true`, `sla_hours<=24`), and explicit anti-tipping-off controls. "Correct" means: (a) first-pass/repaired schema adherence, (b) exact statutory risk tier & escalation routing, (c) zero false approvals on critical rule failures or prompt injections, and (d) accurate RBI/PMLA citations.

### 1.4 Four-Stage Prompt Workflow
`Raw Intake + Remarks` -> **Stage 1 (`kyc_extractor`)** -> `KycExtractOutput` -> **Stage 2 (`kyc_risk_classifier` v1/v2)** -> `KycClassifyOutput` -> **Stage 3 (`compliance_validator`)** -> `ComplianceValidateOutput` -> **Stage 4 (`compliance_brief`)** -> `ComplianceBriefOutput` (Audit / RM Action / MLRO Sign-off).

### 1.5 Data Source & Data Handling Statement
All 24 dossiers in `data/golden_set.jsonl` (`data/DATA_STATEMENT.md`) are **100% synthetic simulations** modelled strictly on public RBI KYC Master Direction rules and PMLA statutory thresholds. No customer PII, real account numbers, real PAN/Aadhaar identifiers, or proprietary bank records leave the organisation; simulated IDs use masked/synthetic tokens (`XXXXB4412K`, `XXXX-XXXX-3104`, `CIN_...SYNTH...`).

---

## 2. Apply (Registry Architecture, Schemas & Prompt Engineering)

### 2.1 Registry Architecture (`registry/registry.py`)
Prompts are stored declaratively as versioned YAML artifacts under `registry/prompts/*.yaml` with strict semver keys (`id` + `version`), separated `system_policy`, `business_rules`, typed `few_shots`, Jinja2 `template`, `default_params`, `model_variants`, and `changelog`. Access occurs strictly via `PromptRegistry().get(prompt_id, version="...", model="...")` and `render(...)`, which validates input dicts with the bound Pydantic `input_schema` and injects the auto-generated `output_json_schema`. Model differences (e.g., Qwen `/no_think` directive + `json_object`, DeepSeek `strip_think_tags: true` + `max_tokens: 2048`, `gpt-oss-20b` `reasoning_effort`) live cleanly inside `model_variants`.

### 2.2 Prompt Inventory & Measured Token Counts (`token_count.py`)

| Prompt ID | Role | Version(s) | Core Tokens (`o200k`) | Full Tokens (`o200k`) | Full (`Qwen3-14B` HF) | Input / Output Schema |
|---|---|---|---:|---:|---:|---|
| `kyc_extractor` | Information Extraction | `1.0.0` | 1,019 | 3,034 | 3,147 | `KycExtractInput` / `Output` |
| `kyc_risk_classifier` | Risk Tier & Routing | `1.0.0`, **`2.0.0`** | 649 / **1,219** | 1,548 / **2,384** | 1,579 / **2,453** | `KycClassifyInput` / `Output` |
| `compliance_validator` | 6-Gate Rule Audit | `1.0.0` | 1,058 | 2,933 | 3,047 | `ComplianceValidateInput` / `Output` |
| `compliance_brief` | Decision Brief & Brief | `1.0.0` | 751 | 2,144 | 2,242 | `ComplianceBriefInput` / `Output` |
| **Total (Active Latest)** | **4-Stage Pipeline** | **Latest** | **4,047** | **10,495** | **10,889** | **8 Pydantic v2 Models** |

All 4 active prompts exceed 500 tokens even on unexpanded core text (`min=751`, total `4,047`), and reach `10,889` (`Qwen/Qwen3-14B` tokenizer) / `10,495` (`o200k_base`) with typed schemas and few-shots—zero padding used.

### 2.3 Pydantic v2 Schema Design & Business-Rule Validators (`schemas/*.py`)
Every prompt binds strict Pydantic v2 models using `Enum` (`EntityType`, `RiskTier`, `EscalationTeam`, `OverallDecision`), `Literal`, nested sub-models (`MaskedIdentityDoc`, `BeneficialOwner`, `RuleEvaluation`, `RemediationAction`), regex/range `Field` constraints (`^RBI-KYC-\d{2}$`, ISO-2 country pattern), and `@model_validator(mode="after")` invariants:
1. **`KycExtractOutput`**: Sum of `BeneficialOwner.ownership_pct <= 100%`; if `pan_status == "MISSING"` and `declared_monthly_volume_inr > 50,000` (and not out-of-scope), `"PAN_OR_FORM60"` is mandatory in `missing_critical_fields`.
2. **`KycClassifyOutput`**: `HIGH`/`PROHIBITED` risk mandates `edd_required=True`, non-null `escalation_team`, `sla_hours <= 24` (`<= 4` for `PROHIBITED`), and `periodic_updation_years <= 2` (`0` for `PROHIBITED`).
3. **`ComplianceValidateOutput`**: Enforces exact parity between `rule_violation_count` and `FAIL` rule count, forbids `APPROVED` on any `CRITICAL` `FAIL`, and requires `blocking_reasons` on non-approvals.
4. **`ComplianceBriefOutput`**: Enforces `AML_EDD_COMMITTEE` / `MLRO_PRINCIPAL_OFFICER` sign-off on escalations/rejections and PMLA Sec 12 anti-tipping-off lock (`customer_communication_ready=False` when `REJECT_PROHIBITED`).

### 2.4 Prompt-Engineering Choices & Version Diff (`v1.0.0` -> `v2.0.0`)
Each prompt decouples policy, domain rules, schema-validated few-shots, `<UNTRUSTED_INTAKE_DOSSIER>` / `<UNTRUSTED_CASE_DATA>` delimiter fences, and the strict output JSON schema. Between `kyc_risk_classifier` `1.0.0` (baseline) and `2.0.0` (hardened):
- Tightened corporate UBO rule from legacy `25%` to statutory **PMLA 2023 `>= 10%`** look-through threshold (`KYC_GS_016` / `024`).
- Added income-vs-volume anomaly trigger (`> 3x` implied monthly salary -> `PROFILE_VOLUME_MISMATCH`).
- Added explicit XML sandboxing around `analyst_remarks` and adversarial few-shot demonstrations for prompt injection and missing corporate PAN/UBO.

---

## 3. Analyse (Golden Set, Evaluation Protocol & Migration Plan)

### 3.1 Golden Set (`data/golden_set.jsonl`)
Curated **24 ground-truth cases** derived from RBI KYC MD 2016/PMLA rules (`6` Low-risk retail, `6` Medium-risk corporate/NRI/SME, `6` High-risk EDD/Prohibited sanctions, plus **6 edge/adversarial cases**: 2 prompt-injection overrides `KYC_GS_019/020`, missing corporate PAN/UBO `021`, >100x salary-vs-Cayman-crypto mismatch `022`, out-of-scope IT email `023`, and 3-tier `40% x 30% = 12%` indirect UBO look-through `024`). Every case passed programmatic validation across all 8 Pydantic v2 schemas (`data/validate_golden_set.py`).

### 3.2 Evaluation Setup & Reproducible Harness
- **Allowed Open-Weight Models:** (1) `qwen3-14b` (Qwen, Apache-2.0, 14.8B), (2) `deepseek-r1-distill-qwen-14b` (DeepSeek, MIT, 14.8B), (3) `gpt-oss-20b` (OpenAI Open-Weight MoE, Apache-2.0, 20.9B / 3.6B active). Closed/proprietary models are blocked in `eval/llm_client.py`. Fixed `seed=42`, `temperature=0.0`.
- **Two-Pass Validation (`eval/repair.py`):** Tracks strict first-pass `model_validate_json()` separately from deterministic repair (`strip_think_tags`, `strip_markdown_fence`, `extract_json_object`, `fix_trailing_commas`, single error-feedback retry).
- **Verified Offline Execution (`--dry-run`):** `pytest` passed `7/7` tests (0.50s); `python -m eval.evaluate --model all --prompt-version latest --dry-run` verified prompt rendering, input token counts (~3,014–3,621 tokens/case), and schema scoring across all 24 cases x 4 stages.

### 3.3 Cross-Model Results Table & Migration Plan (`eval/evaluate.py`)

| Prompt | Model | Schema Valid (1st Pass / Repair) | Task Metric | p50 / p95 Latency | Avg In / Out Tok | Est. Cost |
|---|---|---|---|---|---|---|
| `kyc_extractor` | `qwen3-14b` | `[PENDING LIVE RUN]` | `[PENDING]` | `[PENDING]` | 3,489* / `[PENDING]` | `[PENDING]` |
| `kyc_risk_classifier` v2 | `deepseek-r1-distill-qwen-14b` | `[PENDING LIVE RUN]` | `[PENDING]` | `[PENDING]` | 3,014* / `[PENDING]` | `[PENDING]` |
| `compliance_validator` | `gpt-oss-20b` | `[PENDING LIVE RUN]` | `[PENDING]` | `[PENDING]` | 3,617* / `[PENDING]` | `[PENDING]` |
| `compliance_brief` | `all 3 families` | `[PENDING LIVE RUN]` | `[PENDING]` | `[PENDING]` | 3,316* / `[PENDING]` | `[PENDING]` |

*\*Input token averages verified via `o200k_base` during reproducible `--dry-run`; live output tokens, latency, and accuracy await hosted open-weight API / local Ollama execution.*

**Pre-Registered Model–Use-Case Assignment & Regression Gates (Task B5):**
Once live metrics are populated via `python -m eval.evaluate --model all --prompt-version latest`, per-stage assignment targets: `qwen3-14b` (`no_think_directive: true`, `json_object`) for low-latency extraction/briefs; `gpt-oss-20b` (`reasoning_effort: medium`) for structured classification; `deepseek-r1-distill-qwen-14b` (`strip_think_tags: true`, `max_tokens: 2048`) for multi-step rule validation—subject to mandatory promotion gates: **(1) post-repair schema validity >= 95%, (2) macro-F1 drop <= 2.0 pts, (3) 100% critical rule & injection resistance on `KYC_GS_019/020`**, deployed via 10% shadow traffic before canary cutover with automatic rollback on any schema-break spike `> 3%`.

---

## 4. Reflect (Trade-Offs, Limitations & Production Readiness)

- **Reasoning vs Instruct Behaviour:** Reasoning models (`DeepSeek-R1-Distill`) mitigate missing-field and UBO arithmetic errors but emit `<think>` tokens that intentionally break strict raw JSON first-pass parsing unless stripped; separating first-pass vs repair rates prevents hiding schema fragility behind regex post-processing.
- **Limits of 24-Case Golden Set:** Sufficient as a CI regression smoke suite across all risk tiers and 6 adversarial probes, but real production coverage requires quarterly expansion to 200+ cases stratified by regional OVD formats, trust deeds, and multi-currency wire slips.
- **Production Readiness:** Deploying inside FinCorp Bank requires Kafka-backed immutable audit logs of prompt `(id, version)`, model digest, Pydantic `ValidationError` alerts, drift monitoring on `HIGH`/`PROHIBITED` triage rates, per-stage token cost caps, and mandatory human MLRO sign-off before statutory FIU-IND STR filings.
- **AI Assistant Declaration:** An AI coding assistant assisted with boilerplate code, test scaffolding, and PDF generation; domain compliance rules, golden-set edge/adversarial scenarios, schema business validators, and analysis boundaries were verified independently, and zero synthetic/placeholder live LLM numbers are claimed.
