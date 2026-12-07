# PCAM* ZG516 Assignment 2 – Part B: Versioned Prompt Registry with Schema-Validated Evaluation & Model Migration

**Author:** Ganesh G. Chaudhari  
**Domain Use Case:** Banking & Financial Compliance — RBI KYC Master Direction Screening, PMLA 2023 Risk Tiering & EDD Escalation Workflow  
**Allowed Models (Open-Weight Only):** `Qwen3-14B` (Qwen), `DeepSeek-R1-Distill-Qwen-14B` (DeepSeek), `OpenAI gpt-oss-20b` (OpenAI Open-Weight)

---

## 1. Repository Layout

```text
PART-B/
├── README.md                          # Setup + one-command reproducible evaluation
├── requirements.txt                   # Pinned dependencies (Pydantic v2, Jinja2, YAML, httpx, tiktoken, tokenizers)
├── token_count.py                     # Proves >= 4,000 meaningful tokens across registry & >= 500 per prompt
├── report.pdf                         # <= 8-page technical report following Part B template
├── registry/
│   ├── prompts/
│   │   ├── kyc_extractor_v1.yaml      # Stage 1: Information Extraction
│   │   ├── kyc_risk_classifier_v1.yaml# Stage 2 (v1.0.0): Baseline Risk Classifier (legacy 25% UBO)
│   │   ├── kyc_risk_classifier_v2.yaml# Stage 2 (v2.0.0): Hardened Classifier (PMLA 10% UBO + anti-injection)
│   │   ├── compliance_validator_v1.yaml# Stage 3: Codified 6-Gate RBI/PMLA Rule Validator
│   │   └── compliance_brief_v1.yaml   # Stage 4: Decision Brief & Anti-Tipping-Off Generator
│   └── registry.py                    # PromptRegistry: load / list / get / render API
├── schemas/
│   ├── common.py                      # Shared Enums, regex-constrained & nested Pydantic v2 models
│   ├── kyc_extractor.py               # Stage 1 I/O + PAN/Form-60 & <=100% UBO rules
│   ├── kyc_classifier.py              # Stage 2 I/O + HIGH/PROHIBITED EDD escalation & SLA rules
│   ├── compliance_validator.py        # Stage 3 I/O + critical-fail approval blocker & violation count parity
│   └── compliance_brief.py            # Stage 4 I/O + MLRO sign-off & PMLA anti-tipping-off guard
├── data/
│   ├── golden_set.jsonl               # 24 schema-verified ground-truth cases (including 6 edge/adversarial)
│   ├── validate_golden_set.py         # Verifies all 24 cases against all 8 Pydantic I/O models
│   └── DATA_STATEMENT.md              # Confidentiality, synthetic simulation & masking statement
├── models/
│   └── config.yaml                    # OpenRouter / Groq / Together / HF Inference / Ollama endpoints & pricing
├── eval/
│   ├── llm_client.py                  # Open-weight allowlisted inference client (blocks closed APIs)
│   ├── repair.py                      # Two-pass validator tracking first-pass vs after-repair separately
│   ├── metrics.py                     # Extraction EM/F1, Macro-F1, violation MAE, ROUGE-1, latency, cost
│   ├── evaluate.py                    # One-command CLI evaluator outputting JSONL case logs & summary CSV
│   └── results/                       # Evaluation outputs
├── tests/
│   └── test_registry_and_schemas.py   # Automated pytest verification suite
└── report/
    ├── PartB_Report.md                # Structured report source (<= 8 pages rendered)
    └── build_report.py                # Generates root-level report.pdf cleanly
```

---

## 2. Quick Setup

```bash
cd /Users/ganeshgchaudhari/Desktop/GenAI_Assign2/PART-B
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Verify unit tests, Pydantic v2 contracts, 24-case golden set, and exact token budgets:

```bash
pytest -q
python token_count.py --all-versions
python -m data.validate_golden_set
```

---

## 3. Reproducible Evaluation Commands

### A. Offline Pipeline & Schema Dry-Run (No API Key Required)
Validates full Jinja2 prompt rendering, token usage, two-pass repair logic, metric computation, and CSV/JSONL logging:

```bash
python -m eval.evaluate --model all --prompt-version latest --dry-run
```

### B. Live Open-Weight Model Evaluation (Qwen + DeepSeek + `gpt-oss-20b`)
Export any hosted open-weight provider key (`OPENROUTER_API_KEY`, `GROQ_API_KEY`, `TOGETHER_API_KEY`, or `HF_TOKEN`) or run local Ollama (`http://localhost:11434`), then execute one command:

```bash
# Evaluate all 3 open-weight model families on latest prompt versions
export OPENROUTER_API_KEY="<YOUR_REAL_OPENROUTER_API_KEY>"   # or GROQ_API_KEY / TOGETHER_API_KEY / HF_TOKEN
python -m eval.evaluate --model all --prompt-version latest --seed 42

# Compare v1.0.0 vs v2.0.0 of kyc_risk_classifier
python -m eval.evaluate --model qwen3-14b --prompt kyc_risk_classifier --prompt-version 1.0.0 --seed 42
python -m eval.evaluate --model qwen3-14b --prompt kyc_risk_classifier --prompt-version 2.0.0 --seed 42
```

---

## 4. Academic Integrity & AI Assistant Declaration

Per Assignment 2 Constraint #17:
- An AI coding assistant was used for repository scaffolding, Pydantic v2 boilerplate, evaluation harness wiring, and ReportLab PDF formatting.
- All banking KYC domain rules (RBI KYC Master Direction 2016 Sec 16/30/38/41/51 & PMLA 2023 10% UBO rule), synthetic case construction, adversarial prompt-injection test design, and migration strategy trade-offs were authored and verified against the schemas explicitly for this submission.
- **No fabricated or closed-model benchmark results are included.** Live cross-model benchmark cells remain marked pending until executed against live Qwen, DeepSeek, and `gpt-oss-20b` endpoints.
