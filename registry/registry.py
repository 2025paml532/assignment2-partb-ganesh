"""File-backed Versioned Prompt Registry with semver resolution, Jinja2 rendering,
model-variant overrides, and Pydantic v2 I/O contract binding.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from jinja2 import Environment, StrictUndefined
from pydantic import BaseModel, Field, model_validator

from schemas import resolve_schema


def _parse_semver(version: str) -> tuple[int, int, int]:
    parts = version.strip().split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise ValueError(f"Invalid semver string: {version!r}")
    return int(parts[0]), int(parts[1]), int(parts[2])


class FewShotExample(BaseModel):
    label: str = Field(min_length=3, max_length=80)
    input_excerpt: str = Field(min_length=15)
    expected_json: dict[str, Any]


class PromptEntry(BaseModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{2,48}$")
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    owner: str = Field(min_length=3, max_length=120)
    description: str = Field(min_length=15, max_length=400)
    task_type: str = Field(min_length=3, max_length=60)
    tags: list[str] = Field(default_factory=list)
    input_schema: str
    output_schema: str
    default_params: dict[str, Any] = Field(default_factory=dict)
    system_policy: str = Field(min_length=50)
    business_rules: str = Field(min_length=50)
    few_shots: list[FewShotExample] = Field(min_length=1)
    template: str = Field(min_length=40)
    model_variants: dict[str, dict[str, Any]] = Field(default_factory=dict)
    changelog: list[str] = Field(min_length=1)
    created_at: str = Field(min_length=8, max_length=40)
    source_path: str | None = None

    @model_validator(mode="after")
    def verify_schemas_exist(self) -> "PromptEntry":
        resolve_schema(self.input_schema)
        resolve_schema(self.output_schema)
        return self


@dataclass
class ResolvedPrompt:
    entry: PromptEntry
    model: str | None = None
    effective_params: dict[str, Any] = field(default_factory=dict)
    variant_config: dict[str, Any] = field(default_factory=dict)

    @property
    def input_model(self):
        return resolve_schema(self.entry.input_schema)

    @property
    def output_model(self):
        return resolve_schema(self.entry.output_schema)


class PromptRegistry:
    """Loads YAML prompt definitions and serves versioned, model-aware prompts."""

    def __init__(self, prompts_dir: str | Path | None = None) -> None:
        if prompts_dir is None:
            prompts_dir = Path(__file__).resolve().parent / "prompts"
        self.prompts_dir = Path(prompts_dir)
        self._entries: dict[str, dict[str, PromptEntry]] = {}
        self._jinja = Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
        self.load()

    def load(self) -> None:
        self._entries.clear()
        if not self.prompts_dir.exists():
            raise FileNotFoundError(f"Prompts directory not found: {self.prompts_dir}")
        for yaml_file in sorted(self.prompts_dir.glob("*.yaml")):
            raw = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
            raw["source_path"] = str(yaml_file)
            entry = PromptEntry.model_validate(raw)
            self._entries.setdefault(entry.id, {})[entry.version] = entry

    def list(self, prompt_id: str | None = None) -> list[PromptEntry]:
        if prompt_id is not None:
            if prompt_id not in self._entries:
                raise KeyError(f"Prompt ID not found: {prompt_id}")
            versions = self._entries[prompt_id]
            return [versions[v] for v in sorted(versions, key=_parse_semver)]
        out: list[PromptEntry] = []
        for pid in sorted(self._entries):
            for v in sorted(self._entries[pid], key=_parse_semver):
                out.append(self._entries[pid][v])
        return out

    def latest_version(self, prompt_id: str) -> str:
        if prompt_id not in self._entries:
            raise KeyError(f"Prompt ID not found: {prompt_id}")
        return max(self._entries[prompt_id].keys(), key=_parse_semver)

    def get(
        self,
        prompt_id: str,
        version: str = "latest",
        model: str | None = None,
    ) -> ResolvedPrompt:
        if prompt_id not in self._entries:
            raise KeyError(f"Prompt ID not found: {prompt_id}")
        resolved_version = self.latest_version(prompt_id) if version == "latest" else version
        if resolved_version not in self._entries[prompt_id]:
            available = sorted(self._entries[prompt_id].keys(), key=_parse_semver)
            raise KeyError(
                f"Version {resolved_version!r} not found for {prompt_id!r}. Available: {available}"
            )
        entry = self._entries[prompt_id][resolved_version]
        effective_params = dict(entry.default_params)
        variant_config: dict[str, Any] = {}
        if model:
            variant_config = self._match_variant(entry.model_variants, model)
            for k in ("temperature", "max_tokens", "top_p", "seed"):
                if k in variant_config:
                    effective_params[k] = variant_config[k]
        return ResolvedPrompt(
            entry=entry,
            model=model,
            effective_params=effective_params,
            variant_config=variant_config,
        )

    @staticmethod
    def _match_variant(variants: dict[str, dict[str, Any]], model: str) -> dict[str, Any]:
        if model in variants:
            return dict(variants[model])
        low = model.lower()
        for key, cfg in variants.items():
            if key.lower() in low or low in key.lower():
                return dict(cfg)
        if "qwen" in low and "qwen" in variants:
            return dict(variants["qwen"])
        if "deepseek" in low and "deepseek" in variants:
            return dict(variants["deepseek"])
        if "gpt-oss" in low and "gpt-oss-20b" in variants:
            return dict(variants["gpt-oss-20b"])
        return {}

    def render(
        self,
        prompt_id: str,
        input_data: dict[str, Any] | BaseModel,
        version: str = "latest",
        model: str | None = None,
    ) -> tuple[list[dict[str, str]], ResolvedPrompt]:
        resolved = self.get(prompt_id=prompt_id, version=version, model=model)
        validated_input = resolved.input_model.model_validate(input_data)
        output_json_schema = json.dumps(
            resolved.output_model.model_json_schema(), indent=2, ensure_ascii=False
        )
        tmpl = self._jinja.from_string(resolved.entry.template)
        user_content = tmpl.render(
            system_policy=resolved.entry.system_policy.strip(),
            business_rules=resolved.entry.business_rules.strip(),
            few_shots=resolved.entry.few_shots,
            input_payload=validated_input.model_dump_json(indent=2),
            output_json_schema=output_json_schema,
            variant_config=resolved.variant_config,
        )
        system_content = (
            resolved.entry.system_policy.strip()
            + "\n\nCRITICAL OUTPUT CONTRACT: Return ONLY valid JSON conforming strictly to the provided schema."
        )
        if resolved.variant_config.get("no_think_directive"):
            system_content = "/no_think\n" + system_content
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]
        return messages, resolved

    def canonical_prompt_text(self, prompt_id: str, version: str = "latest") -> str:
        """Deterministic canonical prompt text used for tokenizer auditing (no dummy payload)."""
        resolved = self.get(prompt_id=prompt_id, version=version)
        output_json_schema = json.dumps(
            resolved.output_model.model_json_schema(), indent=2, ensure_ascii=False
        )
        tmpl = self._jinja.from_string(resolved.entry.template)
        return tmpl.render(
            system_policy=resolved.entry.system_policy.strip(),
            business_rules=resolved.entry.business_rules.strip(),
            few_shots=resolved.entry.few_shots,
            input_payload='{"case_id": "KYC_SAMPLE_001"}',
            output_json_schema=output_json_schema,
            variant_config=resolved.variant_config,
        )
