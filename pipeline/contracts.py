"""Pydantic v2 contracts enforcing API <-> UI schema stability and honest proof-tier hygiene."""
from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

ProofTier = Literal["Proven (holdout)", "Lift: Proven · ₹: Estimate", "Estimate", "Exposure"]
UnitKind = Literal["per_month_flow", "one_time_lot", "per_month_exposure"]
CardStage = Literal["new", "sent", "acknowledged", "done", "outcome_measured", "closed"]


class MetaInfo(BaseModel):
    as_of: str
    run_id: str
    generated_at: str
    generated_seconds: float
    git_sha: str
    dataset_sha256: str
    group: str
    auth_disclosure: str
    model_versions: dict[str, str]
    package_versions: dict[str, str]
    assumptions: dict[str, Any]
    feedback_logged_count: int
    checks: dict[str, bool]


class ValueLine(BaseModel):
    module: str
    line: str
    unit_kind: UnitKind
    unit_label: str
    per_month: float | None = None
    one_time_lot: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    blanket_per_month: float | None = None
    proof_tier: ProofTier
    how: str
    footnote: str | None = None


class ActionItem(BaseModel):
    module: str
    ref: str
    persona: str
    title: str
    text: str
    why: str
    rupees: float | None = None
    rupee_unit: str | None = None
    proof_tier: ProofTier
    owner: str
    stage: CardStage = "new"
    holdout_eligible: bool = False
    holdout_withheld: bool = False
    risk: bool = False
    evidence_summary: dict[str, Any] = Field(default_factory=dict)


class TrustSummary(BaseModel):
    row_counts: dict[str, int]
    null_rates: dict[str, float]
    survey_response_by_store: dict[int, float]
    sql_anti_leakage_checks: list[dict[str, Any]]
    model_baselines: list[dict[str, Any]]
    seed_validation: dict[str, Any] | None = None
    auth_disclosure: str


class PulseReport(BaseModel):
    meta: MetaInfo
    stores: list[dict[str, Any]]
    benchmark: dict[str, Any]
    churn: dict[str, Any]
    dts: dict[str, Any]
    fni: dict[str, Any]
    value: list[ValueLine]
    actions: list[ActionItem]
    trust: TrustSummary
