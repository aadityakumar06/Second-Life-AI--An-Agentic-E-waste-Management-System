"""Pydantic schemas and LangGraph state definition for Second Life AI."""

import operator
from typing import Annotated, Any, Literal
from pydantic import BaseModel, Field
from typing_extensions import TypedDict


# --- LLM Structured Output Models ---

class IdentifyOutput(BaseModel):
    """Structured perception output for item identification."""
    input_type: Literal["device", "part"] = Field(
        description="'device' if photo shows a whole device, 'part' if a single loose component."
    )
    category: Literal["phone", "tablet", "laptop", "accessory", "other"] = Field(
        description="Category of the device, or for a loose part, what it fits."
    )
    device_class: str | None = Field(
        default=None,
        description="One of: phone_budget, phone_mid, phone_flagship, tablet_mid, laptop_budget, laptop_mid, earbuds, unknown, or null for a part."
    )
    part_type: str | None = Field(
        default=None,
        description="One of: ram_stick, ssd, laptop_battery, laptop_charger, laptop_screen, phone_screen, phone_battery, camera_module, phone_charger, or null for a device."
    )
    age_years: float | None = Field(
        default=2.0,
        description="Estimated age in years from user note or visual appearance."
    )
    model_guess: str | None = Field(
        default="unknown",
        description="Best guess of the specific device or component make/model."
    )
    confidence: float = Field(
        default=0.8,
        description="Confidence score between 0.0 and 1.0."
    )


class ClarifyOutput(BaseModel):
    """Output for generating a clarifying question."""
    question: str = Field(description="One short question to resolve the item uncertainty.")


class SafetyCheckOutput(BaseModel):
    """Structured output for hazard perception."""
    hazard_type: Literal[
        "swollen_battery",
        "leaking_battery",
        "cracked_crt",
        "broken_mercury_lamp",
        "burn_marks",
        "none",
    ] = Field(
        description="Detected hazard key, or 'none' if no physical hazard is present."
    )


class AssessOutput(BaseModel):
    """Structured output for condition grading and faults."""
    grade: Literal["A", "B", "C", "D", "E"] = Field(
        description="Condition grade: A (like new), B (minor wear), C (works, visible damage), D (major fault), E (dead/parts)."
    )
    faults: list[str] = Field(
        default_factory=list,
        description="List of detected faults. Use allowed keys from repair costs or 'other_unrepairable'. Empty for loose parts."
    )
    damaged_parts: list[str] = Field(
        default_factory=list,
        description="Visible part keys that look broken/damaged. Empty for loose parts."
    )


class DecisionReasonOutput(BaseModel):
    """Structured output for explaining the algorithmic decision."""
    reason: str = Field(description="A single clear plain-English sentence summarizing the decision reason using only the provided numbers.")


class ActionDraftOutput(BaseModel):
    """Structured output for drafting action communications."""
    draft: str = Field(description="The complete drafted text (message, listing, or pickup request).")


# --- Final Output Models (Matches Section 10 exactly) ---

class DeviceInfo(BaseModel):
    category: str
    device_class: str | None
    part_type: str | None
    age_years: float | None
    confidence: float


class HazardInfo(BaseModel):
    present: bool
    type: str | None
    advice: str | None


class ConditionInfo(BaseModel):
    grade: str
    faults: list[str]
    damaged_parts: list[str]


class EstimatesInfo(BaseModel):
    as_is_value_inr: int | None = None
    repair_cost_inr: int | None = None
    after_repair_value_inr: int | None = None
    net_gain_inr: int | None = None
    part_value_inr: int | None = None


class HarvestPart(BaseModel):
    part: str
    value_inr: int
    tested: bool


class HarvestInfo(BaseModel):
    parts: list[HarvestPart] = Field(default_factory=list)
    total_value_inr: int | None = None


class DecisionInfo(BaseModel):
    path: str
    reason: str


class ActionInfo(BaseModel):
    type: str
    partner_ids: list[str]
    draft: str


class ApprovalInfo(BaseModel):
    status: Literal["pending", "approved", "rejected"]


class ImpactInfo(BaseModel):
    weight_diverted_kg: float


class SecondLifeOutput(BaseModel):
    """Final validated JSON output schema for Second Life AI."""
    case_id: str
    input_type: Literal["device", "part"]
    device: DeviceInfo
    hazard: HazardInfo
    condition: ConditionInfo
    estimates: EstimatesInfo
    harvest: HarvestInfo
    decision: DecisionInfo
    action: ActionInfo
    data_safety_checklist: list[str]
    approval: ApprovalInfo
    impact: ImpactInfo


# --- LangGraph State Schema ---

class SLState(TypedDict):
    """The central state dictionary passing through all LangGraph nodes."""
    case_id: str
    user_note: str
    image_b64: str
    clarify_count: int
    clarification_answer: str | None
    input_type: str
    device: dict[str, Any]
    hazard: dict[str, Any]
    condition: dict[str, Any]
    estimates: dict[str, Any]
    harvest: dict[str, Any]
    decision: dict[str, Any]
    action: dict[str, Any]
    edit_notes: str | None
    edit_count: int
    approval: dict[str, Any]
    impact: dict[str, Any]
    data_safety_checklist: list[str]
    log: Annotated[list[str], operator.add]

