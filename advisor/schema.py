"""Data models: generated architectures and their evaluation."""
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

STYLES = ["layered_monolith", "modular_monolith", "microservices",
          "event_driven", "serverless", "hybrid"]
CATEGORIES = ["communication", "data_management", "deployment", "scaling",
              "resilience", "security", "consistency", "observability", "other"]
ATTRIBUTES = ["maintainability", "scalability", "performance", "security", "reliability"]

Style = Literal["layered_monolith", "modular_monolith", "microservices",
                "event_driven", "serverless", "hybrid"]
Category = Literal["communication", "data_management", "deployment", "scaling",
                   "resilience", "security", "consistency", "observability", "other"]
Attribute = Literal["maintainability", "scalability", "performance", "security", "reliability"]


def normalize_style(value):
    """Map free-text style labels from an LLM onto the fixed vocabulary."""
    if not isinstance(value, str):
        return value
    v = value.strip().lower().replace("-", "_").replace(" ", "_")
    if v in STYLES:
        return v
    if "micro" in v:
        return "microservices"
    if "event" in v:
        return "event_driven"
    if "serverless" in v or "function" in v:
        return "serverless"
    if "modular" in v:
        return "modular_monolith"
    if "monolith" in v or "layered" in v:
        return "layered_monolith"
    return "hybrid"


def normalize_category(value):
    if not isinstance(value, str):
        return value
    v = value.strip().lower().replace("-", "_").replace(" ", "_")
    if v in CATEGORIES:
        return v
    for key, cat in [("commun", "communication"), ("data", "data_management"),
                     ("stor", "data_management"), ("deploy", "deployment"),
                     ("scal", "scaling"), ("resil", "resilience"),
                     ("avail", "resilience"), ("secur", "security"),
                     ("consist", "consistency"), ("observ", "observability"),
                     ("monitor", "observability")]:
        if key in v:
            return cat
    return "other"


class Component(BaseModel):
    name: str
    responsibility: str
    technology: str | None = None


class Decision(BaseModel):
    category: Category = Field(description="one of: " + ", ".join(CATEGORIES))
    choice: str
    rationale: str
    requirements_addressed: list[str] = Field(
        description="IDs of the requirements this decision serves, e.g. F2, Q1")
    trade_offs: str

    _norm_cat = field_validator("category", mode="before")(normalize_category)


class RejectedOption(BaseModel):
    option: str
    reason: str


class Architecture(BaseModel):
    """The single architecture the model recommends for a set of requirements."""
    name: str
    style: Style = Field(description="one of: " + ", ".join(STYLES))
    summary: str
    components: list[Component] = Field(min_length=1)
    decisions: list[Decision] = Field(min_length=1)
    assumptions: list[str] = Field(
        default_factory=list,
        description="Anything relied upon that is NOT stated in the requirements")
    main_risks: list[str] = Field(default_factory=list)
    rejected_options: list[RejectedOption] = Field(
        default_factory=list,
        description="Other options considered and why they were not chosen")

    _norm_style = field_validator("style", mode="before")(normalize_style)


class AttributeScore(BaseModel):
    attribute: Attribute
    scenario: str = Field(description="quality scenario: stimulus and expected response")
    justification: str
    score: int = Field(ge=1, le=5)


class JudgeResult(BaseModel):
    scores: list[AttributeScore]
    summary: str = ""

    @model_validator(mode="after")
    def _all_attributes_present(self):
        missing = set(ATTRIBUTES) - {s.attribute for s in self.scores}
        if missing:
            raise ValueError(f"missing attribute scores: {sorted(missing)}")
        return self
