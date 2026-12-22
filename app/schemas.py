from pydantic import BaseModel, Field, field_validator
from typing import Any

class PredictRequest(BaseModel):
    transaction_id: str | None = Field(None, max_length=64, pattern=r"^[A-Za-z0-9_.:-]+$")
    features: dict[str, float | str | None] = Field(..., description="Feature name -> value; omitted features are treated as missing (train median)")
    amount: float | None = Field(None, ge=0, le=1e7, description="Defaults to features.TransactionAmt")
    sample_id: int | None = None
    explain: bool = True

    @field_validator("features")
    @classmethod
    def _nonempty(cls, v):
        if not v: raise ValueError("features must not be empty")
        if len(v) > 600: raise ValueError("too many features")
        return v

class Contribution(BaseModel):
    feature: str; value: float; contribution: float

class PredictResponse(BaseModel):
    transaction_id: str; raw_score: float; risk: float; decision: str; uncertain: bool
    expected_cost_approve: float; expected_cost_block: float; review_cost: float
    explanation: list[Contribution] = []; model_version: str; latency_ms: float

class LabelIn(BaseModel):
    transaction_id: str = Field(..., max_length=64); label: int = Field(..., ge=0, le=1)
    delay_hours: float = Field(0.0, ge=0, le=24 * 365)

class SimulateIn(BaseModel):
    delay_hours: float = Field(0.0, ge=0, le=24 * 365); fraction: float = Field(1.0, gt=0, le=1.0)
