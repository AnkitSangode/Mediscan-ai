from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ReviewCreate(BaseModel):
    prediction_id: str
    reviewer_id: str = Field(min_length=1, max_length=100)
    decision: Literal["APPROVED", "REJECTED"]
    comments: str | None = Field(default=None, max_length=1000)


class ReviewResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    study_id: str
    prediction_id: str
    reviewer_id: str
    decision: str
    comments: str | None
    created_at: datetime


class AuditLogResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    study_id: str
    actor: str
    action: str
    details: dict | None
    timestamp: datetime