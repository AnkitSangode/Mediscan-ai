
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class StudyCreate(BaseModel):
    modality: str = Field(
        ...,
        min_length=1,
        max_length=20,
        examples=["CT"],
    )
    study_date: str | None = Field(
        default=None,
        max_length=30,
        examples=["2026-11-24"],
    )
    orthanc_study_id: str | None = Field(
        default=None,
        max_length=100,
    )


class StudyResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    orthanc_study_id: str | None
    modality: str
    study_date: str | None
    status: str
    created_at: datetime
