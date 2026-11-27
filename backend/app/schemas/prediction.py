
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class PredictionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    study_id: str
    model_name: str
    predicted_class: str
    confidence: float
    heatmap_path: str | None
    segmentation_path: str | None
    created_at: datetime
