
from pathlib import Path

import numpy as np
from sqlalchemy.orm import Session

from app.models.prediction import Prediction
from app.models.audit_log import AuditLog
from app.models.study import Study
from app.services.dicom_volume_service import build_ct_volume
from app.services.segmentation_service import segmentation_service


OUTPUT_DIR = Path("data/processed/predictions")


def run_study_prediction(
    db: Session,
    study: Study,
) -> Prediction:
    """
    Retrieve a CT volume, run geometry-aware segmentation,
    and persist the prediction and audit event.
    """

    if not study.orthanc_study_id:
        raise ValueError(
            "This study is not linked to an Orthanc study."
        )

    if study.modality.upper() != "CT":
        raise ValueError(
            "Segmentation inference currently supports CT studies only."
        )

    try:
        # Retrieve the complete DICOM volume and geometry metadata.
        volume_result = build_ct_volume(
            study.orthanc_study_id
        )

        # Pass the complete result, not only the NumPy volume.
        result = segmentation_service.predict(
            volume_result
        )

        # Verify the output before persisting it.
        original_volume = volume_result["volume"]
        prediction_mask = result["mask"]

        if prediction_mask.shape != original_volume.shape:
            raise ValueError(
                "Prediction mask geometry does not match "
                "the original DICOM volume."
            )

        if not np.isin(prediction_mask, [0, 1]).all():
            raise ValueError(
                "Prediction mask must contain only binary values."
            )

        # Create the database record first to obtain its UUID.
        prediction = Prediction(
            study_id=study.id,
            model_name=result["model_name"],
            predicted_class=result["predicted_class"],
            confidence=result[
                "mean_cancer_voxel_probability"
            ],
            heatmap_path=None,
            segmentation_path=None,
        )

        db.add(prediction)
        db.flush()

        # Save a separate mask for this prediction.
        prediction_dir = OUTPUT_DIR / study.id

        prediction_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        mask_path = prediction_dir / (
            f"{prediction.id}_mask.npy"
        )

        np.save(mask_path, prediction_mask)

        prediction.segmentation_path = str(mask_path)

        audit_log = AuditLog(
            study_id=study.id,
            actor="SYSTEM",
            action="SEGMENTATION_GENERATED",
            details={
                "prediction_id": prediction.id,
                "model_name": result["model_name"],
                "input_shape": list(result["input_shape"]),
                "ras_input_shape": list(result["ras_input_shape"]),
                "output_shape": list(result["output_shape"]),
                "orientation": result["orientation"],
                "cancer_voxel_count": result[
                    "cancer_voxel_count"
                ],
                "mean_cancer_voxel_probability": result[
                    "mean_cancer_voxel_probability"
                ],
                "orthanc_series_id": volume_result[
                    "orthanc_series_id"
                ],
            },
        )

        db.add(audit_log)
        db.commit()
        db.refresh(prediction)

        return prediction

    except Exception:
        db.rollback()
        raise
