
from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    status,
)
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.prediction import PredictionResponse
from app.models.prediction import Prediction
from app.services.study_service import get_study_by_id
from app.services.prediction_service import run_study_prediction
from app.services.visualization_service import create_ct_slice_png
from app.services.dicom_volume_service import build_ct_volume
from app.models.study import Study


router = APIRouter()


@router.post(
    "/studies/{study_id}/run",
    response_model=PredictionResponse,
    status_code=status.HTTP_201_CREATED,
)
def run_prediction_endpoint(
    study_id: str,
    db: Session = Depends(get_db),
):
    study = get_study_by_id(db, study_id)

    if study is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Study not found.",
        )

    try:
        return run_study_prediction(db, study)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Segmentation inference failed.",
        ) from exc


@router.get(
    "/studies/{study_id}",
    response_model=list[PredictionResponse],
)
def get_study_predictions_endpoint(
    study_id: str,
    db: Session = Depends(get_db),
):
    study = get_study_by_id(db, study_id)

    if study is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Study not found.",
        )

    return (
        db.query(Prediction)
        .filter(Prediction.study_id == study_id)
        .order_by(Prediction.created_at.desc())
        .all()
    )


@router.get(
    "/{prediction_id}/slices/{slice_index}",
    responses={
        200: {
            "content": {"image/png": {}},
            "description": "CT slice with optional segmentation overlay.",
        }
    },
)
def get_prediction_slice_endpoint(
    prediction_id: str,
    slice_index: int,
    overlay: bool = Query(default=True),
    db: Session = Depends(get_db),
):
    prediction = (
        db.query(Prediction)
        .filter(Prediction.id == prediction_id)
        .first()
    )

    if prediction is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Prediction not found.",
        )

    if not prediction.segmentation_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Segmentation mask is not available.",
        )

    study = get_study_by_id(db, prediction.study_id)

    if study is None or not study.orthanc_study_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Associated Orthanc study not found.",
        )

    try:
        image = create_ct_slice_png(
            orthanc_study_id=study.orthanc_study_id,
            segmentation_path=prediction.segmentation_path,
            slice_index=slice_index,
            show_overlay=overlay,
        )

        return StreamingResponse(
            image,
            media_type="image/png",
            headers={
                "Cache-Control": "no-store",
                "Content-Disposition": (
                    f'inline; filename="prediction-{prediction_id}-'
                    f'slice-{slice_index}.png"'
                ),
            },
        )

    except IndexError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to generate CT visualization.",
        ) from exc


@router.get("/{prediction_id}/metadata")
def get_prediction_metadata(
    prediction_id: str,
    db: Session = Depends(get_db),
):
    prediction = (
        db.query(Prediction)
        .filter(Prediction.id == prediction_id)
        .first()
    )

    if prediction is None:
        raise HTTPException(status_code=404, detail="Prediction not found")

    study = (
        db.query(Study)
        .filter(Study.id == prediction.study_id)
        .first()
    )

    if study is None or not study.orthanc_study_id:
        raise HTTPException(
            status_code=404,
            detail="Associated Orthanc study not found",
        )

    try:
        volume_result = build_ct_volume(study.orthanc_study_id)
        volume = volume_result["volume"]

        return {
            "prediction_id": prediction.id,
            "study_id": prediction.study_id,
            "model_name": prediction.model_name,
            "shape": list(volume.shape),
            "num_slices": int(volume.shape[0]),
            "slice_spacing": volume_result["slice_spacing"],
            "pixel_spacing": volume_result["pixel_spacing"],
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve scan metadata: {str(exc)}",
        ) from exc