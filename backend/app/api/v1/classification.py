
import logging

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from starlette.concurrency import run_in_threadpool

from backend.app.services.classification_service import classification_service

logger = logging.getLogger(__name__)

router = APIRouter()

MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10 MB


@router.post(
    "/analyze",
    status_code=status.HTTP_200_OK,
    summary="Classify a chest X-ray and generate Grad-CAM",
)
async def analyze_chest_xray(
    file: UploadFile = File(...),
):
    """
    Accepts a chest X-ray image and returns:
    - Predicted class
    - Prediction confidence
    - Class probabilities
    - Original image
    - Grad-CAM heatmap
    - Grad-CAM overlay

    This endpoint is for educational and research purposes only.
    """

    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No file was provided.",
        )

    try:
        image_bytes = await file.read(MAX_UPLOAD_SIZE + 1)

        if not image_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="The uploaded file is empty.",
            )

        if len(image_bytes) > MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail="Image size must not exceed 10 MB.",
            )

        result = await run_in_threadpool(
            classification_service.analyze,
            image_bytes,
        )

        return result

    except HTTPException:
        raise

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    except FileNotFoundError as exc:
        logger.exception("Classification model checkpoint was not found.")

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Classification model checkpoint is unavailable.",
        ) from exc

    except Exception as exc:
        logger.exception("Chest X-ray classification failed.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while processing the image.",
        ) from exc

    finally:
        await file.close()
