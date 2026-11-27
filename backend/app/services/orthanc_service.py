
import httpx
from fastapi import HTTPException

from app.core.config import settings


def fetch_orthanc_study(orthanc_study_id: str) -> dict:
    """
    Retrieve a study and its series metadata from Orthanc.
    """

    base_url = settings.ORTHANC_URL.rstrip("/")
    auth = (
        settings.ORTHANC_USERNAME,
        settings.ORTHANC_PASSWORD,
    )

    try:
        with httpx.Client(
            base_url=base_url,
            auth=auth,
            timeout=15.0,
        ) as client:

            # Retrieve the study.
            study_response = client.get(
                f"/studies/{orthanc_study_id}"
            )

            if study_response.status_code == 404:
                raise HTTPException(
                    status_code=404,
                    detail="Study not found in Orthanc.",
                )

            study_response.raise_for_status()
            study_data = study_response.json()

            # Retrieve modality from the study's series.
            series_ids = study_data.get("Series", [])

            if not series_ids:
                raise HTTPException(
                    status_code=422,
                    detail="The Orthanc study has no series.",
                )

            modalities = []

            for series_id in series_ids:
                series_response = client.get(
                    f"/series/{series_id}"
                )
                series_response.raise_for_status()

                series_data = series_response.json()

                modality = (
                    series_data
                    .get("MainDicomTags", {})
                    .get("Modality")
                )

                if modality:
                    modalities.append(modality)

            if not modalities:
                raise HTTPException(
                    status_code=422,
                    detail="Unable to determine study modality.",
                )

            # Extract study metadata.
            study_tags = study_data.get("MainDicomTags", {})

            return {
                "orthanc_study_id": study_data["ID"],
                "modality": modalities[0],
                "study_date": study_tags.get("StudyDate"),
            }

    except HTTPException:
        raise

    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail="Orthanc returned an unsuccessful response.",
        ) from exc

    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=503,
            detail="Unable to connect to the Orthanc server.",
        ) from exc
