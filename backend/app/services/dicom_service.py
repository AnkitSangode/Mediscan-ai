
from io import BytesIO

import httpx
import numpy as np
import pydicom
from fastapi import HTTPException
from pydicom.dataset import Dataset

from app.core.config import settings

try:
    from pydicom.pixels.processing import apply_modality_lut
except ImportError:
    from pydicom.pixel_data_handlers.util import apply_modality_lut


def get_first_instance_id(orthanc_study_id: str) -> str:
    """Find the first DICOM instance belonging to an Orthanc study."""

    base_url = settings.ORTHANC_URL.rstrip("/")
    auth = (
        settings.ORTHANC_USERNAME,
        settings.ORTHANC_PASSWORD,
    )

    try:
        with httpx.Client(
            base_url=base_url,
            auth=auth,
            timeout=30.0,
        ) as client:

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

            for series_id in study_data.get("Series", []):
                series_response = client.get(
                    f"/series/{series_id}"
                )
                series_response.raise_for_status()

                instances = series_response.json().get(
                    "Instances", []
                )

                if instances:
                    return instances[0]

            raise HTTPException(
                status_code=422,
                detail="No DICOM instances found in this study.",
            )

    except HTTPException:
        raise

    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=503,
            detail="Unable to connect to Orthanc.",
        ) from exc

    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail="Orthanc returned an unsuccessful response.",
        ) from exc


def retrieve_dicom_dataset(instance_id: str) -> Dataset:
    """Download and decode a DICOM dataset from Orthanc."""

    from pydicom.dataset import FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian

    base_url = settings.ORTHANC_URL.rstrip("/")
    auth = (
        settings.ORTHANC_USERNAME,
        settings.ORTHANC_PASSWORD,
    )

    try:
        with httpx.Client(
            base_url=base_url,
            auth=auth,
            timeout=60.0,
        ) as client:

            response = client.get(
                f"/instances/{instance_id}/file"
            )
            response.raise_for_status()

        # Some source files lack the standard DICOM preamble.
        # force=True allows pydicom to read their dataset content.
        dataset = pydicom.dcmread(
            BytesIO(response.content),
            force=True,
        )

        # Ensure file metadata exists.
        if not hasattr(dataset, "file_meta") or dataset.file_meta is None:
            dataset.file_meta = FileMetaDataset()

        # The supplied 10-slice dataset uses Explicit VR Little
        # Endian encoding but does not declare its transfer syntax.
        if not getattr(
            dataset.file_meta,
            "TransferSyntaxUID",
            None,
        ):
            dataset.file_meta.TransferSyntaxUID = (
                ExplicitVRLittleEndian
            )

        return dataset

    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Unable to retrieve the DICOM instance "
                "from Orthanc."
            ),
        ) from exc

    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=(
                "Orthanc could not return the requested "
                "DICOM instance."
            ),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail="Unable to decode the retrieved DICOM file.",
        ) from exc



def _first_numeric_value(value) -> float | None:
    """Get the first numeric value from a DICOM window attribute."""

    if value is None:
        return None

    if not isinstance(value, (int, float, str, bytes)):
        try:
            value = value[0]
        except (IndexError, KeyError, TypeError):
            return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None



def preprocess_dicom_dataset(dataset: Dataset) -> dict:
    """
    Convert a single-frame monochrome CT DICOM image
    into a normalized float32 NumPy array.
    """

    modality = str(dataset.get("Modality", "")).upper()

    if modality != "CT":
        raise HTTPException(
            status_code=422,
            detail=f"CT preprocessing does not support modality: {modality}",
        )

    try:
        pixels = dataset.pixel_array.astype(np.float32)

        if pixels.ndim != 2:
            raise HTTPException(
                status_code=422,
                detail="Only single-frame 2D DICOM images are supported currently.",
            )

        photometric = str(
            dataset.get("PhotometricInterpretation", "")
        ).upper()

        if photometric not in ("MONOCHROME1", "MONOCHROME2"):
            raise HTTPException(
                status_code=422,
                detail="Only monochrome DICOM images are supported.",
            )

        # Convert stored pixel values into modality values.
        # For CT, these are generally Hounsfield Units.
        modality_pixels = apply_modality_lut(
            pixels,
            dataset,
        ).astype(np.float32)

        # Apply the first available DICOM window.
        center = _first_numeric_value(
            dataset.get("WindowCenter")
        )
        width = _first_numeric_value(
            dataset.get("WindowWidth")
        )

        if center is not None and width is not None and width > 1:
            lower = center - width / 2
            upper = center + width / 2

        else:
            # Fallback when no valid window is supplied.
            lower, upper = np.percentile(
                modality_pixels,
                [1, 99],
            )

        if not np.isfinite(lower) or not np.isfinite(upper):
            raise ValueError("Invalid image intensity range.")

        if upper <= lower:
            raise ValueError("Image intensity range is empty.")

        # Clip and normalize to [0, 1].
        normalized = np.clip(
            (modality_pixels - lower) / (upper - lower),
            0.0,
            1.0,
        )

        # MONOCHROME1 means low pixel values display as white.
        if photometric == "MONOCHROME1":
            normalized = 1.0 - normalized

        image = np.ascontiguousarray(
            normalized,
            dtype=np.float32,
        )

        if not np.isfinite(image).all():
            raise ValueError("Processed image contains invalid values.")

        return {
            "image": image,
            "modality": modality,
            "rows": int(dataset.Rows),
            "columns": int(dataset.Columns),
            "photometric_interpretation": photometric,
            "original_min": float(modality_pixels.min()),
            "original_max": float(modality_pixels.max()),
            "normalized_min": float(image.min()),
            "normalized_max": float(image.max()),
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail="DICOM pixel preprocessing failed.",
        ) from exc


def extract_first_image_from_orthanc(
    orthanc_study_id: str,
) -> dict:
    """Retrieve and preprocess the first image in an Orthanc study."""

    instance_id = get_first_instance_id(orthanc_study_id)
    dataset = retrieve_dicom_dataset(instance_id)

    result = preprocess_dicom_dataset(dataset)

    result["orthanc_instance_id"] = instance_id

    return result
