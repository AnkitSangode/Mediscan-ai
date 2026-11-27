
from typing import Any

import numpy as np
from fastapi import HTTPException

from app.core.config import settings
from app.services.dicom_service import retrieve_dicom_dataset

import httpx


def _get_orthanc_json(path: str) -> dict[str, Any]:
    """Retrieve JSON metadata from Orthanc."""

    try:
        with httpx.Client(
            base_url=settings.ORTHANC_URL.rstrip("/"),
            auth=(
                settings.ORTHANC_USERNAME,
                settings.ORTHANC_PASSWORD,
            ),
            timeout=60.0,
        ) as client:
            response = client.get(path)
            response.raise_for_status()
            return response.json()

    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            raise HTTPException(
                status_code=404,
                detail="Requested Orthanc resource was not found.",
            ) from exc

        raise HTTPException(
            status_code=502,
            detail="Orthanc returned an unsuccessful response.",
        ) from exc

    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=503,
            detail="Unable to connect to Orthanc.",
        ) from exc


def get_ct_series_instances(
    orthanc_study_id: str,
    series_id: str | None = None,
) -> tuple[str, list[str]]:
    """
    Find a CT series and retrieve its instance IDs.

    If a study contains multiple CT series, the caller must
    specify the desired Orthanc series ID.
    """

    study_data = _get_orthanc_json(
        f"/studies/{orthanc_study_id}"
    )

    ct_series = []

    for current_series_id in study_data.get("Series", []):
        series_data = _get_orthanc_json(
            f"/series/{current_series_id}"
        )

        modality = (
            series_data.get("MainDicomTags", {})
            .get("Modality", "")
            .upper()
        )

        if modality == "CT":
            ct_series.append(
                (
                    current_series_id,
                    series_data.get("Instances", []),
                )
            )

    if not ct_series:
        raise HTTPException(
            status_code=422,
            detail="No CT series found in this Orthanc study.",
        )

    if series_id is not None:
        selected = [
            item for item in ct_series
            if item[0] == series_id
        ]

        if not selected:
            raise HTTPException(
                status_code=404,
                detail="The requested CT series was not found.",
            )

        selected_series_id, instance_ids = selected[0]

    else:
        if len(ct_series) > 1:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Multiple CT series exist in this study. "
                    "Specify a series_id to select one."
                ),
            )

        selected_series_id, instance_ids = ct_series[0]

    if len(instance_ids) < 2:
        raise HTTPException(
            status_code=422,
            detail=(
                "A 3D CT volume requires at least two "
                "single-frame DICOM instances."
            ),
        )

    return selected_series_id, instance_ids


def build_ct_volume(
    orthanc_study_id: str,
    series_id: str | None = None,
) -> dict[str, Any]:
    """
    Retrieve a complete CT series and reconstruct a 3D volume.

    Output volume axes: [slice, row, column].

    Pixel values are transformed using the DICOM modality LUT.
    They are not windowed or normalized here.
    """

    selected_series_id, instance_ids = get_ct_series_instances(
        orthanc_study_id,
        series_id,
    )

    slices = []

    for instance_id in instance_ids:
        dataset = retrieve_dicom_dataset(instance_id)

        if str(dataset.get("Modality", "")).upper() != "CT":
            raise HTTPException(
                status_code=422,
                detail="A non-CT instance was found in the selected series.",
            )

        if int(dataset.get("NumberOfFrames", 1)) != 1:
            raise HTTPException(
                status_code=422,
                detail="Multi-frame DICOM instances are not supported.",
            )

        required_tags = [
            "ImagePositionPatient",
            "ImageOrientationPatient",
            "PixelSpacing",
            "Rows",
            "Columns",
            "PixelData",
        ]

        missing = [
            tag for tag in required_tags
            if tag not in dataset
        ]

        if missing:
            raise HTTPException(
                status_code=422,
                detail=f"DICOM instance is missing required tags: {missing}",
            )

        orientation = np.asarray(
            dataset.ImageOrientationPatient,
            dtype=np.float64,
        )

        position = np.asarray(
            dataset.ImagePositionPatient,
            dtype=np.float64,
        )

        if orientation.shape != (6,) or position.shape != (3,):
            raise HTTPException(
                status_code=422,
                detail="Invalid DICOM spatial orientation metadata.",
            )

        row_direction = orientation[:3]
        column_direction = orientation[3:]

        normal = np.cross(row_direction, column_direction)

        if not np.isclose(np.linalg.norm(normal), 1.0, atol=1e-3):
            raise HTTPException(
                status_code=422,
                detail="Invalid DICOM slice orientation vectors.",
            )

        normal = normal / np.linalg.norm(normal)

        try:
            pixels = dataset.pixel_array

            if pixels.ndim != 2:
                raise ValueError("Expected a single-frame 2D image.")

            if str(dataset.PhotometricInterpretation).upper() not in (
                "MONOCHROME1",
                "MONOCHROME2",
            ):
                raise ValueError("Unsupported photometric interpretation.")

            from app.services.dicom_service import apply_modality_lut

            pixels = apply_modality_lut(
                pixels,
                dataset,
            ).astype(np.float32)

        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Unable to decode or transform a CT slice. "
                    "Check its DICOM transfer syntax and pixel data."
                ),
            ) from exc

        slices.append({
            "instance_id": instance_id,
            "position": position,
            "orientation": orientation,
            "normal": normal,
            "pixels": pixels,
            "pixel_spacing": np.asarray(
                dataset.PixelSpacing,
                dtype=np.float64,
            ),
            "rows": int(dataset.Rows),
            "columns": int(dataset.Columns),
        })

    reference = slices[0]

    # Verify that all slices have compatible geometry.
    for item in slices[1:]:
        if (
            item["rows"] != reference["rows"]
            or item["columns"] != reference["columns"]
        ):
            raise HTTPException(
                status_code=422,
                detail="CT slices have inconsistent image dimensions.",
            )

        if not np.allclose(
            item["orientation"],
            reference["orientation"],
            atol=1e-4,
        ):
            raise HTTPException(
                status_code=422,
                detail="CT slices have inconsistent orientations.",
            )

        if not np.allclose(
            item["pixel_spacing"],
            reference["pixel_spacing"],
            atol=1e-4,
        ):
            raise HTTPException(
                status_code=422,
                detail="CT slices have inconsistent pixel spacing.",
            )

    normal = reference["normal"]

    # Sort slices using their physical position, not filenames.
    slices.sort(
        key=lambda item: float(
            np.dot(item["position"], normal)
        )
    )

    projected_positions = np.asarray([
        np.dot(item["position"], normal)
        for item in slices
    ])

    gaps = np.diff(projected_positions)

    if np.any(gaps <= 0):
        raise HTTPException(
            status_code=422,
            detail="CT slice positions are duplicated or invalid.",
        )

    slice_spacing = float(np.median(gaps))

    if not np.allclose(
        gaps,
        slice_spacing,
        rtol=0.02,
        atol=0.1,
    ):
        raise HTTPException(
            status_code=422,
            detail="CT series has irregular slice spacing.",
        )

    volume = np.stack(
        [item["pixels"] for item in slices],
        axis=0,
    ).astype(np.float32)

    if not np.isfinite(volume).all():
        raise HTTPException(
            status_code=422,
            detail="Reconstructed CT volume contains invalid values.",
        )

    return {
        "volume": volume,
        "orthanc_study_id": orthanc_study_id,
        "orthanc_series_id": selected_series_id,
        "num_slices": len(slices),
        "shape": tuple(volume.shape),
        "slice_spacing": slice_spacing,
        "pixel_spacing": reference["pixel_spacing"].tolist(),
        "image_orientation": reference["orientation"].tolist(),
        "first_image_position": slices[0]["position"].tolist(),
        "last_image_position": slices[-1]["position"].tolist(),
        "intensity_min": float(volume.min()),
        "intensity_max": float(volume.max()),
    }
