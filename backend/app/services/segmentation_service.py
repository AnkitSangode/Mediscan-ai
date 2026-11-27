
from pathlib import Path

import numpy as np
import torch
from monai.inferers import sliding_window_inference

from ml.segmentation.model import build_model
from app.services.volume_geometry_service import (
    build_dicom_affine,
    convert_volume_to_ras,
    restore_prediction_to_original,
)


DEVICE = torch.device("cpu")

CHECKPOINT_PATH = Path(
    "models/segmentation/best_model.pth"
)

OUTPUT_DIR = Path(
    "data/processed/predictions"
)

PATCH_SIZE = (64, 64, 64)
OVERLAP = 0.25


class SegmentationService:
    def __init__(self):
        self.model = build_model().to(DEVICE)
        self._load_model()

    def _load_model(self):
        if not CHECKPOINT_PATH.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found: {CHECKPOINT_PATH}"
            )

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=True,
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        print(
            "Segmentation model loaded. "
            f"Checkpoint epoch: {checkpoint['epoch']}"
        )

    @staticmethod
    def preprocess_volume(volume: np.ndarray) -> torch.Tensor:
        """
        Normalize a RAS-oriented CT volume.

        Input shape: [R, A, S]
        Output shape: [1, 1, R, A, S]
        """

        if volume.ndim != 3:
            raise ValueError("Expected a 3D CT volume.")

        if not np.isfinite(volume).all():
            raise ValueError(
                "CT volume contains invalid values."
            )

        volume = np.clip(
            volume,
            -1000.0,
            1000.0,
        )

        volume = (
            (volume + 1000.0) / 2000.0
        ).astype(np.float32)

        tensor = torch.from_numpy(
            np.ascontiguousarray(volume)
        )

        return tensor.unsqueeze(0).unsqueeze(0)

    def predict(self, volume_data: dict) -> dict:
        """
        Run geometry-aware CT segmentation inference.

        Input:
            Complete result from build_ct_volume().

        Model input:
            RAS-oriented, normalized volume.

        Returned mask:
            Original DICOM array ordering [slice, row, column].
        """

        required_fields = [
            "volume",
            "image_orientation",
            "first_image_position",
            "pixel_spacing",
            "slice_spacing",
        ]

        missing = [
            field
            for field in required_fields
            if field not in volume_data
        ]

        if missing:
            raise ValueError(
                f"Missing CT geometry fields: {missing}"
            )

        original_volume = np.asarray(
            volume_data["volume"],
            dtype=np.float32,
        )

        affine_ras = build_dicom_affine(
            image_orientation=volume_data["image_orientation"],
            first_image_position=volume_data["first_image_position"],
            pixel_spacing=volume_data["pixel_spacing"],
            slice_spacing=volume_data["slice_spacing"],
        )

        geometry = convert_volume_to_ras(
            original_volume,
            affine_ras,
        )

        ras_volume = geometry["volume"]

        image = self.preprocess_volume(
            ras_volume
        ).to(DEVICE)

        with torch.inference_mode():
            logits = sliding_window_inference(
                inputs=image,
                roi_size=PATCH_SIZE,
                sw_batch_size=1,
                predictor=self.model,
                overlap=OVERLAP,
                mode="constant",
            )

            probabilities = torch.softmax(
                logits,
                dim=1,
            )

            cancer_probabilities = probabilities[:, 1]

            predicted_mask = torch.argmax(
                probabilities,
                dim=1,
            )

        ras_mask = (
            predicted_mask[0]
            .cpu()
            .numpy()
            .astype(np.uint8)
        )

        probability_array = (
            cancer_probabilities[0]
            .cpu()
            .numpy()
        )

        cancer_voxels = ras_mask == 1

        if np.any(cancer_voxels):
            mean_cancer_probability = float(
                probability_array[cancer_voxels].mean()
            )
        else:
            mean_cancer_probability = 0.0

        # Restore prediction to the original DICOM array ordering.
        original_mask = restore_prediction_to_original(
            ras_mask,
            geometry["inverse_transform"],
        )

        if original_mask.shape != original_volume.shape:
            raise RuntimeError(
                "Restored segmentation shape does not match "
                "the original DICOM volume."
            )

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = OUTPUT_DIR / "segmentation_mask.npy"

        np.save(output_path, original_mask)

        original_cancer_voxels = original_mask == 1

        return {
            "mask": original_mask,
            "segmentation_path": str(output_path),
            "predicted_class": "SEGMENTATION_GENERATED",
            "cancer_voxel_count": int(
                original_cancer_voxels.sum()
            ),
            "mean_cancer_voxel_probability": (
                mean_cancer_probability
            ),
            "input_shape": tuple(original_volume.shape),
            "ras_input_shape": tuple(ras_volume.shape),
            "output_shape": tuple(original_mask.shape),
            "model_name": "MONAI_3D_UNet",
            "orientation": "RAS",
            "original_affine": affine_ras.tolist(),
        }


# Reuse one model instance instead of loading the
# checkpoint for every prediction request.
segmentation_service = SegmentationService()
