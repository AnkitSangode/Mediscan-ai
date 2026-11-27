
from pathlib import Path

import nibabel as nib
import numpy as np

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"

sys.path.insert(0, str(BACKEND_DIR))

from app.services.dicom_volume_service import build_ct_volume


def inspect_training_volume():
    print("\n" + "=" * 60)
    print("TRAINING DATA GEOMETRY")
    print("=" * 60)

    training_dir = Path("data/raw/msd-lung/Task06_Lung/imagesTr")

    files = [
    path
    for path in training_dir.glob("*.nii.gz")
    if not path.name.startswith("._")
    ]

    if not files:
        raise FileNotFoundError(
            f"No training NIfTI files found in {training_dir}"
        )

    image_path = files[0]
    image = nib.load(str(image_path))

    print("File:", image_path.name)
    print("Shape:", image.shape)
    print("Voxel spacing:", image.header.get_zooms()[:3])
    print("Orientation:", nib.aff2axcodes(image.affine))
    print("Affine matrix:")
    print(image.affine)

    data = image.get_fdata()

    print("Intensity min:", float(np.min(data)))
    print("Intensity max:", float(np.max(data)))


def inspect_inference_volume():
    print("\n" + "=" * 60)
    print("ORTHANC INFERENCE GEOMETRY")
    print("=" * 60)

    # Replace this with your actual Orthanc Study ID.
    orthanc_study_id = "0c43de50-9f1ad743-82e30319-09fbd0ce-17af3940"

    result = build_ct_volume(orthanc_study_id)

    volume = result["volume"]

    print("Volume shape:", volume.shape)
    print("Slice count:", result["num_slices"])

    print("Slice spacing:", result["slice_spacing"])
    print("Pixel spacing:", result["pixel_spacing"])

    print("DICOM orientation:")
    print(result["image_orientation"])

    print("First slice position:")
    print(result["first_image_position"])

    print("Last slice position:")
    print(result["last_image_position"])

    print("Intensity min:", result["intensity_min"])
    print("Intensity max:", result["intensity_max"])

    print("Volume dtype:", volume.dtype)


if __name__ == "__main__":
    inspect_training_volume()
    inspect_inference_volume()
