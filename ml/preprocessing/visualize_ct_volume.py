
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pydicom
from pydicom.uid import ExplicitVRLittleEndian

DICOM_DIR = Path("data/raw/dicom-samples/multislice-ct")
OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "ct_volume_preview.png"

WINDOW_CENTER = 90
WINDOW_WIDTH = 400


def load_ct_volume():
    files = sorted(DICOM_DIR.glob("*.dcm"))

    if not files:
        raise FileNotFoundError("No DICOM files found.")

    slices = []

    for file_path in files:
        ds = pydicom.dcmread(file_path, force=True)

        # Restore the confirmed transfer syntax in memory.
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

        pixels = ds.pixel_array.astype(np.float32)

        slope = float(getattr(ds, "RescaleSlope", 1))
        intercept = float(getattr(ds, "RescaleIntercept", 0))

        pixels = pixels * slope + intercept

        orientation = np.asarray(
            ds.ImageOrientationPatient,
            dtype=np.float64,
        )

        normal = np.cross(orientation[:3], orientation[3:])

        position = np.asarray(
            ds.ImagePositionPatient,
            dtype=np.float64,
        )

        sort_position = float(np.dot(position, normal))

        slices.append((sort_position, pixels, ds))

    slices.sort(key=lambda item: item[0])

    volume = np.stack(
        [item[1] for item in slices],
        axis=0,
    )

    return volume, slices[0][2]


def apply_window(image, center, width):
    lower = center - width / 2
    upper = center + width / 2

    image = np.clip(image, lower, upper)

    return (image - lower) / (upper - lower)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    volume, reference_ds = load_ct_volume()

    print("Volume shape:", volume.shape)

    # Select central slices for each viewing plane.
    axial = volume[volume.shape[0] // 2]
    coronal = volume[:, volume.shape[1] // 2, :]
    sagittal = volume[:, :, volume.shape[2] // 2]

    fig, axes = plt.subplots(1, 3, figsize=(15, 6))

    views = [
        ("Axial", axial),
        ("Coronal", coronal),
        ("Sagittal", sagittal),
    ]

    for ax, (title, image) in zip(axes, views):
        display_image = apply_window(
            image,
            WINDOW_CENTER,
            WINDOW_WIDTH,
        )

        ax.imshow(
            display_image,
            cmap="gray",
            origin="upper",
            aspect="auto",
        )

        ax.set_title(title)
        ax.axis("off")

    fig.suptitle(
        "MediScan AI - Reconstructed CT Volume",
        fontsize=15,
    )

    plt.tight_layout()
    plt.savefig(OUTPUT_FILE, dpi=150, bbox_inches="tight")
    plt.show()

    print("Preview saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
