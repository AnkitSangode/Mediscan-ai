
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pydicom
from pydicom.uid import ExplicitVRLittleEndian

DICOM_DIR = Path("data/raw/dicom-samples/multislice-ct")
OUTPUT_DIR = Path("data/processed")


def load_slices():
    slices = []

    for file_path in DICOM_DIR.glob("*.dcm"):
        ds = pydicom.dcmread(file_path, force=True)
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

        pixels = ds.pixel_array.astype(np.float32)

        slope = float(getattr(ds, "RescaleSlope", 1))
        intercept = float(getattr(ds, "RescaleIntercept", 0))
        pixels = pixels * slope + intercept

        orientation = np.asarray(
            ds.ImageOrientationPatient, dtype=np.float64
        )
        position = np.asarray(
            ds.ImagePositionPatient, dtype=np.float64
        )
        normal = np.cross(orientation[:3], orientation[3:])

        location = float(np.dot(position, normal))
        slices.append((location, pixels))

    slices.sort(key=lambda item: item[0])
    return slices


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    slices = load_slices()

    fig, axes = plt.subplots(2, 5, figsize=(16, 7))

    for index, ax in enumerate(axes.flat):
        location, image = slices[index]

        center = 90
        width = 400
        lower = center - width / 2
        upper = center + width / 2

        display = np.clip(image, lower, upper)
        display = (display - lower) / width

        ax.imshow(display, cmap="gray")
        ax.set_title(f"Slice {index + 1}\nZ={location:.1f} mm")
        ax.axis("off")

    fig.suptitle("MediScan AI - CT Slice Montage", fontsize=16)
    plt.tight_layout()

    output_file = OUTPUT_DIR / "ct_slice_montage.png"
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.show()

    print("Saved:", output_file)


if __name__ == "__main__":
    main()
