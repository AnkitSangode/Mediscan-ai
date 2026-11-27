
from pathlib import Path

import numpy as np
import pydicom
from pydicom.uid import ExplicitVRLittleEndian

DICOM_DIR = Path("data/raw/dicom-samples/multislice-ct")

files = sorted(DICOM_DIR.glob("*.dcm"))

if not files:
    raise FileNotFoundError(f"No DICOM files found in {DICOM_DIR}")

# Test the first slice only.
file_path = files[0]

print("=" * 70)
print(f"Testing: {file_path.name}")

ds = pydicom.dcmread(file_path, force=True)

# The dataset is Explicit VR Little Endian, but its file metadata
# is missing the Transfer Syntax UID.
ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

print("\nTransfer Syntax:", ds.file_meta.TransferSyntaxUID)
print("Modality:", ds.Modality)
print("Rows:", ds.Rows)
print("Columns:", ds.Columns)
print("Bits Allocated:", ds.BitsAllocated)
print("Bits Stored:", ds.BitsStored)
print("Pixel Representation:", ds.PixelRepresentation)

print("\nDecoding Pixel Data...")

try:
    pixels = ds.pixel_array

    print("\nSUCCESS: Pixel data decoded.")
    print("Shape:", pixels.shape)
    print("Data type:", pixels.dtype)
    print("Minimum:", np.min(pixels))
    print("Maximum:", np.max(pixels))
    print("Mean:", np.mean(pixels))
    print("Standard deviation:", np.std(pixels))

    # Convert stored pixel values to modality values.
    slope = float(getattr(ds, "RescaleSlope", 1))
    intercept = float(getattr(ds, "RescaleIntercept", 0))

    hu_pixels = pixels.astype(np.float32) * slope + intercept

    print("\nAfter modality rescaling:")
    print("Slope:", slope)
    print("Intercept:", intercept)
    print("Minimum:", hu_pixels.min())
    print("Maximum:", hu_pixels.max())

    assert pixels.shape == (512, 512), (
        f"Unexpected image shape: {pixels.shape}"
    )

    assert np.isfinite(hu_pixels).all(), (
        "Decoded image contains invalid values."
    )

    print("\nVALIDATION PASSED")

except Exception as exc:
    print("\nPIXEL DECODING FAILED")
    print(repr(exc))
    raise
