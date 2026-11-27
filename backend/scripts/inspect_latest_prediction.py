
from pathlib import Path

import numpy as np
from scipy import ndimage


PREDICTIONS_DIR = Path("data/processed/predictions")


def main():
    files = list(PREDICTIONS_DIR.glob("*/*_mask.npy"))

    if not files:
        raise FileNotFoundError(
            "No prediction masks found."
        )

    # Inspect the latest prediction.
    mask_path = max(
        files,
        key=lambda path: path.stat().st_mtime,
    )

    mask = np.load(
        mask_path,
        allow_pickle=False,
    )

    print("=" * 60)
    print("LATEST SEGMENTATION PREDICTION")
    print("=" * 60)

    print("File:", mask_path)
    print("Shape:", mask.shape)
    print("Data type:", mask.dtype)
    print("Unique values:", np.unique(mask))

    total_voxels = mask.size
    foreground_voxels = int(np.count_nonzero(mask))

    print("\nOVERALL STATISTICS")
    print("Total voxels:", total_voxels)
    print("Foreground voxels:", foreground_voxels)
    print(
        "Foreground percentage:",
        round(foreground_voxels / total_voxels * 100, 3),
        "%",
    )

    print("\nPER-SLICE STATISTICS")

    for index, slice_mask in enumerate(mask):
        foreground = int(np.count_nonzero(slice_mask))

        print(
            f"Slice {index}: "
            f"{foreground} foreground voxels "
            f"({foreground / slice_mask.size * 100:.2f}%)"
        )

    print("\nCONNECTED COMPONENTS")

    for index, slice_mask in enumerate(mask):
        labels, count = ndimage.label(slice_mask)

        sizes = np.bincount(labels.ravel())[1:]

        largest = sorted(
            sizes.tolist(),
            reverse=True,
        )[:5]

        print(
            f"Slice {index}: "
            f"{count} components; "
            f"largest components: {largest}"
        )


if __name__ == "__main__":
    main()
