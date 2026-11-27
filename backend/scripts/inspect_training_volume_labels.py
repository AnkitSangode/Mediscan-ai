
import numpy as np
import torch

from monai.data import Dataset
from ml.segmentation.dataset import (
    split_dataset,
    get_common_preprocessing,
)

from monai.transforms import Compose


def main():
    torch.set_num_threads(2)

    print("MEDISCAN AI - FULL TRAINING LABEL AUDIT")
    print("=" * 65)

    training_data, _ = split_dataset()

    dataset = Dataset(
        data=training_data,
        transform=Compose(get_common_preprocessing()),
    )

    empty_volumes = 0
    nonempty_volumes = 0

    foreground_percentages = []
    total_foreground_voxels = 0
    total_voxels = 0

    print("\nInspecting complete training volumes...\n")

    for index in range(len(dataset)):

        sample = dataset[index]

        image = sample["image"]
        label = sample["label"]

        if image.shape != label.shape:
            raise ValueError(
                f"Image/label mismatch in volume {index + 1}: "
                f"{image.shape} vs {label.shape}"
            )

        if not torch.isfinite(image).all():
            raise ValueError(
                f"Non-finite image values in volume {index + 1}"
            )

        if not torch.isfinite(label).all():
            raise ValueError(
                f"Non-finite label values in volume {index + 1}"
            )

        unique_labels = torch.unique(label).tolist()

        if not set(unique_labels).issubset({0.0, 1.0}):
            raise ValueError(
                f"Unexpected labels in volume {index + 1}: "
                f"{unique_labels}"
            )

        cancer_voxels = int((label == 1).sum().item())
        volume_voxels = label.numel()

        background_voxels = volume_voxels - cancer_voxels

        percentage = (
            cancer_voxels / volume_voxels
        ) * 100

        foreground_percentages.append(percentage)

        total_foreground_voxels += cancer_voxels
        total_voxels += volume_voxels

        if cancer_voxels == 0:
            empty_volumes += 1
        else:
            nonempty_volumes += 1

        print(
            f"Volume {index + 1:02d}: "
            f"Shape={tuple(label.shape[1:])}, "
            f"Cancer={cancer_voxels:,}, "
            f"Background={background_voxels:,}, "
            f"Cancer%={percentage:.6f}%"
        )

        del image, label, sample

    percentages = np.asarray(foreground_percentages)

    print("\n" + "=" * 65)
    print("FULL TRAINING DATASET STATISTICS")
    print("=" * 65)

    print("Total training volumes:", len(dataset))
    print("Volumes with cancer:", nonempty_volumes)
    print("Volumes without cancer:", empty_volumes)

    print(
        "Total cancer voxels:",
        f"{total_foreground_voxels:,}"
    )

    print(
        "Total voxels:",
        f"{total_voxels:,}"
    )

    print(
        "Overall cancer percentage:",
        f"{100 * total_foreground_voxels / total_voxels:.6f}%"
    )

    print(
        "Mean volume cancer percentage:",
        f"{np.mean(percentages):.6f}%"
    )

    print(
        "Median volume cancer percentage:",
        f"{np.median(percentages):.6f}%"
    )

    print("\nFULL TRAINING LABEL AUDIT COMPLETED")


if __name__ == "__main__":
    main()
