
import numpy as np
import torch

from ml.segmentation.dataset import (
    split_dataset,
    get_patch_train_transforms,
)

from monai.data import Dataset


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)

    print("MEDISCAN AI - MULTI-PATCH SAMPLING AUDIT")
    print("=" * 65)

    training_data, _ = split_dataset()

    train_transform = get_patch_train_transforms()
    train_transform.set_random_state(seed=42)

    dataset = Dataset(
        data=training_data,
        transform=train_transform,
    )

    foreground_counts = []
    foreground_percentages = []

    empty_patches = 0
    nonempty_patches = 0

    print("\nInspecting four sampled patches per volume...\n")

    for index in range(len(dataset)):

        samples = dataset[index]

        if not isinstance(samples, list):
            samples = [samples]

        for patch_index, sample in enumerate(samples):

            image = sample["image"]
            label = sample["label"]

            cancer_voxels = int(
                (label == 1).sum().item()
            )

            total_voxels = label.numel()

            percentage = (
                cancer_voxels / total_voxels
            ) * 100

            foreground_counts.append(cancer_voxels)
            foreground_percentages.append(percentage)

            if cancer_voxels == 0:
                empty_patches += 1
            else:
                nonempty_patches += 1

            print(
                f"Volume {index + 1:02d}, "
                f"Patch {patch_index + 1}: "
                f"Cancer={cancer_voxels:,}, "
                f"Cancer%={percentage:.4f}%"
            )

            del image, label, sample

        del samples

    percentages = np.asarray(foreground_percentages)

    print("\n" + "=" * 65)
    print("MULTI-PATCH SAMPLING RESULTS")
    print("=" * 65)

    print("Training volumes:", len(dataset))
    print("Patches per volume: 4")
    print("Total patches:", len(foreground_counts))

    print("Empty patches:", empty_patches)
    print("Patches containing cancer:", nonempty_patches)

    print(
        "Mean cancer percentage:",
        f"{np.mean(percentages):.6f}%"
    )

    print(
        "Median cancer percentage:",
        f"{np.median(percentages):.6f}%"
    )

    print(
        "Minimum cancer percentage:",
        f"{np.min(percentages):.6f}%"
    )

    print(
        "Maximum cancer percentage:",
        f"{np.max(percentages):.6f}%"
    )

    print("\nMULTI-PATCH AUDIT COMPLETED")


if __name__ == "__main__":
    main()
