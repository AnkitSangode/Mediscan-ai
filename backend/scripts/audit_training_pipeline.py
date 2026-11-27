import torch
from monai.data import Dataset

from ml.segmentation.dataset import (
    split_dataset,
    get_patch_train_transforms,
)


def main():
    training_data, _ = split_dataset()

    # Use the exact transform that the training loader uses.
    transform = get_patch_train_transforms()
    transform.set_random_state(seed=42)

    dataset = Dataset(
        data=training_data,
        transform=transform,
    )

    total_patches = 0
    empty_patches = 0
    nonempty_patches = 0
    cancer_percentages = []

    print("\nACTUAL TRAINING PIPELINE AUDIT")
    print("=" * 55)

    for volume_index in range(len(dataset)):
        patches = dataset[volume_index]

        volume_empty = 0
        volume_nonempty = 0

        for patch in patches:
            label = patch["label"]
            cancer_voxels = int((label > 0).sum().item())

            cancer_percentage = (
                cancer_voxels / label.numel()
            ) * 100

            cancer_percentages.append(cancer_percentage)
            total_patches += 1

            if cancer_voxels == 0:
                empty_patches += 1
                volume_empty += 1
            else:
                nonempty_patches += 1
                volume_nonempty += 1

        print(
            f"Volume {volume_index + 1:02d}: "
            f"{volume_nonempty} foreground, "
            f"{volume_empty} empty"
        )

    print("\nFINAL RESULTS")
    print("-" * 55)
    print("Total patches:", total_patches)
    print("Foreground-containing patches:", nonempty_patches)
    print("Empty patches:", empty_patches)

    print(
        "Foreground patch percentage:",
        round(nonempty_patches / total_patches * 100, 2),
    )

    print(
        "Mean cancer percentage per patch:",
        round(sum(cancer_percentages) / len(cancer_percentages), 4),
    )

    print(
        "Median cancer percentage per patch:",
        round(
            sorted(cancer_percentages)[len(cancer_percentages) // 2],
            4,
        ),
    )

    assert total_patches == 200
    assert nonempty_patches > 0

    print("\nTRAINING PIPELINE AUDIT COMPLETED")


if __name__ == "__main__":
    main()