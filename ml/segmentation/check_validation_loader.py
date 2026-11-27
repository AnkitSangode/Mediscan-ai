
import torch

from ml.segmentation.dataset import (
    create_validation_loader,
    PATCH_SIZE,
)


def get_first_validation_patch():
    _, loader = create_validation_loader()
    batch = next(iter(loader))

    return (
        batch["image"].clone(),
        batch["label"].clone(),
    )


def main():
    print("Creating first validation loader...")
    image_1, label_1 = get_first_validation_patch()

    print("Creating second validation loader...")
    image_2, label_2 = get_first_validation_patch()

    print("\nValidation patch information")
    print("-" * 40)

    print("Image shape:", tuple(image_1.shape))
    print("Label shape:", tuple(label_1.shape))

    print(
        "Cancer voxels:",
        torch.count_nonzero(label_1 > 0).item(),
    )

    print("Image patches identical:", torch.equal(image_1, image_2))
    print("Label patches identical:", torch.equal(label_1, label_2))

    assert image_1.shape[2:] == PATCH_SIZE
    assert label_1.shape == image_1.shape

    assert torch.equal(image_1, image_2)
    assert torch.equal(label_1, label_2)

    assert torch.isfinite(image_1).all()
    assert torch.isfinite(label_1).all()

    assert torch.any(label_1 > 0), (
        "Validation patch does not contain cancer annotations."
    )

    print("\nDETERMINISTIC VALIDATION TEST PASSED")


if __name__ == "__main__":
    main()
