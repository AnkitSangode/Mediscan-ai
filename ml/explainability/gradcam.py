
from pathlib import Path

import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from PIL import Image

from ml.classification.model import build_classifier
from ml.preprocessing.transforms import get_validation_transforms


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = PROJECT_ROOT / "data/processed/classification/test.csv"

IMAGE_DIR = (
    PROJECT_ROOT
    / "data/raw/nih-chest-xray/images/extracted"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models/classification/densenet121_finetuned_best.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/processed/explainability"
)

DEVICE = torch.device("cpu")

CLASS_NAMES = {
    0: "No Finding",
    1: "Pneumonia",
}


# --------------------------------------------------
# GRAD-CAM IMPLEMENTATION
# --------------------------------------------------

class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self.hook = target_layer.register_forward_hook(
            self._forward_hook
        )

    def _forward_hook(self, module, inputs, output):

        self.activations = output

        # Capture gradients flowing through the target
        # layer's output tensor.
        output.register_hook(self._gradient_hook)

    def _gradient_hook(self, gradient):

        self.gradients = gradient

    def generate(self, image_tensor, target_class=None):

        self.model.zero_grad(set_to_none=True)

        logits = self.model(image_tensor)

        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())

        score = logits[:, target_class].sum()

        score.backward()

        if self.gradients is None or self.activations is None:
            raise RuntimeError("Grad-CAM hooks did not capture tensors.")

        # Average gradients spatially to obtain channel weights.
        weights = self.gradients.mean(
            dim=(2, 3),
            keepdim=True,
        )

        # Weighted combination of feature maps.
        cam = (weights * self.activations).sum(dim=1)

        # Keep positive contributions.
        cam = F.relu(cam)

        # Resize heatmap to input resolution.
        cam = F.interpolate(
            cam.unsqueeze(1),
            size=image_tensor.shape[2:],
            mode="bilinear",
            align_corners=False,
        )

        cam = cam.squeeze().detach().cpu().numpy()

        # Normalize heatmap.
        cam -= cam.min()

        maximum = cam.max()

        if maximum > 0:
            cam /= maximum

        return cam, logits.detach()

    def close(self):
        self.hook.remove()


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

def load_model():

    model = build_classifier(
        num_classes=2,
        pretrained=False,
        freeze_backbone=False,
    ).to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    # Support both training checkpoint dictionaries
    # and plain state dictionaries.
    state_dict = checkpoint.get(
        "model_state_dict",
        checkpoint,
    ) if isinstance(checkpoint, dict) else checkpoint

    model.load_state_dict(state_dict)

    model.eval()

    return model


# --------------------------------------------------
# IMAGE SELECTION
# --------------------------------------------------

def select_test_image():

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Test CSV not found: {CSV_PATH}")

    dataframe = pd.read_csv(CSV_PATH)

    positive_samples = dataframe[dataframe["label"] == 1]

    if positive_samples.empty:
        raise ValueError("No positive Pneumonia samples found in test.csv")

    row = positive_samples.iloc[0]

    image_path = IMAGE_DIR / row["image_path"]

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    return image_path, int(row["label"])


# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------

def save_visualization(original_image, heatmap, output_path):

    original_array = np.asarray(
        original_image.resize((224, 224))
    )

    figure, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5),
    )

    axes[0].imshow(original_array, cmap="gray")
    axes[0].set_title("Original Chest X-ray")

    axes[1].imshow(heatmap, cmap="jet")
    axes[1].set_title("Grad-CAM Heatmap")

    axes[2].imshow(original_array, cmap="gray")
    axes[2].imshow(
        heatmap,
        cmap="jet",
        alpha=0.4,
    )
    axes[2].set_title("Grad-CAM Overlay")

    for axis in axes:
        axis.axis("off")

    figure.tight_layout()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figure)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Optional path to a chest X-ray image.",
    )

    args = parser.parse_args()

    torch.set_num_threads(2)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    if args.image:
        image_path = Path(args.image)
        true_label = None
    else:
        image_path, true_label = select_test_image()

    original_image = Image.open(image_path).convert("RGB")

    image_tensor = get_validation_transforms()(
        original_image
    ).unsqueeze(0).to(DEVICE)

    model = load_model()

    # Final convolutional feature block of DenseNet121.
    target_layer = model.features.denseblock4

    gradcam = GradCAM(
        model=model,
        target_layer=target_layer,
    )

    try:
        heatmap, logits = gradcam.generate(image_tensor)
    finally:
        gradcam.close()

    probabilities = torch.softmax(
        logits,
        dim=1,
    )[0]

    predicted_class = int(probabilities.argmax().item())

    confidence = float(
        probabilities[predicted_class].item()
    )

    output_path = (
        OUTPUT_DIR / "gradcam_pneumonia_example.png"
    )

    save_visualization(
        original_image,
        heatmap,
        output_path,
    )

    print("\n========== GRAD-CAM RESULTS ==========")
    print("Image:", image_path.name)

    if true_label is not None:
        print("Dataset label:", CLASS_NAMES[true_label])

    print("Predicted class:", CLASS_NAMES[predicted_class])
    print(f"Model confidence: {confidence:.4f}")

    print("Heatmap shape:", heatmap.shape)
    print("Heatmap minimum:", float(heatmap.min()))
    print("Heatmap maximum:", float(heatmap.max()))

    print("Saved visualization:", output_path)

    print("\nGrad-CAM generation completed!")


if __name__ == "__main__":
    main()
