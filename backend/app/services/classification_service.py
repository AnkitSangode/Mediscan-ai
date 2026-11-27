
from pathlib import Path
from io import BytesIO
import base64

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image, ImageOps
from torchvision import transforms
from matplotlib import colormaps

from ml.classification.model import build_classifier


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "classification"
    / "densenet121_finetuned_best.pth"
)

IMAGE_SIZE = 224

DEVICE = torch.device("cpu")

CLASS_NAMES = {
    0: "No Finding",
    1: "Pneumonia",
}

VALIDATION_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
])


# --------------------------------------------------
# GRAD-CAM
# --------------------------------------------------

class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.activations = None
        self.gradients = None

        self.hook = target_layer.register_forward_hook(
            self.forward_hook
        )

    
    def forward_hook(self, module, inputs, output):
        self.activations = output

        # Register the gradient hook only when gradients are enabled.
        if output.requires_grad:
            output.register_hook(self.gradient_hook)


    def gradient_hook(self, gradient):

        self.gradients = gradient

    def generate(self, image_tensor, target_class):

        self.model.zero_grad(set_to_none=True)

        logits = self.model(image_tensor)

        score = logits[:, target_class].sum()

        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError(
                "Unable to capture Grad-CAM activations or gradients."
            )

        weights = self.gradients.mean(
            dim=(2, 3),
            keepdim=True,
        )

        cam = (
            weights * self.activations
        ).sum(dim=1)

        cam = F.relu(cam)

        cam = F.interpolate(
            cam.unsqueeze(1),
            size=image_tensor.shape[2:],
            mode="bilinear",
            align_corners=False,
        )

        cam = cam.squeeze().detach().cpu().numpy()

        cam = cam - cam.min()

        maximum = cam.max()

        if maximum > 0:
            cam = cam / maximum

        return cam, logits.detach()

    def close(self):

        self.hook.remove()


# --------------------------------------------------
# CLASSIFICATION SERVICE
# --------------------------------------------------

class ClassificationService:

    def __init__(self):

        self.model = None

    def load_model(self):

        if self.model is not None:
            return self.model

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Classification checkpoint not found: {MODEL_PATH}"
            )

        torch.set_num_threads(2)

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

        state_dict = (
            checkpoint.get("model_state_dict", checkpoint)
            if isinstance(checkpoint, dict)
            else checkpoint
        )

        model.load_state_dict(state_dict)

        model.eval()

        self.model = model

        return self.model

    # --------------------------------------------------
    # IMAGE UTILITIES
    # --------------------------------------------------

    @staticmethod
    def encode_image(image: Image.Image) -> str:

        buffer = BytesIO()

        image.save(
            buffer,
            format="PNG",
        )

        encoded = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        return f"data:image/png;base64,{encoded}"

    @staticmethod
    def create_visualizations(original_image, heatmap):

        original = original_image.resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ).convert("RGB")

        # Convert Grad-CAM values into a colored heatmap.
        colored_heatmap = colormaps["jet"](
            heatmap
        )[:, :, :3]

        colored_heatmap = (
            np.clip(
                colored_heatmap * 255,
                0,
                255,
            )
        ).astype(np.uint8)

        heatmap_image = Image.fromarray(
            colored_heatmap
        )

        # Overlay heatmap on the original X-ray.
        overlay = Image.blend(
            original,
            heatmap_image,
            alpha=0.40,
        )

        return {
            "original_image": ClassificationService.encode_image(
                original
            ),
            "heatmap": ClassificationService.encode_image(
                heatmap_image
            ),
            "overlay": ClassificationService.encode_image(
                overlay
            ),
        }

    # --------------------------------------------------
    # MAIN INFERENCE
    # --------------------------------------------------

    def analyze(self, image_bytes: bytes):

        if not image_bytes:
            raise ValueError("Uploaded image is empty.")

        try:
            original_image = Image.open(
                BytesIO(image_bytes)
            )

            original_image = ImageOps.exif_transpose(
                original_image
            ).convert("RGB")

            # Reject unusually large images.
            if (
                original_image.width > 10000
                or original_image.height > 10000
            ):
                raise ValueError(
                    "Image dimensions exceed the supported limit."
                )

        except ValueError:
            raise

        except Exception as exc:
            raise ValueError(
                "Invalid image. Please upload a valid chest X-ray."
            ) from exc

        model = self.load_model()

        image_tensor = VALIDATION_TRANSFORM(
            original_image
        ).unsqueeze(0).to(DEVICE)

        gradcam = GradCAM(
            model=model,
            target_layer=model.features.denseblock4,
        )

        try:
            # First pass determines the predicted class.
            with torch.no_grad():
                logits = model(image_tensor)

            probabilities = torch.softmax(
                logits,
                dim=1,
            )[0]

            predicted_class = int(
                probabilities.argmax().item()
            )

            # Second pass generates Grad-CAM for that class.
            with torch.enable_grad():

                heatmap, _ = gradcam.generate(
                    image_tensor,
                    predicted_class,
                )

        finally:
            gradcam.close()

        visualizations = self.create_visualizations(
            original_image,
            heatmap,
        )

        return {
            "model_name": "DenseNet121 Fine-tuned",
            "predicted_class": CLASS_NAMES[predicted_class],
            "predicted_class_id": predicted_class,
            "confidence": float(
                probabilities[predicted_class].item()
            ),
            "probabilities": {
                CLASS_NAMES[index]: float(probabilities[index].item())
                for index in range(len(CLASS_NAMES))
            },
            **visualizations,
            "heatmap_shape": list(heatmap.shape),
            "notice": (
                "Educational research prototype only. "
                "Not for clinical diagnosis or treatment."
            ),
        }


# Shared service instance.
classification_service = ClassificationService()
