
import torch
import torch.nn as nn

from torchvision.models import (
    densenet121,
    DenseNet121_Weights,
)


def build_classifier(
    num_classes: int = 2,
    pretrained: bool = True,
    freeze_backbone: bool = True,
):
    """
    Build DenseNet121 for chest X-ray classification.

    If freeze_backbone=True:
        Only the classification head is trainable.

    If freeze_backbone=False:
        All feature extraction layers are trainable.
        Use configure_finetuning() to selectively unfreeze
        the final feature block.
    """

    weights = (
        DenseNet121_Weights.DEFAULT
        if pretrained
        else None
    )

    model = densenet121(weights=weights)

    if freeze_backbone:
        for parameter in model.features.parameters():
            parameter.requires_grad = False

    in_features = model.classifier.in_features

    model.classifier = nn.Linear(
        in_features,
        num_classes,
    )

    return model


def configure_finetuning(model):
    """
    Freeze early DenseNet blocks and unfreeze denseblock4.

    Trainable:
        - denseblock4
        - norm5
        - classifier

    Frozen:
        - conv0
        - norm0
        - denseblock1
        - transition1
        - denseblock2
        - transition2
        - denseblock3
        - transition3
    """

    # Freeze everything first.
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Unfreeze final feature block.
    for parameter in model.features.denseblock4.parameters():
        parameter.requires_grad = True

    # Unfreeze final normalization layer.
    for parameter in model.features.norm5.parameters():
        parameter.requires_grad = True

    # Unfreeze classification head.
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True

    return model


def get_parameter_counts(model):
    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }


if __name__ == "__main__":

    torch.set_num_threads(2)

    model = build_classifier(
        num_classes=2,
        pretrained=True,
        freeze_backbone=False,
    )

    model = configure_finetuning(model)

    counts = get_parameter_counts(model)

    print("DenseNet121 Fine-tuning Configuration")
    print("--------------------------------------")
    print("Total parameters:", counts["total"])
    print("Trainable parameters:", counts["trainable"])
    print("Frozen parameters:", counts["frozen"])

    sample = torch.randn(1, 3, 224, 224)

    model.eval()

    with torch.inference_mode():
        output = model(sample)

    print("Output shape:", output.shape)
    print("Fine-tuning configuration successful!")
