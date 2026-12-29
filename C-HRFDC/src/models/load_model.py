import torch
from torchvision import models


def load_target_model(model_name: str, device: torch.device):
    """
    Load ImageNet-1K pretrained target model.

    Returns:
        model: pretrained model
        preprocess: official transform from torchvision weights
        categories: ImageNet-1K category names
    """
    model_name = model_name.lower()

    if model_name == "resnet34":
        weights = models.ResNet34_Weights.IMAGENET1K_V1
        model = models.resnet34(weights=weights)

    elif model_name == "googlenet":
        weights = models.GoogLeNet_Weights.IMAGENET1K_V1
        model = models.googlenet(weights=weights)

    elif model_name in ["inception_v3", "inceptionv3", "inception-v3"]:
        weights = models.Inception_V3_Weights.IMAGENET1K_V1
        model = models.inception_v3(weights=weights)

    else:
        raise ValueError(
            f"Unknown model_name: {model_name}. "
            "Choose from: resnet34, googlenet, inception_v3."
        )

    preprocess = weights.transforms()
    categories = weights.meta["categories"]

    model.eval()
    model.to(device)

    return model, preprocess, categories
