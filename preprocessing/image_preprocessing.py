"""
Image Preprocessing, Normalization, Augmentation, and Autoencoder Noise Injection.
Follows standard ImageNet normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
and supports Gaussian / speckle noise injection for Denoising Convolutional Autoencoder training and evaluation.
"""

from pathlib import Path
from typing import Tuple, Union
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T

from training.config import CONFIG

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_cnn_transforms(is_train: bool = False) -> T.Compose:
    if is_train:
        return T.Compose([
            T.Resize((CONFIG.image_size, CONFIG.image_size)),
            T.RandomHorizontalFlip(p=0.3),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    return T.Compose([
        T.Resize((CONFIG.image_size, CONFIG.image_size)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_autoencoder_transforms() -> T.Compose:
    """Returns [0, 1] scaled tensor transform for Convolutional Autoencoder reconstruction."""
    return T.Compose([
        T.Resize((CONFIG.image_size, CONFIG.image_size)),
        T.ToTensor(),
    ])


def load_image_pil(image_input: Union[str, Path, Image.Image]) -> Image.Image:
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")
    return Image.open(image_input).convert("RGB")


def preprocess_image_for_cnn(image_input: Union[str, Path, Image.Image], device: str = CONFIG.device) -> torch.Tensor:
    pil_img = load_image_pil(image_input)
    transform = get_cnn_transforms(is_train=False)
    return transform(pil_img).unsqueeze(0).to(device)


def preprocess_image_for_ae(image_input: Union[str, Path, Image.Image], device: str = CONFIG.device) -> torch.Tensor:
    pil_img = load_image_pil(image_input)
    transform = get_autoencoder_transforms()
    return transform(pil_img).unsqueeze(0).to(device)


def inject_gaussian_noise(clean_tensor: torch.Tensor, noise_factor: float = CONFIG.ae_noise_factor) -> torch.Tensor:
    """Adds Gaussian noise to a [0, 1] image tensor and clips back to [0, 1] for Denoising Autoencoder."""
    noise = torch.randn_like(clean_tensor) * noise_factor
    return torch.clamp(clean_tensor + noise, 0.0, 1.0)


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Converts a [0, 1] (3, H, W) or (1, 3, H, W) tensor back to a PIL Image."""
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    arr = (tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(arr)
