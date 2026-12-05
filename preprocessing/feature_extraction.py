"""
CNN Spatial Feature Extraction & Convolutional Denoising Autoencoder Pre-training Pipeline.
- Trains/aligns the ResNet-50 and EfficientNet-B0 spatial encoders (7x7x2048 = 49x2048) on the training split
  so that the 49 spatial cells encode both global scene category and localized foreground object coordinates.
- Trains the 2D Convolutional Denoising Autoencoder (224x224x3 -> 7x7x512 -> 224x224x3) on noisy/clean image pairs.
- Caches extracted (49, 2048) spatial features to disk (`dataset/processed/features_<backbone>.pt`)
  so that all 5 decoder experiments train rapidly on the RTX 4060 GPU.
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from models.autoencoder import ConvDenoisingAutoencoder
from models.encoder import CNNSpatialEncoder
from preprocessing.image_preprocessing import (
    get_autoencoder_transforms,
    get_cnn_transforms,
    inject_gaussian_noise,
    load_image_pil,
)
from training.config import CONFIG


class RawImageDataset(Dataset):
    def __init__(self, records: List[Dict], is_train: bool = False):
        self.records = records
        self.cnn_tf = get_cnn_transforms(is_train=is_train)
        self.ae_tf = get_autoencoder_transforms()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        img_name = rec["image"]
        cat_id = rec.get("category_id", 0)
        pil_img = load_image_pil(CONFIG.images_dir / img_name)
        cnn_tensor = self.cnn_tf(pil_img)
        ae_tensor = self.ae_tf(pil_img)

        # Build a 7x7 spatial foreground saliency target from object bounding boxes if available
        saliency_7x7 = torch.ones((7, 7), dtype=torch.float32) * 0.15
        regions = rec.get("regions", {})
        bg_keys = {"sky", "grass", "road", "field", "water", "street", "ocean", "meadow", "park", "night", "beach"}
        for obj_name, box in regions.items():
            if len(box) == 4:
                x1, y1, x2, y2 = [max(0, min(223, int(v))) for v in box]
                gx1, gy1 = int(x1 * 7 // 224), int(y1 * 7 // 224)
                gx2, gy2 = min(6, int(x2 * 7 // 224)), min(6, int(y2 * 7 // 224))
                weight = 0.45 if obj_name in bg_keys else 1.0
                saliency_7x7[gy1 : gy2 + 1, gx1 : gx2 + 1] = torch.maximum(
                    saliency_7x7[gy1 : gy2 + 1, gx1 : gx2 + 1],
                    torch.tensor(weight),
                )

        return cnn_tensor, ae_tensor, cat_id, saliency_7x7, img_name


def train_conv_denoising_autoencoder(
    split_data: Dict,
    epochs: int = CONFIG.ae_epochs,
    force_retrain: bool = False,
) -> Tuple[ConvDenoisingAutoencoder, Dict]:
    """
    Trains the 2D Convolutional Denoising Autoencoder on the training split and evaluates on validation/test.
    Saves checkpoint to checkpoints/conv_denoising_ae.pt and history to results/autoencoder_history.json.
    """
    ckpt_path = CONFIG.checkpoints_dir / "conv_denoising_ae.pt"
    hist_path = CONFIG.results_dir / "autoencoder_history.json"
    device = CONFIG.device

    ae_model = ConvDenoisingAutoencoder(latent_channels=CONFIG.ae_latent_dim).to(device)
    if ckpt_path.exists() and hist_path.exists() and not force_retrain:
        ae_model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        with open(hist_path, "r", encoding="utf-8") as f:
            history = json.load(f)
        return ae_model, history

    train_ds = RawImageDataset(split_data["train"], is_train=True)
    val_ds = RawImageDataset(split_data["val"], is_train=False)
    train_loader = DataLoader(train_ds, batch_size=24, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=24, shuffle=False)

    optimizer = torch.optim.AdamW(ae_model.parameters(), lr=CONFIG.ae_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_mse": [], "val_mse": [], "val_psnr": []}
    best_val_mse = float("inf")

    for epoch in range(1, epochs + 1):
        ae_model.train()
        train_loss_sum, n_train = 0.0, 0
        for _, clean_ae, _, _, _ in train_loader:
            clean_ae = clean_ae.to(device)
            noisy_ae = inject_gaussian_noise(clean_ae, CONFIG.ae_noise_factor)
            optimizer.zero_grad()
            recon, _ = ae_model(noisy_ae)
            loss = F.mse_loss(recon, clean_ae) + 0.15 * F.l1_loss(recon, clean_ae)
            loss.backward()
            optimizer.step()
            train_loss_sum += F.mse_loss(recon, clean_ae).item() * clean_ae.size(0)
            n_train += clean_ae.size(0)

        scheduler.step()
        train_mse = train_loss_sum / max(1, n_train)

        ae_model.eval()
        val_loss_sum, n_val = 0.0, 0
        with torch.no_grad():
            for _, clean_ae, _, _, _ in val_loader:
                clean_ae = clean_ae.to(device)
                noisy_ae = inject_gaussian_noise(clean_ae, CONFIG.ae_noise_factor)
                recon, _ = ae_model(noisy_ae)
                val_loss_sum += F.mse_loss(recon, clean_ae).item() * clean_ae.size(0)
                n_val += clean_ae.size(0)

        val_mse = val_loss_sum / max(1, n_val)
        val_psnr = 10.0 * torch.log10(torch.tensor(1.0 / max(val_mse, 1e-8))).item()
        history["train_mse"].append(round(train_mse, 6))
        history["val_mse"].append(round(val_mse, 6))
        history["val_psnr"].append(round(val_psnr, 2))

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            torch.save(ae_model.state_dict(), ckpt_path)

    ae_model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    history["best_val_mse"] = round(best_val_mse, 6)
    history["best_val_psnr"] = round(10.0 * torch.log10(torch.tensor(1.0 / max(best_val_mse, 1e-8))).item(), 2)
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return ae_model, history


def extract_and_cache_cnn_features(
    split_data: Dict,
    backbone_name: str = "resnet50",
    fine_tune_epochs: int = 10,
    force_recompute: bool = False,
) -> Tuple[Dict[str, torch.Tensor], CNNSpatialEncoder]:
    """
    Extracts and caches (49, 2048) spatial features for every image in train, val, and test splits.
    Aligns the spatial descriptor & top projection layer on the training split first so that the 7x7 spatial
    feature grid carries strong object & scene semantics.
    """
    cache_path = CONFIG.processed_dir / f"features_{backbone_name}.pt"
    enc_ckpt_path = CONFIG.checkpoints_dir / f"encoder_{backbone_name}.pt"
    device = CONFIG.device
    num_classes = max(15, split_data.get("num_categories", 15))

    encoder = CNNSpatialEncoder(
        backbone_name=backbone_name,
        out_channels=CONFIG.resnet_feature_dim,
        fine_tune=True,
        num_scene_classes=num_classes,
    ).to(device)

    if cache_path.exists() and enc_ckpt_path.exists() and not force_recompute:
        encoder.load_state_dict(torch.load(enc_ckpt_path, map_location=device, weights_only=True))
        encoder.eval()
        features_dict = torch.load(cache_path, map_location="cpu", weights_only=True)
        return features_dict, encoder

    # Align CNN spatial fusion & top residual block on training images
    train_ds = RawImageDataset(split_data["train"], is_train=True)
    train_loader = DataLoader(train_ds, batch_size=24, shuffle=True)
    optimizer = torch.optim.AdamW(
        [p for p in encoder.parameters() if p.requires_grad],
        lr=6e-4,
        weight_decay=1e-4,
    )

    encoder.train()
    for _ in range(fine_tune_epochs):
        for cnn_img, _, cat_id, saliency_7x7, _ in train_loader:
            cnn_img = cnn_img.to(device)
            cat_id = cat_id.to(device)
            saliency_7x7 = saliency_7x7.to(device)

            optimizer.zero_grad()
            fmap = encoder.forward_spatial_map(cnn_img, enable_gradcam=False)  # (B, 2048, 7, 7)
            pooled = fmap.mean(dim=(2, 3))
            logits = encoder.aux_classifier(pooled)
            cls_loss = F.cross_entropy(logits, cat_id)

            # Encourage spatial feature norm at (7, 7) to correlate with foreground object regions
            spatial_norm = fmap.mean(dim=1)  # (B, 7, 7)
            spatial_norm = spatial_norm / (spatial_norm.amax(dim=(1, 2), keepdim=True) + 1e-6)
            sal_loss = F.mse_loss(spatial_norm, saliency_7x7)

            loss = cls_loss + 0.5 * sal_loss
            loss.backward()
            optimizer.step()

    encoder.set_fine_tune(False)
    encoder.eval()
    torch.save(encoder.state_dict(), enc_ckpt_path)

    # Extract (49, 2048) features for all images
    all_records = split_data["train"] + split_data["val"] + split_data["test"]
    full_ds = RawImageDataset(all_records, is_train=False)
    full_loader = DataLoader(full_ds, batch_size=32, shuffle=False)

    features_dict: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for cnn_img, _, _, _, img_names in full_loader:
            cnn_img = cnn_img.to(device)
            spatial_vecs = encoder(cnn_img).cpu()  # (B, 49, 2048)
            for idx, name in enumerate(img_names):
                features_dict[name] = spatial_vecs[idx]

    torch.save(features_dict, cache_path)
    return features_dict, encoder
