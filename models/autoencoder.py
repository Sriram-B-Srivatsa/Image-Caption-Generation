"""
Autoencoder Suite for Image Caption Generation (CNN + RNN + Autoencoders):
1. ConvDenoisingAutoencoder (2D Convolutional Encoder-Decoder):
   - Compresses 224x224x3 images into a 7x7x512 spatial latent bottleneck and reconstructs clean 224x224x3 images.
   - Removes Gaussian/sensor noise prior to captioning.
   - Computes pixel-wise & spatial 7x7 reconstruction error maps for Out-of-Distribution (OOD) / Anomaly detection.
2. LatentFeatureAutoencoder (Variational & Bottleneck Feature Autoencoder):
   - Compresses the 49x2048 CNN spatial features into a regularised 49x512 latent bottleneck (with optional
     Variational Reparameterization mu/logvar) and reconstructs the 49x2048 features.
   - Jointly trained with the Attention + LSTM captioning model to prevent overfitting and enrich latent representations.
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from training.config import CONFIG


class ConvDenoisingAutoencoder(nn.Module):
    """
    Deep 2D Convolutional Denoising Autoencoder:
    Input: (B, 3, 224, 224) noisy or clean image in [0, 1]
    Latent Bottleneck: (B, 512, 7, 7) -> matches the 7x7 spatial attention grid!
    Output: (B, 3, 224, 224) reconstructed clean image in [0, 1]
    """

    def __init__(self, latent_channels: int = CONFIG.ae_latent_dim):
        super().__init__()
        self.latent_channels = latent_channels

        # Convolutional Encoder: 224 -> 112 -> 56 -> 28 -> 14 -> 7
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),    # 112x112
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),   # 56x56
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),  # 28x28
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1), # 14x14
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, latent_channels, kernel_size=3, stride=2, padding=1), # 7x7
            nn.BatchNorm2d(latent_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Transposed Convolutional Decoder: 7 -> 14 -> 28 -> 56 -> 112 -> 224
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, 256, kernel_size=4, stride=2, padding=1), # 14x14
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),             # 28x28
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),              # 56x56
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),               # 112x112
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),                # 224x224
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)  # (B, 512, 7, 7)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        latent_map = self.encoder(x)         # (B, 512, 7, 7)
        reconstructed = self.decoder(latent_map)  # (B, 3, 224, 224)
        return reconstructed, latent_map

    def analyze_image(
        self,
        clean_tensor: torch.Tensor,
        noisy_tensor: torch.Tensor,
        threshold: float = 0.035,
    ) -> Dict:
        """
        Denoises an input image and returns reconstruction metrics, PSNR, pixel-level error map,
        and Out-of-Distribution (OOD) anomaly evaluation.
        """
        self.eval()
        with torch.no_grad():
            recon, latent = self.forward(noisy_tensor)
            mse = F.mse_loss(recon, clean_tensor).item()
            mae = F.l1_loss(recon, clean_tensor).item()
            psnr = 10.0 * torch.log10(torch.tensor(1.0 / max(mse, 1e-8))).item()
            error_map = (recon - clean_tensor).abs().mean(dim=1).squeeze(0).cpu()  # (224, 224)
            spatial_7x7_error = F.adaptive_avg_pool2d(error_map.unsqueeze(0).unsqueeze(0), (7, 7)).squeeze().cpu()
            latent_norm = latent.norm(dim=1).squeeze(0).cpu()  # (7, 7)

        return {
            "reconstructed_tensor": recon.detach().cpu(),
            "latent_map": latent.detach().cpu(),
            "latent_spatial_energy": latent_norm,
            "error_map_224": error_map,
            "spatial_7x7_error": spatial_7x7_error,
            "mse": round(mse, 6),
            "mae": round(mae, 6),
            "psnr_db": round(psnr, 2),
            "is_anomaly_or_ood": bool(mse > threshold),
            "anomaly_threshold": threshold,
        }


class LatentFeatureAutoencoder(nn.Module):
    """
    Variational / Bottleneck Feature Autoencoder operating on the 49x2048 CNN spatial features.
    - Encoder compresses (B, 49, 2048) -> latent bottleneck z in (B, 49, 512) with mu & logvar.
    - Decoder reconstructs (B, 49, 2048) and produces a residual-enhanced feature tensor for the Attention-LSTM.
    """

    def __init__(
        self,
        input_dim: int = CONFIG.resnet_feature_dim,
        latent_dim: int = CONFIG.ae_latent_dim,
        variational: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.variational = variational

        self.enc_hidden = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.fc_mu = nn.Linear(1024, latent_dim)
        self.fc_logvar = nn.Linear(1024, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Linear(1024, input_dim),
        )
        self.gate = nn.Parameter(torch.tensor(0.35))

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training and self.variational:
            std = torch.exp(0.5 * torch.clamp(logvar, -10.0, 2.0))
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            features: (B, 49, 2048) spatial features from CNN
        Returns:
            enhanced_features: (B, 49, 2048) gated fusion of original & AE-denoised features
            reconstructed: (B, 49, 2048) AE reconstruction
            latent_z: (B, 49, 512) compressed bottleneck vectors
            ae_loss: scalar reconstruction + KL divergence loss
        """
        h = self.enc_hidden(features)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        reconstructed = self.decoder(z)

        recon_loss = F.mse_loss(reconstructed, features.detach())
        if self.variational:
            kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp().clamp(max=50.0))
            ae_loss = recon_loss + CONFIG.ae_kl_weight * kl_loss
        else:
            ae_loss = recon_loss

        alpha = torch.sigmoid(self.gate)
        enhanced_features = (1.0 - alpha) * features + alpha * reconstructed
        return enhanced_features, reconstructed, z, ae_loss
