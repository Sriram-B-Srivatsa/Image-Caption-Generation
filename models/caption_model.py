"""
Unified Image Captioning System encapsulating all 5 Experimental Architectures:
- Exp 1 (`cnn_lstm_baseline`): ResNet-50 CNN + LSTM without Attention
- Exp 2 (`cnn_lstm_attention`): ResNet-50 CNN + Bahdanau Attention + LSTM (Core Flagship)
- Exp 3 (`cnn_ae_attention_lstm`): ResNet-50 CNN + Variational/Bottleneck Feature Autoencoder + Bahdanau Attention + LSTM
- Exp 4 (`cnn_transformer`): ResNet-50 CNN + Multi-Head Cross-Attention Transformer Decoder
- Exp 5 (`efficientnet_lstm_attention`): EfficientNet-B0 CNN + Bahdanau Attention + LSTM (Backbone Comparison)
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn

from models.autoencoder import LatentFeatureAutoencoder
from models.decoder import AttentionLSTMDecoder, BaselineLSTMDecoder
from models. transformer_decoder import TransformerCaptionDecoder
from training.config import CONFIG


ARCH_METADATA: Dict[str, Dict] = {
    "cnn_lstm_baseline": {
        "title": "Exp 1: CNN (ResNet-50) + LSTM (No Attention)",
        "short_name": "CNN + LSTM Baseline",
        "backbone": "resnet50",
        "visual_attention": "None (Global Pooled Context)",
        "autoencoder": "None",
        "sequence_model": "LSTM",
        "complexity": "Lower",
    },
    "cnn_lstm_attention": {
        "title": "Exp 2: CNN (ResNet-50) + Bahdanau Attention + LSTM",
        "short_name": "CNN + Attention + LSTM",
        "backbone": "resnet50",
        "visual_attention": "Bahdanau Additive Attention (49 Regions)",
        "autoencoder": "None",
        "sequence_model": "Gated Attention-LSTM",
        "complexity": "Medium",
    },
    "cnn_ae_attention_lstm": {
        "title": "Exp 3: CNN + Latent Feature Autoencoder (VAE/AE) + Attention + LSTM",
        "short_name": "CNN + Autoencoder + Attn + LSTM",
        "backbone": "resnet50",
        "visual_attention": "Bahdanau Additive Attention on AE Manifold",
        "autoencoder": "Variational Bottleneck Feature Autoencoder + Conv2D Denoiser",
        "sequence_model": "Gated Attention-LSTM",
        "complexity": "Medium-High",
    },
    "cnn_transformer": {
        "title": "Exp 4: CNN (ResNet-50) + Multi-Head Transformer Decoder",
        "short_name": "CNN + Transformer Decoder",
        "backbone": "resnet50",
        "visual_attention": "Multi-Head Cross-Attention (8 Heads)",
        "autoencoder": "None",
        "sequence_model": "Transformer Decoder (3 Layers)",
        "complexity": "Higher",
    },
    "efficientnet_lstm_attention": {
        "title": "Exp 5: EfficientNet-B0 + Bahdanau Attention + LSTM",
        "short_name": "EfficientNet + Attention + LSTM",
        "backbone": "efficientnet_b0",
        "visual_attention": "Bahdanau Additive Attention (49 Regions)",
        "autoencoder": "None",
        "sequence_model": "Gated Attention-LSTM",
        "complexity": "Medium",
    },
}


class CaptioningModel(nn.Module):
    """
    Modular Captioning Network operating on (B, 49, 2048) extracted spatial features.
    """

    def __init__(
        self,
        arch_name: str,
        vocab_size: int,
        encoder_dim: int = CONFIG.resnet_feature_dim,
    ):
        super().__init__()
        if arch_name not in ARCH_METADATA:
            raise ValueError(f"Unknown architecture '{arch_name}'. Valid options: {list(ARCH_METADATA.keys())}")

        self.arch_name = arch_name
        self.vocab_size = vocab_size
        self.encoder_dim = encoder_dim
        self.use_autoencoder = arch_name == "cnn_ae_attention_lstm"
        self.is_transformer = arch_name == "cnn_transformer"
        self.has_attention = arch_name != "cnn_lstm_baseline"

        self.feature_ae: Optional[LatentFeatureAutoencoder] = None
        if self.use_autoencoder:
            self.feature_ae = LatentFeatureAutoencoder(
                input_dim=encoder_dim,
                latent_dim=CONFIG.ae_latent_dim,
                variational=True,
            )

        if arch_name == "cnn_lstm_baseline":
            self.decoder = BaselineLSTMDecoder(vocab_size=vocab_size, encoder_dim=encoder_dim)
        elif arch_name == "cnn_transformer":
            self.decoder = TransformerCaptionDecoder(vocab_size=vocab_size, encoder_dim=encoder_dim)
        else:
            self.decoder = AttentionLSTMDecoder(vocab_size=vocab_size, encoder_dim=encoder_dim)

    def encode_features(self, spatial_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Passes spatial features through the LatentFeatureAutoencoder if enabled.
        Returns: (processed_features, ae_loss, latent_z)
        """
        if self.use_autoencoder and self.feature_ae is not None:
            enhanced, _, latent_z, ae_loss = self.feature_ae(spatial_features)
            return enhanced, ae_loss, latent_z
        zero_loss = torch.tensor(0.0, device=spatial_features.device)
        return spatial_features, zero_loss, None

    def forward(
        self,
        spatial_features: torch.Tensor,
        encoded_captions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for training & validation.
        Returns:
            logits: (B, max_len - 1, vocab_size)
            alphas: (B, max_len - 1, 49)
            ae_loss: scalar tensor
        """
        proc_features, ae_loss, _ = self.encode_features(spatial_features)
        logits, alphas = self.decoder(proc_features, encoded_captions)
        return logits, alphas, ae_loss

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_params": total, "trainable_params": trainable}
