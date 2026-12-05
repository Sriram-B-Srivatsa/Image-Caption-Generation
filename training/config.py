"""
Central Configuration for Intelligent Image Caption Generation Project.
Covers CNN Encoders (ResNet-50, EfficientNet-B0), Convolutional & Latent Autoencoders (CAE/VAE),
Bahdanau & Luong Attention, LSTM/GRU RNN Decoders, and Transformer Decoders.
Optimized for NVIDIA GeForce RTX 4060 Laptop GPU (CUDA) with automatic CPU fallback.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
IMAGES_DIR = DATASET_DIR / "images"
CAPTIONS_FILE = DATASET_DIR / "captions.txt"
PROCESSED_DIR = DATASET_DIR / "processed"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"


@dataclass
class ProjectConfig:
    # Directories
    project_root: Path = PROJECT_ROOT
    dataset_dir: Path = DATASET_DIR
    images_dir: Path = IMAGES_DIR
    captions_file: Path = CAPTIONS_FILE
    processed_dir: Path = PROCESSED_DIR
    checkpoints_dir: Path = CHECKPOINTS_DIR
    results_dir: Path = RESULTS_DIR

    # Hardware & Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp: bool = True  # Automatic Mixed Precision for RTX 4060 Tensor Cores
    num_workers: int = 0  # Safe for Windows multiprocessing
    seed: int = 42

    # Image Preprocessing
    image_size: int = 224
    spatial_grid_size: int = 7  # 7x7 = 49 spatial locations
    num_spatial_regions: int = 49
    resnet_feature_dim: int = 2048
    efficientnet_feature_dim: int = 1280

    # Autoencoder Hyperparameters (Conv2D Denoising AE + Latent Bottleneck AE/VAE)
    ae_latent_dim: int = 512
    ae_noise_factor: float = 0.18
    ae_epochs: int = 18
    ae_lr: float = 1e-3
    ae_recon_weight: float = 0.25
    ae_kl_weight: float = 0.01

    # Vocabulary & Text Preprocessing
    freq_threshold: int = 1
    max_caption_length: int = 28
    pad_token: str = "<PAD>"
    start_token: str = "<START>"
    end_token: str = "<END>"
    unk_token: str = "<UNK>"

    # Model Architecture Hyperparameters
    embed_dim: int = 256
    attention_dim: int = 256
    decoder_dim: int = 512
    dropout: float = 0.25
    num_layers: int = 1

    # Transformer Decoder Hyperparameters
    transformer_heads: int = 8
    transformer_layers: int = 3
    transformer_ff_dim: int = 1024

    # Training Hyperparameters
    batch_size: int = 32
    learning_rate: float = 8e-4
    weight_decay: float = 1e-4
    num_epochs: int = 25
    early_stopping_patience: int = 7
    alpha_c: float = 1.0  # Doubly stochastic attention regularization weight
    grad_clip: float = 5.0
    teacher_forcing_ratio: float = 1.0

    # Decoding & Inference Hyperparameters
    default_beam_width: int = 3
    length_penalty_alpha: float = 0.7

    # Experimental Suite Architectures
    experiments: list = field(default_factory=lambda: [
        "cnn_lstm_baseline",          # Exp 1: ResNet-50 + LSTM (No Attention)
        "cnn_lstm_attention",         # Exp 2: ResNet-50 + Bahdanau Attention + LSTM (Core Flagship)
        "cnn_ae_attention_lstm",      # Exp 3: ResNet-50 + Latent/Denoising Autoencoder + Attention + LSTM
        "cnn_transformer",            # Exp 4: ResNet-50 + Multi-Head Cross-Attention Transformer Decoder
        "efficientnet_lstm_attention" # Exp 5: EfficientNet-B0 + Bahdanau Attention + LSTM (Backbone Comparison)
    ])

    def ensure_dirs(self) -> None:
        for d in [
            self.dataset_dir,
            self.images_dir,
            self.processed_dir,
            self.checkpoints_dir,
            self.results_dir,
            self.results_dir / "plots",
            self.results_dir / "attention_maps",
            self.results_dir / "autoencoder",
            self.results_dir / "gradcam",
        ]:
            os.makedirs(d, exist_ok=True)


CONFIG = ProjectConfig()
CONFIG.ensure_dirs()
