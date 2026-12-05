"""
Experiment 4: Multi-Head Causal Self-Attention + Cross-Attention Transformer Decoder.
Compares recurrent sequence modelling (LSTM) against parallel Transformer sequence modelling
(Self-Attention + Cross-Attention to 49 spatial image features + Positional Encoding + Feed-Forward Networks).
"""

import math
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from training.config import CONFIG


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class TransformerCaptionDecoder(nn.Module):
    """
    Transformer Decoder for Image Captioning:
    - Projects 49x2048 CNN features to 49xd_model visual memory tokens with 2D spatial positional embeddings.
    - Embeds target words with sinusoidal positional encodings.
    - Applies causal self-attention and visual cross-attention layers.
    - Also computes explicit cross-attention weights over the 49 spatial locations for visualization.
    """

    def __init__(
        self,
        vocab_size: int,
        encoder_dim: int = CONFIG.resnet_feature_dim,
        d_model: int = CONFIG.embed_dim,
        nhead: int = CONFIG.transformer_heads,
        num_layers: int = CONFIG.transformer_layers,
        dim_feedforward: int = CONFIG.transformer_ff_dim,
        dropout: float = CONFIG.dropout,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model

        self.visual_proj = nn.Sequential(
            nn.Linear(encoder_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.spatial_pos_embed = nn.Parameter(torch.randn(1, CONFIG.num_spatial_regions, d_model) * 0.02)

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoder = PositionalEncoding(d_model, max_len=CONFIG.max_caption_length + 10)
        self.dropout = nn.Dropout(dropout)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.cross_attn_probe = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.fc_out = nn.Linear(d_model, vocab_size)

    @staticmethod
    def _generate_causal_mask(sz: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones((sz, sz), dtype=torch.bool, device=device), diagonal=1)

    def forward(
        self,
        encoder_out: torch.Tensor,
        encoded_captions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            encoder_out: (B, 49, encoder_dim)
            encoded_captions: (B, max_len)
        Returns:
            logits: (B, max_len - 1, vocab_size)
            cross_alphas: (B, max_len - 1, 49) spatial cross-attention weights
        """
        inp_tokens = encoded_captions[:, :-1]  # (B, T)
        B, T = inp_tokens.shape

        memory = self.visual_proj(encoder_out) + self.spatial_pos_embed[:, : encoder_out.size(1), :]  # (B, 49, d_model)
        tgt = self.embedding(inp_tokens) * math.sqrt(self.d_model)
        tgt = self.dropout(self.pos_encoder(tgt))  # (B, T, d_model)

        causal_mask = self._generate_causal_mask(T, encoder_out.device)
        tgt_pad_mask = inp_tokens == 0

        dec_out = self.transformer_decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_pad_mask,
        )  # (B, T, d_model)

        _, cross_alphas = self.cross_attn_probe(dec_out, memory, memory, need_weights=True, average_attn_weights=True)
        logits = self.fc_out(dec_out)  # (B, T, vocab_size)
        return logits, cross_alphas
