"""
Recurrent Neural Network (LSTM) Decoders for Image Caption Generation:
1. BaselineLSTMDecoder (Experiment 1: CNN + LSTM without Attention):
   - Global average pooled CNN vector initializes hidden/cell states and is projected into the LSTM sequence.
2. AttentionLSTMDecoder (Experiments 2, 3, 5: CNN [+ Autoencoder] + Bahdanau Attention + LSTM):
   - Recomputes spatial attention weights alpha_{t, 1..49} at every decoding step.
   - Applies doubly-stochastic context gating beta_t = sigmoid(W_beta * h_{t-1}).
   - Extracts live LSTM Gate Telemetry (Forget Gate f_t, Input Gate i_t, Output Gate o_t, Cell State norm)
     for explainable deep learning visualization in the frontend.
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.attention import BahdanauAttention
from training.config import CONFIG


def compute_lstm_cell_gates(
    lstm_cell: nn.LSTMCell,
    x_t: torch.Tensor,
    h_prev: torch.Tensor,
    c_prev: torch.Tensor,
) -> Dict[str, float]:
    """
    Explicitly inspects the 4 internal LSTM gates (Input i_t, Forget f_t, Cell Candidate g_t, Output o_t)
    from PyTorch's weight_ih and weight_hh matrices for educational & viva inspection.
    """
    with torch.no_grad():
        gates = F.linear(x_t, lstm_cell.weight_ih, lstm_cell.bias_ih) + F.linear(
            h_prev, lstm_cell.weight_hh, lstm_cell.bias_hh
        )
        i_gate, f_gate, g_gate, o_gate = gates.chunk(4, dim=1)
        i_act = torch.sigmoid(i_gate).mean().item()
        f_act = torch.sigmoid(f_gate).mean().item()
        g_act = torch.tanh(g_gate).abs().mean().item()
        o_act = torch.sigmoid(o_gate).mean().item()
    return {
        "input_gate": round(i_act, 4),
        "forget_gate": round(f_act, 4),
        "candidate_gate": round(g_act, 4),
        "output_gate": round(o_act, 4),
    }


class BaselineLSTMDecoder(nn.Module):
    """
    Experiment 1: CNN + LSTM without Attention.
    Uses a fixed global image feature representation averaged over the 49 spatial locations.
    """

    def __init__(
        self,
        vocab_size: int,
        encoder_dim: int = CONFIG.resnet_feature_dim,
        embed_dim: int = CONFIG.embed_dim,
        decoder_dim: int = CONFIG.decoder_dim,
        dropout: float = CONFIG.dropout,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.encoder_dim = encoder_dim
        self.embed_dim = embed_dim
        self.decoder_dim = decoder_dim

        self.init_h = nn.Linear(encoder_dim, decoder_dim)
        self.init_c = nn.Linear(encoder_dim, decoder_dim)
        self.img_proj = nn.Linear(encoder_dim, embed_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.decode_step = nn.LSTMCell(embed_dim * 2, decoder_dim, bias=True)
        self.fc = nn.Linear(decoder_dim, vocab_size)

    def init_hidden_state(self, encoder_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean_encoder_out = encoder_out.mean(dim=1)  # (B, encoder_dim)
        h = torch.tanh(self.init_h(mean_encoder_out))
        c = torch.tanh(self.init_c(mean_encoder_out))
        global_ctx = F.gelu(self.img_proj(mean_encoder_out))  # (B, embed_dim)
        return h, c, global_ctx

    def forward(
        self,
        encoder_out: torch.Tensor,
        encoded_captions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Teacher-forcing training pass.
        Args:
            encoder_out: (B, 49, encoder_dim)
            encoded_captions: (B, max_len)
        Returns:
            predictions: (B, max_len - 1, vocab_size)
            uniform_alphas: (B, max_len - 1, 49) uniform weights (no spatial attention)
        """
        B, max_len = encoded_captions.shape
        steps = max_len - 1
        embeddings = self.embedding(encoded_captions)  # (B, max_len, embed_dim)
        h, c, global_ctx = self.init_hidden_state(encoder_out)

        predictions = torch.zeros(B, steps, self.vocab_size, device=encoder_out.device)
        uniform_alphas = torch.full((B, steps, encoder_out.size(1)), 1.0 / encoder_out.size(1), device=encoder_out.device)

        for t in range(steps):
            x_t = torch.cat([embeddings[:, t, :], global_ctx], dim=1)
            h, c = self.decode_step(x_t, (h, c))
            preds = self.fc(self.dropout(h))
            predictions[:, t, :] = preds

        return predictions, uniform_alphas


class AttentionLSTMDecoder(nn.Module):
    """
    Core Flagship Decoder: Bahdanau Attention + Gated Context + LSTMCell.
    Used in Experiment 2 (ResNet-50 + Attention + LSTM),
    Experiment 3 (ResNet-50 + Autoencoder + Attention + LSTM),
    and Experiment 5 (EfficientNet-B0 + Attention + LSTM).
    """

    def __init__(
        self,
        vocab_size: int,
        encoder_dim: int = CONFIG.resnet_feature_dim,
        embed_dim: int = CONFIG.embed_dim,
        attention_dim: int = CONFIG.attention_dim,
        decoder_dim: int = CONFIG.decoder_dim,
        dropout: float = CONFIG.dropout,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.encoder_dim = encoder_dim
        self.embed_dim = embed_dim
        self.attention_dim = attention_dim
        self.decoder_dim = decoder_dim

        self.attention = BahdanauAttention(encoder_dim, decoder_dim, attention_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.decode_step = nn.LSTMCell(embed_dim + encoder_dim, decoder_dim, bias=True)
        self.init_h = nn.Linear(encoder_dim, decoder_dim)
        self.init_c = nn.Linear(encoder_dim, decoder_dim)
        self.f_beta = nn.Linear(decoder_dim, encoder_dim)  # Context gating linear layer
        self.sigmoid = nn.Sigmoid()
        self.fc = nn.Linear(decoder_dim, vocab_size)

    def init_hidden_state(self, encoder_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean_encoder_out = encoder_out.mean(dim=1)
        h = torch.tanh(self.init_h(mean_encoder_out))
        c = torch.tanh(self.init_c(mean_encoder_out))
        return h, c

    def forward(
        self,
        encoder_out: torch.Tensor,
        encoded_captions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Teacher-forcing training pass across T = max_len - 1 steps.
        Returns:
            predictions: (B, max_len - 1, vocab_size)
            alphas: (B, max_len - 1, 49) spatial attention distributions at each step
        """
        B, max_len = encoded_captions.shape
        steps = max_len - 1
        num_pixels = encoder_out.size(1)

        embeddings = self.embedding(encoded_captions)  # (B, max_len, embed_dim)
        h, c = self.init_hidden_state(encoder_out)

        predictions = torch.zeros(B, steps, self.vocab_size, device=encoder_out.device)
        alphas = torch.zeros(B, steps, num_pixels, device=encoder_out.device)

        for t in range(steps):
            context_vec, alpha = self.attention(encoder_out, h)
            gate = self.sigmoid(self.f_beta(h))
            gated_context = gate * context_vec
            x_t = torch.cat([embeddings[:, t, :], gated_context], dim=1)
            h, c = self.decode_step(x_t, (h, c))
            preds = self.fc(self.dropout(h))
            predictions[:, t, :] = preds
            alphas[:, t, :] = alpha

        return predictions, alphas
