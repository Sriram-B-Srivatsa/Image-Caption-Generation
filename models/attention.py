"""
Attention Mechanisms for Image Caption Generation:
1. BahdanauAttention (Additive Attention - Show, Attend and Tell):
   e_{t,i} = v_a^T * tanh(W_a * a_i + U_a * h_{t-1} + b_a)
   alpha_{t,i} = softmax(e_{t,i})
   C_t = sum_{i=1}^{49} alpha_{t,i} * a_i
2. LuongAttention (Multiplicative / General Attention):
   e_{t,i} = h_{t-1}^T * W_l * a_i
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class BahdanauAttention(nn.Module):
    """
    Additive (Bahdanau) Attention Network over 49 spatial image regions.
    """

    def __init__(self, encoder_dim: int, decoder_dim: int, attention_dim: int):
        super().__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)
        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=1)

    def forward(
        self,
        encoder_out: torch.Tensor,
        decoder_hidden: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            encoder_out: (B, 49, encoder_dim)
            decoder_hidden: (B, decoder_dim)
        Returns:
            context_vector: (B, encoder_dim)
            alpha: (B, 49) normalized attention weights summing to 1
        """
        att1 = self.encoder_att(encoder_out)                 # (B, 49, att_dim)
        att2 = self.decoder_att(decoder_hidden).unsqueeze(1) # (B, 1, att_dim)
        energy = self.full_att(self.tanh(att1 + att2)).squeeze(2)  # (B, 49)
        alpha = self.softmax(energy)                         # (B, 49)
        context_vector = (encoder_out * alpha.unsqueeze(2)).sum(dim=1)  # (B, encoder_dim)
        return context_vector, alpha


class LuongAttention(nn.Module):
    """
    Multiplicative (Luong) Attention Network over 49 spatial image regions.
    """

    def __init__(self, encoder_dim: int, decoder_dim: int):
        super().__init__()
        self.W = nn.Linear(decoder_dim, encoder_dim, bias=False)

    def forward(
        self,
        encoder_out: torch.Tensor,
        decoder_hidden: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        proj_h = self.W(decoder_hidden).unsqueeze(2)         # (B, encoder_dim, 1)
        scores = torch.bmm(encoder_out, proj_h).squeeze(2)   # (B, 49)
        alpha = F.softmax(scores, dim=1)                     # (B, 49)
        context_vector = (encoder_out * alpha.unsqueeze(2)).sum(dim=1)
        return context_vector, alpha
