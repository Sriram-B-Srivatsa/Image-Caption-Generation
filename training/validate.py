"""
Validation Loop & Loss Computation for Image Caption Generation.
Computes Cross-Entropy Loss, Perplexity, Doubly-Stochastic Attention Regularization,
Autoencoder Bottleneck Loss, and Epoch-Level Validation BLEU-4 & METEOR.
"""

import math
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from evaluation.metrics import evaluate_predictions
from inference.beam_search import greedy_decode
from models.caption_model import CaptioningModel
from preprocessing.vocabulary import Vocabulary
from training.config import CONFIG


def compute_caption_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alphas: torch.Tensor,
    ae_loss: torch.Tensor,
    criterion: nn.Module,
    has_attention: bool = True,
    use_autoencoder: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Computes combined loss:
      L_total = L_ce + alpha_c * L_doubly_stochastic_attn + w_ae * L_autoencoder
    """
    B, T, V = logits.shape
    ce_loss = criterion(logits.reshape(B * T, V), targets.reshape(B * T))

    attn_reg = torch.tensor(0.0, device=logits.device)
    if has_attention and alphas is not None:
        # Doubly stochastic regularization: encourage sum_t alpha_{t, i} approx 1
        attn_reg = CONFIG.alpha_c * ((1.0 - alphas.sum(dim=1)) ** 2).mean()

    total_loss = ce_loss + 0.15 * attn_reg
    if use_autoencoder:
        total_loss = total_loss + CONFIG.ae_recon_weight * ae_loss

    return total_loss, {
        "ce_loss": float(ce_loss.item()),
        "attn_reg": float(attn_reg.item()),
        "ae_loss": float(ae_loss.item()),
        "total_loss": float(total_loss.item()),
    }


@torch.no_grad()
def validate_epoch(
    model: CaptioningModel,
    val_loader: DataLoader,
    val_records: List[Dict],
    features_dict: Dict[str, torch.Tensor],
    vocab: Vocabulary,
    criterion: nn.Module,
    device: str = CONFIG.device,
) -> Dict[str, float]:
    """
    Evaluates the model on the validation split, computing Cross-Entropy loss, Perplexity,
    and corpus-level BLEU-1, BLEU-4, METEOR, ROUGE-L, and CIDEr on unique validation images.
    """
    model.eval()
    ce_loss_sum = 0.0
    total_loss_sum = 0.0
    n_batches = 0

    for spatial_feat, captions, _, _, _ in val_loader:
        spatial_feat = spatial_feat.to(device)
        captions = captions.to(device)
        targets = captions[:, 1:]

        logits, alphas, ae_loss = model(spatial_feat, captions)
        _, parts = compute_caption_loss(
            logits=logits,
            targets=targets,
            alphas=alphas,
            ae_loss=ae_loss,
            criterion=criterion,
            has_attention=model.has_attention,
            use_autoencoder=model.use_autoencoder,
        )
        ce_loss_sum += parts["ce_loss"]
        total_loss_sum += parts["total_loss"]
        n_batches += 1

    avg_ce = ce_loss_sum / max(1, n_batches)
    avg_total = total_loss_sum / max(1, n_batches)
    perplexity = math.exp(min(15.0, avg_ce))

    # Generate greedy captions on unique validation images
    refs_list: List[List[str]] = []
    hyps_list: List[str] = []
    for rec in val_records:
        img_name = rec["image"]
        if img_name not in features_dict:
            continue
        feat = features_dict[img_name].unsqueeze(0).to(device)
        res = greedy_decode(model, feat, vocab)
        refs_list.append(rec["captions"])
        hyps_list.append(res["caption"])

    metrics = evaluate_predictions(refs_list, hyps_list)
    metrics["val_ce_loss"] = round(avg_ce, 4)
    metrics["val_total_loss"] = round(avg_total, 4)
    metrics["perplexity"] = round(perplexity, 2)
    return metrics
