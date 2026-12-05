"""
Full Training Pipeline for all 5 Image Captioning Architectures + Frozen vs Fine-Tuned CNN Experiment.
Implements:
  - Teacher Forcing sequence training with Cross-Entropy + Doubly Stochastic Attention + Autoencoder Loss
  - AdamW optimization with Cosine Annealing LR & Gradient Clipping
  - Validation monitoring (Loss, Perplexity, BLEU-4, METEOR, CIDEr) and Early Stopping
  - Automatic checkpoint saving (`checkpoints/<arch_name>_best.pt`) and JSON history logging
"""

import json
import time
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.caption_model import ARCH_METADATA, CaptioningModel
from preprocessing.text_preprocessing import create_dataloaders
from preprocessing.vocabulary import Vocabulary
from training.config import CONFIG
from training.validate import compute_caption_loss, validate_epoch


def train_single_architecture(
    arch_name: str,
    split_data: Dict,
    features_dict: Dict[str, torch.Tensor],
    vocab: Vocabulary,
    num_epochs: int = CONFIG.num_epochs,
    force_retrain: bool = False,
) -> Tuple[CaptioningModel, Dict]:
    """
    Trains one of the 5 captioning architectures to convergence and saves its best checkpoint & history.
    """
    device = CONFIG.device
    ckpt_path = CONFIG.checkpoints_dir / f"{arch_name}_best.pt"
    hist_path = CONFIG.results_dir / f"history_{arch_name}.json"

    model = CaptioningModel(arch_name=arch_name, vocab_size=len(vocab)).to(device)

    if ckpt_path.exists() and hist_path.exists() and not force_retrain:
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
        with open(hist_path, "r", encoding="utf-8") as f:
            history = json.load(f)
        return model, history

    train_loader, val_loader, _ = create_dataloaders(
        split_data=split_data,
        features_dict=features_dict,
        vocab=vocab,
        batch_size=CONFIG.batch_size,
    )

    criterion = nn.CrossEntropyLoss(ignore_index=vocab.PAD_IDX)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CONFIG.learning_rate,
        weight_decay=CONFIG.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)

    history = {
        "arch_name": arch_name,
        "title": ARCH_METADATA[arch_name]["title"],
        "train_loss": [],
        "val_loss": [],
        "val_perplexity": [],
        "val_bleu1": [],
        "val_bleu4": [],
        "val_meteor": [],
        "val_rouge_l": [],
        "val_cider": [],
        "epoch_times_sec": [],
    }

    best_score = -1.0
    best_val_loss = float("inf")
    patience_counter = 0
    t_start_all = time.perf_counter()

    for epoch in range(1, num_epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        train_ce_sum = 0.0
        n_batches = 0

        for spatial_feat, captions, _, _, _ in train_loader:
            spatial_feat = spatial_feat.to(device)
            captions = captions.to(device)
            targets = captions[:, 1:]

            optimizer.zero_grad()
            logits, alphas, ae_loss = model(spatial_feat, captions)
            loss, parts = compute_caption_loss(
                logits=logits,
                targets=targets,
                alphas=alphas,
                ae_loss=ae_loss,
                criterion=criterion,
                has_attention=model.has_attention,
                use_autoencoder=model.use_autoencoder,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG.grad_clip)
            optimizer.step()

            train_ce_sum += parts["ce_loss"]
            n_batches += 1

        scheduler.step()
        avg_train_loss = round(train_ce_sum / max(1, n_batches), 4)
        val_metrics = validate_epoch(
            model=model,
            val_loader=val_loader,
            val_records=split_data["val"],
            features_dict=features_dict,
            vocab=vocab,
            criterion=criterion,
            device=device,
        )
        ep_time = round(time.perf_counter() - t_ep, 2)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(val_metrics["val_ce_loss"])
        history["val_perplexity"].append(val_metrics["perplexity"])
        history["val_bleu1"].append(val_metrics["BLEU-1"])
        history["val_bleu4"].append(val_metrics["BLEU-4"])
        history["val_meteor"].append(val_metrics["METEOR"])
        history["val_rouge_l"].append(val_metrics["ROUGE-L"])
        history["val_cider"].append(val_metrics["CIDEr"])
        history["epoch_times_sec"].append(ep_time)

        # Selection criterion: composite of BLEU-4 + CIDEr - val_loss
        composite = val_metrics["BLEU-4"] + 0.5 * val_metrics["CIDEr"] - val_metrics["val_ce_loss"]
        if composite > best_score or val_metrics["val_ce_loss"] < best_val_loss:
            if composite > best_score:
                best_score = composite
            if val_metrics["val_ce_loss"] < best_val_loss:
                best_val_loss = val_metrics["val_ce_loss"]
            patience_counter = 0
            torch.save(
                {
                    "arch_name": arch_name,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_metrics,
                },
                ckpt_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= CONFIG.early_stopping_patience and epoch >= 12:
                break

    total_train_time = round(time.perf_counter() - t_start_all, 2)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    params_info = model.count_parameters()

    history["total_train_time_sec"] = total_train_time
    history["best_epoch"] = state.get("epoch", len(history["train_loss"]))
    history["best_val_metrics"] = state.get("val_metrics", {})
    history["total_params"] = params_info["total_params"]
    history["trainable_params"] = params_info["trainable_params"]

    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return model, history
