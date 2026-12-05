"""
End-to-End Orchestrator for Intelligent Image Caption Generation (CNN + RNN + Autoencoders + Attention + Transformer).
Executes all 7 Project Phases in sequence on the RTX 4060 GPU:
  Phase 1: Dataset Collection / Generation & Stratified Image-Level Splitting + Vocabulary Building
  Phase 2: 2D Convolutional Denoising Autoencoder Training (224x224x3 -> 7x7x512 -> 224x224x3)
  Phase 3: ResNet-50 & EfficientNet-B0 Spatial Feature Extraction (49x2048) & Disk Caching
  Phase 4: Training all 5 Experimental Captioning Architectures:
           - Exp 1: CNN (ResNet-50) + LSTM Baseline (No Attention)
           - Exp 2: CNN (ResNet-50) + Bahdanau Attention + LSTM (Core Flagship)
           - Exp 3: CNN (ResNet-50) + Latent Feature Autoencoder (VAE/AE) + Bahdanau Attention + LSTM
           - Exp 4: CNN (ResNet-50) + Multi-Head Cross-Attention Transformer Decoder
           - Exp 5: EfficientNet-B0 + Bahdanau Attention + LSTM
  Phase 5: Quantitative Benchmark Evaluation (BLEU-1..4, METEOR, ROUGE-L, CIDEr, Perplexity, Latency)
  Phase 6: Generating Publication-Ready Plots, Word-by-Word Spatial Attention Grids, Grad-CAM, AE Denoising Panels, and LSTM Gate Telemetry.
"""

import argparse
import json
import random
import time
from pathlib import Path
import numpy as np
import torch

from dataset.flickr8k_benchmark_builder import ensure_flickr8k_dataset
from evaluation.evaluate import evaluate_all_models_on_test
from evaluation.visualize import (
    generate_all_benchmark_plots,
    plot_autoencoder_denoising_panel,
    plot_gradcam_and_attention_summary,
    plot_lstm_gate_telemetry,
    plot_word_attention_grid,
)
from inference.generate_caption import CaptionInferenceEngine
from preprocessing.feature_extraction import (
    extract_and_cache_cnn_features,
    train_conv_denoising_autoencoder,
)
from preprocessing.image_preprocessing import load_image_pil
from preprocessing.vocabulary import Vocabulary
from training.config import CONFIG
from training.train import train_single_architecture


def set_global_seed(seed: int = CONFIG.seed) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_complete_pipeline(force_retrain: bool = False) -> None:
    t_pipeline_start = time.perf_counter()
    set_global_seed(CONFIG.seed)
    CONFIG.ensure_dirs()

    print("=" * 88)
    print(" INTELLIGENT IMAGE CAPTION GENERATION PIPELINE (CNN + RNN + AUTOENCODERS + ATTENTION)")
    print(f" Device: {CONFIG.device.upper()} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 88)

    # Phase 1: Dataset & Vocabulary
    print("\n[Phase 1/6] Preparing Flickr8k Dataset & Building Vocabulary...")
    split_data = ensure_flickr8k_dataset()
    print(
        f"  -> Dataset: {split_data['dataset_name']} | Images: {split_data['total_images']} | "
        f"Captions: {split_data['total_captions']} (Train: {len(split_data['train'])}, "
        f"Val: {len(split_data['val'])}, Test: {len(split_data['test'])})"
    )

    all_train_captions = [cap for rec in split_data["train"] for cap in rec["captions"]]
    vocab = Vocabulary(freq_threshold=CONFIG.freq_threshold)
    vocab.build_vocabulary(all_train_captions)
    vocab_path = CONFIG.processed_dir / "vocabulary.json"
    vocab.save(vocab_path)
    print(f"  -> Vocabulary built & saved ({len(vocab)} unique tokens) -> {vocab_path.name}")

    # Phase 2: 2D Convolutional Denoising Autoencoder
    print("\n[Phase 2/6] Training 2D Convolutional Denoising Autoencoder (224x224x3 -> 7x7x512 -> 224x224x3)...")
    _, ae_history = train_conv_denoising_autoencoder(split_data, epochs=CONFIG.ae_epochs, force_retrain=force_retrain)
    print(
        f"  -> ConvDenoisingAutoencoder ready | Best Val MSE: {ae_history['best_val_mse']} | "
        f"Best Val PSNR: {ae_history['best_val_psnr']} dB"
    )

    # Phase 3: Spatial Feature Extraction (ResNet-50 & EfficientNet-B0)
    print("\n[Phase 3/6] Extracting & Caching Spatial Feature Grids (7x7x2048 = 49x2048)...")
    features_by_backbone = {}
    for backbone in ["resnet50", "efficientnet_b0"]:
        feats, _ = extract_and_cache_cnn_features(
            split_data=split_data,
            backbone_name=backbone,
            fine_tune_epochs=10,
            force_recompute=force_retrain,
        )
        features_by_backbone[backbone] = feats
        print(f"  -> Cached {len(feats)} spatial tensors (49x2048) for backbone '{backbone}'")

    # Phase 4: Train all 5 Captioning Architectures
    print("\n[Phase 4/6] Training All 5 Experimental Image Captioning Architectures...")
    histories = {}
    for arch_name in CONFIG.experiments:
        backbone = "efficientnet_b0" if "efficientnet" in arch_name else "resnet50"
        _, hist = train_single_architecture(
            arch_name=arch_name,
            split_data=split_data,
            features_dict=features_by_backbone[backbone],
            vocab=vocab,
            num_epochs=CONFIG.num_epochs,
            force_retrain=force_retrain,
        )
        histories[arch_name] = hist
        best_val = hist.get("best_val_metrics", {})
        print(
            f"  -> [{arch_name}] Best Epoch: {hist.get('best_epoch')} | "
            f"Val Loss: {best_val.get('val_ce_loss', 0):.4f} | "
            f"Val BLEU-4: {best_val.get('BLEU-4', 0):.2f}% | "
            f"Val CIDEr: {best_val.get('CIDEr', 0):.2f} | "
            f"Time: {hist.get('total_train_time_sec', 0)}s"
        )

    # Phase 5: Quantitative Benchmark Evaluation on Held-Out Test Split
    print("\n[Phase 5/6] Running Quantitative Benchmark Evaluation on Held-Out Test Split...")
    benchmark_report = evaluate_all_models_on_test(
        split_data=split_data,
        features_by_backbone=features_by_backbone,
        vocab=vocab,
        histories=histories,
        ae_history=ae_history,
    )
    print("\n  BENCHMARK SUMMARY (Test Split, Beam Search k=3):")
    print("  " + "-" * 84)
    print(f"  {'Architecture':<34} | {'BLEU-1':>6} | {'BLEU-4':>6} | {'METEOR':>6} | {'ROUGE-L':>7} | {'CIDEr':>6}")
    print("  " + "-" * 84)
    for row in benchmark_report["models_benchmark"]:
        print(
            f"  {row['short_name']:<34} | {row['BLEU-1']:>6.2f} | {row['BLEU-4']:>6.2f} | "
            f"{row['METEOR']:>6.2f} | {row['ROUGE-L']:>7.2f} | {row['CIDEr']:>6.2f}"
        )
    print("  " + "-" * 84)

    # Phase 6: Generate Publication-Ready Plots & Sample Explainability Visuals
    print("\n[Phase 6/6] Generating Benchmark Graphs, Attention Heatmaps, Grad-CAM, & AE Visuals...")
    plot_paths = generate_all_benchmark_plots(histories, ae_history, benchmark_report)

    engine = CaptionInferenceEngine(device=CONFIG.device)
    engine.load_all()
    sample_test_rec = split_data["test"][0]
    sample_img_path = CONFIG.images_dir / sample_test_rec["image"]
    sample_pil = load_image_pil(sample_img_path)

    inf_out = engine.caption_image(sample_pil, arch_name="cnn_ae_attention_lstm")
    attn_grid_path = plot_word_attention_grid(
        pil_img=sample_pil,
        words=inf_out["greedy"]["words"],
        attention_maps=inf_out["greedy"]["attention_maps"],
    )
    gradcam_path = plot_gradcam_and_attention_summary(
        pil_img=sample_pil,
        gradcam_map=inf_out["gradcam_heatmap"],
        attention_maps=inf_out["greedy"]["attention_maps"],
        caption=inf_out["beam"]["caption"],
    )
    ae_panel_path = plot_autoencoder_denoising_panel(
        clean_tensor=inf_out["clean_tensor"],
        noisy_tensor=inf_out["noisy_tensor"],
        ae_analysis=inf_out["autoencoder"],
    )
    gates_path = plot_lstm_gate_telemetry(inf_out["greedy"]["gate_telemetry"])

    total_elapsed = round(time.perf_counter() - t_pipeline_start, 2)
    print(f"\n  -> Saved Attention Grid: {attn_grid_path.name}")
    print(f"  -> Saved Grad-CAM Overlay: {gradcam_path.name}")
    print(f"  -> Saved Autoencoder Denoising Panel: {ae_panel_path.name}")
    print(f"  -> Saved LSTM Gate Telemetry Plot: {gates_path.name}")
    for k, v in plot_paths.items():
        print(f"  -> Saved Plot [{k}]: {Path(v).name}")
    print("=" * 88)
    print(f" PIPELINE COMPLETED SUCCESSFULLY IN {total_elapsed} SECONDS!")
    print("=" * 88)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Image Captioning Training & Evaluation Pipeline")
    parser.add_argument("--force", action="store_true", help="Force re-training of all models")
    args = parser.parse_args()
    run_complete_pipeline(force_retrain=args.force)
