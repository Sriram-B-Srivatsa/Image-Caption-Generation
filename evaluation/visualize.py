"""
Publication-Ready Visualization Suite for Image Caption Generation:
Generates high-resolution plots saved to Project/results/:
1. Word-by-Word Spatial Attention Heatmap Grid (7x7 upsampled to 224x224 overlaid on image per word)
2. Grad-CAM Visual Attribution Overlay (ResNet-50 / EfficientNet-B0 final conv layer saliency)
3. Convolutional Denoising Autoencoder 4-Panel Inspection (Clean, Noisy, Reconstructed, Error Map + 7x7 Latent)
4. Multi-Model Training & Validation Loss + BLEU-4 Convergence Curves
5. 5-Architecture Quantitative Benchmark Bar Chart (BLEU-1, BLEU-2, BLEU-4, METEOR, ROUGE-L, CIDEr)
6. Greedy vs Beam Search & Frozen vs Fine-Tuned CNN Ablation Plot
7. LSTM Internal Gate Activation Timeline (Forget, Input, Candidate, Output Gates across generated tokens)
"""

import base64
import io
import math
from pathlib import Path
from typing import Dict, List, Optional, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from preprocessing.image_preprocessing import tensor_to_pil
from training.config import CONFIG


def _fig_to_b64_or_path(fig: plt.Figure, save_path: Optional[Path] = None, dpi: int = 105) -> Union[str, Path]:
    """
    Renders a Matplotlib figure entirely in RAM (returning a 'data:image/png;base64,...' data URI)
    when save_path is None so that uploaded user images are NEVER saved to disk.
    """
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        return save_path
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def b64_to_pil(b64_uri: Union[str, Path]) -> Image.Image:
    """Decodes an in-memory 'data:image/png;base64,...' string back to a PIL Image in RAM without touching disk."""
    if isinstance(b64_uri, Path):
        return Image.open(b64_uri).convert("RGB")
    raw_b64 = b64_uri.split(",", 1)[1] if "," in b64_uri else b64_uri
    return Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB")


plt.rcParams.update({
    "figure.facecolor": "#0f172a",
    "axes.facecolor": "#1e293b",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#e2e8f0",
    "xtick.color": "#cbd5e1",
    "ytick.color": "#cbd5e1",
    "text.color": "#f8fafc",
    "grid.color": "#334155",
    "grid.alpha": 0.45,
    "font.size": 10,
})


def plot_word_attention_grid(
    pil_img: Image.Image,
    words: List[str],
    attention_maps: List[torch.Tensor],
    save_path: Optional[Path] = None,
    title: str = "Bahdanau Spatial Attention Trajectory (7x7 -> 224x224 per Generated Word)",
) -> Path:
    """
    Overlays the 7x7 spatial attention weights (upsampled smoothly to 224x224) onto the input image
    for every generated word in the caption.
    """
    img_224 = pil_img.resize((CONFIG.image_size, CONFIG.image_size))
    img_np = np.array(img_224)
    n_words = min(len(words), len(attention_maps), 15)
    total_panels = n_words + 1
    cols = min(4, total_panels)
    rows = math.ceil(total_panels / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.6 * rows))
    axes_flat = np.array(axes).reshape(-1) if total_panels > 1 else [axes]

    # Panel 0: Original Image
    axes_flat[0].imshow(img_np)
    axes_flat[0].set_title("Input Image (224x224)", fontsize=11, fontweight="bold", color="#38bdf8")
    axes_flat[0].axis("off")

    for idx in range(n_words):
        ax = axes_flat[idx + 1]
        word = words[idx]
        attn_7x7 = attention_maps[idx].float()
        attn_up = F.interpolate(
            attn_7x7.unsqueeze(0).unsqueeze(0),
            size=(CONFIG.image_size, CONFIG.image_size),
            mode="bicubic",
            align_corners=False,
        ).squeeze().numpy()
        attn_up = (attn_up - attn_up.min()) / (attn_up.max() - attn_up.min() + 1e-8)

        ax.imshow(img_np)
        ax.imshow(attn_up, cmap="jet", alpha=0.52)
        peak_val = float(attn_7x7.max().item())
        ax.set_title(f"Step {idx + 1}: '{word}' (α_max={peak_val:.2f})", fontsize=10, fontweight="bold", color="#facc15")
        ax.axis("off")

    for idx in range(total_panels, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", color="#f8fafc", y=0.99)
    plt.tight_layout()
    return _fig_to_b64_or_path(fig, save_path, dpi=105)


def plot_gradcam_and_attention_summary(
    pil_img: Image.Image,
    gradcam_map: torch.Tensor,
    attention_maps: List[torch.Tensor],
    caption: str,
    save_path: Optional[Path] = None,
) -> Path:
    """Plots Original Image, CNN Grad-CAM Saliency Map, and Mean Decoder Spatial Attention Heatmap."""
    img_224 = pil_img.resize((CONFIG.image_size, CONFIG.image_size))
    img_np = np.array(img_224)

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))
    axes[0].imshow(img_np)
    axes[0].set_title("Original Image (224x224)", fontweight="bold", color="#38bdf8")
    axes[0].axis("off")

    axes[1].imshow(img_np)
    axes[1].imshow(gradcam_map.numpy(), cmap="turbo", alpha=0.55)
    axes[1].set_title("ResNet-50 Grad-CAM Saliency", fontweight="bold", color="#f43f5e")
    axes[1].axis("off")

    if attention_maps:
        mean_7x7 = torch.stack([m.float() for m in attention_maps], dim=0).mean(dim=0)
        mean_224 = F.interpolate(
            mean_7x7.unsqueeze(0).unsqueeze(0),
            size=(CONFIG.image_size, CONFIG.image_size),
            mode="bicubic",
            align_corners=False,
        ).squeeze().numpy()
        mean_224 = (mean_224 - mean_224.min()) / (mean_224.max() - mean_224.min() + 1e-8)
    else:
        mean_224 = np.zeros((CONFIG.image_size, CONFIG.image_size))

    axes[2].imshow(img_np)
    axes[2].imshow(mean_224, cmap="magma", alpha=0.55)
    axes[2].set_title("Cumulative Sequence Attention", fontweight="bold", color="#a855f7")
    axes[2].axis("off")

    fig.suptitle(f"Generated Caption: \"{caption}\"", fontsize=12, fontweight="bold", color="#f8fafc", y=1.02)
    plt.tight_layout()
    return _fig_to_b64_or_path(fig, save_path, dpi=105)


def plot_autoencoder_denoising_panel(
    clean_tensor: torch.Tensor,
    noisy_tensor: torch.Tensor,
    ae_analysis: Dict,
    save_path: Optional[Path] = None,
) -> Path:
    """
    Visualizes the 2D Convolutional Denoising Autoencoder:
    Panel 1: Clean Input | Panel 2: Noisy Input | Panel 3: AE Reconstructed Output
    Panel 4: Pixel Reconstruction Error Heatmap | Panel 5: 7x7x512 Bottleneck Latent Energy
    """
    clean_pil = tensor_to_pil(clean_tensor)
    noisy_pil = tensor_to_pil(noisy_tensor)
    recon_pil = tensor_to_pil(ae_analysis["reconstructed_tensor"])
    err_map = ae_analysis["error_map_224"].numpy()
    latent_7x7 = ae_analysis["latent_spatial_energy"].numpy()

    fig, axes = plt.subplots(1, 5, figsize=(17.5, 3.8))
    axes[0].imshow(clean_pil)
    axes[0].set_title("1. Original Clean Image", fontweight="bold", color="#38bdf8")
    axes[0].axis("off")

    axes[1].imshow(noisy_pil)
    axes[1].set_title(f"2. Noisy Input (σ={CONFIG.ae_noise_factor})", fontweight="bold", color="#fb923c")
    axes[1].axis("off")

    axes[2].imshow(recon_pil)
    axes[2].set_title(f"3. AE Denoised ({ae_analysis['psnr_db']} dB PSNR)", fontweight="bold", color="#4ade80")
    axes[2].axis("off")

    im3 = axes[3].imshow(err_map, cmap="inferno")
    axes[3].set_title(f"4. Recon Error (MSE={ae_analysis['mse']:.4f})", fontweight="bold", color="#f43f5e")
    axes[3].axis("off")
    plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    im4 = axes[4].imshow(latent_7x7, cmap="viridis")
    axes[4].set_title("5. Latent Bottleneck (7x7x512)", fontweight="bold", color="#c084fc")
    axes[4].axis("off")
    plt.colorbar(im4, ax=axes[4], fraction=0.046, pad=0.04)

    plt.tight_layout()
    return _fig_to_b64_or_path(fig, save_path, dpi=105)


def plot_lstm_gate_telemetry(
    gate_telemetry: List[Dict],
    save_path: Optional[Path] = None,
) -> Path:
    """Plots LSTM Internal Gate Activations (Input, Forget, Candidate, Output) across generated words."""
    if not gate_telemetry:
        gate_telemetry = [{"word": "N/A", "input_gate": 0.5, "forget_gate": 0.5, "candidate_gate": 0.5, "output_gate": 0.5}]

    words = [f"{g['step']}.{g['word']}" for g in gate_telemetry]
    x = np.arange(len(words))
    in_g = [g["input_gate"] for g in gate_telemetry]
    fg_g = [g["forget_gate"] for g in gate_telemetry]
    cd_g = [g["candidate_gate"] for g in gate_telemetry]
    out_g = [g["output_gate"] for g in gate_telemetry]

    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.plot(x, fg_g, marker="o", linewidth=2.2, label="Forget Gate (f_t)", color="#38bdf8")
    ax.plot(x, in_g, marker="s", linewidth=2.2, label="Input Gate (i_t)", color="#4ade80")
    ax.plot(x, out_g, marker="^", linewidth=2.2, label="Output Gate (o_t)", color="#facc15")
    ax.plot(x, cd_g, marker="d", linewidth=2.0, linestyle="--", label="Cell Candidate (|g_t|)", color="#f43f5e")

    ax.set_xticks(x)
    ax.set_xticklabels(words, rotation=28, ha="right", fontsize=10, fontweight="bold")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Mean Gate Activation")
    ax.set_title("LSTM Decoder Gate Telemetry Across Word Generation Steps", fontsize=12, fontweight="bold")
    ax.grid(True)
    ax.legend(loc="lower right", facecolor="#0f172a", edgecolor="#475569")
    plt.tight_layout()
    return _fig_to_b64_or_path(fig, save_path, dpi=105)


def generate_all_benchmark_plots(
    histories: Dict[str, Dict],
    ae_history: Dict,
    benchmark_report: Dict,
) -> Dict[str, str]:
    """
    Generates all project-level benchmark & training graphs in Project/results/plots/.
    """
    plots_dir = CONFIG.results_dir / "plots"
    colors = ["#94a3b8", "#38bdf8", "#4ade80", "#c084fc", "#f97316"]

    # 1. Training & Validation Loss + Validation BLEU-4 Convergence Curves
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    for idx, (arch_name, hist) in enumerate(histories.items()):
        col = colors[idx % len(colors)]
        label = hist.get("arch_name", arch_name).replace("_", " ").title()
        epochs = list(range(1, len(hist["train_loss"]) + 1))
        axes[0].plot(epochs, hist["train_loss"], label=label, color=col, linewidth=2.0)
        axes[1].plot(epochs, hist["val_loss"], label=label, color=col, linewidth=2.0, linestyle="-")
        axes[2].plot(epochs, hist["val_bleu4"], label=label, color=col, linewidth=2.2, marker="o", markersize=3.5)

    axes[0].set_title("Training Cross-Entropy Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True)

    axes[1].set_title("Validation Cross-Entropy Loss", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Loss")
    axes[1].grid(True)

    axes[2].set_title("Validation BLEU-4 Trajectory", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("BLEU-4 (%)")
    axes[2].grid(True)
    axes[2].legend(facecolor="#0f172a", edgecolor="#475569", fontsize=8.5)

    plt.tight_layout()
    loss_plot_path = plots_dir / "training_convergence_curves.png"
    fig.savefig(loss_plot_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. Multi-Metric Benchmark Comparison Bar Chart across all 5 Architectures
    rows = benchmark_report["models_benchmark"]
    arch_labels = [r["short_name"] for r in rows]
    metrics_to_plot = ["BLEU-1", "BLEU-2", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr"]
    metric_colors = ["#38bdf8", "#60a5fa", "#4ade80", "#facc15", "#fb923c", "#c084fc"]

    x = np.arange(len(arch_labels))
    width = 0.13
    fig, ax = plt.subplots(figsize=(14.5, 5.5))
    for m_idx, m_name in enumerate(metrics_to_plot):
        vals = [r[m_name] for r in rows]
        offset = (m_idx - len(metrics_to_plot) / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=m_name, color=metric_colors[m_idx], edgecolor="#0f172a")
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#e2e8f0",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(arch_labels, fontsize=10, fontweight="bold")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Comprehensive Architecture Benchmark (BLEU-1/2/4, METEOR, ROUGE-L, CIDEr)", fontsize=13, fontweight="bold")
    ax.grid(True, axis="y")
    ax.legend(ncol=6, loc="upper center", facecolor="#0f172a", edgecolor="#475569")
    plt.tight_layout()
    bench_plot_path = plots_dir / "architecture_benchmark_comparison.png"
    fig.savefig(bench_plot_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 3. Autoencoder Training & Greedy vs Beam Search Ablation Plot
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    ae_epochs = list(range(1, len(ae_history["train_mse"]) + 1))
    axes[0].plot(ae_epochs, ae_history["train_mse"], label="Train MSE", color="#38bdf8", linewidth=2.2)
    axes[0].plot(ae_epochs, ae_history["val_mse"], label="Validation MSE", color="#4ade80", linewidth=2.2, linestyle="--")
    axes[0].set_title(f"Conv2D Denoising Autoencoder Convergence (Best PSNR: {ae_history.get('best_val_psnr', 0)} dB)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Reconstruction MSE")
    axes[0].grid(True)
    axes[0].legend(facecolor="#0f172a", edgecolor="#475569")

    ablation = benchmark_report["decoding_ablation"]
    ab_labels = [a["short_name"] for a in ablation]
    g_b4 = [a["greedy_BLEU-4"] for a in ablation]
    b_b4 = [a["beam_BLEU-4"] for a in ablation]
    xa = np.arange(len(ab_labels))
    axes[1].bar(xa - 0.18, g_b4, 0.34, label="Greedy Decoding", color="#fb923c")
    axes[1].bar(xa + 0.18, b_b4, 0.34, label=f"Beam Search (k={CONFIG.default_beam_width})", color="#4ade80")
    axes[1].set_xticks(xa)
    axes[1].set_xticklabels(ab_labels, rotation=15, ha="right", fontsize=9)
    axes[1].set_ylabel("BLEU-4 (%)")
    axes[1].set_title("Experiment 4: Greedy Decoding vs Beam Search BLEU-4", fontweight="bold")
    axes[1].grid(True, axis="y")
    axes[1].legend(facecolor="#0f172a", edgecolor="#475569")

    plt.tight_layout()
    ablation_plot_path = plots_dir / "autoencoder_and_decoding_ablation.png"
    fig.savefig(ablation_plot_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    return {
        "training_convergence_curves": str(loss_plot_path),
        "architecture_benchmark_comparison": str(bench_plot_path),
        "autoencoder_and_decoding_ablation": str(ablation_plot_path),
    }


def plot_what_if_perturbation_comparison(
    what_if_res: Dict,
    save_path: Optional[Path] = None,
) -> Path:
    """
    Plots a 4-panel Counterfactual Attention Perturbation diagnostic:
    1. Original Image + Cumulative Attention
    2. Perturbed / Masked Image (Selected 7x7 Regions Occluded)
    3. Re-directed Attention Overlay on Perturbed Image
    4. Attention Shift Matrix Delta Alpha (Perturbed - Original)
    """
    orig_np = np.array(what_if_res["original_pil"].resize((CONFIG.image_size, CONFIG.image_size)))
    pert_np = np.array(what_if_res["perturbed_pil"].resize((CONFIG.image_size, CONFIG.image_size)))

    orig_7x7 = torch.tensor(what_if_res["orig_mean_7x7"], dtype=torch.float32)
    pert_7x7 = torch.tensor(what_if_res["pert_mean_7x7"], dtype=torch.float32)
    delta_7x7 = np.array(what_if_res["delta_7x7"], dtype=np.float32)

    def upsample(m7):
        up = F.interpolate(
            m7.unsqueeze(0).unsqueeze(0),
            size=(CONFIG.image_size, CONFIG.image_size),
            mode="bicubic",
            align_corners=False,
        ).squeeze().numpy()
        return (up - up.min()) / (up.max() - up.min() + 1e-8)

    orig_up = upsample(orig_7x7)
    pert_up = upsample(pert_7x7)

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.3))
    axes[0].imshow(orig_np)
    axes[0].imshow(orig_up, cmap="jet", alpha=0.48)
    axes[0].set_title("1. Original Attention Focus", fontweight="bold", color="#38bdf8")
    axes[0].axis("off")

    axes[1].imshow(pert_np)
    axes[1].set_title(
        f"2. Perturbed Input ({len(what_if_res['masked_cells'])} Cells Masked)",
        fontweight="bold",
        color="#fb923c",
    )
    axes[1].axis("off")

    axes[2].imshow(pert_np)
    axes[2].imshow(pert_up, cmap="jet", alpha=0.52)
    axes[2].set_title("3. Shifted Counterfactual Attention", fontweight="bold", color="#4ade80")
    axes[2].axis("off")

    max_abs = max(0.01, float(np.abs(delta_7x7).max()))
    im3 = axes[3].imshow(delta_7x7, cmap="coolwarm", vmin=-max_abs, vmax=max_abs)
    axes[3].set_title("4. Attention Shift Δα (7×7 Grid)", fontweight="bold", color="#c084fc")
    axes[3].set_xticks(range(7))
    axes[3].set_yticks(range(7))
    plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    fig.suptitle(
        f"Original: \"{what_if_res['original_beam_caption']}\"  →  Perturbed: \"{what_if_res['perturbed_beam_caption']}\"",
        fontsize=11.5,
        fontweight="bold",
        color="#f8fafc",
        y=1.02,
    )
    plt.tight_layout()
    return _fig_to_b64_or_path(fig, save_path, dpi=105)

