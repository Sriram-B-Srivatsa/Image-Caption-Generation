"""Automated test suite for checkpoints, inference engine, and FastAPI endpoints."""

import io
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from PIL import Image

from app.web_dashboard import app
from training.config import CONFIG

client = TestClient(app)


def _sample_image_bytes() -> bytes:
    sample = next(iter(sorted(CONFIG.images_dir.glob("*.jpg"))), None)
    if sample and sample.exists():
        return sample.read_bytes()
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), (90, 140, 200)).save(buf, format="JPEG")
    return buf.getvalue()


def test_checkpoints_and_benchmarks_exist():
    expected_ckpts = [
        "conv_denoising_ae.pt",
        "encoder_resnet50.pt",
        "encoder_efficientnet_b0.pt",
        "cnn_lstm_baseline_best.pt",
        "cnn_lstm_attention_best.pt",
        "cnn_ae_attention_lstm_best.pt",
        "cnn_transformer_best.pt",
        "efficientnet_lstm_attention_best.pt",
    ]
    for ckpt in expected_ckpts:
        assert (CONFIG.checkpoints_dir / ckpt).exists(), f"Missing checkpoint: {ckpt}"

    expected_results = [
        CONFIG.results_dir / "benchmark_report.json",
        CONFIG.results_dir / "benchmark_comparison.csv",
        CONFIG.results_dir / "autoencoder_history.json",
        CONFIG.results_dir / "plots" / "training_convergence_curves.png",
        CONFIG.results_dir / "plots" / "architecture_benchmark_comparison.png",
        CONFIG.results_dir / "plots" / "autoencoder_and_decoding_ablation.png",
    ]
    for rp in expected_results:
        assert rp.exists(), f"Missing benchmark artifact: {rp}"


def test_frontend_and_metadata_routes():
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "<title>Neural Caption</title>" in r_home.text

    r_fav = client.get("/favicon.ico")
    assert r_fav.status_code == 204

    r_meta = client.get("/api/metadata")
    assert r_meta.status_code == 200
    assert len(r_meta.json()["architectures"]) == 5


def test_caption_and_whatif_endpoints():
    img_bytes = _sample_image_bytes()

    r_cap = client.post(
        "/api/caption",
        data={"arch_name": "cnn_ae_attention_lstm", "beam_width": "3", "noise_level": "0.18"},
        files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
    )
    assert r_cap.status_code == 200
    cap = r_cap.json()
    assert cap["beam_caption"]
    assert cap["visuals"]["attention_grid_b64"].startswith("data:image/png;base64,")
    assert cap["visuals"]["gradcam_b64"].startswith("data:image/png;base64,")

    r_wi = client.post(
        "/api/what_if",
        data={
            "arch_name": "cnn_ae_attention_lstm",
            "beam_width": "3",
            "masked_cells_json": "[16, 17, 23, 24]",
            "perturbation_mode": "blackout",
            "suppress_feature_attention": "true",
        },
        files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
    )
    assert r_wi.status_code == 200
    wi = r_wi.json()
    assert wi["original_beam_caption"]
    assert wi["perturbed_beam_caption"]
    assert wi["comparison_plot_b64"].startswith("data:image/png;base64,")


def test_arena_and_autoencoder_endpoints():
    img_bytes = _sample_image_bytes()

    r_arena = client.post(
        "/api/arena",
        data={"beam_width": "3"},
        files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
    )
    assert r_arena.status_code == 200
    arena = r_arena.json()
    assert len(arena["all_models_comparison"]) == 5

    r_ae = client.post(
        "/api/autoencoder",
        data={"noise_level": "0.18"},
        files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
    )
    assert r_ae.status_code == 200
    ae = r_ae.json()
    assert ae["autoencoder_b64"].startswith("data:image/png;base64,")
    assert ae["autoencoder_metrics"]["psnr_db"] > 0


if __name__ == "__main__":
    test_checkpoints_and_benchmarks_exist()
    test_frontend_and_metadata_routes()
    test_caption_and_whatif_endpoints()
    test_arena_and_autoencoder_endpoints()
    print("All tests passed.")
