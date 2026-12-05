"""FastAPI server for Neural Caption web application."""

import base64
from contextlib import asynccontextmanager
import io
import json
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Optional

warnings.filterwarnings("ignore", message=r".*urllib3.*doesn't match a supported version.*")
warnings.filterwarnings("ignore", category=UserWarning, module=r"requests")

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
import torch
import uvicorn

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.visualize import (
    plot_autoencoder_denoising_panel,
    plot_gradcam_and_attention_summary,
    plot_lstm_gate_telemetry,
    plot_what_if_perturbation_comparison,
    plot_word_attention_grid,
)
from inference.generate_caption import CaptionInferenceEngine
from models.caption_model import ARCH_METADATA
from preprocessing.image_preprocessing import inject_gaussian_noise, preprocess_image_for_ae
from training.config import CONFIG

ENGINE: Optional[CaptionInferenceEngine] = None
_ENGINE_LOCK = threading.Lock()
TEMPLATE_PATH = APP_DIR / "templates" / "index.html"
STATIC_DIR = APP_DIR / "static"


def get_engine() -> CaptionInferenceEngine:
    global ENGINE
    with _ENGINE_LOCK:
        if ENGINE is None:
            ENGINE = CaptionInferenceEngine(device=CONFIG.device)
            ENGINE.load_all()
        return ENGINE


def _background_warmup() -> None:
    try:
        eng = get_engine()
        dummy = Image.new("RGB", (224, 224), (128, 128, 128))
        eng.caption_image(dummy, arch_name="cnn_ae_attention_lstm", beam_width=3)
        eng._open_vocab_cache.clear()
        eng._what_if_cache.clear()
        print("[Startup] Models ready.")
    except Exception as exc:
        print(f"[Warmup] {exc}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_background_warmup, daemon=True).start()
    yield


app = FastAPI(title="Neural Caption", version="6.1.0", lifespan=lifespan)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/results", StaticFiles(directory=str(CONFIG.results_dir)), name="results")


def _pil_to_b64(img: Image.Image, max_side: int = 960) -> str:
    preview = img.copy()
    if max(preview.size) > max_side:
        preview.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    preview.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


async def _read_uploaded_image(file: Optional[UploadFile]) -> Image.Image:
    if file is None or not file.filename:
        raise ValueError("Please upload an image file (JPG, PNG, or WebP) first.")
    raw = await file.read()
    if not raw:
        raise ValueError("Uploaded image file is empty.")
    return Image.open(io.BytesIO(raw)).convert("RGB")


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(
        TEMPLATE_PATH.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/api/metadata")
def api_metadata():
    bench_path = CONFIG.results_dir / "benchmark_report.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else {}
    return {"architectures": ARCH_METADATA, "benchmark": bench}


@app.post("/api/caption")
async def api_caption(
    arch_name: str = Form("cnn_ae_attention_lstm"),
    beam_width: int = Form(3),
    noise_level: float = Form(0.18),
    file: Optional[UploadFile] = File(None),
):
    engine = get_engine()
    try:
        pil_img = await _read_uploaded_image(file)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    res = engine.caption_image(
        image_input=pil_img,
        arch_name=arch_name,
        beam_width=beam_width,
        noise_level=noise_level,
    )

    attn_b64 = str(plot_word_attention_grid(
        pil_img=pil_img,
        words=res["greedy"]["words"],
        attention_maps=res["greedy"]["attention_maps"],
        save_path=None,
    ))
    gradcam_b64 = str(plot_gradcam_and_attention_summary(
        pil_img=pil_img,
        gradcam_map=res["gradcam_heatmap"],
        attention_maps=res["greedy"]["attention_maps"],
        caption=res["beam"]["caption"],
        save_path=None,
    ))
    gate_data = [] if arch_name == "cnn_transformer" else (res["greedy"].get("gate_telemetry") or [])
    gates_b64 = str(plot_lstm_gate_telemetry(gate_data, save_path=None)) if gate_data else ""

    word_attns = [m.tolist() for m in res["greedy"]["attention_maps"]]
    if word_attns:
        mean_7x7 = torch.stack([m.float() for m in res["greedy"]["attention_maps"]], dim=0).mean(dim=0)
        top_cells = [int(i) for i in mean_7x7.flatten().argsort(descending=True)[:5].tolist()]
        mean_list = mean_7x7.tolist()
    else:
        top_cells = [16, 17, 23, 24]
        mean_list = [[1.0 / 49.0] * 7 for _ in range(7)]

    return {
        "input_image_b64": _pil_to_b64(pil_img, max_side=960),
        "architecture": res["architecture"],
        "architecture_title": res["architecture_title"],
        "beam_caption": res["beam"]["caption"],
        "greedy_caption": res["greedy"]["caption"],
        "avg_confidence": res["beam"]["avg_confidence"],
        "beam_candidates": res["beam"]["beam_candidates"],
        "words": res["greedy"]["words"],
        "token_probs": res["greedy"]["token_probs"],
        "word_attentions_7x7": word_attns,
        "mean_attention_7x7": mean_list,
        "top_salient_cells": top_cells,
        "gate_telemetry": res["greedy"]["gate_telemetry"],
        "greedy_latency_ms": res["greedy_latency_ms"],
        "beam_latency_ms": res["beam_latency_ms"],
        "autoencoder_metrics": {
            "mse": res["autoencoder"]["mse"],
            "mae": res["autoencoder"]["mae"],
            "psnr_db": res["autoencoder"]["psnr_db"],
            "is_anomaly_or_ood": res["autoencoder"]["is_anomaly_or_ood"],
        },
        "visuals": {
            "attention_grid_b64": attn_b64,
            "gradcam_b64": gradcam_b64,
            "gates_b64": gates_b64,
        },
    }


@app.post("/api/what_if")
async def api_what_if(
    arch_name: str = Form("cnn_ae_attention_lstm"),
    beam_width: int = Form(3),
    masked_cells_json: str = Form("[]"),
    perturbation_mode: str = Form("blackout"),
    suppress_feature_attention: bool = Form(True),
    file: Optional[UploadFile] = File(None),
):
    engine = get_engine()
    try:
        pil_img = await _read_uploaded_image(file)
        masked_cells = [int(x) for x in json.loads(masked_cells_json)]
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    what_if_res = engine.run_what_if_perturbation(
        image_input=pil_img,
        masked_cells=masked_cells,
        perturbation_mode=perturbation_mode,
        suppress_feature_attention=suppress_feature_attention,
        arch_name=arch_name,
        beam_width=beam_width,
    )
    fig_b64 = str(plot_what_if_perturbation_comparison(what_if_res, save_path=None))

    return {
        "original_image_b64": _pil_to_b64(what_if_res["original_pil"], max_side=720),
        "perturbed_image_b64": _pil_to_b64(what_if_res["perturbed_pil"], max_side=720),
        "masked_cells": what_if_res["masked_cells"],
        "perturbation_mode": what_if_res["perturbation_mode"],
        "original_beam_caption": what_if_res["original_beam_caption"],
        "perturbed_beam_caption": what_if_res["perturbed_beam_caption"],
        "original_greedy_caption": what_if_res["original_greedy_caption"],
        "perturbed_greedy_caption": what_if_res["perturbed_greedy_caption"],
        "original_confidence": what_if_res["original_confidence"],
        "perturbed_confidence": what_if_res["perturbed_confidence"],
        "confidence_delta": what_if_res["confidence_delta"],
        "semantic_similarity_pct": what_if_res["semantic_similarity_pct"],
        "added_words": what_if_res["added_words"],
        "removed_words": what_if_res["removed_words"],
        "orig_mean_7x7": what_if_res["orig_mean_7x7"],
        "pert_mean_7x7": what_if_res["pert_mean_7x7"],
        "delta_7x7": what_if_res["delta_7x7"],
        "perturbed_words": what_if_res["perturbed_words"],
        "perturbed_word_attns": what_if_res["perturbed_word_attns"],
        "top_salient_cells": what_if_res["top_salient_cells"],
        "ae_mse_delta": what_if_res["ae_mse_delta"],
        "perturbed_ae_mse": what_if_res["perturbed_ae_mse"],
        "latency_ms": what_if_res["latency_ms"],
        "comparison_plot_b64": fig_b64,
    }


@app.post("/api/autoencoder")
async def api_autoencoder(
    noise_level: float = Form(0.18),
    file: Optional[UploadFile] = File(None),
):
    engine = get_engine()
    assert engine.conv_ae is not None
    try:
        pil_img = await _read_uploaded_image(file)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    t0 = time.perf_counter()
    clean_t = preprocess_image_for_ae(pil_img, device=engine.device)
    noisy_t = inject_gaussian_noise(clean_t, noise_factor=noise_level)
    ae_analysis = engine.conv_ae.analyze_image(clean_t, noisy_t, threshold=0.0115)
    ae_b64 = str(plot_autoencoder_denoising_panel(
        clean_tensor=clean_t.detach().cpu(),
        noisy_tensor=noisy_t.detach().cpu(),
        ae_analysis=ae_analysis,
        save_path=None,
    ))
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "autoencoder_metrics": {
            "mse": ae_analysis["mse"],
            "mae": ae_analysis["mae"],
            "psnr_db": ae_analysis["psnr_db"],
            "is_anomaly_or_ood": ae_analysis["is_anomaly_or_ood"],
        },
        "autoencoder_b64": ae_b64,
        "latency_ms": elapsed_ms,
    }


@app.post("/api/arena")
async def api_arena(
    beam_width: int = Form(3),
    file: Optional[UploadFile] = File(None),
):
    engine = get_engine()
    try:
        pil_img = await _read_uploaded_image(file)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    t0 = time.perf_counter()
    all_models = engine.compare_all_models(pil_img, beam_width=beam_width)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "input_image_b64": _pil_to_b64(pil_img, max_side=960),
        "all_models_comparison": all_models,
        "latency_ms": elapsed_ms,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
