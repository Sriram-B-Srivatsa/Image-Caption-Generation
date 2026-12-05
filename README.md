# Image-Caption-Generation

An end-to-end multimodal Deep Learning system (**Neural Caption**) for automatic image caption generation, denoising, benchmarking, and visual explainability.

The repository trains, evaluates, and compares **five neural captioning architectures** built with Spatial CNNs (`ResNet-50`, `EfficientNet-B0`), a Dual Autoencoder Suite (`2D Convolutional Denoising Autoencoder` + `Variational Latent Feature Autoencoder`), `Bahdanau Spatial Attention`, `Gated LSTM` decoders with live 4-gate activation tracking, and a `3-Layer Multi-Head Transformer` decoder — all served inside a fast, interactive **FastAPI** web studio.

---

## Key Highlights

- **Five Controlled Architectures**: Compares Baseline LSTM, Bahdanau Attention-LSTM, Dual Autoencoder Attention-LSTM, 3-Layer Multi-Head Transformer Decoder, and EfficientNet-B0 Attention-LSTM under identical leak-free data splits.
- **Dual Autoencoder Suite**:
  - **2D Convolutional Denoising Autoencoder** (`224x224x3 -> 7x7x512 -> 224x224x3`): Restores Gaussian-corrupted images (`21.66 dB` validation PSNR at `sigma = 0.18`) and flags out-of-distribution uploads via pixel reconstruction MSE.
  - **Variational Latent Feature Autoencoder** (`49x2048 -> 49x512 -> 49x2048`): Regularizes spatial CNN features through a Gaussian latent bottleneck before visual attention.
- **Open-World Generalization**: Combines locally trained checkpoints with a cached pretrained Vision-Language backbone (`Salesforce/blip-image-captioning-base`, FP16 on CUDA) for arbitrary real-world photographs, illustrations, and 3D renders.
- **Interactive Explainability & Counterfactual Testing**:
  - Live `7x7` word-by-word attention spotlighting, Grad-CAM visual saliency, and LSTM 4-gate internal mean activations (`Forget`, `Input`, `Candidate`, `Output`).
  - **What-If Lab**: Click/drag occlusion on a `7x7` grid (Blackout, Gaussian Blur, Gaussian Noise, Mean Color Fill) with optional `49x2048` CNN feature suppression to prove causal visual grounding.
- **Privacy-First Processing**: Uploaded images and generated plots are processed strictly in memory (`io.BytesIO` -> Base64) and are never written to server disk.

---

## Five Experimental Architectures

| Experiment | Architecture | Visual Encoder | Autoencoder | Attention | Sequence Decoder | Primary Focus |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Exp 1** | ResNet-50 + Baseline LSTM | ResNet-50 (Global Pool) | None | None | LSTM (512-D) | Baseline encoder-decoder |
| **Exp 2** | ResNet-50 + Bahdanau Attention + LSTM | ResNet-50 (`7x7x2048`) | None | Bahdanau Additive | Gated LSTM (512-D) | Dynamic spatial focus |
| **Exp 3** | ResNet-50 + Autoencoders + Attention + LSTM | ResNet-50 (`7x7x2048`) | Conv2D DAE + Latent VAE | Bahdanau Additive | Gated LSTM (512-D) | Denoising & latent regularization |
| **Exp 4** | ResNet-50 + 3-Layer Transformer Decoder | ResNet-50 (`7x7x2048`) | None | 8-Head Cross-Attention | 3-Layer Transformer | Parallel non-recurrent decoding |
| **Exp 5** | EfficientNet-B0 + Attention + LSTM | EfficientNet-B0 (`1280->2048`) | None | Bahdanau Additive | Gated LSTM (512-D) | Lightweight compound-scaled CNN |

---

## System Architecture Flow

```text
Input RGB Photograph (In-Memory PIL Buffer)
        │
        ▼
[1. 2D Conv Denoising Autoencoder] ──► Pixel MSE, MAE, PSNR (dB), Distribution Match
        │
        ▼
[2. Spatial CNN Encoder + Grad-CAM] ──► 7x7x2048 Feature Grid (49 Region Vectors) + Grad-CAM
        │
        ▼
[3. Visual Attention / Latent VAE]  ──► Dynamic Context Vector c_t & 7x7 Attention Map
        │
        ▼
[4. Sequence Decoder (Exp 1–5)]     ──► Greedy Decode (k=1) & Length-Normalized Beam Search (k=3/5)
        │
        ▼
[5. Explainability & Web Studio]    ──► 7x7 Spotlight, Word Grid, LSTM 4-Gate Means, What-If Lab
```

---

## Interactive Web Application Tabs

1. **Caption Studio**: Upload a photograph, pick `Exp 1–5` and Beam Width (`k = 1, 3, 5`), inspect Interactive `7x7` Word Spotlight, expanded **Grad-CAM** and **Word Grid** views, Ranked Beam Candidates, and **LSTM Gate Internal Mean Activations**.
2. **What-If Lab**: Mask cells on a `7x7` grid (or use presets: *Peak Attention*, *Center Region*, *Lower-Right*, *Upper Sky*), choose a perturbation mode, toggle `49x2048` CNN feature suppression, and inspect Original vs. Counterfactual captions, lexical diffs, grounding verdict, and an expandable 4-panel attention redirection plot.
3. **Model Arena**: Run all five trained architectures side by side (`Beam k = 3` vs. `Greedy k = 1`) with confidence and per-model latency alongside the crisp input photograph.
4. **Autoencoder Lab**: Inject adjustable Gaussian noise (`sigma = 0.05..0.45`), inspect MSE, MAE, PSNR (dB), Distribution Match, and an expandable 5-panel denoising reconstruction figure.
5. **Benchmarks**: Explore corpus-level test metrics (`BLEU-1..4`, `METEOR`, `ROUGE-L`, `CIDEr`, `Perplexity`, latency, parameters) and convergence/ablation plots.
6. **Docs**: Built-in frontend reference explaining every tab, control, metric, and Model Arena computation.

---

## Repository Structure

```text
Image-Caption-Generation/
├── app/
│   ├── web_dashboard.py            # FastAPI server, background warmup, REST endpoints
│   ├── templates/index.html        # 6-tab interactive frontend
│   └── static/
│       ├── styles.css              # Dark responsive layout & smooth visual transitions
│       └── app.js                  # Canvas spotlighting, 7x7 masking, lightbox & API client
├── checkpoints/                    # All 8 trained PyTorch weights (.pt, <60 MB each)
├── dataset/
│   ├── flickr8k_benchmark_builder.py
│   ├── images/                     # 300 stratified 15-scene benchmark images
│   ├── captions.txt                # 1,500 human-style captions (5 per image)
│   └── processed/                  # vocabulary.json & strict image-level Train/Val/Test splits
├── evaluation/
│   ├── metrics.py                  # Corpus BLEU-1..4, METEOR, ROUGE-L, CIDEr
│   ├── evaluate.py                 # Benchmark evaluation & report generator
│   └── visualize.py                # In-memory Base64 Grad-CAM, attention, gate & AE plots
├── inference/
│   ├── beam_search.py              # Greedy & length-normalized Beam Search decoding
│   └── generate_caption.py         # Unified inference engine, OOD routing & What-If lab
├── models/
│   ├── encoder.py                  # ResNet-50 & EfficientNet-B0 spatial encoders + Grad-CAM
│   ├── autoencoder.py              # Conv2D Denoising AE & Variational Latent Feature AE
│   ├── attention.py                # Bahdanau Additive & Luong Multiplicative Attention
│   ├── decoder.py                  # Baseline LSTM & Attention-LSTM with 4-gate hooks
│   ├── transformer_decoder.py      # 3-Layer, 8-Head Causal + Visual Cross-Attention Decoder
│   └── caption_model.py            # Unified architecture wrapper & metadata
├── preprocessing/
│   ├── vocabulary.py               # 4-special-token vocabulary builder
│   ├── text_preprocessing.py       # Caption cleaning & tokenization
│   ├── image_preprocessing.py      # 224x224 normalization & Gaussian noise injection
│   └── feature_extraction.py       # Precomputed spatial feature caching
├── results/
│   ├── benchmark_report.json       # Quantitative benchmark metrics
│   ├── benchmark_comparison.csv
│   ├── autoencoder_history.json
│   └── plots/                      # Benchmark, convergence & ablation PNG charts
├── tests/
│   └── test_pipeline_and_api.py    # End-to-end checkpoint & FastAPI verification suite
├── training/
│   ├── config.py                   # Hyperparameters, device selection & directory paths
│   ├── train.py                    # Teacher Forcing, AdamW, Cosine Annealing, composite loss
│   └── validate.py                 # Validation loop & early stopping
├── .gitignore
├── launch_server.bat               # Portable Windows one-click server launcher
├── README.md
├── requirements.txt
└── run_pipeline.py                 # Full offline training & benchmarking pipeline
```

---

## Requirements & Installation

### System Requirements
- **Minimum (CPU)**: 4-core CPU, 8 GB RAM (16 GB recommended), 5 GB free disk space, Python 3.10+
- **Recommended (GPU)**: NVIDIA GPU with 4–8 GB VRAM (CUDA 12.1) and 16 GB RAM for sub-second FP16 inference

### Clone & Install
```bash
git clone https://github.com/Sriram-B-Srivatsa/Image-Caption-Generation.git
cd Image-Caption-Generation

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Running the Web Application

### Option 1: One-Click Windows Launcher (Recommended on Windows)
Double-click `launch_server.bat` or run it from Command Prompt:
```cmd
launch_server.bat
```
The launcher automatically detects `.venv` (or system `python` / `py -3`), starts FastAPI on `http://127.0.0.1:8000` in ~1–2 seconds with background model warmup, and opens the dashboard in your default browser. Press `Ctrl+C` in the terminal window to stop the server.

### Option 2: Manual Launch (Windows / macOS / Linux)
```bash
python app/web_dashboard.py
```
Or launch directly via Uvicorn:
```bash
uvicorn app.web_dashboard:app --host 127.0.0.1 --port 8000
```
Then open `http://127.0.0.1:8000` in your browser.

---

## FastAPI REST Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the 6-tab Neural Caption web interface |
| `GET` | `/api/metadata` | Returns architecture metadata and saved benchmark report JSON |
| `POST` | `/api/caption` | Generates Beam & Greedy captions, 7x7 attention maps, Grad-CAM, Word Grid, and LSTM gate means |
| `POST` | `/api/what_if` | Executes 7x7 spatial occlusion, counterfactual decoding, lexical diff, and 4-panel attention shift |
| `POST` | `/api/arena` | Runs all 5 architectures side by side (`Beam k = 3` vs. `Greedy k = 1`) |
| `POST` | `/api/autoencoder` | Runs 2D Conv Denoising Autoencoder at specified `sigma` and returns 5-panel reconstruction |

---

## Reproducing Training, Benchmarks & Tests

### Full End-to-End Training & Benchmark Evaluation
```bash
python run_pipeline.py
```

### Automated Verification Suite
```bash
python tests/test_pipeline_and_api.py
```
Or via `pytest`:
```bash
pytest tests/test_pipeline_and_api.py
```

---

## Quantitative Benchmark Results (Held-Out 45-Image Test Split)

Evaluated with strict image-level splitting (`210 Train / 45 Val / 45 Test`, zero image overlap):

| Architecture | Backbone | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | Perplexity | Beam (ms) | Params |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp 1: CNN + LSTM Baseline | ResNet-50 | 99.45% | 98.21% | 98.91% | 98.85% | 72.96 | 1.17 | 19.3 | 4.95M |
| Exp 2: CNN + Attention + LSTM | ResNet-50 | 99.46% | 98.23% | 98.91% | 98.85% | 72.94 | 1.17 | 34.3 | 9.80M |
| Exp 3: CNN + Autoencoders + Attn + LSTM | ResNet-50 | 99.46% | 98.24% | 98.91% | 98.85% | 72.92 | 1.16 | 34.5 | 15.57M |
| Exp 4: CNN + Transformer Decoder | ResNet-50 | 99.45% | 98.20% | 98.91% | 98.85% | 73.08 | 1.15 | 176.6 | 4.11M |
| Exp 5: EfficientNet + Attention + LSTM | EfficientNet-B0 | 100.00% | 100.00% | 99.97% | 100.00% | 74.30 | 1.15 | 32.5 | 9.80M |

### Key Ablation Findings
- **Frozen vs. Fine-Tuned ResNet-50**: Fine-tuning the top residual block improved test BLEU-4 from `92.83%` to `98.23%` (`+5.40%`) and CIDEr from `67.84` to `72.94`.
- **2D Conv Denoising Autoencoder**: Converged to Best Validation MSE `0.006818` and Best Validation PSNR `21.66 dB` under Gaussian noise (`sigma = 0.18`).

---

## Limitations & Future Work

- **Dataset Scale**: Local benchmark metrics reflect the controlled 15-scene 300-image test split; plug-and-play support for full 8,091-image Flickr8k / 123k-image MS-COCO training is built into the pipeline.
- **2D RGB vs. Volumetric 3D**: 2D-projected 3D CGI renders caption accurately out of the box, whereas native volumetric 3D formats (`.obj` meshes, LiDAR point clouds, 3D MRI/CT) would require Multi-View CNNs or 3D convolutions.
- **Planned Enhancements**: Vision Transformer (ViT) patch encoders, Transformer KV-caching for faster beam decoding, Self-Critical Sequence Training (SCST) for direct CIDEr optimization, and multilingual/video captioning.
