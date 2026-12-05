(() => {
  const state = {
    activeTab: "studio",
    uploadedFile: null,
    previewUrl: null,
    previewImageObj: null,
    visualMode: "interactive",
    captionData: null,
    activeWordIdx: null,
    maskedCells: new Set(),
    isDraggingMask: false,
    dragAddMode: true,
    whatifPlotSrc: null,
    aePlotSrc: null,
  };

  const $ = (id) => document.getElementById(id);
  const fileInput = $("globalFileInput");

  // Toast helper
  let toastTimer = null;
  function showToast(message) {
    const el = $("toastBanner");
    el.textContent = message;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 2600);
  }

  // Lightbox helper
  function openLightbox(src, title) {
    if (!src) return;
    $("lightboxTitle").textContent = title;
    $("lightboxImg").src = src;
    $("imageLightbox").classList.remove("hidden");
  }

  function closeLightbox() {
    $("imageLightbox").classList.add("hidden");
  }

  $("lightboxCloseBtn").addEventListener("click", closeLightbox);
  $("lightboxBackdrop").addEventListener("click", closeLightbox);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeLightbox();
  });

  // Tab switching + context-aware control bar visibility
  const tabButtons = document.querySelectorAll(".nav-tab");
  const tabPanels = document.querySelectorAll(".tab-panel");

  function switchTab(tabName) {
    state.activeTab = tabName;
    tabButtons.forEach((btn) => {
      const isActive = btn.dataset.tab === tabName;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-selected", String(isActive));
    });
    tabPanels.forEach((panel) => {
      panel.classList.toggle("active", panel.id === `panel-${tabName}`);
    });

    const showGlobalBar = tabName === "studio" || tabName === "whatif";
    $("globalControlBar").classList.toggle("hidden", !showGlobalBar);
    $("studioActionWrap").classList.toggle("hidden", tabName !== "studio");

    if (tabName === "whatif" && state.previewImageObj) {
      renderWhatifCanvas();
    }
    if (state.previewUrl) {
      $("arenaPreviewImg").src = state.previewUrl;
      $("arenaPreviewImg").classList.remove("hidden");
      $("arenaPreviewEmpty").classList.add("hidden");
      $("aePreviewImg").src = state.previewUrl;
      $("aePreviewImg").classList.remove("hidden");
      $("aePreviewEmpty").classList.add("hidden");
    }
  }

  tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // Upload handling across all Upload Photograph buttons
  document.querySelectorAll(".upload-trigger").forEach((btn) => {
    btn.addEventListener("click", () => fileInput.click());
  });

  fileInput.addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;

    state.uploadedFile = file;
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = URL.createObjectURL(file);

    const img = new Image();
    img.onload = () => {
      state.previewImageObj = img;
      // Update Studio preview canvas
      renderSpotlightCanvas(null);
      $("studioEmpty").classList.add("hidden");
      $("spotlightCanvas").classList.remove("hidden");
      $("spotlightFooter").classList.remove("hidden");

      // Update What-If canvas
      renderWhatifCanvas();
      $("whatifEmpty").classList.add("hidden");
      $("whatifCanvas").classList.remove("hidden");

      // Update Model Arena & Autoencoder Lab previews
      $("arenaPreviewImg").src = state.previewUrl;
      $("arenaPreviewImg").classList.remove("hidden");
      $("arenaPreviewEmpty").classList.add("hidden");

      $("aePreviewImg").src = state.previewUrl;
      $("aePreviewImg").classList.remove("hidden");
      $("aePreviewEmpty").classList.add("hidden");

      showToast("Photograph uploaded");
    };
    img.src = state.previewUrl;
  });

  // Visual mode switching with smooth layout expansion
  document.querySelectorAll("#visualModePills .pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      const mode = pill.dataset.mode;
      state.visualMode = mode;
      document.querySelectorAll("#visualModePills .pill").forEach((p) => {
        p.classList.toggle("active", p.dataset.mode === mode);
      });

      $("interactiveStage").classList.toggle("hidden", mode !== "interactive");
      $("gradcamStage").classList.toggle("hidden", mode !== "gradcam");
      $("wordGridStage").classList.toggle("hidden", mode !== "grid");

      const grid = $("studioGrid");
      grid.classList.remove("expanded-gradcam", "expanded-grid");
      if (mode === "gradcam") grid.classList.add("expanded-gradcam");
      if (mode === "grid") grid.classList.add("expanded-grid");
    });
  });

  // Spotlight 7x7 Canvas (preserves crisp aspect ratio)
  function renderSpotlightCanvas(attn7x7) {
    const img = state.previewImageObj;
    if (!img) return;
    const canvas = $("spotlightCanvas");
    const maxDim = 480;
    const scale = Math.min(maxDim / img.naturalWidth, maxDim / img.naturalHeight, 1);
    const w = Math.round(img.naturalWidth * scale);
    const h = Math.round(img.naturalHeight * scale);
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0, w, h);

    if (!attn7x7 || !attn7x7.length) return;
    const flat = attn7x7.flat();
    const maxV = Math.max(...flat, 1e-6);
    const cellW = w / 7;
    const cellH = h / 7;

    for (let r = 0; r < 7; r++) {
      for (let c = 0; c < 7; c++) {
        const norm = attn7x7[r][c] / maxV;
        if (norm < 0.15) continue;
        const alpha = Math.min(0.68, norm * 0.65);
        ctx.fillStyle = `rgba(251, 191, 36, ${alpha.toFixed(3)})`;
        ctx.fillRect(c * cellW, r * cellH, cellW, cellH);
      }
    }
  }

  $("resetFocusBtn").addEventListener("click", () => {
    state.activeWordIdx = null;
    document.querySelectorAll(".word-chip").forEach((c) => c.classList.remove("active"));
    $("focusWordBadge").textContent = "Cumulative Focus";
    if (state.captionData) {
      renderSpotlightCanvas(state.captionData.mean_attention_7x7);
    }
  });

  // Tab 1: Generate Caption
  $("runCaptionBtn").addEventListener("click", async () => {
    if (!state.uploadedFile) {
      showToast("Please upload a photograph first");
      return;
    }
    $("spinner-studio").classList.remove("hidden");
    try {
      const fd = new FormData();
      fd.append("file", state.uploadedFile);
      fd.append("arch_name", $("archSelect").value);
      fd.append("beam_width", $("beamSelect").value);
      fd.append("noise_level", $("noiseSlider").value);

      const resp = await fetch("/api/caption", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok || data.error) throw new Error(data.error || "Caption generation failed");

      state.captionData = data;
      $("archTitleSub").textContent = data.architecture_title || data.architecture;
      $("confChip").textContent = `Confidence: ${(data.avg_confidence * 100).toFixed(1)}%`;
      $("beamCaptionText").textContent = data.beam_caption;
      $("greedyCaptionText").textContent = data.greedy_caption;
      $("beamLatVal").textContent = `${data.beam_latency_ms.toFixed(1)} ms`;
      $("greedyLatVal").textContent = `${data.greedy_latency_ms.toFixed(1)} ms`;
      $("aeMseVal").textContent = data.autoencoder_metrics.mse.toFixed(5);
      $("aePsnrVal").textContent = `${data.autoencoder_metrics.psnr_db.toFixed(2)} dB`;

      // Word attention chips
      const chipsWrap = $("wordChipsContainer");
      chipsWrap.innerHTML = "";
      (data.words || []).forEach((w, idx) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "word-chip";
        chip.textContent = w;
        const activate = () => {
          state.activeWordIdx = idx;
          document.querySelectorAll(".word-chip").forEach((c) => c.classList.remove("active"));
          chip.classList.add("active");
          $("focusWordBadge").textContent = `Word Focus: "${w}"`;
          if (data.word_attentions_7x7 && data.word_attentions_7x7[idx]) {
            renderSpotlightCanvas(data.word_attentions_7x7[idx]);
          }
        };
        chip.addEventListener("mouseenter", activate);
        chip.addEventListener("click", activate);
        chipsWrap.appendChild(chip);
      });

      // Ranked beam list
      const beamList = $("beamList");
      beamList.innerHTML = "";
      (data.beam_candidates || []).forEach((cand, i) => {
        const item = document.createElement("div");
        item.className = "beam-item";
        const capText = typeof cand === "string" ? cand : (cand.caption || "");
        const scoreVal = typeof cand === "object" && cand.score !== undefined ? Number(cand.score).toFixed(3) : "";
        item.innerHTML = `<span>#${i + 1} ${capText}</span><span class="beam-score">${scoreVal}</span>`;
        beamList.appendChild(item);
      });

      // Visual outputs
      renderSpotlightCanvas(data.mean_attention_7x7);
      $("focusWordBadge").textContent = "Cumulative Focus";
      $("gradcamImg").src = data.visuals.gradcam_b64;
      $("wordGridImg").src = data.visuals.attention_grid_b64;
      if (data.visuals.gates_b64) {
        $("gatesImg").src = data.visuals.gates_b64;
        $("gatesImg").classList.remove("hidden");
        $("gatesEmpty").classList.add("hidden");
      } else {
        $("gatesImg").classList.add("hidden");
        $("gatesEmpty").textContent =
          "Exp 4 uses a 3-Layer Multi-Head Transformer Decoder (self-attention + visual cross-attention) and has no recurrent LSTM gates.";
        $("gatesEmpty").classList.remove("hidden");
      }
    } catch (err) {
      showToast(err.message);
    } finally {
      $("spinner-studio").classList.add("hidden");
    }
  });

  // Tab 2: What-If 7x7 Canvas
  function renderWhatifCanvas() {
    const img = state.previewImageObj;
    if (!img) return;
    const canvas = $("whatifCanvas");
    const maxDim = 420;
    const scale = Math.min(maxDim / img.naturalWidth, maxDim / img.naturalHeight, 1);
    const w = Math.round(img.naturalWidth * scale);
    const h = Math.round(img.naturalHeight * scale);
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0, w, h);

    const cw = w / 7;
    const ch = h / 7;
    for (let r = 0; r < 7; r++) {
      for (let c = 0; c < 7; c++) {
        const idx = r * 7 + c;
        if (state.maskedCells.has(idx)) {
          ctx.fillStyle = "rgba(251, 113, 133, 0.52)";
          ctx.fillRect(c * cw, r * ch, cw, ch);
        }
        ctx.strokeStyle = "rgba(255, 255, 255, 0.28)";
        ctx.lineWidth = 1;
        ctx.strokeRect(c * cw, r * ch, cw, ch);
      }
    }
    $("maskedCountChip").textContent = `${state.maskedCells.size} cells masked`;
  }

  function cellFromPointer(evt) {
    const canvas = $("whatifCanvas");
    const rect = canvas.getBoundingClientRect();
    const x = ((evt.clientX - rect.left) / rect.width) * 7;
    const y = ((evt.clientY - rect.top) / rect.height) * 7;
    const c = Math.max(0, Math.min(6, Math.floor(x)));
    const r = Math.max(0, Math.min(6, Math.floor(y)));
    return r * 7 + c;
  }

  $("whatifCanvas").addEventListener("pointerdown", (e) => {
    const idx = cellFromPointer(e);
    state.isDraggingMask = true;
    state.dragAddMode = !state.maskedCells.has(idx);
    if (state.dragAddMode) state.maskedCells.add(idx);
    else state.maskedCells.delete(idx);
    renderWhatifCanvas();
  });

  $("whatifCanvas").addEventListener("pointermove", (e) => {
    if (!state.isDraggingMask) return;
    const idx = cellFromPointer(e);
    if (state.dragAddMode) state.maskedCells.add(idx);
    else state.maskedCells.delete(idx);
    renderWhatifCanvas();
  });

  window.addEventListener("pointerup", () => {
    state.isDraggingMask = false;
  });

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = btn.dataset.preset;
      state.maskedCells.clear();
      if (p === "peak" && state.captionData && state.captionData.top_salient_cells) {
        state.captionData.top_salient_cells.forEach((i) => state.maskedCells.add(i));
      } else if (p === "center") {
        [16, 17, 18, 23, 24, 25, 30, 31, 32].forEach((i) => state.maskedCells.add(i));
      } else if (p === "lower_right") {
        [32, 33, 34, 39, 40, 41, 46, 47, 48].forEach((i) => state.maskedCells.add(i));
      } else if (p === "sky") {
        for (let i = 0; i < 14; i++) state.maskedCells.add(i);
      } else {
        [16, 17, 23, 24].forEach((i) => state.maskedCells.add(i));
      }
      renderWhatifCanvas();
    });
  });

  $("clearMaskBtn").addEventListener("click", () => {
    state.maskedCells.clear();
    renderWhatifCanvas();
  });

  $("runWhatifBtn").addEventListener("click", async () => {
    if (!state.uploadedFile) {
      showToast("Please upload a photograph first");
      return;
    }
    if (state.maskedCells.size === 0) {
      showToast("Select at least one cell on the 7x7 grid");
      return;
    }
    $("spinner-whatif").classList.remove("hidden");
    try {
      const fd = new FormData();
      fd.append("file", state.uploadedFile);
      fd.append("arch_name", $("archSelect").value);
      fd.append("beam_width", $("beamSelect").value);
      fd.append("masked_cells_json", JSON.stringify(Array.from(state.maskedCells)));
      fd.append("perturbation_mode", $("perturbModeSelect").value);
      fd.append("suppress_feature_attention", $("suppressFeatureChk").checked ? "true" : "false");

      const resp = await fetch("/api/what_if", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok || data.error) throw new Error(data.error || "What-If analysis failed");

      $("wiOrigCaption").textContent = data.original_beam_caption;
      $("wiPertCaption").textContent = data.perturbed_beam_caption;
      $("whatifSimChip").textContent = `Similarity: ${Number(data.semantic_similarity_pct).toFixed(1)}%`;
      $("wiConfDelta").textContent = `${(data.confidence_delta * 100).toFixed(2)}%`;
      $("wiAeDelta").textContent = data.ae_mse_delta.toFixed(5);
      $("wiLatVal").textContent = `${data.latency_ms.toFixed(1)} ms`;
      $("wiOrigGreedy").textContent = data.original_greedy_caption || "--";
      $("wiPertGreedy").textContent = data.perturbed_greedy_caption || "--";

      const maskedCnt = (data.masked_cells || []).length;
      const pctArea = ((maskedCnt / 49) * 100).toFixed(1);
      const suppressLabel = $("suppressFeatureChk").checked ? "CNN 49x2048 Suppressed" : "Pixel-Only Mask";
      $("wiSummaryMeta").textContent = `${maskedCnt}/49 cells (${pctArea}% area) • Mode: ${data.perturbation_mode} • ${suppressLabel}`;

      const simPct = Number(data.semantic_similarity_pct);
      let verdict = "Moderate Causal Shift — masking adjusted descriptive phrasing while keeping core context.";
      if (simPct < 65) {
        verdict = "Strong Causal Grounding — occluding this region removed key visual concepts and redirected attention.";
      } else if (simPct >= 95) {
        verdict = "High Robustness — surrounding unmasked regions preserved the original scene interpretation.";
      }
      $("wiVerdict").textContent = verdict;

      const remWrap = $("wiRemovedChips");
      remWrap.innerHTML = (data.removed_words || []).length
        ? data.removed_words.map((w) => `<span class="diff-chip removed">- ${w}</span>`).join("")
        : `<span class="sec-label">None</span>`;

      const addWrap = $("wiAddedChips");
      addWrap.innerHTML = (data.added_words || []).length
        ? data.added_words.map((w) => `<span class="diff-chip added">+ ${w}</span>`).join("")
        : `<span class="sec-label">None</span>`;

      state.whatifPlotSrc = data.comparison_plot_b64;
      $("whatifPlotImg").src = state.whatifPlotSrc;
      $("whatifPlotImg").classList.remove("hidden");
      $("whatifPlotEmpty").classList.add("hidden");
      $("expandWhatifBtn").classList.remove("hidden");
    } catch (err) {
      showToast(err.message);
    } finally {
      $("spinner-whatif").classList.add("hidden");
    }
  });

  $("expandWhatifBtn").addEventListener("click", () => {
    openLightbox(state.whatifPlotSrc, "4-Panel Spatial Attention Redirection");
  });

  // Tab 3: Model Arena (fixed k = 3 beam width vs k = 1 greedy)
  $("runArenaBtn").addEventListener("click", async () => {
    if (!state.uploadedFile) {
      showToast("Please upload a photograph first");
      return;
    }
    const arenaK = "3";
    $("spinner-arena").classList.remove("hidden");
    try {
      const fd = new FormData();
      fd.append("file", state.uploadedFile);
      fd.append("beam_width", arenaK);

      const resp = await fetch("/api/arena", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok || data.error) throw new Error(data.error || "Model comparison failed");

      $("arenaBeamColHeader").textContent = "Beam Caption (k = 3)";
      $("arenaSubLabel").textContent = "Beam search (k = 3) vs. Greedy decode (k = 1), confidence, and inference latency";
      $("arenaLatChip").textContent = `Total: ${data.latency_ms.toFixed(1)} ms`;
      const tbody = $("arenaTbody");
      tbody.innerHTML = "";
      (data.all_models_comparison || []).forEach((row) => {
        const tr = document.createElement("tr");
        const name = row.title || row.architecture_title || row.short_name || row.arch_name || "Unknown Architecture";
        const conf = row.avg_confidence !== undefined ? `${(row.avg_confidence * 100).toFixed(1)}%` : "--";
        const lat = row.beam_latency_ms !== undefined ? `${Number(row.beam_latency_ms).toFixed(1)} ms` : "--";
        tr.innerHTML = `
          <td><strong>${name}</strong></td>
          <td>${row.beam_caption || "--"}</td>
          <td>${row.greedy_caption || "--"}</td>
          <td>${conf}</td>
          <td>${lat}</td>
        `;
        tbody.appendChild(tr);
      });
      $("arenaTable").classList.remove("hidden");
      $("arenaTableEmpty").classList.add("hidden");
    } catch (err) {
      showToast(err.message);
    } finally {
      $("spinner-arena").classList.add("hidden");
    }
  });

  // Tab 4: Autoencoder Lab
  $("noiseSlider").addEventListener("input", (e) => {
    $("noiseValLabel").textContent = Number(e.target.value).toFixed(2);
  });

  $("runAeBtn").addEventListener("click", async () => {
    if (!state.uploadedFile) {
      showToast("Please upload a photograph first");
      return;
    }
    $("spinner-ae").classList.remove("hidden");
    try {
      const fd = new FormData();
      fd.append("file", state.uploadedFile);
      fd.append("noise_level", $("noiseSlider").value);

      const resp = await fetch("/api/autoencoder", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok || data.error) throw new Error(data.error || "Denoising failed");

      const m = data.autoencoder_metrics;
      $("aeTabMse").textContent = m.mse.toFixed(5);
      $("aeTabMae").textContent = m.mae.toFixed(5);
      $("aeTabPsnr").textContent = `${m.psnr_db.toFixed(2)} dB`;
      $("aeTabOod").textContent = m.is_anomaly_or_ood ? "Out-of-Distribution" : "In-Domain";

      const sigmaVal = Number($("noiseSlider").value).toFixed(2);
      let diag = `At noise sigma = ${sigmaVal}, PSNR = ${m.psnr_db.toFixed(2)} dB (MSE = ${m.mse.toFixed(5)}). `;
      if (m.psnr_db >= 22) {
        diag += "Strong denoising fidelity with clean structural preservation.";
      } else if (m.psnr_db >= 18) {
        diag += "Moderate restoration — coarse colors and layout recovered with minor high-frequency edge smoothing.";
      } else {
        diag += "Heavy corruption or out-of-distribution texture — residual error highlights fine details lost in the 7x7 bottleneck.";
      }
      $("aeDiagnosisText").textContent = diag;

      state.aePlotSrc = data.autoencoder_b64;
      $("aePlotImg").src = state.aePlotSrc;
      $("aePlotImg").classList.remove("hidden");
      $("aePlotEmpty").classList.add("hidden");
      $("expandAeBtn").classList.remove("hidden");
    } catch (err) {
      showToast(err.message);
    } finally {
      $("spinner-ae").classList.add("hidden");
    }
  });

  $("expandAeBtn").addEventListener("click", () => {
    openLightbox(state.aePlotSrc, "5-Panel Denoising Reconstruction");
  });

  // Tab 5: Benchmarks metadata loader
  async function loadBenchmarks() {
    try {
      const resp = await fetch("/api/metadata");
      const data = await resp.json();
      const rows = (data.benchmark && data.benchmark.models_benchmark) || [];
      const tbody = $("benchTbody");
      tbody.innerHTML = "";
      rows.forEach((r) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td><strong>${r.short_name}</strong></td>
          <td>${r.backbone}</td>
          <td>${r["BLEU-1"].toFixed(2)}%</td>
          <td>${r["BLEU-4"].toFixed(2)}%</td>
          <td>${r.METEOR.toFixed(2)}%</td>
          <td>${r["ROUGE-L"].toFixed(2)}%</td>
          <td>${r.CIDEr.toFixed(2)}</td>
          <td>${r.perplexity.toFixed(2)}</td>
          <td>${r.beam_latency_ms.toFixed(1)}</td>
          <td>${(r.trainable_params / 1e6).toFixed(2)}M</td>
        `;
        tbody.appendChild(tr);
      });
    } catch (err) {
      console.error("Failed to load benchmarks:", err);
    }
  }

  loadBenchmarks();
})();
