/* ============================================================
   ECG-ResViT Dashboard — Client-Side Application Logic
   ============================================================ */

(function () {
  "use strict";

  // ---------- DOM References ----------
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => document.querySelectorAll(sel);

  const DOM = {
    // Badges
    badgeGpu: $("#badgeGpu"),
    badgeDataset: $("#badgeDataset"),
    badgeModel: $("#badgeModel"),

    // Config
    modeQuick: $("#modeQuick"),
    modeFull: $("#modeFull"),
    modeCustom: $("#modeCustom"),
    epochsSlider: $("#epochsSlider"),
    epochsDisplay: $("#epochsDisplay"),
    batchSlider: $("#batchSlider"),
    batchDisplay: $("#batchDisplay"),
    samplesSlider: $("#samplesSlider"),
    samplesDisplay: $("#samplesDisplay"),

    // Buttons
    btnLoadDataset: $("#btnLoadDataset"),
    btnStart: $("#btnStart"),
    btnCancel: $("#btnCancel"),

    // Progress
    progressCard: $("#progressCard"),
    progressPhase: $("#progressPhase"),
    progressPct: $("#progressPct"),
    progressBar: $("#progressBar"),
    logConsole: $("#logConsole"),
    phase1: $("#phase1"),
    phase2: $("#phase2"),
    phase3: $("#phase3"),

    // Metrics
    metricAccuracy: $("#metricAccuracy"),
    metricLoss: $("#metricLoss"),
    metricPrecision: $("#metricPrecision"),
    metricRecall: $("#metricRecall"),
    metricF1: $("#metricF1"),
    metricAUC: $("#metricAUC"),

    // Results
    resultsCard: $("#resultsCard"),
    hpGrid: $("#hpGrid"),
    foldTabs: $("#foldTabs"),
    foldImages: $("#foldImages"),

    // Prediction
    uploadArea: $("#uploadArea"),
    fileInput: $("#fileInput"),
    ecgPreview: $("#ecgPreview"),
    ecgTextInput: $("#ecgTextInput"),
    btnPredict: $("#btnPredict"),
    predictionEmpty: $("#predictionEmpty"),
    predictionOutput: $("#predictionOutput"),
    gaugeFill: $("#gaugeFill"),
    gaugeValue: $("#gaugeValue"),
    predictionClassName: $("#predictionClassName"),
    barArr: $("#barArr"),
    barChf: $("#barChf"),
    barNsr: $("#barNsr"),
    barArrVal: $("#barArrVal"),
    barChfVal: $("#barChfVal"),
    barNsrVal: $("#barNsrVal"),

    // Toast
    toastContainer: $("#toastContainer"),
  };

  // ---------- State ----------
  let currentMode = "quick";
  let isTraining = false;
  let eventSource = null;

  // Chart.js instances
  let lossChart = null;
  let accuracyChart = null;
  let lossData = [];
  let accData = [];
  let epochLabels = [];

  // ---------- Toasts ----------
  function showToast(message, type = "info") {
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = message;
    DOM.toastContainer.appendChild(el);
    setTimeout(() => el.remove(), 4000);
  }

  // ---------- Badge Helpers ----------
  function setBadge(el, state, text) {
    el.className = `badge ${state}`;
    el.lastElementChild
      ? null
      : null;
    // Update text after dot
    const dot = el.querySelector(".dot");
    if (dot && dot.nextSibling) {
      dot.nextSibling.textContent = text || dot.nextSibling.textContent;
    }
  }

  // ---------- System Status ----------
  async function fetchStatus() {
    try {
      const res = await fetch("/api/status");
      const data = await res.json();
      setBadge(DOM.badgeGpu, data.gpu_available ? "active" : "warning",
        data.gpu_available ? "GPU ✓" : "CPU Only");
      setBadge(DOM.badgeDataset, data.dataset_present ? "active" : "",
        data.dataset_present ? "Dataset ✓" : "Dataset");
      setBadge(DOM.badgeModel, data.model_saved ? "active" : "",
        data.model_saved ? "Model ✓" : "Model");

      // Load existing results if available
      if (data.results_available) {
        loadResults();
      }
    } catch (e) {
      console.error("Status fetch failed:", e);
    }
  }

  // ---------- Mode Selector ----------
  const MODE_DEFAULTS = {
    quick: { epochs: 2, batch: 16, samples: 60 },
    full: { epochs: 50, batch: 16, samples: 300 },
    custom: null,
  };

  function setMode(mode) {
    currentMode = mode;
    $$(".mode-btn").forEach((b) => b.classList.remove("active"));
    $(`[data-mode="${mode}"]`).classList.add("active");

    if (MODE_DEFAULTS[mode]) {
      const d = MODE_DEFAULTS[mode];
      DOM.epochsSlider.value = d.epochs;
      DOM.epochsDisplay.textContent = d.epochs;
      DOM.batchSlider.value = d.batch;
      DOM.batchDisplay.textContent = d.batch;
      DOM.samplesSlider.value = d.samples;
      DOM.samplesDisplay.textContent = d.samples;
    }
  }

  $$(".mode-btn").forEach((btn) =>
    btn.addEventListener("click", () => setMode(btn.dataset.mode))
  );

  // Slider live-update displays
  DOM.epochsSlider.addEventListener("input", () => {
    DOM.epochsDisplay.textContent = DOM.epochsSlider.value;
    if (currentMode !== "custom") setMode("custom");
  });
  DOM.batchSlider.addEventListener("input", () => {
    DOM.batchDisplay.textContent = DOM.batchSlider.value;
    if (currentMode !== "custom") setMode("custom");
  });
  DOM.samplesSlider.addEventListener("input", () => {
    DOM.samplesDisplay.textContent = DOM.samplesSlider.value;
    if (currentMode !== "custom") setMode("custom");
  });

  // ---------- Load Dataset ----------
  DOM.btnLoadDataset.addEventListener("click", async () => {
    DOM.btnLoadDataset.disabled = true;
    DOM.btnLoadDataset.innerHTML = '<span class="spinner"></span> Loading...';
    showToast("Loading dataset — this may download files on first run...", "info");

    try {
      const res = await fetch("/api/dataset/load", { method: "POST" });
      const data = await res.json();
      if (data.success) {
        showToast(`Dataset ready: ${data.shape} — ${data.counts}`, "success");
        setBadge(DOM.badgeDataset, "active", "Dataset ✓");
      } else {
        showToast(`Dataset error: ${data.error}`, "error");
      }
    } catch (e) {
      showToast("Failed to load dataset", "error");
    }

    DOM.btnLoadDataset.disabled = false;
    DOM.btnLoadDataset.innerHTML = "Load Dataset";
  });

  // ---------- Charts Initialization ----------
  function initCharts() {
    const chartOptions = (title, color) => ({
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 300 },
      plugins: {
        legend: { display: false },
        title: {
          display: true,
          text: title,
          color: "#94A3B8",
          font: { family: "Inter", size: 12, weight: 500 },
        },
      },
      scales: {
        x: {
          title: { display: true, text: "Epoch", color: "#64748B", font: { size: 10 } },
          ticks: { color: "#64748B", font: { size: 9 } },
          grid: { color: "rgba(255,255,255,0.04)" },
        },
        y: {
          ticks: { color: "#64748B", font: { family: "JetBrains Mono", size: 10 } },
          grid: { color: "rgba(255,255,255,0.04)" },
        },
      },
    });

    const lossCtx = $("#lossChart").getContext("2d");
    lossChart = new Chart(lossCtx, {
      type: "line",
      data: {
        labels: [],
        datasets: [
          {
            label: "Train Loss",
            data: [],
            borderColor: "#FF6B6B",
            backgroundColor: "rgba(255,107,107,0.1)",
            fill: true,
            tension: 0.3,
            pointRadius: 2,
            borderWidth: 2,
          },
          {
            label: "Val Loss",
            data: [],
            borderColor: "#FFD93D",
            backgroundColor: "rgba(255,217,61,0.1)",
            fill: true,
            tension: 0.3,
            pointRadius: 2,
            borderWidth: 2,
          },
        ],
      },
      options: chartOptions("Loss", "#FF6B6B"),
    });

    const accCtx = $("#accuracyChart").getContext("2d");
    accuracyChart = new Chart(accCtx, {
      type: "line",
      data: {
        labels: [],
        datasets: [
          {
            label: "Train Acc",
            data: [],
            borderColor: "#00D4AA",
            backgroundColor: "rgba(0,212,170,0.1)",
            fill: true,
            tension: 0.3,
            pointRadius: 2,
            borderWidth: 2,
          },
          {
            label: "Val Acc",
            data: [],
            borderColor: "#60A5FA",
            backgroundColor: "rgba(96,165,250,0.1)",
            fill: true,
            tension: 0.3,
            pointRadius: 2,
            borderWidth: 2,
          },
        ],
      },
      options: chartOptions("Accuracy", "#00D4AA"),
    });
  }

  function resetCharts() {
    if (!lossChart || !accuracyChart) return;
    lossChart.data.labels = [];
    lossChart.data.datasets[0].data = [];
    lossChart.data.datasets[1].data = [];
    lossChart.update();

    accuracyChart.data.labels = [];
    accuracyChart.data.datasets[0].data = [];
    accuracyChart.data.datasets[1].data = [];
    accuracyChart.update();
  }

  function addChartPoint(epoch, trainLoss, valLoss, trainAcc, valAcc) {
    const label = `${epoch}`;
    lossChart.data.labels.push(label);
    lossChart.data.datasets[0].data.push(trainLoss);
    lossChart.data.datasets[1].data.push(valLoss);
    lossChart.update("none");

    accuracyChart.data.labels.push(label);
    accuracyChart.data.datasets[0].data.push(trainAcc);
    accuracyChart.data.datasets[1].data.push(valAcc);
    accuracyChart.update("none");
  }

  // ---------- Animated Counter ----------
  function animateValue(el, targetVal, decimals = 4) {
    const target = parseFloat(targetVal);
    if (isNaN(target)) {
      el.textContent = targetVal;
      return;
    }
    const start = parseFloat(el.textContent) || 0;
    const diff = target - start;
    const duration = 600;
    const startTime = performance.now();

    function tick(now) {
      const elapsed = now - startTime;
      const progress = Math.min(elapsed / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3); // ease-out cubic
      const current = start + diff * eased;
      el.textContent = current.toFixed(decimals);
      if (progress < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }

  // ---------- Log ----------
  function appendLog(text, cls = "") {
    const line = document.createElement("div");
    line.className = `log-line ${cls}`;
    line.textContent = text;
    DOM.logConsole.appendChild(line);
    DOM.logConsole.scrollTop = DOM.logConsole.scrollHeight;
  }

  // ---------- Phase Helpers ----------
  function setPhase(phaseNum) {
    [DOM.phase1, DOM.phase2, DOM.phase3].forEach((el, idx) => {
      el.classList.remove("active", "completed");
      if (idx + 1 < phaseNum) el.classList.add("completed");
      if (idx + 1 === phaseNum) el.classList.add("active");
    });
  }

  // ---------- Start Training ----------
  DOM.btnStart.addEventListener("click", async () => {
    if (isTraining) return;
    isTraining = true;

    // UI state
    DOM.btnStart.classList.add("hidden");
    DOM.btnCancel.classList.remove("hidden");
    DOM.progressCard.classList.remove("hidden");
    DOM.resultsCard.classList.add("hidden");
    DOM.logConsole.innerHTML = "";
    resetCharts();

    const config = {
      mode: currentMode,
      epochs: parseInt(DOM.epochsSlider.value),
      batch_size: parseInt(DOM.batchSlider.value),
      samples_per_class: parseInt(DOM.samplesSlider.value),
    };

    appendLog(`Starting training (mode=${config.mode}, epochs=${config.epochs})`, "log-info");

    try {
      const res = await fetch("/api/train/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(config),
      });
      const data = await res.json();
      if (!data.success) {
        showToast(`Error: ${data.error}`, "error");
        resetTrainingUI();
        return;
      }
    } catch (e) {
      showToast("Failed to start training", "error");
      resetTrainingUI();
      return;
    }

    // Connect SSE
    connectSSE();
  });

  // ---------- Cancel Training ----------
  DOM.btnCancel.addEventListener("click", async () => {
    try {
      await fetch("/api/train/cancel", { method: "POST" });
      showToast("Cancellation requested...", "warning");
      appendLog("Cancellation requested by user", "log-warn");
    } catch (e) {
      showToast("Failed to cancel", "error");
    }
  });

  // ---------- SSE Connection ----------
  function connectSSE() {
    if (eventSource) eventSource.close();
    eventSource = new EventSource("/api/train/status");

    eventSource.onmessage = (event) => {
      const data = JSON.parse(event.data);

      switch (data.type) {
        case "phase":
          setPhase(data.phase);
          DOM.progressPhase.textContent = data.message;
          appendLog(data.message, "log-info");
          break;

        case "epoch":
          // Update charts
          addChartPoint(
            data.epoch_label || data.epoch,
            data.train_loss,
            data.val_loss,
            data.train_accuracy,
            data.val_accuracy
          );
          // Update progress
          if (data.progress !== undefined) {
            const pct = Math.round(data.progress * 100);
            DOM.progressPct.textContent = `${pct}%`;
            DOM.progressBar.style.width = `${pct}%`;
          }
          // Update live metric
          animateValue(DOM.metricAccuracy, data.val_accuracy);
          animateValue(DOM.metricLoss, data.val_loss);
          appendLog(
            `Epoch ${data.epoch}: loss=${data.train_loss?.toFixed(4)} val_loss=${data.val_loss?.toFixed(4)} acc=${data.train_accuracy?.toFixed(4)} val_acc=${data.val_accuracy?.toFixed(4)}`,
            ""
          );
          break;

        case "fold_done":
          appendLog(`Fold ${data.fold} complete — acc=${data.accuracy?.toFixed(4)}`, "log-info");
          break;

        case "metrics":
          // Final metrics update
          animateValue(DOM.metricAccuracy, data.accuracy);
          animateValue(DOM.metricLoss, data.loss);
          animateValue(DOM.metricPrecision, data.precision);
          animateValue(DOM.metricRecall, data.recall);
          animateValue(DOM.metricF1, data.f1);
          animateValue(DOM.metricAUC, data.roc_auc);
          break;

        case "log":
          appendLog(data.message, data.level || "");
          break;

        case "complete":
          appendLog("Training complete!", "log-info");
          showToast("Training complete! Results are ready.", "success");
          DOM.progressPct.textContent = "100%";
          DOM.progressBar.style.width = "100%";
          setPhase(4); // all completed
          setBadge(DOM.badgeModel, "active", "Model ✓");
          loadResults();
          resetTrainingUI();
          if (eventSource) { eventSource.close(); eventSource = null; }
          break;

        case "error":
          appendLog(`Error: ${data.message}`, "log-error");
          showToast(`Training error: ${data.message}`, "error");
          resetTrainingUI();
          if (eventSource) { eventSource.close(); eventSource = null; }
          break;

        case "cancelled":
          appendLog("Training cancelled.", "log-warn");
          showToast("Training cancelled", "warning");
          resetTrainingUI();
          if (eventSource) { eventSource.close(); eventSource = null; }
          break;
      }
    };

    eventSource.onerror = () => {
      // SSE connection lost — will auto-reconnect unless we close
      if (!isTraining) {
        eventSource.close();
        eventSource = null;
      }
    };
  }

  function resetTrainingUI() {
    isTraining = false;
    DOM.btnStart.classList.remove("hidden");
    DOM.btnCancel.classList.add("hidden");
  }

  // ---------- Load Results ----------
  async function loadResults() {
    try {
      const res = await fetch("/api/results");
      if (!res.ok) return;
      const data = await res.json();

      // Show results card
      DOM.resultsCard.classList.remove("hidden");

      // Populate metrics
      if (data.final_metrics) {
        const m = data.final_metrics;
        animateValue(DOM.metricAccuracy, m.accuracy);
        animateValue(DOM.metricLoss, m.loss);
        animateValue(DOM.metricPrecision, m.precision);
        animateValue(DOM.metricRecall, m.recall);
        animateValue(DOM.metricF1, m.f1);
        animateValue(DOM.metricAUC, m.roc_auc);
      }

      // Best hyperparameters
      if (data.best_hyperparameters) {
        DOM.hpGrid.innerHTML = "";
        for (const [key, val] of Object.entries(data.best_hyperparameters)) {
          const item = document.createElement("div");
          item.className = "hp-item";
          item.innerHTML = `<div class="hp-name">${key.replace(/_/g, " ")}</div><div class="hp-val">${val}</div>`;
          DOM.hpGrid.appendChild(item);
        }
      }

      // Load result images
      const imgsRes = await fetch("/api/results/images");
      if (imgsRes.ok) {
        const imgs = await imgsRes.json();
        buildFoldGallery(imgs.images || []);
      }
    } catch (e) {
      console.error("Failed to load results:", e);
    }
  }

  function buildFoldGallery(imageList) {
    // Group by fold
    const folds = {};
    imageList.forEach((name) => {
      const match = name.match(/fold(\w+)_(confusion_matrix|roc_curve)/);
      if (match) {
        const fold = match[1];
        if (!folds[fold]) folds[fold] = [];
        folds[fold].push(name);
      }
    });

    DOM.foldTabs.innerHTML = "";
    DOM.foldImages.innerHTML = "";

    const foldKeys = Object.keys(folds);
    if (foldKeys.length === 0) return;

    // Add 'All 5 Folds' tab if multiple folds are present
    if (foldKeys.length > 1) {
      const allTab = document.createElement("button");
      allTab.className = "fold-tab active";
      allTab.textContent = "All 5 Folds";
      allTab.dataset.fold = "all";
      allTab.addEventListener("click", () => selectFold("all"));
      DOM.foldTabs.appendChild(allTab);
    }

    foldKeys.forEach((fold, idx) => {
      const tab = document.createElement("button");
      tab.className = `fold-tab ${foldKeys.length <= 1 && idx === 0 ? "active" : ""}`;
      tab.textContent = fold === "final" ? "Final Model" : `Fold ${fold}`;
      tab.dataset.fold = fold;
      tab.addEventListener("click", () => selectFold(fold));
      DOM.foldTabs.appendChild(tab);
    });

    // Default to 'all' if available, otherwise first fold
    selectFold(foldKeys.length > 1 ? "all" : foldKeys[0]);

    function selectFold(foldKey) {
      $$(".fold-tab").forEach((t) =>
        t.classList.toggle("active", t.dataset.fold === foldKey)
      );
      DOM.foldImages.innerHTML = "";

      if (foldKey === "all") {
        // Show all fold images grouped by fold
        foldKeys.filter(k => k !== "final").forEach((f) => {
          (folds[f] || []).forEach((imgName) => {
            const img = document.createElement("img");
            img.src = `/api/results/images/${imgName}`;
            img.alt = imgName.replace(/_/g, " ").replace(".png", "");
            img.loading = "lazy";
            DOM.foldImages.appendChild(img);
          });
        });
      } else {
        (folds[foldKey] || []).forEach((imgName) => {
          const img = document.createElement("img");
          img.src = `/api/results/images/${imgName}`;
          img.alt = imgName.replace(/_/g, " ").replace(".png", "");
          img.loading = "lazy";
          DOM.foldImages.appendChild(img);
        });
      }
    }
  }

  // ---------- Prediction ----------
  let uploadedFile = null;

  // Drag & drop
  DOM.uploadArea.addEventListener("click", () => DOM.fileInput.click());
  DOM.uploadArea.addEventListener("dragover", (e) => {
    e.preventDefault();
    DOM.uploadArea.classList.add("drag-over");
  });
  DOM.uploadArea.addEventListener("dragleave", () =>
    DOM.uploadArea.classList.remove("drag-over")
  );
  DOM.uploadArea.addEventListener("drop", (e) => {
    e.preventDefault();
    DOM.uploadArea.classList.remove("drag-over");
    if (e.dataTransfer.files.length) {
      handleFile(e.dataTransfer.files[0]);
    }
  });
  DOM.fileInput.addEventListener("change", () => {
    if (DOM.fileInput.files.length) {
      handleFile(DOM.fileInput.files[0]);
    }
  });

  function handleFile(file) {
    uploadedFile = file;
    DOM.uploadArea.querySelector("p").textContent = file.name;
    showToast(`File loaded: ${file.name}`, "success");

    // If JSON, try to preview
    if (file.name.endsWith(".json")) {
      const reader = new FileReader();
      reader.onload = (e) => {
        try {
          const arr = JSON.parse(e.target.result);
          if (Array.isArray(arr)) {
            drawECGPreview(arr.slice(0, 4096));
          }
        } catch (err) { /* ignore */ }
      };
      reader.readAsText(file);
    }
  }

  function drawECGPreview(data) {
    const canvas = DOM.ecgPreview;
    canvas.classList.remove("hidden");
    const ctx = canvas.getContext("2d");
    const w = canvas.width = canvas.offsetWidth * 2;
    const h = canvas.height = canvas.offsetHeight * 2;
    ctx.clearRect(0, 0, w, h);

    const min = Math.min(...data);
    const max = Math.max(...data);
    const range = max - min || 1;
    const step = w / (data.length - 1);

    ctx.strokeStyle = "#00D4AA";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    data.forEach((v, i) => {
      const x = i * step;
      const y = h - ((v - min) / range) * (h * 0.8) - h * 0.1;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  DOM.btnPredict.addEventListener("click", async () => {
    DOM.btnPredict.disabled = true;
    DOM.btnPredict.innerHTML = '<span class="spinner"></span> Analyzing...';

    try {
      let body;
      let headers = {};

      // Check if we have text input
      const textVal = DOM.ecgTextInput.value.trim();
      if (textVal) {
        headers["Content-Type"] = "application/json";
        body = JSON.stringify({ signal: JSON.parse(textVal) });
      } else if (uploadedFile) {
        const formData = new FormData();
        formData.append("file", uploadedFile);
        body = formData;
      } else {
        showToast("No input provided", "warning");
        DOM.btnPredict.disabled = false;
        DOM.btnPredict.innerHTML = "Run Prediction";
        return;
      }

      const opts = { method: "POST", body };
      if (headers["Content-Type"]) opts.headers = headers;

      const res = await fetch("/api/predict", opts);
      const data = await res.json();

      if (data.error) {
        showToast(`Prediction error: ${data.error}`, "error");
      } else {
        showPrediction(data);
      }
    } catch (e) {
      showToast(`Prediction failed: ${e.message}`, "error");
    }

    DOM.btnPredict.disabled = false;
    DOM.btnPredict.innerHTML = "Run Prediction";
  });

  function showPrediction(data) {
    DOM.predictionEmpty.classList.add("hidden");
    DOM.predictionOutput.classList.remove("hidden");

    const confidence = data.confidence * 100;
    const circumference = 326.73; // 2 * PI * 52
    const offset = circumference - (confidence / 100) * circumference;
    DOM.gaugeFill.style.strokeDashoffset = offset;
    DOM.gaugeValue.textContent = `${confidence.toFixed(1)}%`;

    const classNames = { ARR: "Arrhythmia", CHF: "Congestive Heart Failure", NSR: "Normal Sinus Rhythm" };
    DOM.predictionClassName.textContent = classNames[data.predicted_class] || data.predicted_class;

    // Color the gauge based on class
    const classColors = { ARR: "#FF6B6B", CHF: "#FFD93D", NSR: "#00D4AA" };
    DOM.gaugeFill.style.stroke = classColors[data.predicted_class] || "#00D4AA";
    DOM.predictionClassName.style.color = classColors[data.predicted_class] || "#00D4AA";

    // Probability bars
    const probs = data.probabilities || {};
    DOM.barArr.style.width = `${(probs.ARR || 0) * 100}%`;
    DOM.barArrVal.textContent = `${((probs.ARR || 0) * 100).toFixed(1)}%`;
    DOM.barChf.style.width = `${(probs.CHF || 0) * 100}%`;
    DOM.barChfVal.textContent = `${((probs.CHF || 0) * 100).toFixed(1)}%`;
    DOM.barNsr.style.width = `${(probs.NSR || 0) * 100}%`;
    DOM.barNsrVal.textContent = `${((probs.NSR || 0) * 100).toFixed(1)}%`;

    // Draw preview if signal data available
    if (data.signal_preview) {
      drawECGPreview(data.signal_preview);
    }
  }

  // ---------- Init ----------
  initCharts();
  fetchStatus();
})();
