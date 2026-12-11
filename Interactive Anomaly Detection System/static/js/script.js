(() => {
  "use strict";

  const state = {
    datasetId: null,
    datasetMeta: null,
    lastResults: null,
    debounceTimer: null,
    activeRequestController: null,
  };

  const MAX_DISPLAY_ROWS = 250;

  // DOM Elements
  const statusBanner = document.getElementById("status-banner");
  const loadingIndicator = document.getElementById("loading-indicator");
  const loadingText = document.getElementById("loading-text");

  const csvFileInput = document.getElementById("csv-file-input");
  const uploadBtn = document.getElementById("upload-btn");
  const loadSyntheticBtn = document.getElementById("load-synthetic-btn");
  const loadRealBtn = document.getElementById("load-real-btn");
  const datasetSourceNote = document.getElementById("dataset-source-note");

  const datasetInfoSection = document.getElementById("dataset-info-section");
  const datasetMetaPills = document.getElementById("dataset-meta-pills");
  const previewTable = document.getElementById("preview-table");

  const controlsSection = document.getElementById("controls-section");
  const featureCheckboxes = document.getElementById("feature-checkboxes");
  const selectAllFeaturesBtn = document.getElementById("select-all-features");
  const clearAllFeaturesBtn = document.getElementById("clear-all-features");
  const xAxisSelect = document.getElementById("x-axis-select");
  const yAxisSelect = document.getElementById("y-axis-select");

  const contaminationSlider = document.getElementById("contamination-slider");
  const contaminationValue = document.getElementById("contamination-value");
  const estimatorsSlider = document.getElementById("estimators-slider");
  const estimatorsValue = document.getElementById("estimators-value");
  const runDetectionBtn = document.getElementById("run-detection-btn");
  const resetControlsBtn = document.getElementById("reset-controls-btn");

  const resultsSection = document.getElementById("results-section");
  const statTotal = document.getElementById("stat-total");
  const statNormal = document.getElementById("stat-normal");
  const statAnomalies = document.getElementById("stat-anomalies");
  const statPct = document.getElementById("stat-pct");
  const statTime = document.getElementById("stat-time");

  const filterAnomaliesCheckbox = document.getElementById("filter-anomalies-checkbox");
  const downloadCsvBtn = document.getElementById("download-csv-btn");
  const resultsTable = document.getElementById("results-table");
  const resultsTableNote = document.getElementById("results-table-note");

  function showAlert(message, type = "error") {
    statusBanner.textContent = message;
    statusBanner.className = `alert ${type === "success" ? "alert-success" : "alert-error"}`;
  }

  function clearAlert() {
    statusBanner.textContent = "";
    statusBanner.className = "alert hidden";
  }

  function setLoading(isLoading, message = "Running Isolation Forest...") {
    loadingText.textContent = message;
    loadingIndicator.classList.toggle("hidden", !isLoading);
  }

  function escapeHtml(value) {
    if (value === null || value === undefined) return "";
    return String(value)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function getSelectedFeatures() {
    return Array.from(featureCheckboxes.querySelectorAll('input[type="checkbox"]:checked')).map(
      (cb) => cb.value
    );
  }

  function populateDatasetUI(meta) {
    state.datasetId = meta.dataset_id;
    state.datasetMeta = meta;

    datasetSourceNote.textContent = `Active Dataset: ${meta.dataset_name} — ${meta.source_description}`;
    datasetInfoSection.classList.remove("hidden");
    controlsSection.classList.remove("disabled-section");

    const excludedNote =
      meta.excluded_columns.length > 0 ? meta.excluded_columns.join(", ") : "None";
    datasetMetaPills.innerHTML = `
      <span class="meta-pill"><strong>Records:</strong> ${meta.total_records.toLocaleString()}</span>
      <span class="meta-pill"><strong>Total Columns:</strong> ${meta.total_columns}</span>
      <span class="meta-pill"><strong>Numerical Features:</strong> ${meta.numerical_columns.length}</span>
      <span class="meta-pill"><strong>Total Missing Values:</strong> ${meta.total_missing_values}</span>
      <span class="meta-pill"><strong>Excluded Non-Numerical:</strong> ${escapeHtml(excludedNote)}</span>
    `;

    // Render Preview Table
    const cols = meta.all_columns;
    const thead = `<thead><tr>${cols.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}</tr></thead>`;
    const tbodyRows = meta.preview
      .map(
        (row) =>
          `<tr>${cols
            .map((c) => `<td>${row[c] === null ? "<em>NaN</em>" : escapeHtml(row[c])}</td>`)
            .join("")}</tr>`
      )
      .join("");
    previewTable.innerHTML = `${thead}<tbody>${tbodyRows}</tbody>`;

    // Render Numerical Feature Checkboxes
    featureCheckboxes.innerHTML = meta.numerical_columns
      .map(
        (col) => `
        <label class="feature-item">
          <input type="checkbox" value="${escapeHtml(col)}" checked />
          <span>${escapeHtml(col)}</span>
        </label>`
      )
      .join("");

    // Wire feature change listeners with debounce
    featureCheckboxes.querySelectorAll('input[type="checkbox"]').forEach((cb) => {
      cb.addEventListener("change", () => {
        syncAxisDropdowns();
        scheduleDetection();
      });
    });

    syncAxisDropdowns(true);
  }

  function syncAxisDropdowns(resetDefaults = false) {
    const selected = getSelectedFeatures();
    const pool = selected.length > 0 ? selected : (state.datasetMeta?.numerical_columns || []);
    const prevX = xAxisSelect.value;
    const prevY = yAxisSelect.value;

    const optionsHtml = pool
      .map((col) => `<option value="${escapeHtml(col)}">${escapeHtml(col)}</option>`)
      .join("");
    xAxisSelect.innerHTML = optionsHtml;
    yAxisSelect.innerHTML = optionsHtml;

    if (pool.length === 0) return;

    if (!resetDefaults && pool.includes(prevX)) {
      xAxisSelect.value = prevX;
    } else {
      xAxisSelect.value = pool[0];
    }

    if (!resetDefaults && pool.includes(prevY)) {
      yAxisSelect.value = prevY;
    } else {
      yAxisSelect.value = pool.length > 1 ? pool[1] : pool[0];
    }
  }

  async function loadExampleDataset(key) {
    clearAlert();
    setLoading(true, "Loading example dataset...");
    try {
      const response = await fetch(`/api/example/${encodeURIComponent(key)}`);
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "Failed to load example dataset.");
      }
      populateDatasetUI(data);
      await runDetection();
    } catch (err) {
      showAlert(err.message, "error");
    } finally {
      setLoading(false);
    }
  }

  async function uploadCsvFile() {
    clearAlert();
    const file = csvFileInput.files[0];
    if (!file) {
      showAlert("Please select a CSV file before clicking Upload.", "error");
      return;
    }

    const formData = new FormData();
    formData.append("file", file);

    setLoading(true, "Uploading and validating CSV dataset...");
    try {
      const response = await fetch("/api/upload", { method: "POST", body: formData });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "Failed to upload CSV.");
      }
      populateDatasetUI(data);
      await runDetection();
    } catch (err) {
      showAlert(err.message, "error");
    } finally {
      setLoading(false);
    }
  }

  function scheduleDetection() {
    if (!state.datasetId) return;
    if (state.debounceTimer) clearTimeout(state.debounceTimer);
    state.debounceTimer = setTimeout(() => {
      runDetection();
    }, 300);
  }

  async function runDetection() {
    if (!state.datasetId) {
      showAlert("Please upload or load a dataset first.", "error");
      return;
    }

    const features = getSelectedFeatures();
    if (features.length === 0) {
      showAlert("Please select at least 1 numerical feature for anomaly detection.", "error");
      return;
    }

    if (state.activeRequestController) {
      state.activeRequestController.abort();
    }
    state.activeRequestController = new AbortController();

    clearAlert();
    setLoading(true, "Running Isolation Forest...");

    try {
      const response = await fetch("/api/detect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: state.activeRequestController.signal,
        body: JSON.stringify({
          dataset_id: state.datasetId,
          features,
          contamination: parseFloat(contaminationSlider.value),
          n_estimators: parseInt(estimatorsSlider.value, 10),
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "Anomaly detection failed.");
      }

      state.lastResults = data;
      resultsSection.classList.remove("hidden");
      renderSummaryCards(data.summary);
      renderScatterPlot();
      renderHistogramPlot();
      renderDonutPlot();
      renderResultsTable();
      showAlert(
        `Isolation Forest completed in ${data.summary.execution_time_ms} ms — detected ${data.summary.anomaly_count} anomalies (${data.summary.anomaly_percentage}%).`,
        "success"
      );
    } catch (err) {
      if (err.name !== "AbortError") {
        showAlert(err.message, "error");
      }
    } finally {
      setLoading(false);
    }
  }

  function renderSummaryCards(summary) {
    statTotal.textContent = summary.total_points.toLocaleString();
    statNormal.textContent = summary.normal_count.toLocaleString();
    statAnomalies.textContent = summary.anomaly_count.toLocaleString();
    statPct.textContent = `${summary.anomaly_percentage}%`;
    statTime.textContent = `${summary.execution_time_ms} ms`;
  }

  function renderScatterPlot() {
    if (!state.lastResults || typeof Plotly === "undefined") return;

    const xCol = xAxisSelect.value;
    const yCol = yAxisSelect.value;
    const records = state.lastResults.records;

    const normal = records.filter((r) => r.label === 1);
    const anomalies = records.filter((r) => r.label === -1);

    const buildHoverText = (row) =>
      `Row ID: ${row.row_id}<br>` +
      `${xCol}: ${row.features[xCol]}<br>` +
      `${yCol}: ${row.features[yCol]}<br>` +
      `Anomaly Score: ${row.anomaly_score}<br>` +
      `Status: ${row.status} (${row.label})`;

    const normalTrace = {
      x: normal.map((r) => r.features[xCol]),
      y: normal.map((r) => r.features[yCol]),
      text: normal.map(buildHoverText),
      hoverinfo: "text",
      mode: "markers",
      type: "scatter",
      name: `Normal (1) — ${normal.length}`,
      marker: { color: "#2563eb", size: 7, opacity: 0.72 },
    };

    const anomalyTrace = {
      x: anomalies.map((r) => r.features[xCol]),
      y: anomalies.map((r) => r.features[yCol]),
      text: anomalies.map(buildHoverText),
      hoverinfo: "text",
      mode: "markers",
      type: "scatter",
      name: `Anomaly (-1) — ${anomalies.length}`,
      marker: { color: "#dc2626", size: 10, symbol: "diamond", line: { color: "#7f1d1d", width: 1 } },
    };

    const layout = {
      title: `Anomaly Scatter Plot (${xCol} vs. ${yCol})`,
      xaxis: { title: xCol, zeroline: false },
      yaxis: { title: yCol, zeroline: false },
      hovermode: "closest",
      margin: { t: 48, r: 20, b: 50, l: 60 },
      legend: { orientation: "h", y: 1.12, x: 0 },
    };

    Plotly.newPlot("scatter-plot", [normalTrace, anomalyTrace], layout, { responsive: true });
  }

  function renderHistogramPlot() {
    if (!state.lastResults || typeof Plotly === "undefined") return;

    const records = state.lastResults.records;
    const normalScores = records.filter((r) => r.label === 1).map((r) => r.anomaly_score);
    const anomalyScores = records.filter((r) => r.label === -1).map((r) => r.anomaly_score);

    const traces = [
      {
        x: normalScores,
        type: "histogram",
        name: "Normal (1)",
        opacity: 0.72,
        marker: { color: "#2563eb" },
        nbinsx: 30,
      },
      {
        x: anomalyScores,
        type: "histogram",
        name: "Anomaly (-1)",
        opacity: 0.85,
        marker: { color: "#dc2626" },
        nbinsx: 20,
      },
    ];

    const layout = {
      title: "Anomaly Score Distribution (Higher = More Anomalous)",
      barmode: "overlay",
      xaxis: { title: "Anomaly Score (-decision_function)" },
      yaxis: { title: "Observation Count" },
      margin: { t: 48, r: 20, b: 50, l: 55 },
      legend: { orientation: "h", y: 1.12, x: 0 },
      shapes: [
        {
          type: "line",
          x0: 0,
          x1: 0,
          y0: 0,
          y1: 1,
          yref: "paper",
          line: { color: "#0f172a", width: 2, dash: "dash" },
        },
      ],
    };

    Plotly.newPlot("histogram-plot", traces, layout, { responsive: true });
  }

  function renderDonutPlot() {
    if (!state.lastResults || typeof Plotly === "undefined") return;

    const { normal_count, anomaly_count } = state.lastResults.summary;
    const data = [
      {
        values: [normal_count, anomaly_count],
        labels: ["Normal (1)", "Anomaly (-1)"],
        type: "pie",
        hole: 0.56,
        marker: { colors: ["#2563eb", "#dc2626"] },
        textinfo: "label+percent",
      },
    ];

    const layout = {
      title: "Detection Summary Proportion",
      margin: { t: 48, r: 20, b: 30, l: 20 },
      showlegend: true,
      legend: { orientation: "h", y: -0.05, x: 0.2 },
    };

    Plotly.newPlot("donut-plot", data, layout, { responsive: true });
  }

  function renderResultsTable() {
    if (!state.lastResults) return;

    const features = state.lastResults.summary.selected_features;
    const onlyAnomalies = filterAnomaliesCheckbox.checked;
    const filtered = onlyAnomalies
      ? state.lastResults.records.filter((r) => r.label === -1)
      : state.lastResults.records;

    const displayRows = filtered.slice(0, MAX_DISPLAY_ROWS);
    resultsTableNote.textContent =
      filtered.length > MAX_DISPLAY_ROWS
        ? `Showing first ${MAX_DISPLAY_ROWS} of ${filtered.length.toLocaleString()} matching rows. Download CSV for the complete dataset.`
        : `Showing all ${filtered.length.toLocaleString()} matching rows.`;

    const headerCols = ["Row ID", ...features, "Anomaly Score", "Status"];
    const thead = `<thead><tr>${headerCols.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}</tr></thead>`;

    const tbody = displayRows
      .map((row) => {
        const badgeClass = row.label === -1 ? "status-anomaly" : "status-normal";
        const featureCells = features.map((f) => `<td>${escapeHtml(row.features[f])}</td>`).join("");
        return `
          <tr>
            <td><strong>${escapeHtml(row.row_id)}</strong></td>
            ${featureCells}
            <td>${row.anomaly_score}</td>
            <td><span class="status-badge ${badgeClass}">${row.status} (${row.label})</span></td>
          </tr>`;
      })
      .join("");

    resultsTable.innerHTML = `${thead}<tbody>${tbody}</tbody>`;
  }

  function downloadResultsCsv() {
    if (!state.lastResults) return;
    const features = state.lastResults.summary.selected_features;
    const header = ["row_id", ...features, "anomaly_score", "label", "status"];

    const csvEscape = (val) => {
      const str = String(val ?? "");
      return /[",\n]/.test(str) ? `"${str.replaceAll('"', '""')}"` : str;
    };

    const lines = [header.map(csvEscape).join(",")];
    for (const row of state.lastResults.records) {
      const values = [
        row.row_id,
        ...features.map((f) => row.features[f]),
        row.anomaly_score,
        row.label,
        row.status,
      ];
      lines.push(values.map(csvEscape).join(","));
    }

    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "isolation_forest_results.csv";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }

  function resetControls() {
    contaminationSlider.value = "0.05";
    contaminationValue.textContent = "0.05";
    estimatorsSlider.value = "100";
    estimatorsValue.textContent = "100";
    filterAnomaliesCheckbox.checked = false;

    featureCheckboxes.querySelectorAll('input[type="checkbox"]').forEach((cb) => {
      cb.checked = true;
    });
    syncAxisDropdowns(true);

    if (state.datasetId) {
      runDetection();
    }
  }

  // Event Listeners
  uploadBtn.addEventListener("click", uploadCsvFile);
  loadSyntheticBtn.addEventListener("click", () => loadExampleDataset("synthetic"));
  loadRealBtn.addEventListener("click", () => loadExampleDataset("real_world"));

  selectAllFeaturesBtn.addEventListener("click", () => {
    featureCheckboxes.querySelectorAll('input[type="checkbox"]').forEach((cb) => {
      cb.checked = true;
    });
    syncAxisDropdowns();
    scheduleDetection();
  });

  clearAllFeaturesBtn.addEventListener("click", () => {
    featureCheckboxes.querySelectorAll('input[type="checkbox"]').forEach((cb) => {
      cb.checked = false;
    });
    syncAxisDropdowns();
  });

  // Changing axes updates scatter plot client-side only (no model retraining)
  xAxisSelect.addEventListener("change", renderScatterPlot);
  yAxisSelect.addEventListener("change", renderScatterPlot);

  contaminationSlider.addEventListener("input", () => {
    contaminationValue.textContent = Number(contaminationSlider.value).toFixed(2);
    scheduleDetection();
  });

  estimatorsSlider.addEventListener("input", () => {
    estimatorsValue.textContent = estimatorsSlider.value;
    scheduleDetection();
  });

  runDetectionBtn.addEventListener("click", runDetection);
  resetControlsBtn.addEventListener("click", resetControls);
  filterAnomaliesCheckbox.addEventListener("change", renderResultsTable);
  downloadCsvBtn.addEventListener("click", downloadResultsCsv);
})();
