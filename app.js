const API_BASE = ""; // same-origin: FastAPI serves this file too

let OPTIONS = null;
const priorOrganisms = [];   // {genus, days_ago}
const priorAntibiotics = []; // {drug_name, days_ago}
const selectedCandidates = new Set();

// ---------------------------------------------------------------- Tabs
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// ---------------------------------------------------------------- Init
async function init() {
  const res = await fetch(`${API_BASE}/api/options`);
  OPTIONS = await res.json();

  fillDatalist("organism-list", OPTIONS.organisms);
  fillSelect("culture_description", OPTIONS.culture_descriptions);
  fillSelect("ordering_mode", OPTIONS.ordering_modes);
  fillSelect("age_bucket", OPTIONS.age_buckets);
  fillSelect("gender", OPTIONS.genders, false, GENDER_LABELS);

  fillSelect("prior-organism-genus", OPTIONS.organism_genus_history_options);
  fillSelect("prior-antibiotic-name", OPTIONS.antibiotic_history_options, true);

  buildCandidateGrid(OPTIONS.antibiotics);
  loadModelPerformance();
}

function fillDatalist(id, values) {
  const el = document.getElementById(id);
  el.innerHTML = values.map(v => `<option value="${escapeHtml(v)}"></option>`).join("");
}

// Display-only label overrides. The VALUE sent to the backend (and used to
// look up category_maps) is unchanged — only what the user sees is remapped.
const GENDER_LABELS = { "0": "Female", "1": "Male", "Null": "Unknown" };

function defaultLabel(v) {
  // Every dropdown sourced from category_maps can contain a "Null" bucket
  // (missing/not-recorded in the training data) — show it as "Unknown".
  return v === "Null" ? "Unknown" : v;
}

function fillSelect(id, values, titleCase = false, labelOverrides = null) {
  const el = document.getElementById(id);
  el.innerHTML = values
    .map(v => {
      const label = labelOverrides && v in labelOverrides
        ? labelOverrides[v]
        : defaultLabel(titleCase ? toTitle(v) : v);
      return `<option value="${escapeHtml(v)}">${escapeHtml(label)}</option>`;
    })
    .join("");
}

function toTitle(s) {
  return s.replace(/\b\w/g, c => c.toUpperCase());
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[c]));
}

// ---------------------------------------------------------------- Candidate grid
function buildCandidateGrid(antibiotics) {
  const grid = document.getElementById("candidate-grid");
  grid.innerHTML = antibiotics.map((a, i) => `
    <label class="candidate-item">
      <input type="checkbox" data-drug="${escapeHtml(a)}" id="cand-${i}" />
      ${escapeHtml(a)}
    </label>
  `).join("");

  grid.querySelectorAll("input[type=checkbox]").forEach(cb => {
    cb.addEventListener("change", () => {
      if (cb.checked) selectedCandidates.add(cb.dataset.drug);
      else selectedCandidates.delete(cb.dataset.drug);
    });
  });
}

document.getElementById("select-all-candidates").addEventListener("click", () => {
  document.querySelectorAll("#candidate-grid input[type=checkbox]").forEach(cb => {
    cb.checked = true;
    selectedCandidates.add(cb.dataset.drug);
  });
});

document.getElementById("clear-candidates").addEventListener("click", () => {
  document.querySelectorAll("#candidate-grid input[type=checkbox]").forEach(cb => cb.checked = false);
  selectedCandidates.clear();
});

// ---------------------------------------------------------------- Prior organism chips
document.getElementById("add-prior-organism").addEventListener("click", () => {
  const genus = document.getElementById("prior-organism-genus").value;
  const days = parseFloat(document.getElementById("prior-organism-days").value);
  if (!genus || isNaN(days) || days < 0) return;
  priorOrganisms.push({ genus, days_ago: days });
  renderChips("prior-organism-list", priorOrganisms, e => `${e.genus} · ${e.days_ago}d ago`, priorOrganisms);
  document.getElementById("prior-organism-days").value = "";
});

document.getElementById("add-prior-antibiotic").addEventListener("click", () => {
  const drug = document.getElementById("prior-antibiotic-name").value;
  const days = parseFloat(document.getElementById("prior-antibiotic-days").value);
  if (!drug || isNaN(days) || days < 0) return;
  priorAntibiotics.push({ drug_name: drug, days_ago: days });
  renderChips("prior-antibiotic-list", priorAntibiotics, e => `${toTitle(e.drug_name)} · ${e.days_ago}d ago`, priorAntibiotics);
  document.getElementById("prior-antibiotic-days").value = "";
});

function renderChips(listId, arr, labelFn) {
  const ul = document.getElementById(listId);
  ul.innerHTML = arr.map((e, i) => `
    <li class="chip">
      ${escapeHtml(labelFn(e))}
      <button data-idx="${i}" data-list="${listId}" aria-label="Remove">×</button>
    </li>
  `).join("");

  ul.querySelectorAll("button").forEach(btn => {
    btn.addEventListener("click", () => {
      const idx = parseInt(btn.dataset.idx, 10);
      arr.splice(idx, 1);
      renderChips(listId, arr, labelFn);
    });
  });
}

// ---------------------------------------------------------------- Run prediction
document.getElementById("run-prediction").addEventListener("click", async () => {
  const errEl = document.getElementById("form-error");
  errEl.style.display = "none";

  const organism = document.getElementById("organism").value.trim();
  const culture_description = document.getElementById("culture_description").value;
  const ordering_mode = document.getElementById("ordering_mode").value;
  const age_bucket = document.getElementById("age_bucket").value;
  const gender = document.getElementById("gender").value;

  if (!organism) {
    showError("Please enter the infecting organism.");
    return;
  }
  if (selectedCandidates.size === 0) {
    showError("Select at least one candidate antibiotic.");
    return;
  }

  const payload = {
    organism,
    culture_description,
    ordering_mode,
    age_bucket,
    gender,
    prior_organisms: priorOrganisms,
    prior_antibiotics: priorAntibiotics,
    candidate_antibiotics: Array.from(selectedCandidates),
  };

  const runBtn = document.getElementById("run-prediction");
  runBtn.disabled = true;
  runBtn.textContent = "Running model…";

  try {
    const res = await fetch(`${API_BASE}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Request failed (${res.status})`);
    }
    const data = await res.json();
    renderResults(data);
  } catch (e) {
    showError(e.message || "Something went wrong calling the model.");
  } finally {
    runBtn.disabled = false;
    runBtn.textContent = "Rank Candidate Antibiotics";
  }
});

function showError(msg) {
  const errEl = document.getElementById("form-error");
  errEl.textContent = msg;
  errEl.style.display = "block";
}

function renderResults(data) {
  document.getElementById("results-placeholder").style.display = "none";

  const warnBox = document.getElementById("results-warnings");
  if (data.warnings && data.warnings.length) {
    warnBox.style.display = "block";
    warnBox.innerHTML = `<strong>Notes on your inputs:</strong><ul>${
      data.warnings.map(w => `<li>${escapeHtml(w)}</li>`).join("")
    }</ul>`;
  } else {
    warnBox.style.display = "none";
  }

  const listEl = document.getElementById("results-list");
  listEl.innerHTML = data.results.map(r => {
    const pct = (r.probability_susceptible * 100).toFixed(1);
    const tier = r.probability_susceptible >= 0.7 ? "high" : r.probability_susceptible >= 0.4 ? "mid" : "low";
    return `
      <div class="result-row ${tier}">
        <div class="result-top">
          <span><span class="result-rank">#${r.rank}</span><span class="result-name">${escapeHtml(r.antibiotic)}</span></span>
          <span class="result-prob">${pct}%</span>
        </div>
        <div class="bar-track"><div class="bar-fill ${tier}" style="width:${pct}%"></div></div>
      </div>
    `;
  }).join("");
}

// ---------------------------------------------------------------- Model performance
async function loadModelPerformance() {
  const res = await fetch(`${API_BASE}/api/model-performance`);
  const perf = await res.json();

  const cells = [
    ["Test AUROC", perf.test.auroc],
    ["Test AUPRC", perf.test.auprc],
    ["Test Accuracy", perf.test.accuracy],
    ["Brier Score", perf.test.brier_score],
    ["Precision@1", perf.ranking_at_k_test.precision_at_1],
    ["Precision@3", perf.ranking_at_k_test.precision_at_3],
    ["Precision@5", perf.ranking_at_k_test.precision_at_5],
    ["Val AUROC", perf.validation.auroc],
  ];

  document.getElementById("perf-grid").innerHTML = cells.map(([label, val]) => `
    <div class="perf-cell">
      <div class="perf-value">${val.toFixed(4)}</div>
      <div class="perf-label">${escapeHtml(label)}</div>
    </div>
  `).join("");

  document.getElementById("perf-note").textContent = perf.note;
}

init();
