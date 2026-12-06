const state = {
  page: 1,
  pageSize: 10,
  totalPages: 1,
  filters: {
    severity: "",
    category: "",
    risk_category: "",
    date: "",
  },
  charts: {
    severity: null,
    category: null,
    trend: null,
  },
};

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function buildFilterQuery(extraParams = {}) {
  const params = new URLSearchParams();
  Object.entries(state.filters).forEach(([k, v]) => {
    if (v) params.set(k, v);
  });
  Object.entries(extraParams).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== "") params.set(k, String(v));
  });
  return params.toString();
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.message || data.detail?.message || `HTTP ${response.status}`);
  }
  return data;
}

async function loadHealth() {
  const pill = document.getElementById("health-pill");
  try {
    const data = await fetchJson("/api/v1/health");
    pill.textContent = `API ${data.status.toUpperCase()} (${data.policy_rules_loaded} rules)`;
    pill.className = `health-pill ${data.status === "healthy" ? "health-ok" : "health-bad"}`;
  } catch (err) {
    pill.textContent = "API UNREACHABLE";
    pill.className = "health-pill health-bad";
  }
}

function renderKPIs(summary) {
  document.getElementById("kpi-total").textContent = summary.total_calls_processed;
  document.getElementById("kpi-simulated").textContent = `Simulated: ${summary.simulated_calls}`;
  document.getElementById("kpi-analyzed").textContent = summary.completed_calls;
  document.getElementById("kpi-failures").textContent = `Failures: ${summary.processing_failures}`;
  document.getElementById("kpi-violations").textContent = summary.total_violations;
  document.getElementById("kpi-pii").textContent =
    `PII Incidents: ${summary.pii_exposure_incidents.total} (${summary.pii_exposure_incidents.confirmed} confirmed)`;
  document.getElementById("kpi-critical").textContent = summary.critical_incidents;
  document.getElementById("kpi-avg-risk").textContent = `Avg Risk: ${summary.average_risk_score}`;
  document.getElementById("kpi-compliance").textContent = `${summary.compliance_percentage}%`;
}

function renderCharts(summary) {
  const sevCtx = document.getElementById("severity-chart").getContext("2d");
  const catCtx = document.getElementById("category-chart").getContext("2d");
  const trendCtx = document.getElementById("trend-chart").getContext("2d");

  if (state.charts.severity) state.charts.severity.destroy();
  if (state.charts.category) state.charts.category.destroy();
  if (state.charts.trend) state.charts.trend.destroy();

  const sev = summary.violations_by_severity || {};
  state.charts.severity = new Chart(sevCtx, {
    type: "doughnut",
    data: {
      labels: ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
      datasets: [
        {
          data: [sev.CRITICAL || 0, sev.HIGH || 0, sev.MEDIUM || 0, sev.LOW || 0],
          backgroundColor: ["#dc2626", "#ea580c", "#d97706", "#16a34a"],
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: "bottom" } },
    },
  });

  const cats = summary.violations_by_category || {};
  const catLabels = Object.keys(cats);
  const catValues = Object.values(cats);
  state.charts.category = new Chart(catCtx, {
    type: "bar",
    data: {
      labels: catLabels.length ? catLabels.map((l) => l.replace(/_/g, " ")) : ["No Violations"],
      datasets: [
        {
          label: "Violations",
          data: catValues.length ? catValues : [0],
          backgroundColor: "#2563eb",
          borderRadius: 5,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { beginAtZero: true, ticks: { precision: 0 } } },
    },
  });

  const daily = summary.daily_compliance_summaries || [];
  state.charts.trend = new Chart(trendCtx, {
    type: "line",
    data: {
      labels: daily.length ? daily.map((d) => d.date) : ["No Data"],
      datasets: [
        {
          label: "Compliance %",
          data: daily.length ? daily.map((d) => d.compliance_percentage) : [0],
          borderColor: "#16a34a",
          backgroundColor: "rgba(22, 163, 74, 0.12)",
          fill: true,
          tension: 0.25,
        },
        {
          label: "Avg Risk Score",
          data: daily.length ? daily.map((d) => d.avg_risk_score) : [0],
          borderColor: "#dc2626",
          backgroundColor: "rgba(220, 38, 38, 0.08)",
          tension: 0.25,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: { y: { min: 0, max: 100 } },
      plugins: { legend: { position: "bottom" } },
    },
  });
}

function renderConversationsTable(pageData) {
  const tbody = document.getElementById("conversations-tbody");
  state.totalPages = pageData.total_pages || 1;
  document.getElementById("page-indicator").textContent =
    `Page ${pageData.page} of ${state.totalPages} (${pageData.total} total)`;

  document.getElementById("prev-page-btn").disabled = pageData.page <= 1;
  document.getElementById("next-page-btn").disabled = pageData.page >= state.totalPages;

  if (!pageData.items || pageData.items.length === 0) {
    tbody.innerHTML = '<tr><td colspan="8" class="empty-cell">No conversations match the current filters.</td></tr>';
    return;
  }

  tbody.innerHTML = pageData.items
    .map((item) => {
      const simTag = item.is_simulated ? '<span class="badge badge-sim">SIM</span>' : "";
      return `
        <tr data-conv-id="${escapeHtml(item.conversation_id)}">
          <td class="mono">${escapeHtml(item.conversation_id.slice(0, 13))}... ${simTag}</td>
          <td><strong>${escapeHtml(item.domain)}</strong><br><span class="card-subtitle">${escapeHtml(item.agent_id)}</span></td>
          <td><strong>${escapeHtml(item.risk_score)}</strong> / 100</td>
          <td><span class="badge badge-${escapeHtml(item.risk_category)}">${escapeHtml(item.risk_category)}</span></td>
          <td>${escapeHtml(item.violation_count)}</td>
          <td>${escapeHtml(item.pii_confirmed_count)} conf / ${escapeHtml(item.pii_candidate_count)} cand</td>
          <td><span class="badge badge-${escapeHtml(item.processing_status)}">${escapeHtml(item.processing_status)}</span></td>
          <td><button type="button" class="btn btn-secondary btn-sm inspect-btn">Inspect</button></td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("tr[data-conv-id]").forEach((row) => {
    row.addEventListener("click", () => loadConversationReport(row.dataset.convId));
  });
}

async function loadConversationReport(conversationId) {
  const detailSection = document.getElementById("detail-section");
  detailSection.classList.remove("hidden");
  document.getElementById("detail-subtitle").textContent = `Loading audit report for ${conversationId}...`;

  try {
    const report = await fetchJson(`/api/v1/conversations/${encodeURIComponent(conversationId)}/report`);
    document.getElementById("detail-sim-badge").style.display = report.is_simulated ? "inline-block" : "none";
    document.getElementById("detail-subtitle").textContent =
      `ID: ${report.conversation_id} | Domain: ${report.domain} | Agent: ${report.agent_id} | Status: ${report.processing_status}`;

    const transcriptEl = document.getElementById("detail-transcript");
    transcriptEl.innerHTML = report.sanitized_turns
      .map(
        (t) => `
        <div class="turn-item turn-${escapeHtml(t.speaker)}">
          <strong>${escapeHtml(t.speaker.toUpperCase())} (Turn ${escapeHtml(t.turn_index)}):</strong>
          <div>${escapeHtml(t.text)}</div>
        </div>
      `
      )
      .join("");

    const ra = report.risk_assessment;
    const comps = ra.breakdown?.components || {};
    const ml = ra.breakdown?.ml_advisor || {};
    document.getElementById("detail-risk-box").innerHTML = `
      <div class="risk-kv"><span>Final Score</span><strong>${escapeHtml(ra.risk_score)} / 100 (${escapeHtml(ra.risk_category)})</strong></div>
      <div class="risk-kv"><span>Base Violations</span><span>+${escapeHtml(comps.base_violation_score ?? 0)}</span></div>
      <div class="risk-kv"><span>Repeat Violations</span><span>+${escapeHtml(comps.repeat_violation_score ?? 0)}</span></div>
      <div class="risk-kv"><span>Category Breadth Bonus</span><span>+${escapeHtml(comps.multi_category_breadth_bonus ?? 0)}</span></div>
      <div class="risk-kv"><span>PII Exposure</span><span>+${escapeHtml((comps.pii_confirmed_score ?? 0) + (comps.pii_candidate_score ?? 0))}</span></div>
      <div class="risk-kv"><span>ML Advisory Signal (uncalibrated)</span><span>${escapeHtml(ml.advisory_score ?? 0)} (+${escapeHtml(comps.ml_advisory_bonus ?? 0)} bonus)</span></div>
      <p class="card-subtitle mt-16">${escapeHtml(ra.breakdown?.note || "")}</p>
    `;

    const piiEl = document.getElementById("detail-pii-list");
    piiEl.innerHTML = report.pii_detections.length
      ? report.pii_detections
          .map(
            (p) => `
          <div class="stack-card">
            <strong>${escapeHtml(p.entity_type)} (${escapeHtml(p.subtype)})</strong> —
            <span class="badge badge-${p.confidence_status === "CONFIRMED" ? "HIGH" : "MEDIUM"}">${escapeHtml(p.confidence_status)}</span>
            <div class="mono">Masked: ${escapeHtml(p.masked_value)} | Turn ${escapeHtml(p.turn_index)}</div>
          </div>
        `
          )
          .join("")
      : '<div class="stack-card">No PII patterns detected.</div>';

    const violEl = document.getElementById("detail-violations-list");
    violEl.innerHTML = report.violations.length
      ? report.violations
          .map(
            (v) => `
          <div class="stack-card">
            <div>
              <span class="badge badge-${escapeHtml(v.severity)}">${escapeHtml(v.severity)}</span>
              <strong>${escapeHtml(v.rule_id)}: ${escapeHtml(v.rule_name)}</strong>
            </div>
            <div>${escapeHtml(v.explanation)}</div>
            <div class="card-subtitle">Evidence: ${escapeHtml(v.evidence_span)}</div>
          </div>
        `
          )
          .join("")
      : '<div class="stack-card">No policy violations detected.</div>';

    const invEl = document.getElementById("detail-invariants-list");
    const checks = report.invariant_verification?.checks || [];
    invEl.innerHTML = checks
      .map(
        (c) => `
        <div class="inv-pill ${c.passed ? "inv-pass" : "inv-fail"}">
          <strong>${escapeHtml(c.invariant_id)}</strong>: ${c.passed ? "PASS" : "FAIL"} — ${escapeHtml(c.name)}
        </div>
      `
      )
      .join("");

    const auditEl = document.getElementById("detail-audit-list");
    auditEl.innerHTML = report.audit_history
      .map(
        (a) => `
        <div class="stack-card">
          <strong>${escapeHtml(a.event_type)}</strong> <span class="card-subtitle">(${escapeHtml(a.actor)})</span>
          <div class="mono">${escapeHtml(a.timestamp)}</div>
        </div>
      `
      )
      .join("");

    detailSection.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    document.getElementById("detail-subtitle").textContent = `Error loading report: ${err.message}`;
  }
}

async function refreshDashboard() {
  const summaryQuery = buildFilterQuery();
  const convQuery = buildFilterQuery({ page: state.page, page_size: state.pageSize });

  const [summary, conversations] = await Promise.all([
    fetchJson(`/api/v1/dashboard/summary${summaryQuery ? "?" + summaryQuery : ""}`),
    fetchJson(`/api/v1/conversations${convQuery ? "?" + convQuery : ""}`),
  ]);

  renderKPIs(summary);
  renderCharts(summary);
  renderConversationsTable(conversations);
}

function setupEventListeners() {
  document.getElementById("apply-filters-btn").addEventListener("click", () => {
    state.page = 1;
    state.filters.severity = document.getElementById("filter-severity").value;
    state.filters.category = document.getElementById("filter-category").value;
    state.filters.risk_category = document.getElementById("filter-risk").value;
    state.filters.date = document.getElementById("filter-date").value;
    refreshDashboard();
  });

  document.getElementById("reset-filters-btn").addEventListener("click", () => {
    state.page = 1;
    state.filters = { severity: "", category: "", risk_category: "", date: "" };
    document.getElementById("filter-severity").value = "";
    document.getElementById("filter-category").value = "";
    document.getElementById("filter-risk").value = "";
    document.getElementById("filter-date").value = "";
    refreshDashboard();
  });

  document.getElementById("prev-page-btn").addEventListener("click", () => {
    if (state.page > 1) {
      state.page -= 1;
      refreshDashboard();
    }
  });

  document.getElementById("next-page-btn").addEventListener("click", () => {
    if (state.page < state.totalPages) {
      state.page += 1;
      refreshDashboard();
    }
  });

  document.getElementById("close-detail-btn").addEventListener("click", () => {
    document.getElementById("detail-section").classList.add("hidden");
  });

  const modal = document.getElementById("ingest-modal");
  document.getElementById("open-ingest-btn").addEventListener("click", () => {
    document.getElementById("input-idempotency").value = `live-demo-${Date.now()}`;
    document.getElementById("ingest-feedback").classList.add("hidden");
    modal.classList.remove("hidden");
  });
  document.getElementById("close-ingest-btn").addEventListener("click", () => {
    modal.classList.add("hidden");
  });

  document.getElementById("ingest-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const feedback = document.getElementById("ingest-feedback");
    feedback.classList.add("hidden");

    const payload = {
      idempotency_key: document.getElementById("input-idempotency").value.trim(),
      agent_id: document.getElementById("input-agent-id").value.trim(),
      domain: document.getElementById("input-domain").value,
      is_simulated: true,
      transcript: document.getElementById("input-transcript").value,
    };

    try {
      const res = await fetchJson("/api/v1/conversations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      feedback.textContent = `Audited ${res.conversation_id}: Risk ${res.risk_score} (${res.risk_category}), ${res.violation_count} violation(s).`;
      feedback.className = "feedback feedback-ok";
      await refreshDashboard();
      await loadConversationReport(res.conversation_id);
    } catch (err) {
      feedback.textContent = `Submission error: ${err.message}`;
      feedback.className = "feedback feedback-err";
    }
  });
}

document.addEventListener("DOMContentLoaded", async () => {
  setupEventListeners();
  await loadHealth();
  await refreshDashboard();
});
