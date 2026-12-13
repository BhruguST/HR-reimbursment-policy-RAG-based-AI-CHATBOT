/* HR Policy Assistant (a Galent product) — Frontend Controller */
const state = {
  sessionId: "web-" + Math.random().toString(36).slice(2, 10),
  activeDomain: "reimbursement",
  activeVersion: "1.0",
  selectedFile: null,
  showCostBadge: true,
  sessionDirectInr: 0,
  sessionAllInInr: 0,
};

const $ = (id) => document.getElementById(id);

function setEmblemBusy(busy) {
  $("bgStage").classList.toggle("active", busy);
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/* ==================== TOP TABS (Chat | Admin) ==================== */
document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
    btn.classList.add("active");
    const tab = btn.dataset.tab;
    $("view-" + tab).classList.add("active");
    if (tab === "admin") {
      loadAdminStatus();
      const activeSub = document.querySelector(".sub-tab.active")?.dataset.subtab;
      if (activeSub === "analytics" || activeSub === "livechat") loadAnalytics();
      if (activeSub === "rules") loadRulesEditor(state.activeDomain, state.activeVersion);
    }
  });
});

/* ==================== ADMIN SUB-TABS ==================== */
document.querySelectorAll(".sub-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".sub-tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".subview").forEach((v) => v.classList.remove("active"));
    btn.classList.add("active");
    const sub = btn.dataset.subtab;
    $("subview-" + sub).classList.add("active");
    if (sub === "upload") loadAdminStatus();
    if (sub === "rules") loadRulesEditor(state.activeDomain, state.activeVersion);
    if (sub === "analytics" || sub === "livechat") loadAnalytics();
  });
});

/* ==================== CHAT ==================== */
const INITIAL_BOT_PROMPT =
  "Welcome to **HR Policy Assistant**! Please ask queries regarding **expense reimbursement only** — I'm happy to help with hotel caps, meal allowances, travel rules, claim deadlines, or approvals.";

function appendInitialPrompt() {
  const el = document.createElement("div");
  el.className = "msg msg-bot";
  el.innerHTML = `<div class="msg-body">${formatMarkdown(INITIAL_BOT_PROMPT)}</div>`;
  $("chatMessages").appendChild(el);
}

function resetSession() {
  state.sessionId = "web-" + Math.random().toString(36).slice(2, 10);
  state.sessionDirectInr = 0;
  state.sessionAllInInr = 0;
  $("chatMessages").innerHTML = "";
  appendInitialPrompt();
  $("chatInput").focus();
}

function appendUserMsg(text) {
  const el = document.createElement("div");
  el.className = "msg msg-user";
  el.textContent = text;
  $("chatMessages").appendChild(el);
  $("chatMessages").scrollTop = $("chatMessages").scrollHeight;
}

function formatInline(str) {
  const codeSlots = [];
  let s = escapeHtml(str);
  // Protect inline code spans first
  s = s.replace(/`([^`]+)`/g, (_, code) => {
    const idx = codeSlots.length;
    codeSlots.push(`<code>${code}</code>`);
    return `\u0000CODE${idx}\u0000`;
  });
  // Allow safe <br> line breaks emitted by LLMs (e.g. inside Markdown table cells)
  s = s.replace(/&lt;br\s*\/?&gt;/gi, "<br>");
  // Bold and italic
  s = s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/(^|[^*])\*([^*\n]+?)\*(?!\*)/g, "$1<em>$2</em>");
  // Restore code spans
  s = s.replace(/\u0000CODE(\d+)\u0000/g, (_, i) => codeSlots[Number(i)]);
  return s;
}

function splitTableRow(line) {
  let trimmed = line.trim();
  if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
  if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
  return trimmed.split("|").map((cell) => cell.trim());
}

function isTableSeparator(line) {
  const t = line.trim();
  return /^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$/.test(t);
}

function formatMarkdown(str) {
  const lines = String(str ?? "").replace(/\r\n?/g, "\n").split("\n");
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    // Markdown pipe table (header + separator + 1+ rows)
    if (
      line.includes("|") &&
      i + 1 < lines.length &&
      isTableSeparator(lines[i + 1])
    ) {
      const headers = splitTableRow(line);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
        rows.push(splitTableRow(lines[i]));
        i++;
      }
      const thead = `<thead><tr>${headers.map((h) => `<th>${formatInline(h)}</th>`).join("")}</tr></thead>`;
      const tbody = rows.length
        ? `<tbody>${rows
            .map(
              (r) =>
                `<tr>${headers
                  .map((_, ci) => `<td>${formatInline(r[ci] ?? "")}</td>`)
                  .join("")}</tr>`
            )
            .join("")}</tbody>`
        : "";
      out.push(`<div class="md-table-wrap"><table class="md-table">${thead}${tbody}</table></div>`);
      continue;
    }

    // Horizontal rule
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
      out.push(`<hr class="md-hr" />`);
      i++;
      continue;
    }

    // Headings (# .. ####)
    const hm = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (hm) {
      const lvl = hm[1].length <= 2 ? "h3" : "h4";
      out.push(`<${lvl} class="md-h">${formatInline(hm[2])}</${lvl}>`);
      i++;
      continue;
    }

    // Unordered list (-, *, •)
    if (/^[-*•]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
        items.push(`<li>${formatInline(lines[i].trim().replace(/^[-*•]\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ul class="md-list">${items.join("")}</ul>`);
      continue;
    }

    // Ordered list (1. 2. ...)
    if (/^\d+[.)]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^\d+[.)]\s+/.test(lines[i].trim())) {
        items.push(`<li>${formatInline(lines[i].trim().replace(/^\d+[.)]\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ol class="md-list">${items.join("")}</ol>`);
      continue;
    }

    // Normal paragraph (stops before blank line, table, heading, hr, or list)
    const para = [];
    while (i < lines.length) {
      const cur = lines[i];
      const curT = cur.trim();
      if (!curT) break;
      if (
        (cur.includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1])) ||
        /^(#{1,4})\s+/.test(curT) ||
        /^(-{3,}|\*{3,}|_{3,})$/.test(curT) ||
        /^[-*•]\s+/.test(curT) ||
        /^\d+[.)]\s+/.test(curT)
      ) {
        break;
      }
      para.push(formatInline(cur));
      i++;
    }
    if (para.length) {
      out.push(`<p class="md-p">${para.join("<br>")}</p>`);
    }
  }

  return out.join("");
}

function appendBotMsg(res) {
  const el = document.createElement("div");
  el.className = "msg msg-bot";

  const pills = [];
  const ansLow = (res.answer || "").toLowerCase();
  const hasRealCitation = /clause\s+\d+\.\d+/i.test(res.answer || "");
  if (
    hasRealCitation &&
    !ansLow.includes("contact hr") &&
    !res.blocked &&
    res.model !== "greeting" &&
    res.model !== "router:oos_refusal" &&
    res.retrieved_clauses &&
    res.retrieved_clauses.length
  ) {
    pills.push(`<span class="cite-pill">Policy Clause ${escapeHtml(res.retrieved_clauses[0])}</span>`);
  }
  const turnDirect = Number(res.variable_cost_inr ?? 0);
  const turnAllIn = Number(res.cost_inr ?? 0);
  if (!res._clientError) {
    state.sessionDirectInr += turnDirect;
    state.sessionAllInInr += turnAllIn;
  }

  if ((res.guardrail_called || res.blocked) && !res._clientError) {
    const reasonTip = res.guardrail_reason ? ` title="Reason: ${escapeHtml(res.guardrail_reason)}"` : "";
    pills.push(`<span class="guard-pill"${reasonTip}>Guardrail Called</span>`);
  }

  if (state.showCostBadge && !res._clientError) {
    const lbl = `Tier ${res.tier ?? 0} · ₹${turnDirect.toFixed(5)} · ${res.in_tokens || 0}/${res.out_tokens || 0} tok`;
    const cumLbl = `Cumulative: ₹${state.sessionDirectInr.toFixed(5)} (All-in ₹${state.sessionAllInInr.toFixed(4)})`;
    pills.push(`<span class="demo-pill">${escapeHtml(lbl)}</span>`);
    pills.push(`<span class="demo-pill">${escapeHtml(cumLbl)}</span>`);
  }

  const footer = pills.length ? `<div class="cite-row">${pills.join("")}</div>` : "";
  el.innerHTML = `<div class="msg-body">${formatMarkdown(res.answer)}</div>${footer}`;
  $("chatMessages").appendChild(el);
  $("chatMessages").scrollTop = $("chatMessages").scrollHeight;
}

async function sendChat(text) {
  const msg = text.trim();
  if (!msg) return;

  $("chatInput").value = "";
  $("sendBtn").disabled = true;
  appendUserMsg(msg);
  setEmblemBusy(true);

  try {
    const r = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: state.sessionId, message: msg, config_id: "opt-7-final" }),
    });
    if (!r.ok) throw new Error(await r.text());
    const res = await r.json();
    if (res.policy_version) setActiveVersionUI(res.policy_version);
    appendBotMsg(res);
  } catch (err) {
    appendBotMsg({ answer: "Sorry, I couldn't reach the assistant service: " + err.message, blocked: true, _clientError: true });
  } finally {
    setEmblemBusy(false);
    $("sendBtn").disabled = false;
    $("chatInput").focus();
  }
}

$("chatForm").addEventListener("submit", (e) => {
  e.preventDefault();
  sendChat($("chatInput").value);
});
$("newSessionBtn").addEventListener("click", resetSession);

/* ==================== ADMIN ==================== */
function setActiveVersionUI(ver) {
  state.activeVersion = String(ver);
}

async function loadAdminStatus() {
  try {
    const r = await fetch("/admin/status");
    const data = await r.json();
    setActiveVersionUI(data.active_version || "1.0");

    const chunksHtml = data.chunks_in_db.length
      ? `<table><thead><tr><th>Domain</th><th>Version</th><th>Chunks</th></tr></thead><tbody>${data.chunks_in_db
          .map((c) => `<tr><td>${escapeHtml(c.domain)}</td><td>v${escapeHtml(c.policy_version)}</td><td>${c.chunks}</td></tr>`)
          .join("")}</tbody></table>`
      : '<p class="muted">No chunks indexed.</p>';

    const cacheHtml = data.cache_in_db.length
      ? `<table><thead><tr><th>Domain</th><th>Version</th><th>Cached</th></tr></thead><tbody>${data.cache_in_db
          .map((c) => `<tr><td>${escapeHtml(c.domain)}</td><td>v${escapeHtml(c.policy_version)}</td><td>${c.entries}</td></tr>`)
          .join("")}</tbody></table>`
      : '<p class="muted">Cache empty.</p>';

    $("dbSnapshot").innerHTML = `
      <div style="margin-bottom:14px"><div class="card-label">Policy Chunks</div>${chunksHtml}</div>
      <div><div class="card-label">Semantic Cache</div>${cacheHtml}</div>
    `;
  } catch (err) {
    $("dbSnapshot").innerHTML = `<p class="muted">Error: ${escapeHtml(err.message)}</p>`;
  }
}

async function loadRulesEditor(domain, version) {
  $("rulesFileLabel").textContent = `domains/${domain}/rules_v${version}.json — edits hot-reload on next chat turn.`;
  try {
    const r = await fetch(`/admin/rules/${encodeURIComponent(domain)}/${encodeURIComponent(version)}`);
    const data = await r.json();
    $("rulesEditor").value = data.exists ? data.raw_json : "";
    $("rulesStatus").textContent = data.exists ? "" : `No rules file for v${version} — answered via RAG.`;
  } catch (err) {
    $("rulesStatus").textContent = "Error: " + err.message;
  }
}

$("saveRulesBtn").addEventListener("click", async () => {
  $("rulesStatus").textContent = "Validating...";
  try {
    const r = await fetch(
      `/admin/rules/${encodeURIComponent(state.activeDomain)}/${encodeURIComponent(state.activeVersion)}`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ raw_json: $("rulesEditor").value }),
      }
    );
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || "Validation failed");
    $("rulesStatus").style.color = "var(--teal)";
    $("rulesStatus").textContent = `Saved & approved (${data.reviewed_by}).`;
  } catch (err) {
    $("rulesStatus").style.color = "var(--danger)";
    $("rulesStatus").textContent = err.message;
  }
});

// File upload dropzone
const dropzone = $("dropzone");
const fileInput = $("policyFile");
dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    state.selectedFile = e.dataTransfer.files[0];
    $("dropLabel").innerHTML = `Selected: <strong>${escapeHtml(state.selectedFile.name)}</strong>`;
  }
});
fileInput.addEventListener("change", () => {
  if (fileInput.files && fileInput.files[0]) {
    state.selectedFile = fileInput.files[0];
    $("dropLabel").innerHTML = `Selected: <strong>${escapeHtml(state.selectedFile.name)}</strong>`;
  }
});

$("uploadForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!state.selectedFile) return alert("Select a .pdf or .md file first.");
  const btn = $("uploadSubmitBtn");
  const out = $("uploadResult");
  btn.disabled = true;
  btn.textContent = "Digesting policy...";
  out.classList.add("hidden");
  out.classList.remove("error");
  setEmblemBusy(true);

  try {
    const fd = new FormData();
    fd.append("file", state.selectedFile);
    fd.append("domain", $("uploadDomain").value.trim() || "reimbursement");
    fd.append("version", $("uploadVersion").value.trim() || "1.1");
    fd.append("compile_rules", $("optCompileRules").checked ? "true" : "false");
    fd.append("prewarm_faqs", $("optPrewarmFaqs").checked ? "true" : "false");

    const r = await fetch("/admin/upload", { method: "POST", body: fd });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || "Upload failed");

    setActiveVersionUI(data.active_version);
    out.classList.remove("hidden");
    out.innerHTML = `
      <strong>Activated ${escapeHtml(data.domain)} v${escapeHtml(data.active_version)}</strong> (${escapeHtml(data.file)})<br>
      Chunks: <strong>${data.embed.chunks}</strong> · Rules: <strong>${data.rules.compiled ? data.rules.rules_count : 0}</strong> ·
      FAQs: <strong>${data.faqs.prewarmed || 0}</strong> · One-time cost: <strong>₹${Number(data.total_ingestion_cost_inr || 0).toFixed(5)}</strong>
    `;
    resetSession();
    loadAdminStatus();
  } catch (err) {
    out.classList.remove("hidden");
    out.classList.add("error");
    out.textContent = "Upload error: " + err.message;
  } finally {
    setEmblemBusy(false);
    btn.disabled = false;
    btn.textContent = "Upload & Activate Policy";
  }
});

$("restoreV1Btn").addEventListener("click", async () => {
  setEmblemBusy(true);
  try {
    const r = await fetch("/admin/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ domain: "reimbursement", version: "1.0", prewarm: true }),
    });
    if (!r.ok) throw new Error(await r.text());
    setActiveVersionUI("1.0");
    resetSession();
    loadAdminStatus();
  } finally {
    setEmblemBusy(false);
  }
});

/* ==================== ANALYTICS (INSIDE ADMIN) ==================== */
const CAT_SHORT = {
  direct_variable: "Direct API",
  local_estimate: "Local Memo",
  fixed_infra: "Fixed Infra",
  amortized_ingest: "Amort. Ingest",
  non_billed_telemetry: "Telemetry (₹0)",
  one_time_ingest_direct: "Ingest Direct",
  one_time_ingest_local: "Ingest Local",
};

function fmtInrOpt(v, decimals = 4) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "N/A (0 correct)";
  return "₹" + Number(v).toFixed(decimals);
}

function fmtPctOpt(v, decimals = 1) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "N/A";
  return Number(v).toFixed(decimals) + "%";
}

async function loadAnalytics() {
  try {
    const r = await fetch("/admin/analytics");
    const data = await r.json();
    const runs = data.eval_runs || [];
    const base = runs.find((x) => x.config_id === "baseline-v1") || runs[0];
    const target =
      runs.find((x) => x.config_id === "opt-7-final") ||
      [...runs].reverse().find((x) => x.config_id !== "baseline-v1" && x.gate_passed) ||
      runs[runs.length - 1];

    const a = data.assumptions;
    if (target) {
      const vs = target.vs_baseline || {};
      const cb = target.cost_breakdown || {};
      const turns = Math.max(1, Number(target.turns || cb.turns || 1));
      const convs = Math.max(1, Number(target.conversations || cb.conversations || 1));
      const allInTotal = Number(cb.all_in_total_inr ?? Number(target.cost_per_conv_inr || 0) * convs);
      const directTotal = Number(cb.direct_variable_total_inr ?? Number(target.variable_cost_per_conv_inr || 0) * convs);
      const localTotal = Number(cb.local_estimate_total_inr ?? Number(target.local_estimate_per_conv_inr || 0) * convs);
      const fixedTotal = Number(cb.fixed_infra_total_inr ?? Number(target.fixed_infra_per_conv_inr || 0) * convs);
      const ingestTotal = Number(cb.amortized_ingest_total_inr ?? Number(target.amortized_ingest_per_conv_inr || 0) * convs);

      const avgMsgAllIn = allInTotal / turns;
      const avgMsgDirect = directTotal / turns;
      const avgMsgFixed = fixedTotal / turns;
      const avgMsgIngest = ingestTotal / turns;
      const avgMsgLocal = localTotal / turns;

      let baseAvgMsgAllIn = null;
      let msgSavPct = vs.all_in_savings_pct;
      if (base) {
        const bcb = base.cost_breakdown || {};
        const bTurns = Math.max(1, Number(base.turns || bcb.turns || 1));
        const bConvs = Math.max(1, Number(base.conversations || bcb.conversations || 1));
        const bAllInTotal = Number(bcb.all_in_total_inr ?? Number(base.cost_per_conv_inr || 0) * bConvs);
        baseAvgMsgAllIn = bAllInTotal / bTurns;
        if (baseAvgMsgAllIn > 0) {
          msgSavPct = ((baseAvgMsgAllIn - avgMsgAllIn) / baseAvgMsgAllIn) * 100;
        }
      }

      const targetLabel = target.config_id.split("-").map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join("-");
      $("kpiNorthStar").textContent = "₹" + avgMsgAllIn.toFixed(4);
      $("kpiNorthStarSub").textContent = `${targetLabel} · Avg Cost Per Message`;

      const monthlyStr = a ? `₹${Number(a.infra_monthly_inr).toLocaleString()}/mo ÷ ${Number(a.infra_expected_monthly_queries).toLocaleString()} msgs` : "assumed";
      $("kpiCostTooltip").innerHTML = `
        <div class="tt-head">${escapeHtml(targetLabel)} · Avg Cost Per Message</div>
        <div class="tt-meta">From ${convs} golden conversations (${turns} messages)</div>
        <div class="tt-row"><span>Direct LLM API (Groq)</span><strong>₹${avgMsgDirect.toFixed(5)}/msg</strong></div>
        <div class="tt-row"><span>Fixed Server (${escapeHtml(monthlyStr)})</span><strong>₹${avgMsgFixed.toFixed(4)}/msg</strong></div>
        <div class="tt-row"><span>Amortized Ingestion</span><strong>₹${avgMsgIngest.toFixed(5)}/msg</strong></div>
        <div class="tt-row tt-total"><span>Reconciled All-in Avg</span><strong>₹${avgMsgAllIn.toFixed(4)}/msg</strong></div>
        <div class="tt-divider"></div>
        <div class="tt-row"><span>Baseline Avg / Message</span><span>${baseAvgMsgAllIn !== null ? "₹" + baseAvgMsgAllIn.toFixed(4) + "/msg" : "N/A"}</span></div>
        <div class="tt-row"><span>Cost / Correct Conv</span><span>${fmtInrOpt(target.cost_per_correct_inr, 4)}/conv</span></div>
        <div class="tt-row"><span>Local CPU Memo (not added)</span><span>₹${avgMsgLocal.toFixed(5)}/msg</span></div>
        <div class="tt-foot">Local compute runs inside the fixed server budget (no double counting).</div>
      `;

      $("kpiAccuracy").textContent = (Number(target.accuracy) * 100).toFixed(1) + "%";
      const accDiff = vs.accuracy_diff_pp ?? 0;
      $("kpiAccuracySub").textContent = `${accDiff >= 0 ? "+" : ""}${Number(accDiff).toFixed(1)} pp vs baseline`;
      $("kpiSavings").textContent = fmtPctOpt(vs.direct_variable_savings_pct, 1);
      if (base) {
        $("kpiSavingsSub").textContent = `₹${Number(base.variable_cost_per_conv_inr).toFixed(5)} → ₹${Number(target.variable_cost_per_conv_inr).toFixed(5)}/conv`;
      }
      $("kpiCoverage").textContent = ((Number(target.tier0_pct) + Number(target.tier1_pct)) * 100).toFixed(1) + "%";
      $("kpiCoverageSub").textContent = "Zero-LLM turns (T0+T1)";
      $("kpiWrongCache").textContent = String(target.wrong_cache_hits ?? 0);
    }

    const ings = data.one_time_ingestion || [];
    if (a) {
      const convCount = target ? Number(target.conversations || 50) : 50;
      const turnCount = target ? Number(target.turns || 58) : 58;
      const ingBits = ings
        .filter((i) => i.domain === "reimbursement")
        .map((i) => `v${i.policy_version}: ₹${Number(i.direct_inr).toFixed(4)}`)
        .join(" · ");
      $("analyticsAssumptions").innerHTML = `
        <div class="meta-item">
          <div class="meta-label">Benchmark Workload</div>
          <div class="meta-val">${convCount} Conversations (${turnCount} Messages)</div>
        </div>
        <div class="meta-item">
          <div class="meta-label">Price Date</div>
          <div class="meta-val">${escapeHtml(a.price_date)}</div>
        </div>
        <div class="meta-item">
          <div class="meta-label">Fixed Server (Assumed)</div>
          <div class="meta-val">₹${Number(a.infra_monthly_inr).toLocaleString()}/mo ÷ ${Number(a.infra_expected_monthly_queries).toLocaleString()} Msgs</div>
        </div>
        <div class="meta-item">
          <div class="meta-label">One-Time Direct Ingestion</div>
          <div class="meta-val">${escapeHtml(ingBits || "₹0.0000")} <span class="muted">(÷ ${Number(a.ingestion_expected_lifetime_queries).toLocaleString()} q)</span></div>
        </div>
      `;
    }

    if (base && target) {
      const vs = target.vs_baseline || {};
      const bcb = base.cost_breakdown || {};
      const tcb = target.cost_breakdown || {};
      const bTurns = Math.max(1, Number(base.turns || bcb.turns || 1));
      const tTurns = Math.max(1, Number(target.turns || tcb.turns || 1));
      const bConvs = Math.max(1, Number(base.conversations || bcb.conversations || 1));
      const tConvs = Math.max(1, Number(target.conversations || tcb.conversations || 1));

      const bAllInMsg = Number(bcb.all_in_total_inr ?? base.cost_per_conv_inr * bConvs) / bTurns;
      const tAllInMsg = Number(tcb.all_in_total_inr ?? target.cost_per_conv_inr * tConvs) / tTurns;
      const msgSavPct = bAllInMsg > 0 ? ((bAllInMsg - tAllInMsg) / bAllInMsg) * 100 : null;

      const bDirectMsg = Number(bcb.direct_variable_total_inr ?? base.variable_cost_per_conv_inr * bConvs) / bTurns;
      const tDirectMsg = Number(tcb.direct_variable_total_inr ?? target.variable_cost_per_conv_inr * tConvs) / tTurns;

      const bT01 = (Number(base.tier0_pct) + Number(base.tier1_pct)) * 100;
      const tT01 = (Number(target.tier0_pct) + Number(target.tier1_pct)) * 100;
      const accDelta = vs.accuracy_diff_pp ?? 0;

      const rows = [
        {
          label: "Accuracy (50 conversations)",
          b: `${(base.accuracy * 100).toFixed(1)}%`,
          t: `${(target.accuracy * 100).toFixed(1)}%`,
          d: `${accDelta >= 0 ? "+" : ""}${Number(accDelta).toFixed(1)} pp`,
          cls: target.gate_passed ? "pass-tag" : "fail-tag",
        },
        {
          label: "Zero-LLM Coverage (Tier 0 + 1)",
          b: `${bT01.toFixed(1)}%`,
          t: `${tT01.toFixed(1)}%`,
          d: `+${(tT01 - bT01).toFixed(1)} pp`,
          cls: "pass-tag",
        },
        {
          label: "Wrong Cache Hits",
          b: String(base.wrong_cache_hits ?? 0),
          t: String(target.wrong_cache_hits ?? 0),
          d: Number(target.wrong_cache_hits ?? 0) === 0 ? "Target met (0)" : "FAIL",
          cls: Number(target.wrong_cache_hits ?? 0) === 0 ? "pass-tag" : "fail-tag",
        },
        {
          label: "Direct LLM API / Message",
          b: `₹${bDirectMsg.toFixed(5)}`,
          t: `₹${tDirectMsg.toFixed(5)}`,
          d: `${fmtPctOpt(vs.direct_variable_savings_pct, 1)} saved`,
          cls: "pass-tag",
        },
        {
          label: "Direct LLM API / Conversation",
          b: `₹${Number(base.variable_cost_per_conv_inr).toFixed(5)}`,
          t: `₹${Number(target.variable_cost_per_conv_inr).toFixed(5)}`,
          d: `${fmtPctOpt(vs.direct_variable_savings_pct, 1)} saved`,
          cls: "pass-tag",
        },
        {
          label: "Fixed Server / Message (assumed)",
          b: `₹${(Number(bcb.fixed_infra_total_inr ?? base.fixed_infra_per_conv_inr * bConvs) / bTurns).toFixed(4)}`,
          t: `₹${(Number(tcb.fixed_infra_total_inr ?? target.fixed_infra_per_conv_inr * tConvs) / tTurns).toFixed(4)}`,
          d: "Same host budget",
          cls: "muted",
        },
        {
          label: "Avg Cost / Message (All-in)",
          b: `₹${bAllInMsg.toFixed(4)}`,
          t: `₹${tAllInMsg.toFixed(4)}`,
          d: `${fmtPctOpt(msgSavPct, 1)} saved`,
          cls: "pass-tag",
        },
        {
          label: "Cost / Correct Conv (North Star)",
          b: fmtInrOpt(base.cost_per_correct_inr, 4),
          t: fmtInrOpt(target.cost_per_correct_inr, 4),
          d: `${fmtPctOpt(vs.cost_per_correct_savings_pct, 1)} saved`,
          cls: "pass-tag",
        },
        {
          label: "Quality Gate",
          b: base.gate_passed ? "PASS" : "FAIL",
          t: target.gate_passed ? "PASS" : "FAIL",
          d: target.gate_passed ? "Within 1 pp & 0 collisions" : "Failed gate",
          cls: target.gate_passed ? "pass-tag" : "fail-tag",
        },
      ];

      const targetTitle = target.config_id.split("-").map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join("-");
      $("evalRunsTable").innerHTML = `
        <table class="cmp-table">
          <thead>
            <tr>
              <th>Metric</th>
              <th class="num-col">Baseline-v1</th>
              <th class="num-col">${escapeHtml(targetTitle)}</th>
              <th class="num-col">Difference / Savings</th>
            </tr>
          </thead>
          <tbody>${rows.map((row) => `
            <tr>
              <td class="metric-col">${escapeHtml(row.label)}</td>
              <td class="num-col">${escapeHtml(row.b)}</td>
              <td class="num-col strong-col">${escapeHtml(row.t)}</td>
              <td class="num-col ${row.cls}">${escapeHtml(row.d)}</td>
            </tr>`).join("")}
          </tbody>
        </table>`;
    }

    $("comparabilityNotes").textContent =
      "All-in = Direct API + Assumed Fixed Server + Amortized Direct Ingestion (local compute runs inside the fixed server budget and is not double-counted). Full step-by-step ablations are in reports/QUALITY_REPORT.md.";

    const live = data.live_chat;
    if (live) {
      const t = live.totals || {};
      $("liveKpiSessions").textContent = String(live.sessions_count || 0);
      $("liveKpiTurns").textContent = String(live.total_turns || 0);
      $("liveKpiDirect").textContent = "₹" + Number(t.direct_variable_inr || 0).toFixed(5);
      $("liveKpiTokens").textContent = `${Number(t.llm_in_tokens || 0).toLocaleString()} / ${Number(t.llm_out_tokens || 0).toLocaleString()} tokens`;
      $("liveKpiAllIn").textContent = "₹" + Number(t.all_in_inr || 0).toFixed(4);

      const sessions = live.sessions || [];
      if (sessions.length) {
        $("liveChatTable").innerHTML = `
          <table class="cmp-table">
            <thead>
              <tr>
                <th>Session</th>
                <th class="num-col">Messages</th>
                <th class="num-col">LLM Tokens (In/Out)</th>
                <th class="num-col">Direct LLM API</th>
                <th class="num-col">Local Memo</th>
                <th class="num-col">Fixed Server</th>
                <th class="num-col">All-in Total</th>
              </tr>
            </thead>
            <tbody>${sessions.map((s) => {
              const isCur = s.session_id === state.sessionId;
              const tag = isCur ? ` <span class="pass-tag">(current)</span>` : "";
              return `
                <tr>
                  <td>${escapeHtml(s.session_id)}${tag}</td>
                  <td class="num-col">${s.turns}</td>
                  <td class="num-col">${Number(s.llm_in_tokens || 0).toLocaleString()} / ${Number(s.llm_out_tokens || 0).toLocaleString()}</td>
                  <td class="num-col pass-tag">₹${Number(s.direct_variable_inr).toFixed(5)}</td>
                  <td class="num-col muted">₹${Number(s.local_estimate_inr).toFixed(5)}</td>
                  <td class="num-col">₹${Number(s.fixed_infra_inr).toFixed(4)}</td>
                  <td class="num-col strong-col">₹${Number(s.all_in_inr).toFixed(4)}</td>
                </tr>`;
            }).join("")}</tbody>
          </table>`;
      } else {
        $("liveChatTable").innerHTML = `<p class="muted">No live chat sessions logged yet — send a message in the Chat tab and come back here.</p>`;
      }
    }

    const stages = data.by_stage || [];
    if (stages.length) {
      const byKey = {};
      for (const s of stages) {
        const k = `${s.config_id}::${s.stage}`;
        const prev = byKey[k] || { calls: 0, in_tokens: 0, out_tokens: 0, total_inr: 0, category: s.category };
        prev.calls += Number(s.calls || 0);
        prev.in_tokens += Number(s.in_tokens || 0);
        prev.out_tokens += Number(s.out_tokens || 0);
        prev.total_inr += Number(s.total_inr || 0);
        byKey[k] = prev;
      }

      const stageSpec = [
        { label: "LLM Generation", keys: ["llm"], cat: "direct_variable", showTok: true },
        { label: "Fixed Server Share (assumed)", keys: ["infra_alloc"], cat: "fixed_infra", showTok: false },
        { label: "Local Embeddings (BGE-small)", keys: ["embed"], cat: "local_estimate", showTok: true },
        { label: "Vector / Hybrid Retrieval", keys: ["retrieve"], cat: "local_estimate", showTok: false },
        { label: "Local Reranker (BGE-reranker)", keys: ["rerank"], cat: "local_estimate", showTok: false },
        { label: "Security Guardrails (In + Out)", keys: ["guard_in", "guard_out"], cat: "local_estimate", showTok: true },
        { label: "Entity-Aware Cache (Tier 1)", keys: ["cache", "cache_hit"], cat: "local_estimate", showTok: false },
        { label: "Regex Slot Extraction", keys: ["slot"], cat: "non_billed_telemetry", showTok: false },
        { label: "Context Tokens (inside LLM prompt)", keys: ["context"], cat: "non_billed_telemetry", showTok: true },
      ];

      const catClass = {
        direct_variable: "cat-direct",
        fixed_infra: "cat-infra",
        local_estimate: "cat-local",
        non_billed_telemetry: "cat-zero",
      };

      const sumKeys = (cid, keys) => {
        let calls = 0, itok = 0, otok = 0, cost = 0, hitCalls = 0, found = false;
        for (const k of keys) {
          const item = byKey[`${cid}::${k}`];
          if (!item) continue;
          found = true;
          if (k === "cache_hit") {
            hitCalls += item.calls;
          } else {
            calls += item.calls;
          }
          itok += item.in_tokens;
          otok += item.out_tokens;
          cost += item.total_inr;
        }
        return found ? { calls, hitCalls, itok, otok, cost } : null;
      };

      const fmtCell = (d, showTok) => {
        if (!d) return `<span class="muted">—</span>`;
        const tokPart = showTok && (d.itok || d.otok) ? ` · ${d.itok.toLocaleString()}/${d.otok.toLocaleString()} tok` : "";
        const hitPart = d.hitCalls ? ` (${d.hitCalls} hits)` : "";
        return `<strong>₹${d.cost.toFixed(5)}</strong><div class="cell-sub">${d.calls} calls${hitPart}${tokPart}</div>`;
      };

      const targetCid = target ? target.config_id : "opt-7-final";
      const targetHdr = targetCid.split("-").map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join("-");
      $("stageBreakdownTable").innerHTML = `
        <table class="cmp-table">
          <thead>
            <tr>
              <th>Pipeline Stage</th>
              <th>Category</th>
              <th class="num-col">Baseline-v1</th>
              <th class="num-col">${escapeHtml(targetHdr)}</th>
            </tr>
          </thead>
          <tbody>${stageSpec.map((sp) => {
            const bData = sumKeys("baseline-v1", sp.keys);
            const oData = sumKeys(targetCid, sp.keys);
            if (!bData && !oData) return "";
            const badgeCls = catClass[sp.cat] || "cat-zero";
            return `
              <tr>
                <td class="metric-col">${escapeHtml(sp.label)}</td>
                <td><span class="cat-badge ${badgeCls}">${escapeHtml(CAT_SHORT[sp.cat] || sp.cat)}</span></td>
                <td class="num-col">${fmtCell(bData, sp.showTok)}</td>
                <td class="num-col">${fmtCell(oData, sp.showTok)}</td>
              </tr>`;
          }).join("")}</tbody>
        </table>`;
    }
    const ts = Date.now();
    $("imgPareto").src = "/reports/pareto.png?t=" + ts;
    $("imgVolume").src = "/reports/cost_vs_volume.png?t=" + ts;
    $("imgBreakeven").src = "/reports/breakeven.png?t=" + ts;
  } catch (err) {
    $("evalRunsTable").innerHTML = `<p class="muted">Error: ${escapeHtml(err.message)}</p>`;
  }
}

$("runLoadSimBtn").addEventListener("click", async () => {
  const btn = $("runLoadSimBtn");
  btn.disabled = true;
  btn.textContent = "Running...";
  setEmblemBusy(true);
  try {
    await fetch("/admin/load-sim?n_queries=10000", { method: "POST" });
    await loadAnalytics();
  } finally {
    setEmblemBusy(false);
    btn.disabled = false;
    btn.textContent = "Re-run 10k Sim";
  }
});

(async function init() {
  appendInitialPrompt();
  try {
    const r = await fetch("/health");
    if (r.ok) {
      const h = await r.json();
      if (h.active_version) setActiveVersionUI(h.active_version);
    }
  } catch (_) {}
})();
