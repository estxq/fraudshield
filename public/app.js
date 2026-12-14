/* FraudShield front-end: plain JS, talks only to the public REST API. */
const $ = (s) => document.querySelector(s);
const FEATS = [...Array(28)].map((_, i) => `V${i + 1}`);
const fmtEur = (x) => "€" + Number(x).toLocaleString(undefined, { maximumFractionDigits: 0 });
const pct = (x, d = 0) => (x == null || isNaN(x) ? "–" : (x * 100).toFixed(d) + "%");
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const colorFor = (p, thr) => (p >= Math.max(0.9, thr) ? "#dc2626" : p >= thr ? "#d97706" : "#16a34a");

let DEMO = [], MODEL = null, current = null;

async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { "content-type": "application/json" }, ...opts });
  let body; try { body = await r.json(); } catch { body = { error: "bad_response" }; }
  if (!r.ok) { const e = new Error(body?.detail ? JSON.stringify(body.detail) : r.statusText); e.status = r.status; e.body = body; throw e; }
  return body;
}

/* ---------------- tabs ---------------- */
document.querySelectorAll("#tabs button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("#tabs button").forEach((x) => x.classList.toggle("on", x === b));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("on", t.id === b.dataset.tab));
  if (b.dataset.tab === "monitor") loadMonitor();
  if (b.dataset.tab === "lab") loadLab();
}));

/* ---------------- boot ---------------- */
async function boot() {
  try {
    const h = await api("/api/health");
    $("#health").className = "health ok"; $("#health span").textContent = `API online · model v${h.model_version}`;
  } catch { $("#health").className = "health down"; $("#health span").textContent = "API unreachable"; }
  try {
    MODEL = await api("/api/model");
    const t = MODEL.test_metrics;
    const k = { pr_auc: t.pr_auc.toFixed(2), precision: pct(t.precision), recall: pct(t.recall),
      saved: pct(t.fraud_eur_caught / (t.fraud_eur_caught + t.fraud_eur_missed)) };
    document.querySelectorAll("#kpis b").forEach((b) => (b.textContent = k[b.dataset.k]));
  } catch {}
  DEMO = await (await fetch("/data/demo_transactions.json")).json();
  $("#vgrid").innerHTML = FEATS.map((f) => `<label>${f}<input type="number" step="any" data-f="${f}"></label>`).join("");
  pick((r) => r.Class === 1);
}

/* ---------------- single score ---------------- */
function pick(filter) {
  const pool = DEMO.filter(filter);
  current = { ...pool[Math.floor(Math.random() * pool.length)] };
  $("#amount").value = current.Amount;
  FEATS.forEach((f) => ($(`[data-f="${f}"]`).value = current[f]));
  $("#txnHead").innerHTML = `Loaded <b>${current.txn_id}</b> · €${current.Amount.toFixed(2)} · <span class="muted">actual label hidden until scored</span>`;
  $("#scoreBtn").disabled = false;
}
$("#pickLegit").onclick = () => pick((r) => r.Class === 0);
$("#pickFraud").onclick = () => pick((r) => r.Class === 1);
$("#pickAny").onclick = () => pick(() => true);

$("#scoreBtn").onclick = async () => {
  const body = { txn_id: current.txn_id, Amount: parseFloat($("#amount").value) };
  FEATS.forEach((f) => (body[f] = parseFloat($(`[data-f="${f}"]`).value)));
  $("#scoreBtn").disabled = true; $("#scoreBtn").textContent = "Scoring…";
  try {
    const r = await api("/api/predict", { method: "POST", body: JSON.stringify(body) });
    renderResult(r);
  } catch (e) {
    $("#resultEmpty").hidden = false; $("#result").hidden = true;
    $("#resultEmpty").innerHTML = `<b style="color:var(--bad)">Request rejected (${e.status || "network"})</b><br><span class="small">${esc(e.message)}</span>`;
  } finally { $("#scoreBtn").disabled = false; $("#scoreBtn").textContent = "Score transaction →"; }
};

function renderResult(r) {
  $("#resultEmpty").hidden = true; $("#result").hidden = false;
  drawGauge(r.fraud_probability, r.threshold);
  $("#decision").className = "decision " + r.decision; $("#decision").textContent = r.decision;
  $("#resMeta").textContent = `Fraud probability ${pct(r.fraud_probability, 1)} · threshold ${pct(r.threshold, 0)} · ${r.latency_ms.toFixed(1)} ms · request ${r.request_id}`;
  const actual = current.Class === 1;
  const right = actual === (r.decision !== "APPROVE");
  $("#truth").innerHTML = `Actual label: <b>${actual ? "FRAUD" : "legitimate"}</b> → ${right ? "✅ model got it right" : "❌ model got it wrong"}`;
  const mx = Math.max(...r.top_factors.map((f) => Math.abs(f.impact)), 0.01);
  $("#factors").innerHTML = r.top_factors.map((f) => {
    const w = (Math.abs(f.impact) / mx) * 50, up = f.impact > 0;
    return `<div class="factor"><div><b>${f.feature}</b> = ${f.value}</div>
      <div class="bar"><i style="left:${up ? 50 : 50 - w}%;width:${w}%;background:${up ? "#ef4444" : "#22c55e"}"></i><i style="left:50%;width:1px;background:#94a3b8"></i></div>
      <div class="small" style="color:${up ? "var(--bad)" : "var(--ok)"}">${up ? "▲ risk" : "▼ risk"}</div></div>`;
  }).join("");
  $("#warns").innerHTML = (r.warnings || []).map((w) => `<div class="warnbox">⚠ ${esc(w)}</div>`).join("");
  $("#raw").textContent = JSON.stringify(r, null, 2);
}

function drawGauge(p, thr) {
  const a = (v) => Math.PI * (1 - v), R = 80, cx = 100, cy = 100;
  const pt = (v, r = R) => [cx + r * Math.cos(a(v)), cy - r * Math.sin(a(v))];
  const arc = (v0, v1, col) => { const [x0, y0] = pt(v0), [x1, y1] = pt(v1);
    return `<path d="M${x0} ${y0} A${R} ${R} 0 0 1 ${x1} ${y1}" stroke="${col}" stroke-width="16" fill="none"/>`; };
  const [nx, ny] = pt(p, 66);
  $("#gauge").innerHTML = arc(0, thr, "#bbf7d0") + arc(thr, Math.max(0.9, thr), "#fde68a") + arc(Math.max(0.9, thr), 1, "#fecaca") +
    `<line x1="${cx}" y1="${cy}" x2="${nx}" y2="${ny}" stroke="#0f172a" stroke-width="3.5" stroke-linecap="round"/><circle cx="${cx}" cy="${cy}" r="6" fill="#0f172a"/>
     <text x="${cx}" y="${cy + 18}" text-anchor="middle" font-size="15" font-weight="800" fill="${colorFor(p, thr)}">${(p * 100).toFixed(1)}%</text>`;
}

/* ---------------- live stream ---------------- */
let S = null, running = false;
function resetStream() {
  running = false; $("#streamBtn").textContent = "▶ Start";
  S = { i: 0, scored: 0, flag: 0, caught: 0, missed: 0, fa: 0, saved: 0, lat: [] };
  $("#feed").innerHTML = ""; renderStats();
}
function renderStats() {
  const tp = S.caught, prec = S.flag ? tp / S.flag : NaN, rec = tp + S.missed ? tp / (tp + S.missed) : NaN;
  $("#sScored").textContent = S.scored.toLocaleString(); $("#sFlag").textContent = S.flag;
  $("#sCaught").textContent = S.caught; $("#sMissed").textContent = S.missed; $("#sFalse").textContent = S.fa;
  $("#sPrec").textContent = pct(prec); $("#sRec").textContent = pct(rec); $("#sSaved").textContent = fmtEur(S.saved);
  $("#sLat").textContent = S.lat.length ? (S.lat.reduce((a, b) => a + b) / S.lat.length).toFixed(0) + " ms" : "–";
  $("#prog").style.width = (DEMO.length ? (S.i / DEMO.length) * 100 : 0) + "%";
}
async function streamLoop() {
  while (running && S.i < DEMO.length) {
    const n = +$("#speed").value, chunk = DEMO.slice(S.i, S.i + n);
    const t0 = performance.now();
    let res;
    try {
      res = await api("/api/predict/batch", { method: "POST", body: JSON.stringify({ transactions: chunk.map(({ Class, ...t }) => t) }) });
    } catch (e) {
      if (e.status === 429) { await new Promise((r) => setTimeout(r, 3000)); continue; }
      running = false; $("#streamBtn").textContent = "▶ Resume"; alert("API error: " + e.message); return;
    }
    S.lat.push(performance.now() - t0);
    const rows = [];
    res.results.forEach((r, k) => {
      const t = chunk[k], flagged = r.decision !== "APPROVE", fraud = t.Class === 1;
      S.scored++; if (flagged) S.flag++;
      let out = "";
      if (fraud && flagged) { S.caught++; S.saved += t.Amount; out = `<span class="pill approve">fraud caught</span>`; }
      else if (fraud) { S.missed++; out = `<span class="pill block">fraud missed</span>`; }
      else if (flagged) { S.fa++; out = `<span class="pill review">false alarm</span>`; }
      if (flagged || fraud || Math.random() < 0.06) rows.push(feedRow(t, r, out));
    });
    S.i += chunk.length;
    if (rows.length) { $("#feed").insertAdjacentHTML("afterbegin", rows.reverse().join("")); while ($("#feed").children.length > 150) $("#feed").lastChild.remove(); }
    renderStats();
    await new Promise((r) => setTimeout(r, 350));
  }
  if (S.i >= DEMO.length) { running = false; $("#streamBtn").textContent = "✓ Done"; }
}
function feedRow(t, r, out) {
  const c = colorFor(r.fraud_probability, r.threshold);
  return `<tr class="flash"><td>${t.txn_id}</td><td class="r">€${t.Amount.toFixed(2)}</td>
    <td><span class="pbar"><i style="width:${r.fraud_probability * 100}%;background:${c}"></i></span>${pct(r.fraud_probability, 1)}</td>
    <td><span class="pill ${r.decision.toLowerCase()}">${r.decision}</span></td><td>${t.Class ? "<b>fraud</b>" : "legit"}</td><td>${out}</td></tr>`;
}
$("#streamBtn").onclick = () => {
  if (S.i >= DEMO.length) resetStream();
  running = !running; $("#streamBtn").textContent = running ? "❚❚ Pause" : "▶ Resume";
  if (running) streamLoop();
};
$("#resetBtn").onclick = resetStream;

/* ---------------- batch CSV ---------------- */
let batchOut = null;
function parseCSV(text) {
  const lines = text.trim().split(/\r?\n/), head = lines[0].split(",").map((h) => h.trim().replace(/^"|"$/g, ""));
  const miss = [...FEATS, "Amount"].filter((f) => !head.includes(f));
  if (miss.length) throw new Error("Missing columns: " + miss.join(", "));
  if (lines.length - 1 > 1000) throw new Error(`File has ${lines.length - 1} rows; the limit is 1,000 per batch.`);
  return lines.slice(1).map((ln, i) => {
    const v = ln.split(","), o = {};
    head.forEach((h, j) => (o[h] = h === "txn_id" ? v[j] : parseFloat(v[j])));
    if (!o.txn_id) o.txn_id = "row-" + (i + 1);
    return o;
  });
}
async function runBatch(text) {
  $("#batchMsg").textContent = "Scoring…"; $("#batchTbl").innerHTML = "";
  try {
    const txns = parseCSV(text);
    const t0 = performance.now();
    const r = await api("/api/predict/batch", { method: "POST", body: JSON.stringify({ transactions: txns }) });
    batchOut = { txns, r }; $("#dlBtn").disabled = false;
    $("#batchMsg").textContent = `Scored ${r.count} transactions in ${(performance.now() - t0).toFixed(0)} ms round-trip (${r.latency_ms.toFixed(1)} ms model time).`;
    $("#batchStats").hidden = false;
    $("#batchStats").innerHTML = `<div class="good"><b>${r.summary.APPROVE}</b><span>approve</span></div><div class="warn"><b>${r.summary.REVIEW}</b><span>review</span></div>
      <div class="bad"><b>${r.summary.BLOCK}</b><span>block</span></div><div><b>${fmtEur(r.summary.flagged_amount_eur)}</b><span>flagged value</span></div>`;
    const order = r.results.map((x, i) => i).sort((a, b) => r.results[b].fraud_probability - r.results[a].fraud_probability);
    $("#batchTbl").innerHTML = order.map((i) => {
      const x = r.results[i], t = txns[i], c = colorFor(x.fraud_probability, x.threshold), f = x.top_factors[0];
      return `<tr><td>${esc(t.txn_id)}</td><td class="r">€${t.Amount.toFixed(2)}</td><td><span class="pbar"><i style="width:${x.fraud_probability * 100}%;background:${c}"></i></span>${pct(x.fraud_probability, 1)}</td>
        <td><span class="pill ${x.decision.toLowerCase()}">${x.decision}</span></td><td class="muted">${f ? `${f.feature} ${f.impact > 0 ? "▲" : "▼"}` : ""}</td></tr>`;
    }).join("");
  } catch (e) { $("#batchMsg").innerHTML = `<b style="color:var(--bad)">Could not score file:</b> ${esc(e.message)}`; }
}
$("#csv").onchange = async (e) => { const f = e.target.files[0]; if (f) runBatch(await f.text()); };
$("#useSample").onclick = async () => runBatch(await (await fetch("/data/sample_batch.csv")).text());
$("#dlBtn").onclick = () => {
  const { txns, r } = batchOut;
  const csv = ["txn_id,amount,fraud_probability,decision,top_factor"].concat(r.results.map((x, i) => `${txns[i].txn_id},${txns[i].Amount},${x.fraud_probability},${x.decision},${x.top_factors[0]?.feature || ""}`)).join("\n");
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" })); a.download = "fraudshield_scores.csv"; a.click();
};

/* ---------------- model lab ---------------- */
const PALETTE = ["#94a3b8", "#cbd5e1", "#60a5fa", "#2563eb", "#a855f7", "#f59e0b", "#84cc16", "#ef4444", "#0f766e", "#14b8a6"];
let labDone = false;
async function loadLab() {
  if (labDone) return; labDone = true;
  const E = await (await fetch("/data/experiments.json")).json();
  const s = E.split;
  $("#labIntro").innerHTML = `Chronological split, no shuffling: train ${s.train.rows.toLocaleString()} txns (${s.train.frauds} fraud) → validation ${s.val.rows.toLocaleString()} (${s.val.frauds}) → test ${s.test.rows.toLocaleString()} (${s.test.frauds}). Production model: <b>${E.production_model}</b>.`;
  const rows = E.results.map((r, i) => {
    const t = r.test, sel = r.selected_for_production;
    return `<tr class="${sel ? "sel" : ""}"><td><span style="display:inline-block;width:10px;height:10px;border-radius:3px;background:${PALETTE[i]};margin-right:8px"></span>${r.model}${sel ? " ★" : ""}</td>
      <td class="r"><b>${t.pr_auc.toFixed(3)}</b></td><td class="r">${t.roc_auc.toFixed(3)}</td><td class="r">${pct(t.precision)}</td><td class="r">${pct(t.recall)}</td><td class="r">${t.f1.toFixed(2)}</td>
      <td class="r">${t.fraud_caught}/${t.frauds}</td><td class="r">${t.false_alarms}</td><td class="r">${fmtEur(t.savings_vs_no_model_eur)}</td><td class="muted small">${r.note}</td></tr>`;
  }).join("");
  $("#expTbl").innerHTML = `<thead><tr><th>Model</th><th class="r">PR-AUC</th><th class="r">ROC-AUC</th><th class="r">Precision</th><th class="r">Recall</th><th class="r">F1</th><th class="r">Caught</th><th class="r">False alarms</th><th class="r">Net € saved</th><th>Notes</th></tr></thead><tbody>${rows}</tbody>`;

  const W = 460, H = 340, L = 44, B = 36, T = 10, Rr = 10, x = (v) => L + v * (W - L - Rr), y = (v) => H - B - v * (H - B - T);
  let svg = "";
  for (let g = 0; g <= 1.001; g += 0.25) svg += `<line x1="${x(0)}" x2="${x(1)}" y1="${y(g)}" y2="${y(g)}" stroke="#eef2f7"/><text x="${L - 6}" y="${y(g) + 4}" font-size="11" text-anchor="end" fill="#64748b">${g.toFixed(2)}</text><text x="${x(g)}" y="${H - B + 16}" font-size="11" text-anchor="middle" fill="#64748b">${g.toFixed(2)}</text>`;
  svg += `<text x="${(L + W) / 2}" y="${H - 4}" font-size="12" text-anchor="middle" fill="#334155">Recall (share of fraud caught)</text><text transform="translate(12 ${(H - B) / 2}) rotate(-90)" font-size="12" text-anchor="middle" fill="#334155">Precision</text>`;
  E.results.forEach((r, i) => {
    if (r.kind === "baseline" || r.kind === "anomaly") return; // near-zero curves, shown in table only
    const c = E.curves[r.model].pr; const sel = r.selected_for_production;
    const d = c.recall.map((rv, k) => `${k ? "L" : "M"}${x(rv).toFixed(1)} ${y(c.precision[k]).toFixed(1)}`).join("");
    svg += `<path d="${d}" fill="none" stroke="${PALETTE[i]}" stroke-width="${sel ? 3.2 : 1.6}" opacity="${sel ? 1 : 0.85}"/>`;
  });
  $("#prChart").innerHTML = svg;
  $("#prLegend").innerHTML = E.results.map((r, i) => r.kind === "baseline" || r.kind === "anomaly" ? "" : `<span style="--c:${PALETTE[i]}">${r.model}</span>`).join("") + `<span class="muted" style="--c:transparent">Baselines & Isolation Forest omitted: PR-AUC ≤ 0.03</span>`;

  const imp = E.feature_importance.slice(0, 12), mx = imp[0].gain_share;
  $("#impChart").innerHTML = imp.map((f) => `<div class="imp"><b>${f.feature}</b><div class="bar"><i style="width:${(f.gain_share / mx) * 100}%"></i></div><span class="small">${pct(f.gain_share, 1)}</span></div>`).join("");
}

/* ---------------- monitoring ---------------- */
async function loadMonitor() {
  let m; try { m = await api("/api/monitoring"); } catch { $("#monStats").innerHTML = "<div>Monitoring endpoint unreachable.</div>"; return; }
  $("#monTime").textContent = "Updated " + new Date().toLocaleTimeString();
  const d = m.decisions || {}, l = m.latency_ms;
  $("#monStats").innerHTML = [
    ["Requests", m.requests_total], ["Txns scored", m.transactions_scored], ["Alert rate", pct(m.alert_rate, 1)],
    ["p50 latency", l.p50 == null ? "–" : l.p50 + " ms"], ["p95 latency", l.p95 == null ? "–" : l.p95 + " ms"],
    ["Errors (4xx/5xx)", Object.entries(m.responses_by_status).filter(([k]) => +k >= 400).reduce((a, [, v]) => a + v, 0)],
    ["Score drift (PSI)", m.score_drift_psi ?? "n/a"], ["Instance uptime", Math.round(m.uptime_seconds / 60) + " min"],
  ].map(([k, v]) => `<div><b>${v}</b><span>${k}</span></div>`).join("");
  const n = m.score_histogram.reduce((a, b) => a + b, 0) || 1, live = m.score_histogram.map((v) => v / n), ref = m.reference_histogram;
  const W = 460, H = 260, L = 40, B = 34, bw = (W - L - 10) / 10, mxv = Math.max(...live, ...ref, 0.01);
  const sc = (v) => Math.sqrt(v / mxv) * (H - B - 20);
  let s = `<text x="${L}" y="12" font-size="11" fill="#64748b">share of transactions (sqrt scale)</text>`;
  for (let i = 0; i < 10; i++) {
    const x0 = L + i * bw;
    s += `<rect x="${x0 + 3}" y="${H - B - sc(ref[i])}" width="${bw / 2 - 4}" height="${sc(ref[i])}" fill="#cbd5e1" rx="2"/>`;
    s += `<rect x="${x0 + bw / 2}" y="${H - B - sc(live[i])}" width="${bw / 2 - 4}" height="${sc(live[i])}" fill="#0f766e" rx="2"/>`;
    s += `<text x="${x0 + bw / 2}" y="${H - B + 14}" font-size="10.5" text-anchor="middle" fill="#64748b">${i / 10}–${(i + 1) / 10}</text>`;
  }
  s += `<text x="${(L + W) / 2}" y="${H - 3}" font-size="11.5" text-anchor="middle" fill="#334155">fraud probability bucket · grey = test-set reference · teal = live traffic</text>`;
  $("#histChart").innerHTML = s;
  $("#psiNote").textContent = m.score_drift_psi == null ? "PSI appears after 50 scored transactions." :
    `PSI ${m.score_drift_psi} → ${m.drift_status}. (<0.1 stable, 0.1–0.25 watch, >0.25 investigate/retrain.) Note: the live-stream demo is ~20× fraud-enriched, which pushes PSI up on purpose. ${m.note}`;
  $("#monRecent").innerHTML = m.recent_predictions.map((r) => `<tr><td>${r.time}</td><td>${esc(r.txn_id || "–")}</td><td>${pct(r.p, 1)}</td><td><span class="pill ${r.decision.toLowerCase()}">${r.decision}</span></td></tr>`).join("") || `<tr><td colspan="4" class="muted">No traffic on this instance yet. Score something!</td></tr>`;
  $("#monErrors").innerHTML = m.recent_errors.length ? m.recent_errors.map((e) => `<div>${e.time} · ${esc(e.path)} · ${esc(e.error)} · <code>${e.request_id}</code></div>`).join("") : "None.";
}
$("#monRefresh").onclick = loadMonitor;
setInterval(() => { if ($("#monitor").classList.contains("on")) loadMonitor(); }, 5000);

resetStream();
boot();
