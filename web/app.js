/* Odorscape front end. Works fully static (explore + dataset lookup);
   live prediction of new molecules uses the FastAPI server when it is running. */
(() => {
  const $ = (s) => document.querySelector(s);
  const FAMILY_LABEL = {
    fruity: "Fruity", citrus: "Citrus & clean", floral: "Floral", green: "Green & herbal",
    woody: "Woody & musky", sweet: "Sweet & gourmand", savory: "Savory & sulfurous", ethereal: "Ethereal & sharp",
  };
  const css = getComputedStyle(document.documentElement);
  const famColor = (f) => css.getPropertyValue("--" + f).trim();
  const EXAMPLES = [
    ["Vanillin", "COc1cc(C=O)ccc1O"],
    ["Ethyl butyrate", "CCCC(=O)OCC"],
    ["Menthol", "CC(C)C1CCC(C)CC1O"],
    ["Limonene", "C=C(C)C1CC=C(C)CC1"],
    ["β-Ionone", "CC1=C(C=CC(C)=O)C(C)(C)CCC1"],
    ["Indole", "c1ccc2[nH]ccc2c1"],
    ["Allyl disulfide", "C=CCSSCC=C"],
    ["Muscone", "CC1CCCCCCCCCCCCC(=O)C1"],
  ];

  const S = { res: null, mols: [], tasks: [], fams: [], famOf: {}, rdkit: null, api: false,
              view: { k: 1, x: 0, y: 0 }, hidden: new Set(), note: -1, selected: null, live: null, canon: null };

  const fmt = (x, d = 3) => Number(x).toFixed(d);
  const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  // ------------------------------------------------------------------ boot
  async function boot() {
    const [res, mols] = await Promise.all([
      fetch("data/results.json").then((r) => r.json()),
      fetch("data/molecules.json").then((r) => r.json()),
    ]);
    Object.assign(S, { res, mols, tasks: res.tasks, fams: res.families });
    S.tasks.forEach((t) => (S.famOf[t] = res.label_family[t]));

    document.querySelectorAll("[data-stat]").forEach((el) => {
      el.textContent = Number(res.dataset[el.dataset.stat]).toLocaleString("en-US");
    });
    buildExamples(); buildLegend(); buildNoteFilter();
    initMap(); drawCompare(); drawCurves(); buildLabels(); buildSetup();

    fetch("api/health").then((r) => r.ok && r.json()).then((j) => { S.api = !!(j && j.ok); }).catch(() => {})
      .finally(() => { if (!S.api) note("Static mode: you can explore the map and look up any of the dataset's molecules. To predict new molecules, run the API server (see README)."); });

    if (window.initRDKitModule) {
      window.initRDKitModule().then((rd) => { S.rdkit = rd; if (S.selected) render(S.selected); }).catch(() => {});
    }
  }

  function note(msg, isError = false) {
    const el = $("#modeNote");
    el.hidden = !msg; el.textContent = msg || ""; el.classList.toggle("error", isError);
  }

  // ------------------------------------------------------------------ structures
  function svgFor(smiles, w = 260, h = 180) {
    if (!S.rdkit) return `<span style="color:#6f6897;font-size:13px">loading structure…</span>`;
    const mol = S.rdkit.get_mol(smiles);
    if (!mol) return "";
    try {
      return mol.get_svg_with_highlights(JSON.stringify({ width: w, height: h, backgroundColour: [1, 1, 1, 0], bondLineWidth: 1.6, padding: 0.08 }));
    } finally { mol.delete(); }
  }
  function canonical(smiles) {
    if (!S.rdkit) return null;
    const mol = S.rdkit.get_mol(smiles);
    if (!mol) return null;
    try { return mol.get_smiles(); } finally { mol.delete(); }
  }
  function lookup(smiles) {
    if (!S.canon && S.rdkit) {
      S.canon = new Map();
      S.mols.forEach((m, i) => { const c = canonical(m.s); if (c) S.canon.set(c, i); });
    }
    const c = canonical(smiles);
    if (S.canon && c && S.canon.has(c)) return S.canon.get(c);
    const raw = S.mols.findIndex((m) => m.s === smiles);
    return raw >= 0 ? raw : null;
  }

  // ------------------------------------------------------------------ controls
  function buildExamples() {
    const box = $("#examples");
    EXAMPLES.forEach(([name, smi]) => {
      const b = document.createElement("button");
      b.type = "button"; b.textContent = name; b.title = smi;
      b.onclick = () => { $("#smiles").value = smi; run(smi); };
      box.appendChild(b);
    });
    $("#query").addEventListener("submit", (e) => { e.preventDefault(); run($("#smiles").value.trim()); });
  }

  function buildLegend() {
    const ul = $("#legend");
    S.fams.forEach((f, i) => {
      const li = document.createElement("li");
      const b = document.createElement("button");
      b.type = "button"; b.setAttribute("aria-pressed", "true");
      b.innerHTML = `<i style="background:${famColor(f)}"></i>${FAMILY_LABEL[f] || f}`;
      b.onclick = () => {
        S.hidden.has(i) ? S.hidden.delete(i) : S.hidden.add(i);
        b.setAttribute("aria-pressed", String(!S.hidden.has(i)));
        draw();
      };
      li.appendChild(b); ul.appendChild(li);
    });
  }

  function buildNoteFilter() {
    $("#noteList").innerHTML = S.tasks.map((t) => `<option value="${t}">`).join("");
    $("#noteSearch").addEventListener("input", (e) => {
      S.note = S.tasks.indexOf(e.target.value.trim().toLowerCase());
      draw();
    });
  }

  // ------------------------------------------------------------------ prediction
  async function run(smiles) {
    if (!smiles) return;
    note("");
    const btn = $("#query button");
    if (S.api) {
      btn.disabled = true; btn.textContent = "Predicting…";
      try {
        const r = await fetch("api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ smiles }) });
        const j = await r.json();
        if (!r.ok) throw new Error(j.detail || "Prediction failed.");
        S.live = j; S.selected = { kind: "live", data: j };
        render(S.selected); draw(); pulse();
      } catch (err) { note(err.message, true); }
      finally { btn.disabled = false; btn.textContent = "Predict odor"; }
      return;
    }
    const idx = lookup(smiles);
    if (idx == null) {
      note("That molecule isn't in the dataset, and live prediction needs the API server. Start it with: uvicorn server.app:app", true);
      return;
    }
    select(idx);
  }

  async function select(i) {
    S.selected = { kind: "dataset", index: i };
    render(S.selected); draw();
    if (S.api) {   // fetch true 256-d neighbours and uncertainty from the server
      try {
        const r = await fetch("api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ smiles: S.mols[i].s }) });
        if (r.ok && S.selected.index === i) { S.selected.data = await r.json(); render(S.selected); }
      } catch (_) {}
    }
  }

  // ------------------------------------------------------------------ panel
  function render(sel) {
    $("#panelEmpty").hidden = true; $("#panelBody").hidden = false;
    let smiles, preds, truth = null, props = null, neighbors;
    if (sel.kind === "live" || sel.data) {
      const d = sel.data;
      smiles = d.smiles; preds = d.predictions.slice(0, 8); props = d.properties;
      const ki = sel.kind === "dataset" ? sel.index : d.known_index;
      if (ki != null) truth = S.mols[ki].l.map((t) => S.tasks[t]);
      neighbors = d.neighbors.map((n) => ({ i: n.index, sim: `${fmt(n.similarity, 2)} cosine similarity` }));
    } else {
      const m = S.mols[sel.index];
      smiles = m.s; truth = m.l.map((t) => S.tasks[t]);
      preds = m.p.map(([t, p]) => ({ label: S.tasks[t], p }));
      neighbors = mapNeighbors(m).map((j) => ({ i: j, sim: "close on the map" }));
    }
    $("#structure").innerHTML = svgFor(smiles, 320, 190);
    $("#molSmiles").textContent = smiles;
    if (!props && S.rdkit) {
      const mol = S.rdkit.get_mol(smiles);
      if (mol) { const d = JSON.parse(mol.get_descriptors()); props = { formula: "", mw: d.amw.toFixed(2), heavy_atoms: d.NumHeavyAtoms, logp: d.CrippenClogP.toFixed(2) }; mol.delete(); }
    }
    $("#molProps").innerHTML = props
      ? `${props.formula ? `<dt>Formula</dt><dd>${props.formula}</dd>` : ""}<dt>Mass</dt><dd>${props.mw}</dd><dt>Atoms</dt><dd>${props.heavy_atoms}</dd><dt>logP</dt><dd>${props.logp}</dd>`
      : "";

    const truthSet = new Set(truth || []);
    $("#notes").innerHTML = preds.map((p) => {
      const c = famColor(S.famOf[p.label]);
      const sd = p.sd ? `<em style="left:${Math.max(0, p.p - p.sd) * 100}%;width:${Math.min(1, 2 * p.sd) * 100}%"></em>` : "";
      return `<li><span class="${truthSet.has(p.label) ? "hit" : ""}">${p.label}</span>
        <span class="bar" role="img" aria-label="${Math.round(p.p * 100)} percent"><span style="width:${p.p * 100}%;background:${c}"></span>${sd}</span>
        <span class="pct">${Math.round(p.p * 100)}%</span></li>`;
    }).join("");

    $("#truthWrap").hidden = !truth;
    if (truth) $("#truth").innerHTML = truth.map((t) => `<b>${t}</b>`).join(", ");

    $("#neighbors").innerHTML = neighbors.map(({ i, sim }) => {
      const m = S.mols[i];
      return `<li><button type="button" data-i="${i}"><div class="nsvg">${svgFor(m.s, 150, 74)}</div>
        ${m.l.slice(0, 3).map((t) => S.tasks[t]).join(", ")}<small>${sim}</small></button></li>`;
    }).join("");
    $("#neighbors").querySelectorAll("button").forEach((b) => (b.onclick = () => select(+b.dataset.i)));
  }

  function mapNeighbors(m) {
    return S.mols.map((o, j) => [j, (o.x - m.x) ** 2 + (o.y - m.y) ** 2]).filter(([j, d]) => d > 0)
      .sort((a, b) => a[1] - b[1]).slice(0, 6).map(([j]) => j);
  }

  // ------------------------------------------------------------------ map
  let cv, ctx, W = 0, H = 0, dpr = 1, pulseT = 0;
  const PAD = 40;
  function initMap() {
    cv = $("#mapCanvas"); ctx = cv.getContext("2d");
    const ro = new ResizeObserver(resize); ro.observe(cv.parentElement);
    let drag = null;
    cv.addEventListener("wheel", (e) => {
      e.preventDefault();
      const [mx, my] = mouse(e), f = Math.exp(-e.deltaY * 0.0015);
      const k = Math.min(30, Math.max(0.8, S.view.k * f)), r = k / S.view.k;
      S.view.x = mx - (mx - S.view.x) * r; S.view.y = my - (my - S.view.y) * r; S.view.k = k;
      draw();
    }, { passive: false });
    cv.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, vx: S.view.x, vy: S.view.y, moved: false }; cv.setPointerCapture(e.pointerId); });
    cv.addEventListener("pointermove", (e) => {
      if (drag) {
        const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
        if (Math.abs(dx) + Math.abs(dy) > 3) { drag.moved = true; cv.classList.add("dragging"); $("#mapTip").hidden = true; }
        if (drag.moved) { S.view.x = drag.vx + dx; S.view.y = drag.vy + dy; draw(); return; }
      }
      hover(e);
    });
    cv.addEventListener("pointerup", (e) => {
      cv.classList.remove("dragging");
      if (drag && !drag.moved) { const i = nearest(...mouse(e)); if (i != null) select(i); }
      drag = null;
    });
    cv.addEventListener("pointerleave", () => ($("#mapTip").hidden = true));
    $("#resetView").onclick = () => { S.view = { k: 1, x: 0, y: 0 }; draw(); };
  }
  function resize() {
    const r = cv.parentElement.getBoundingClientRect();
    dpr = window.devicePixelRatio || 1; W = r.width; H = r.height;
    cv.width = W * dpr; cv.height = H * dpr; draw();
  }
  const mouse = (e) => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  function toScreen(x, y) {
    // leave room for the filter bar on top and the legend underneath
    const top = W < 700 ? 92 : 64, bottom = W < 700 ? 130 : 96, s = Math.min(W - PAD * 2, H - top - bottom);
    const ox = (W - s) / 2, oy = top + (H - top - bottom - s) / 2;
    return [(ox + x * s) * S.view.k + S.view.x, (oy + (1 - y) * s) * S.view.k + S.view.y];
  }
  function visible(m) { return !S.hidden.has(m.f); }
  function draw() {
    if (!ctx || !W) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const r = Math.min(4.5, 2.1 * Math.sqrt(S.view.k));
    const hl = S.note;
    const colors = S.fams.map(famColor);
    // dim layer first, highlighted layer on top
    for (let pass = 0; pass < 2; pass++) {
      S.mols.forEach((m) => {
        if (!visible(m)) return;
        const on = hl < 0 || m.l.includes(hl);
        if ((pass === 0) === on && hl >= 0) return;
        const [x, y] = toScreen(m.x, m.y);
        if (x < -5 || y < -5 || x > W + 5 || y > H + 5) return;
        ctx.globalAlpha = hl >= 0 ? (on ? 0.95 : 0.12) : 0.72;
        ctx.fillStyle = hl >= 0 && !on ? "#8a83b3" : colors[m.f];
        ctx.beginPath(); ctx.arc(x, y, on && hl >= 0 ? r + 1.8 : r, 0, 6.283); ctx.fill();
      });
      if (hl < 0) break;
    }
    ctx.globalAlpha = 1;
    const sel = S.selected;
    if (sel && sel.kind === "dataset") ring(S.mols[sel.index], "#ffffff");
    if (S.live && sel && sel.kind === "live") liveMarker(S.live.xy);
  }
  function ring(m, c) {
    const [x, y] = toScreen(m.x, m.y);
    ctx.strokeStyle = c; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(x, y, 8, 0, 6.283); ctx.stroke();
  }
  function liveMarker([mx, my]) {
    const [x, y] = toScreen(mx, my);
    const t = pulseT;
    if (t > 0) {
      ctx.strokeStyle = `rgba(255,255,255,${0.6 * t})`; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(x, y, 10 + (1 - t) * 40, 0, 6.283); ctx.stroke();
    }
    ctx.fillStyle = "#fff"; ctx.strokeStyle = "#191630"; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.arc(x, y, 7, 0, 6.283); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#fff"; ctx.font = "600 13px 'Bricolage Grotesque', sans-serif";
    const label = "your molecule", tw = ctx.measureText(label).width;
    const flip = x + 12 + tw > W - 8;   // keep the label inside the map near the right edge
    ctx.fillText(label, flip ? x - 12 - tw : x + 12, y + 4);
  }
  function pulse() {   // the one deliberate animation: the live molecule lands on the map
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let n = 0;
    const step = () => { n++; pulseT = 1 - (n % 60) / 60; draw(); if (n < 180) requestAnimationFrame(step); else { pulseT = 0; draw(); } };
    requestAnimationFrame(step);
  }
  function nearest(mx, my) {
    let best = null, bd = 100;
    S.mols.forEach((m, i) => {
      if (!visible(m)) return;
      if (S.note >= 0 && !m.l.includes(S.note)) return;
      const [x, y] = toScreen(m.x, m.y), d = (x - mx) ** 2 + (y - my) ** 2;
      if (d < bd) { bd = d; best = i; }
    });
    return best;
  }
  function hover(e) {
    const [mx, my] = mouse(e), i = nearest(mx, my), tip = $("#mapTip");
    if (i == null) { tip.hidden = true; return; }
    const m = S.mols[i];
    tip.innerHTML = `<div class="tip-svg">${svgFor(m.s, 200, 120)}</div><code>${esc(m.s)}</code>${m.l.map((t) => S.tasks[t]).join(", ")}`;
    tip.hidden = false;
    const tx = mx + 240 > W ? mx - 236 : mx + 16, ty = Math.min(my + 12, H - tip.offsetHeight - 8);
    tip.style.left = tx + "px"; tip.style.top = Math.max(8, ty) + "px";
  }

  // ------------------------------------------------------------------ charts
  const NS = (w, h, body) => `<svg viewBox="0 0 ${w} ${h}" role="img">${body}</svg>`;
  function drawCompare() {
    const m = S.res.metrics;
    const rows = [
      ["Fingerprint random forest", m.rf_baseline_auroc, "this split", "#8a83b3"],
      [`Single MPNN (mean of ${m.per_model_auroc.length})`, m.single_auroc_mean, "this split", "#a99cf0"],
      [`${m.per_model_auroc.length}-model MPNN ensemble`, m.ensemble_auroc, "this split", "#cdbeff"],
      ["OpenPOM, reported", m.reference.openpom_5fold_cv, "5-fold CV", "#6b648f"],
    ];
    const w = 560, rowH = 52, h = rows.length * rowH + 34, x0 = 200, x1 = w - 60;
    const lo = 0.8, hi = 0.92, X = (v) => x0 + ((v - lo) / (hi - lo)) * (x1 - x0);
    let g = `<g class="grid">`;
    for (let v = lo; v <= hi + 1e-9; v += 0.02) g += `<line x1="${X(v)}" x2="${X(v)}" y1="0" y2="${h - 26}"/><text x="${X(v)}" y="${h - 8}" text-anchor="middle">${v.toFixed(2)}</text>`;
    g += `</g>`;
    rows.forEach(([name, v, sub, c], i) => {
      const y = i * rowH + 26;
      g += `<text class="lbl" x="0" y="${y - 2}">${name}</text><text x="0" y="${y + 15}">${sub}</text>
        <line x1="${X(lo)}" x2="${X(Math.max(lo, v))}" y1="${y}" y2="${y}" stroke="${c}" stroke-width="2"/>
        <circle cx="${X(v)}" cy="${y}" r="7" fill="${c}"/><text class="val" x="${X(v) + 13}" y="${y + 4}">${fmt(v)}</text>`;
      if (name.startsWith("Single")) g += `<line x1="${X(v - m.single_auroc_std)}" x2="${X(v + m.single_auroc_std)}" y1="${y}" y2="${y}" stroke="${c}" stroke-width="6" stroke-opacity=".35" stroke-linecap="round"/>`;
    });
    $("#chartCompare").innerHTML = NS(w, h, g);
  }

  function drawCurves() {
    const hs = S.res.histories, w = 560, h = 300, l = 44, r = 12, t = 10, b = 34;
    const n = hs[0].length;
    const all = hs.flat().map((d) => d.valid_auroc);
    const lo = Math.floor(Math.min(...all) * 20) / 20, hi = Math.ceil(Math.max(...all) * 50) / 50;
    const X = (e) => l + ((e - 1) / (n - 1)) * (w - l - r), Y = (v) => t + (1 - (v - lo) / (hi - lo)) * (h - t - b);
    let g = `<g class="grid">`;
    for (let v = lo; v <= hi + 1e-9; v += 0.05) g += `<line x1="${l}" x2="${w - r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${l - 8}" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(2)}</text>`;
    for (let e = 10; e <= n; e += 10) g += `<text x="${X(e)}" y="${h - 12}" text-anchor="middle">${e}</text>`;
    g += `<text x="${w - r}" y="${h}" text-anchor="end">epoch</text></g>`;
    hs.forEach((hist) => {
      g += `<polyline fill="none" stroke="#cdbeff" stroke-opacity=".35" stroke-width="1.2" points="${hist.map((d) => `${X(d.epoch)},${Y(d.valid_auroc)}`).join(" ")}"/>`;
    });
    const mean = hs[0].map((_, i) => hs.reduce((s, hh) => s + hh[i].valid_auroc, 0) / hs.length);
    g += `<polyline fill="none" stroke="#f4f1fb" stroke-width="2.4" points="${mean.map((v, i) => `${X(i + 1)},${Y(v)}`).join(" ")}"/>`;
    g += `<text class="val" x="${X(n) - 4}" y="${Y(mean[n - 1]) - 10}" text-anchor="end">mean ${fmt(mean[n - 1])}</text>`;
    $("#chartCurves").innerHTML = NS(w, h, g);
    const ec = S.res.metrics.ensemble_size_curve;
    $("#curveNote").textContent = `Averaging models helps: test ROC-AUC rises from ${fmt(ec[0])} with one model to ${fmt(ec[ec.length - 1])} with ${ec.length}. Each model took about ${Math.round(S.res.train_seconds_per_model / 60)} minutes on a laptop CPU, with five training in parallel.`;
  }

  function buildLabels() {
    const list = $("#labelList"), pl = S.res.per_label;
    const rows = pl.map((d, i) => {
      const b = document.createElement("button");
      b.type = "button"; b.className = "label-row"; b.setAttribute("role", "option");
      b.dataset.label = d.label;
      const c = famColor(S.famOf[d.label]);
      b.innerHTML = `<span class="rank">${i + 1}</span><span>${d.label}</span><span class="track"><span style="width:${Math.max(0, (d.auroc - 0.5) / 0.5) * 100}%;background:${c}"></span></span><span class="n" title="positive molecules in the test set">n=${d.n_test_pos}</span><span class="score">${fmt(d.auroc, 2)}</span>`;
      b.onclick = () => showRoc(d, b, true);
      list.appendChild(b);
      return b;
    });
    $("#labelSearch").addEventListener("input", (e) => {
      const q = e.target.value.trim().toLowerCase();
      rows.forEach((r) => (r.hidden = q && !r.dataset.label.includes(q)));
    });
    const start = pl.find((d) => d.label === "fruity") || pl[0];
    showRoc(start, rows[pl.indexOf(start)]);
  }

  function showRoc(d, row, highlight = false) {
    document.querySelectorAll(".label-row").forEach((r) => r.setAttribute("aria-selected", String(r === row)));
    // plot area: x from L to R, y from T (tpr=1) to B (tpr=0)
    const s = 360, L = 40, R = 350, T = 24, B = 320, c = famColor(S.famOf[d.label]);
    const X = (v) => L + v * (R - L), Y = (v) => B - v * (B - T);
    let g = `<g class="grid"><rect x="${L}" y="${T}" width="${R - L}" height="${B - T}" fill="none" stroke="var(--line)"/><line x1="${X(0)}" y1="${Y(0)}" x2="${X(1)}" y2="${Y(1)}" stroke-dasharray="4 4"/>`;
    [0, 0.5, 1].forEach((v) => (g += `<text x="${X(v)}" y="${B + 18}" text-anchor="middle">${v}</text><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`));
    g += `<text x="${R}" y="${B + 36}" text-anchor="end">false positive rate</text><text x="${L}" y="${T - 10}">true positive rate</text></g>`;
    const pts = d.roc.map(([x, y]) => `${X(x)},${Y(y)}`).join(" ");
    g += `<polygon fill="${c}" fill-opacity=".14" points="${X(0)},${Y(0)} ${pts} ${X(1)},${Y(0)}"/>`;
    g += `<polyline fill="none" stroke="${c}" stroke-width="2.5" points="${pts}"/>`;
    $("#chartRoc").innerHTML = NS(s, s, g);
    $("#rocTitle").textContent = `ROC curve for “${d.label}”`;
    $("#rocStats").innerHTML = `<div><dt>ROC-AUC</dt><dd>${fmt(d.auroc)}</dd></div><div><dt>Avg. precision</dt><dd>${fmt(d.auprc)}</dd></div><div><dt>Test positives</dt><dd>${d.n_test_pos}</dd></div>`;
    if (highlight) { S.note = S.tasks.indexOf(d.label); $("#noteSearch").value = d.label; draw(); }
  }

  function buildSetup() {
    const c = S.res.config, d = S.res.dataset;
    const items = [
      ["Molecules", `${d.n_molecules.toLocaleString("en-US")} (train ${d.n_train} / valid ${d.n_valid} / test ${d.n_test})`],
      ["Odor labels", d.n_labels],
      ["Ensemble", `${S.res.histories.length} models, different seeds`],
      ["Epochs", c.epochs],
      ["Batch size", c.batch_size],
      ["Optimiser", `Adam, lr ${c.lr} halved every 640 steps`],
      ["Regularisation", "L1 + L2 (1e-5), dropout 0.12"],
      ["Parameters", "2.09 M per model"],
    ];
    $("#setup").innerHTML = items.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  }

  boot();
})();
