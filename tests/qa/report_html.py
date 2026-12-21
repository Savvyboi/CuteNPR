"""Generates an offline-safe, dark Lookdev Studio HTML Visual QA & Performance Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CuteNPR — Visual QA, Lookdev &amp; Performance Dashboard</title>
<style>
  :root {
    --bg: #121418;
    --surface: #1a1d24;
    --surface-2: #222630;
    --border: #2e3442;
    --text: #e6eaf2;
    --muted: #8f98ab;
    --accent: #6aa9ff;
    --pass: #3ccf8e;
    --warn: #f5b942;
    --fail: #ff6b6b;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    background: var(--bg); color: var(--text);
    font-family: var(--sans); font-size: 13px; line-height: 1.45;
  }
  .wrap { max-width: 1460px; margin: 0 auto; padding: 18px 22px 48px; }
  header.topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; padding: 14px 18px; background: var(--surface);
    border: 1px solid var(--border); border-radius: 10px;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand h1 { margin: 0; font-size: 17px; font-weight: 650; letter-spacing: -0.01em; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 11px;
    letter-spacing: 0.04em; text-transform: uppercase;
  }
  .pill.pass { background: rgba(60, 207, 142, 0.14); color: var(--pass); border: 1px solid rgba(60, 207, 142, 0.35); }
  .pill.fail { background: rgba(255, 107, 107, 0.14); color: var(--fail); border: 1px solid rgba(255, 107, 107, 0.35); }
  .pill.warn { background: rgba(245, 185, 66, 0.14); color: var(--warn); border: 1px solid rgba(245, 185, 66, 0.35); }
  .meta { color: var(--muted); font-family: var(--mono); font-size: 11.5px; display: flex; flex-wrap: wrap; gap: 14px; }
  .kpis {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 12px; margin-top: 14px;
  }
  .kpi {
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 13px 16px;
  }
  .kpi .k-label { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; }
  .kpi .k-val { font-size: 22px; font-weight: 700; margin-top: 4px; font-family: var(--mono); }
  .kpi .k-sub { color: var(--muted); font-size: 11.5px; margin-top: 2px; }
  nav.tabs {
    display: flex; gap: 6px; margin-top: 16px; border-bottom: 1px solid var(--border); padding-bottom: 8px;
  }
  nav.tabs button {
    background: transparent; color: var(--muted); border: 1px solid transparent;
    padding: 7px 14px; border-radius: 7px; font-size: 13px; font-weight: 600; cursor: pointer;
  }
  nav.tabs button:hover { color: var(--text); background: var(--surface); }
  nav.tabs button.active {
    color: var(--text); background: var(--surface-2); border-color: var(--border);
  }
  section.tab-panel { display: none; margin-top: 16px; }
  section.tab-panel.active { display: block; }
  .card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 16px; margin-bottom: 16px;
  }
  .card h2 {
    margin: 0 0 12px; font-size: 14px; font-weight: 650; color: var(--text);
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
  }
  .controls {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 12px;
  }
  select, button.btn {
    background: var(--surface-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 10px; font-size: 12px; cursor: pointer;
  }
  button.btn:hover, select:hover { border-color: #4a556c; }
  button.btn.active { background: #263449; border-color: var(--accent); color: #fff; }
  .checker {
    background-image:
      linear-gradient(45deg, #252932 25%, transparent 25%),
      linear-gradient(-45deg, #252932 25%, transparent 25%),
      linear-gradient(45deg, transparent 75%, #252932 75%),
      linear-gradient(-45deg, transparent 75%, #252932 75%);
    background-size: 18px 18px;
    background-position: 0 0, 0 9px, 9px -9px, -9px 0;
    background-color: #191c22;
  }
  .wb-stage {
    position: relative; width: 100%; max-width: 960px; margin: 0 auto;
    border: 1px solid var(--border); border-radius: 8px; overflow: hidden;
    background: #0d0f13; user-select: none;
  }
  .wb-wipe { position: relative; width: 100%; aspect-ratio: 4 / 3; overflow: hidden; cursor: ew-resize; }
  .wb-wipe img {
    position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; pointer-events: none;
  }
  .wb-top-wrap { position: absolute; inset: 0; overflow: hidden; }
  .wb-handle {
    position: absolute; top: 0; bottom: 0; width: 2px; background: var(--accent);
    box-shadow: 0 0 8px rgba(106, 169, 255, 0.7); pointer-events: none;
  }
  .wb-handle::after {
    content: "⇆"; position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
    width: 26px; height: 26px; border-radius: 50%; background: var(--accent); color: #0c1118;
    font-weight: 700; display: grid; place-items: center; font-size: 13px;
  }
  .wb-tag {
    position: absolute; top: 10px; padding: 3px 8px; border-radius: 4px;
    background: rgba(12, 14, 18, 0.8); border: 1px solid var(--border);
    font-family: var(--mono); font-size: 11px; pointer-events: none; z-index: 5;
  }
  .wb-tag.left { left: 10px; }
  .wb-tag.right { right: 10px; }
  .wb-sbs { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; padding: 8px; }
  .wb-sbs figure { margin: 0; position: relative; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; }
  .wb-sbs img { display: block; width: 100%; height: auto; }
  .wb-single img { display: block; width: 100%; max-height: 700px; object-fit: contain; }
  .loupe {
    position: fixed; width: 168px; height: 168px; border-radius: 8px;
    border: 2px solid var(--accent); box-shadow: 0 8px 26px rgba(0, 0, 0, 0.65);
    pointer-events: none; display: none; z-index: 100;
    background-repeat: no-repeat; image-rendering: pixelated; background-color: #0d0f13;
  }
  .loupe::after {
    content: ""; position: absolute; left: 50%; top: 50%; width: 10px; height: 10px;
    transform: translate(-50%, -50%); border: 1px solid rgba(255, 255, 255, 0.85);
  }
  .metrics-bar {
    display: flex; flex-wrap: wrap; gap: 16px; margin-top: 12px; padding: 10px 14px;
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 7px;
    font-family: var(--mono); font-size: 12px;
  }
  .metrics-bar span b { color: var(--muted); font-weight: 500; margin-right: 4px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 12px; }
  .grid.aovs { grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); }
  .tile {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px;
    overflow: hidden; cursor: pointer; transition: border-color 0.15s ease;
  }
  .tile:hover { border-color: var(--accent); }
  .tile .img-wrap { aspect-ratio: 4 / 3; overflow: hidden; display: grid; place-items: center; background: #0e1015; }
  .tile img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .tile .cap { padding: 8px 10px; display: flex; align-items: center; justify-content: space-between; gap: 6px; }
  .tile .cap .t { font-weight: 600; font-size: 12px; }
  .tile .cap .s { color: var(--muted); font-family: var(--mono); font-size: 11px; }
  .tt-wrap { display: grid; grid-template-columns: minmax(280px, 640px) 1fr; gap: 16px; align-items: center; }
  @media (max-width: 820px) { .tt-wrap { grid-template-columns: 1fr; } .wb-sbs { grid-template-columns: 1fr; } }
  .tt-frame { border: 1px solid var(--border); border-radius: 8px; overflow: hidden; background: #0d0f13; }
  .tt-frame img { display: block; width: 100%; height: auto; }
  input[type="range"] { width: 100%; accent-color: var(--accent); }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td {
    text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top;
  }
  th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }
  td.mono { font-family: var(--mono); }
  details summary { cursor: pointer; color: var(--accent); font-size: 11.5px; }
  pre.log {
    margin: 8px 0 0; padding: 10px; background: #0d0f13; border: 1px solid var(--border);
    border-radius: 6px; overflow-x: auto; max-height: 260px; font-family: var(--mono); font-size: 11px;
    color: #c8d0df; white-space: pre-wrap;
  }
  .charts-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 960px) { .charts-2 { grid-template-columns: 1fr; } }
  .chart-box { background: #14171d; border: 1px solid var(--border); border-radius: 8px; padding: 12px; }
  .chart-box h3 { margin: 0 0 8px; font-size: 12.5px; color: var(--muted); font-weight: 600; }
  .budget-row { margin-bottom: 10px; }
  .budget-row .br-top { display: flex; justify-content: space-between; font-family: var(--mono); font-size: 11.5px; margin-bottom: 4px; }
  .bar-bg { height: 10px; background: #262b36; border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 999px; }
  .muted { color: var(--muted); }
  .empty-note { color: var(--muted); padding: 20px; text-align: center; }
</style>
</head>
<body>
<div class="wrap">
  <header class="topbar">
    <div class="brand">
      <h1>CuteNPR Visual QA Dashboard</h1>
      <span id="overall-pill" class="pill pass">PASS</span>
    </div>
    <div class="meta" id="meta-line"></div>
  </header>

  <div class="kpis" id="kpi-row"></div>

  <nav class="tabs" id="tab-nav">
    <button data-tab="lookdev" class="active">Lookdev &amp; Visual QA</button>
    <button data-tab="perf">Performance Benchmarks</button>
    <button data-tab="bugs">Bug &amp; Regression Matrix</button>
  </nav>

  <!-- TAB 1: LOOKDEV -->
  <section id="tab-lookdev" class="tab-panel active">
    <div id="lookdev-missing" class="card empty-note" style="display:none">
      Lookdev suite was not executed in this run. Run <code>python tests/qa_suite.py --suite lookdev</code>.
    </div>
    <div id="lookdev-content">
      <div class="card">
        <h2>
          <span>Compare Workbench</span>
          <span class="muted" id="cursor-info" style="font-family:var(--mono);font-size:11px">Hover image for pixel coords · Space = Blink</span>
        </h2>
        <div class="controls">
          <select id="cmp-preset" title="Curated comparison"></select>
          <span class="muted">L:</span>
          <select id="cmp-left" title="Left image"></select>
          <span class="muted">R:</span>
          <select id="cmp-right" title="Right image"></select>
          <span style="flex:1"></span>
          <button class="btn active" data-mode="wipe">Split Wipe</button>
          <button class="btn" data-mode="sbs">Side-by-Side</button>
          <button class="btn" data-mode="diff">Diff ×10</button>
          <button class="btn" data-mode="blink">Blink</button>
          <button class="btn" id="btn-loupe">Loupe: Off</button>
          <button class="btn" id="btn-checker">Checker</button>
        </div>
        <div class="wb-stage" id="wb-stage"></div>
        <div class="metrics-bar" id="wb-metrics"></div>
      </div>

      <div class="card" id="turntable-card">
        <h2>
          <span>360° Turntable Scrubber</span>
          <span class="muted" id="tt-meta" style="font-family:var(--mono);font-size:11px"></span>
        </h2>
        <div class="tt-wrap">
          <div class="tt-frame"><img id="tt-img" alt="Turntable frame"></div>
          <div>
            <div class="controls">
              <button class="btn" id="tt-play">▶ Play</button>
              <span id="tt-angle" style="font-family:var(--mono);font-size:14px;font-weight:700">0°</span>
            </div>
            <input type="range" id="tt-slider" min="0" max="0" value="0">
            <p class="muted" style="margin-top:10px">
              Inspect outline thickness stability, shadow anchoring, cross-hatch swimming, and specular highlight continuity across angles.
            </p>
            <div class="controls" style="margin-top:12px">
              <a id="sheet-link" href="lookdev_contact_sheet.png" target="_blank" style="color:var(--accent);text-decoration:none;font-weight:600">Open Full Contact Sheet PNG ↗</a>
            </div>
          </div>
        </div>
      </div>

      <div class="card">
        <h2>Preset Matrix &amp; Classic Scenes <span class="muted" style="font-weight:400;font-size:11.5px">Click any card to inspect in Workbench</span></h2>
        <div class="grid" id="gallery-grid"></div>
      </div>

      <div class="card">
        <h2>AOV Breakdown Strip</h2>
        <div class="grid aovs" id="aov-grid"></div>
      </div>

      <div class="card">
        <h2>Calibration &amp; Diagnostic Passes</h2>
        <div class="grid" id="diag-grid"></div>
      </div>
    </div>
  </section>

  <!-- TAB 2: PERFORMANCE -->
  <section id="tab-perf" class="tab-panel">
    <div id="perf-missing" class="card empty-note" style="display:none">
      Performance suite was not executed in this run. Run <code>python tests/qa_suite.py --suite perf</code>.
    </div>
    <div id="perf-content">
      <div class="charts-2">
        <div class="chart-box">
          <h3>Resolution Scaling — GPU Render vs Total Frame Time (ms)</h3>
          <div id="chart-res"></div>
        </div>
        <div class="chart-box">
          <h3>Preset Cost at 1280×720 RGBA32F (ms)</h3>
          <div id="chart-preset"></div>
        </div>
      </div>
      <div class="card" style="margin-top:16px">
        <h2>Latency &amp; Memory Budgets</h2>
        <div id="perf-budgets"></div>
      </div>
      <div class="charts-2">
        <div class="chart-box">
          <h3>Orbit Sidecar Memory Trace (RSS MB)</h3>
          <div id="chart-rss"></div>
        </div>
        <div class="chart-box">
          <h3>Orbit Per-Frame Time Trace (ms)</h3>
          <div id="chart-orbit"></div>
        </div>
      </div>
      <div class="card" style="margin-top:16px">
        <h2>Detailed Timing Table</h2>
        <table id="perf-table"></table>
      </div>
    </div>
  </section>

  <!-- TAB 3: BUGS & CHECKS -->
  <section id="tab-bugs" class="tab-panel">
    <div class="card">
      <h2>Unified Check Matrix (Bug Suite · Performance Budgets · Lookdev Health)</h2>
      <table id="checks-table"></table>
    </div>
  </section>
</div>

<div class="loupe" id="loupe"></div>

<script id="qa-data" type="application/json">__QA_DATA_JSON__</script>
<script>
(function() {
  const DATA = JSON.parse(document.getElementById("qa-data").textContent);
  const el = (id) => document.getElementById(id);

  // Header & KPIs
  const allChecks = []
    .concat(DATA.bug ? DATA.bug.checks : [])
    .concat(DATA.perf ? DATA.perf.checks : [])
    .concat(DATA.lookdev ? DATA.lookdev.checks : []);
  const passCount = allChecks.filter(c => c.passed).length;
  const failCount = allChecks.length - passCount;

  const pill = el("overall-pill");
  if (failCount === 0 && allChecks.length > 0) { pill.textContent = "PASS"; pill.className = "pill pass"; }
  else if (failCount > 0) { pill.textContent = `FAIL (${failCount})`; pill.className = "pill fail"; }
  else { pill.textContent = "EMPTY"; pill.className = "pill warn"; }

  const adapterStr = (DATA.perf && DATA.perf.adapter) ? DATA.perf.adapter : "N/A";
  el("meta-line").innerHTML = [
    `<span>git: ${DATA.git_branch || "?"}@${DATA.git_sha || "?"}</span>`,
    `<span>blender: ${DATA.blender_version || "?"}</span>`,
    `<span>adapter: ${adapterStr}</span>`,
    `<span>${DATA.timestamp || ""}</span>`,
  ].join("");

  const res720 = DATA.perf && (DATA.perf.resolutions || []).find(r => r.width === 1280 && r.height === 720 && r.format === "rgba32f");
  const kpis = [
    {
      label: "All QA Checks",
      val: `${passCount}/${allChecks.length}`,
      sub: failCount === 0 ? "All assertions green" : `${failCount} failing check(s)`,
      color: failCount === 0 ? "var(--pass)" : "var(--fail)",
    },
    {
      label: "Min Golden SSIM",
      val: (DATA.lookdev && DATA.lookdev.min_golden_ssim != null) ? DATA.lookdev.min_golden_ssim.toFixed(5) : "—",
      sub: DATA.lookdev ? `${DATA.lookdev.passed_count}/${DATA.lookdev.total_checks} lookdev checks` : "not run",
      color: (DATA.lookdev && DATA.lookdev.min_golden_ssim > 0.98) ? "var(--pass)" : "var(--text)",
    },
    {
      label: "720p Viewport FPS",
      val: res720 ? `${res720.fps}` : "—",
      sub: res720 ? `GPU ${res720.gpu.mean_ms} ms · Total ${res720.total.mean_ms} ms` : "perf suite not run",
      color: "var(--accent)",
    },
    {
      label: "Orbit RSS Delta",
      val: DATA.perf ? `${DATA.perf.rss_delta_mb >= 0 ? "+" : ""}${DATA.perf.rss_delta_mb} MB` : "—",
      sub: DATA.perf ? `budget < +${DATA.perf.rss_budget_mb} MB` : "perf suite not run",
      color: (DATA.perf && DATA.perf.rss_delta_mb < 32) ? "var(--pass)" : "var(--warn)",
    },
  ];
  el("kpi-row").innerHTML = kpis.map(k =>
    `<div class="kpi"><div class="k-label">${k.label}</div><div class="k-val" style="color:${k.color}">${k.val}</div><div class="k-sub">${k.sub}</div></div>`
  ).join("");

  // Tabs
  document.querySelectorAll("#tab-nav button").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#tab-nav button").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      el("tab-" + btn.dataset.tab).classList.add("active");
    });
  });

  // --- TAB 1: LOOKDEV ---
  if (!DATA.lookdev) {
    el("lookdev-missing").style.display = "block";
    el("lookdev-content").style.display = "none";
  } else {
    const LD = DATA.lookdev;
    const cmpPreset = el("cmp-preset");
    const cmpLeft = el("cmp-left");
    const cmpRight = el("cmp-right");
    const stage = el("wb-stage");
    const metricsBar = el("wb-metrics");
    const loupe = el("loupe");
    const cursorInfo = el("cursor-info");

    let mode = "wipe";
    let wipePct = 50;
    let blinkState = 0; // 0 = left, 1 = right
    let loupeZoom = 0; // 0, 4, 8
    let checkerOn = false;
    let activeLeft = "";
    let activeRight = "";
    let activeDiff = "";
    let activeMetrics = null;
    let activeNote = "";

    LD.comparisons.forEach((c, idx) => {
      const opt = document.createElement("option");
      opt.value = idx;
      opt.textContent = c.label;
      cmpPreset.appendChild(opt);
    });
    LD.all_images.forEach(im => {
      const o1 = new Option(im.label, im.path);
      const o2 = new Option(im.label, im.path);
      cmpLeft.add(o1);
      cmpRight.add(o2);
    });

    function loadComparison(c) {
      activeLeft = c.left;
      activeRight = c.right;
      activeDiff = c.diff || "";
      activeMetrics = c.metrics || null;
      activeNote = c.note || "";
      cmpLeft.value = c.left;
      cmpRight.value = c.right;
      renderWorkbench();
    }

    function selectCustomPair(leftPath, rightPath) {
      const match = LD.comparisons.find(c => c.left === leftPath && c.right === rightPath);
      if (match) {
        cmpPreset.value = LD.comparisons.indexOf(match);
        loadComparison(match);
      } else {
        activeLeft = leftPath;
        activeRight = rightPath;
        activeDiff = "";
        activeMetrics = null;
        activeNote = "Custom pair (metrics available for curated comparisons)";
        renderWorkbench();
      }
    }

    function attachLoupe(imgEl, srcPath) {
      imgEl.addEventListener("mousemove", (e) => {
        const rect = imgEl.getBoundingClientRect();
        const fx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        const fy = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
        const px = imgEl.naturalWidth ? Math.floor(fx * imgEl.naturalWidth) : 0;
        const py = imgEl.naturalHeight ? Math.floor(fy * imgEl.naturalHeight) : 0;
        cursorInfo.textContent = `px (${px}, ${py}) · ${imgEl.naturalWidth}×${imgEl.naturalHeight} · Space = Blink`;
        if (!loupeZoom) { loupe.style.display = "none"; return; }
        const size = 168;
        const bgW = rect.width * loupeZoom;
        const bgH = rect.height * loupeZoom;
        const bgX = -(fx * bgW - size / 2);
        const bgY = -(fy * bgH - size / 2);
        loupe.style.display = "block";
        loupe.style.left = Math.min(window.innerWidth - size - 12, e.clientX + 20) + "px";
        loupe.style.top = Math.min(window.innerHeight - size - 12, e.clientY + 20) + "px";
        loupe.style.backgroundImage = `url("${srcPath}")`;
        loupe.style.backgroundSize = `${bgW}px ${bgH}px`;
        loupe.style.backgroundPosition = `${bgX}px ${bgY}px`;
      });
      imgEl.addEventListener("mouseleave", () => { loupe.style.display = "none"; });
    }

    function renderWorkbench() {
      stage.className = "wb-stage" + (checkerOn ? " checker" : "");
      stage.innerHTML = "";
      if (mode === "wipe") {
        const box = document.createElement("div");
        box.className = "wb-wipe";
        const rightImg = document.createElement("img");
        rightImg.src = activeRight;
        const topWrap = document.createElement("div");
        topWrap.className = "wb-top-wrap";
        topWrap.style.clipPath = `inset(0 ${100 - wipePct}% 0 0)`;
        const leftImg = document.createElement("img");
        leftImg.src = activeLeft;
        topWrap.appendChild(leftImg);
        const handle = document.createElement("div");
        handle.className = "wb-handle";
        handle.style.left = wipePct + "%";
        const tL = document.createElement("div"); tL.className = "wb-tag left"; tL.textContent = "L: " + activeLeft.replace("images/", "");
        const tR = document.createElement("div"); tR.className = "wb-tag right"; tR.textContent = "R: " + activeRight.replace("images/", "");
        box.append(rightImg, topWrap, handle, tL, tR);
        stage.appendChild(box);

        let dragging = false;
        const updateWipe = (e) => {
          const rect = box.getBoundingClientRect();
          wipePct = Math.max(0, Math.min(100, ((e.clientX - rect.left) / rect.width) * 100));
          topWrap.style.clipPath = `inset(0 ${100 - wipePct}% 0 0)`;
          handle.style.left = wipePct + "%";
        };
        box.addEventListener("mousedown", (e) => { dragging = true; updateWipe(e); });
        window.addEventListener("mouseup", () => { dragging = false; });
        box.addEventListener("mousemove", (e) => { if (dragging) updateWipe(e); });
        attachLoupe(box, activeLeft);
      } else if (mode === "sbs") {
        const grid = document.createElement("div");
        grid.className = "wb-sbs";
        [[activeLeft, "L"], [activeRight, "R"]].forEach(([src, side]) => {
          const fig = document.createElement("figure");
          const img = document.createElement("img"); img.src = src;
          const tag = document.createElement("div"); tag.className = "wb-tag left"; tag.textContent = `${side}: ${src.replace("images/", "")}`;
          fig.append(img, tag); grid.appendChild(fig);
          attachLoupe(img, src);
        });
        stage.appendChild(grid);
      } else if (mode === "diff") {
        const wrap = document.createElement("div");
        wrap.className = "wb-single";
        if (activeDiff) {
          const img = document.createElement("img"); img.src = activeDiff;
          wrap.appendChild(img);
          attachLoupe(img, activeDiff);
        } else {
          wrap.innerHTML = `<div class="empty-note">Select a curated comparison to view its precomputed ×10 Inferno diff heatmap.</div>`;
        }
        stage.appendChild(wrap);
      } else if (mode === "blink") {
        const wrap = document.createElement("div");
        wrap.className = "wb-single"; wrap.style.position = "relative"; wrap.style.cursor = "pointer";
        const src = blinkState === 0 ? activeLeft : activeRight;
        const img = document.createElement("img"); img.src = src;
        const tag = document.createElement("div"); tag.className = "wb-tag left";
        tag.textContent = `BLINK (${blinkState === 0 ? "L" : "R"}): ${src.replace("images/", "")} — click or Space`;
        wrap.append(img, tag);
        wrap.addEventListener("click", () => { blinkState = 1 - blinkState; renderWorkbench(); });
        attachLoupe(img, src);
        stage.appendChild(wrap);
      }

      if (activeMetrics) {
        const parts = [
          `<span><b>SSIM</b>${activeMetrics.ssim}</span>`,
          `<span><b>PSNR</b>${activeMetrics.psnr_db == null ? "∞ dB" : activeMetrics.psnr_db + " dB"}</span>`,
          `<span><b>MAE</b>${activeMetrics.mae}</span>`,
          `<span><b>Max Diff</b>${activeMetrics.max_diff}/255</span>`,
          `<span><b>Changed</b>${activeMetrics.changed_pct}%</span>`,
        ];
        if (activeMetrics.silhouette_ssim != null) {
          parts.push(`<span><b>Silhouette SSIM</b>${activeMetrics.silhouette_ssim}</span>`);
        }
        if (activeNote) parts.push(`<span class="muted">${activeNote}</span>`);
        metricsBar.innerHTML = parts.join("");
      } else {
        metricsBar.innerHTML = `<span class="muted">${activeNote}</span>`;
      }
    }

    cmpPreset.addEventListener("change", () => loadComparison(LD.comparisons[Number(cmpPreset.value)]));
    cmpLeft.addEventListener("change", () => selectCustomPair(cmpLeft.value, cmpRight.value));
    cmpRight.addEventListener("change", () => selectCustomPair(cmpLeft.value, cmpRight.value));
    document.querySelectorAll("[data-mode]").forEach(b => {
      b.addEventListener("click", () => {
        document.querySelectorAll("[data-mode]").forEach(x => x.classList.remove("active"));
        b.classList.add("active");
        mode = b.dataset.mode;
        renderWorkbench();
      });
    });
    el("btn-loupe").addEventListener("click", (e) => {
      loupeZoom = loupeZoom === 0 ? 4 : (loupeZoom === 4 ? 8 : 0);
      e.target.textContent = loupeZoom ? `Loupe: ${loupeZoom}×` : "Loupe: Off";
      e.target.classList.toggle("active", loupeZoom > 0);
      if (!loupeZoom) loupe.style.display = "none";
    });
    el("btn-checker").addEventListener("click", (e) => {
      checkerOn = !checkerOn;
      e.target.classList.toggle("active", checkerOn);
      renderWorkbench();
    });
    document.addEventListener("keydown", (e) => {
      if (e.code === "Space" && mode === "blink") {
        e.preventDefault();
        blinkState = 1 - blinkState;
        renderWorkbench();
      }
    });

    const defaultCmp = LD.comparisons.find(c => c.id === "anime_vs_cycles") || LD.comparisons[0];
    if (defaultCmp) {
      cmpPreset.value = LD.comparisons.indexOf(defaultCmp);
      loadComparison(defaultCmp);
    }

    // Turntable
    if (LD.turntable && LD.turntable.length > 0) {
      const slider = el("tt-slider");
      const ttImg = el("tt-img");
      const ttAngle = el("tt-angle");
      const ttPlay = el("tt-play");
      slider.max = String(LD.turntable.length - 1);
      el("tt-meta").textContent = `${LD.turntable.length} angles · min adj SSIM=${LD.turntable_min_ssim ?? "—"}`;
      let ttTimer = null;
      const showTT = (i) => {
        const item = LD.turntable[i];
        ttImg.src = item.path;
        ttAngle.textContent = `${item.angle_deg}° (f${item.frame})`;
      };
      showTT(0);
      slider.addEventListener("input", () => showTT(Number(slider.value)));
      ttPlay.addEventListener("click", () => {
        if (ttTimer) {
          clearInterval(ttTimer); ttTimer = null; ttPlay.textContent = "▶ Play"; ttPlay.classList.remove("active");
        } else {
          ttPlay.textContent = "⏸ Pause"; ttPlay.classList.add("active");
          ttTimer = setInterval(() => {
            const next = (Number(slider.value) + 1) % LD.turntable.length;
            slider.value = String(next);
            showTT(next);
          }, 260);
        }
      });
    } else {
      el("turntable-card").style.display = "none";
    }

    // Gallery
    el("gallery-grid").innerHTML = LD.gallery.map(g => {
      const badge = g.golden_ssim != null
        ? `<span class="s" style="color:${g.golden_ssim > 0.98 ? "var(--pass)" : "var(--fail)"}">SSIM ${g.golden_ssim.toFixed(4)}</span>`
        : `<span class="s">${g.tag}</span>`;
      return `<div class="tile" data-inspect="${g.path}">
        <div class="img-wrap"><img src="${g.path}" alt="${g.title}"></div>
        <div class="cap"><span class="t">${g.title}</span>${badge}</div>
      </div>`;
    }).join("");

    // AOVs
    el("aov-grid").innerHTML = LD.aovs.map(a =>
      `<div class="tile" data-inspect="${a.path}">
        <div class="img-wrap"><img src="${a.path}" alt="${a.label}"></div>
        <div class="cap"><span class="t">${a.label}</span><span class="s">AOV</span></div>
      </div>`
    ).join("");

    // Diagnostics
    el("diag-grid").innerHTML = LD.diagnostics.map(d =>
      `<div class="tile" data-inspect="${d.path}">
        <div class="img-wrap ${d.checker ? "checker" : ""}"><img src="${d.path}" alt="${d.label}"></div>
        <div class="cap"><span class="t">${d.label}</span><span class="s">Diag</span></div>
      </div>`
    ).join("");

    document.querySelectorAll("[data-inspect]").forEach(tile => {
      tile.addEventListener("click", () => {
        const p = tile.dataset.inspect;
        const ref = LD.all_images.find(x => x.id === "lookdev_cycles_ref")?.path || activeRight;
        selectCustomPair(p, ref);
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
    });
  }

  // --- TAB 2: PERFORMANCE ---
  if (!DATA.perf) {
    el("perf-missing").style.display = "block";
    el("perf-content").style.display = "none";
  } else {
    const P = DATA.perf;

    function groupedBarSVG(items) {
      const W = 580, H = 250, padL = 44, padR = 16, padT = 18, padB = 46;
      const cw = W - padL - padR, ch = H - padT - padB;
      const maxV = Math.max(10, ...items.map(i => Math.max(i.gpu.mean_ms, i.total.mean_ms))) * 1.18;
      const bw = cw / items.length;
      let s = `<svg viewBox="0 0 ${W} ${H}" width="100%">`;
      for (let g = 0; g <= 4; g++) {
        const y = padT + ch - (g / 4) * ch;
        const v = ((g / 4) * maxV).toFixed(0);
        s += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#262c38" stroke-width="1"/>`;
        s += `<text x="${padL - 6}" y="${y + 4}" text-anchor="end" fill="#8f98ab" font-size="10" font-family="monospace">${v}</text>`;
      }
      items.forEach((it, idx) => {
        const x0 = padL + idx * bw + bw * 0.14;
        const barW = bw * 0.34;
        const gh = (it.gpu.mean_ms / maxV) * ch;
        const th = (it.total.mean_ms / maxV) * ch;
        s += `<rect x="${x0}" y="${padT + ch - gh}" width="${barW}" height="${gh}" rx="3" fill="#6aa9ff"/>`;
        s += `<rect x="${x0 + barW + 3}" y="${padT + ch - th}" width="${barW}" height="${th}" rx="3" fill="#3ccf8e"/>`;
        s += `<text x="${x0 + barW}" y="${padT + ch - Math.max(gh, th) - 5}" text-anchor="middle" fill="#e6eaf2" font-size="10" font-family="monospace">${it.fps}fps</text>`;
        const shortLbl = it.label.replace(" (", "\n(").split("\n")[0];
        const fmtLbl = it.format;
        s += `<text x="${x0 + barW}" y="${H - 22}" text-anchor="middle" fill="#c8d0df" font-size="10" font-family="monospace">${shortLbl}</text>`;
        s += `<text x="${x0 + barW}" y="${H - 10}" text-anchor="middle" fill="#8f98ab" font-size="9" font-family="monospace">${fmtLbl}</text>`;
      });
      s += `<rect x="${W - 150}" y="4" width="10" height="10" rx="2" fill="#6aa9ff"/><text x="${W - 135}" y="13" fill="#c8d0df" font-size="10">GPU ms</text>`;
      s += `<rect x="${W - 82}" y="4" width="10" height="10" rx="2" fill="#3ccf8e"/><text x="${W - 67}" y="13" fill="#c8d0df" font-size="10">Total ms</text>`;
      return s + `</svg>`;
    }

    function horizBarSVG(items) {
      const W = 580, rowH = 44, padL = 110, padR = 76, padT = 18;
      const H = padT + items.length * rowH + 14;
      const cw = W - padL - padR;
      const maxV = Math.max(5, ...items.map(i => i.total.mean_ms)) * 1.15;
      let s = `<svg viewBox="0 0 ${W} ${H}" width="100%">`;
      items.forEach((it, idx) => {
        const y = padT + idx * rowH;
        const tw = (it.total.mean_ms / maxV) * cw;
        const gw = (it.gpu.mean_ms / maxV) * cw;
        s += `<text x="${padL - 8}" y="${y + 20}" text-anchor="end" fill="#e6eaf2" font-size="11">${it.label}</text>`;
        s += `<rect x="${padL}" y="${y + 8}" width="${tw}" height="18" rx="3" fill="#3ccf8e" opacity="0.88"/>`;
        s += `<rect x="${padL}" y="${y + 8}" width="${gw}" height="18" rx="3" fill="#6aa9ff"/>`;
        s += `<text x="${padL + tw + 6}" y="${y + 21}" fill="#c8d0df" font-size="10" font-family="monospace">${it.total.mean_ms}ms (${it.fps}fps)</text>`;
      });
      return s + `</svg>`;
    }

    function lineSVG(pts, xKey, yKey, color, unit) {
      if (!pts || pts.length < 2) return `<div class="empty-note">Insufficient samples</div>`;
      const W = 580, H = 200, padL = 48, padR = 16, padT = 18, padB = 28;
      const cw = W - padL - padR, ch = H - padT - padB;
      const ys = pts.map(p => p[yKey]);
      const minY = Math.min(...ys), maxY = Math.max(...ys);
      const span = Math.max(1e-3, maxY - minY);
      const yLo = Math.max(0, minY - span * 0.15);
      const yHi = maxY + span * 0.2;
      const coords = pts.map((p, i) => {
        const x = padL + (i / (pts.length - 1)) * cw;
        const y = padT + ch - ((p[yKey] - yLo) / (yHi - yLo)) * ch;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      }).join(" ");
      let s = `<svg viewBox="0 0 ${W} ${H}" width="100%">`;
      for (let g = 0; g <= 3; g++) {
        const y = padT + ch - (g / 3) * ch;
        const v = (yLo + (g / 3) * (yHi - yLo)).toFixed(1);
        s += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#262c38" stroke-width="1"/>`;
        s += `<text x="${padL - 6}" y="${y + 4}" text-anchor="end" fill="#8f98ab" font-size="10" font-family="monospace">${v}</text>`;
      }
      s += `<polyline fill="none" stroke="${color}" stroke-width="2" points="${coords}"/>`;
      s += `<text x="${padL}" y="${H - 8}" fill="#8f98ab" font-size="10" font-family="monospace">f${pts[0][xKey]}</text>`;
      s += `<text x="${W - padR}" y="${H - 8}" text-anchor="end" fill="#8f98ab" font-size="10" font-family="monospace">f${pts[pts.length - 1][xKey]} (${unit})</text>`;
      return s + `</svg>`;
    }

    el("chart-res").innerHTML = groupedBarSVG(P.resolutions || []);
    el("chart-preset").innerHTML = horizBarSVG(P.presets_720p || []);
    el("chart-rss").innerHTML = lineSVG(P.rss_trace || [], "frame", "rss_mb", "#f5b942", "MB");
    el("chart-orbit").innerHTML = lineSVG(P.orbit_trace || [], "frame", "total_ms", "#6aa9ff", "ms");

    const budgets = [
      { label: "Cold Scene Sync (all meshes/tex)", val: P.cold_sync_ms, max: 500, unit: "ms", color: "var(--accent)" },
      { label: "Warm Camera-Only Sync", val: P.warm_sync_ms, max: 20, unit: "ms", color: "var(--pass)" },
      ...(P.preset_switch || []).map(sw => ({
        label: `Preset Switch → ${sw.preset}`,
        val: sw.latency_ms,
        max: sw.budget_ms,
        unit: "ms",
        color: sw.latency_ms < sw.budget_ms ? "var(--pass)" : "var(--fail)",
      })),
      {
        label: "Live WGSL Hot-Reload",
        val: P.hot_reload_ms ?? 0,
        max: P.hot_reload_budget_ms,
        unit: "ms",
        color: (P.hot_reload_ms != null && P.hot_reload_ms < P.hot_reload_budget_ms) ? "var(--pass)" : "var(--fail)",
      },
    ];
    el("perf-budgets").innerHTML = budgets.map(b => {
      const pct = Math.min(100, (b.val / b.max) * 100);
      return `<div class="budget-row">
        <div class="br-top"><span>${b.label}</span><span>${b.val.toFixed(2)} / ${b.max} ${b.unit}</span></div>
        <div class="bar-bg"><div class="bar-fill" style="width:${pct}%;background:${b.color}"></div></div>
      </div>`;
    }).join("");

    const rows = (P.resolutions || []).map(r =>
      `<tr>
        <td class="mono">${r.label}</td>
        <td class="mono">${r.gpu.mean_ms} ms</td>
        <td class="mono">${r.gpu.p95_ms} ms</td>
        <td class="mono">${r.total.mean_ms} ms</td>
        <td class="mono">${r.total.p95_ms} ms</td>
        <td class="mono">${r.ipc_overhead_ms} ms</td>
        <td class="mono"><b>${r.fps}</b></td>
      </tr>`
    ).join("");
    el("perf-table").innerHTML =
      `<thead><tr><th>Resolution / Format</th><th>GPU Mean</th><th>GPU P95</th><th>Total Mean</th><th>Total P95</th><th>IPC+Readback</th><th>FPS</th></tr></thead><tbody>${rows}</tbody>`;
  }

  // --- TAB 3: BUG & CHECK MATRIX ---
  function esc(str) {
    return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }
  const cRows = allChecks.map(c => {
    const status = c.passed
      ? `<span class="pill pass">PASS</span>`
      : `<span class="pill fail">FAIL</span>`;
    const dur = c.duration_ms != null ? `${(c.duration_ms / 1000).toFixed(2)}s` : "—";
    const logHtml = c.output
      ? `<details><summary>View log</summary><pre class="log">${esc(c.output)}</pre></details>`
      : "";
    return `<tr>
      <td>${status}</td>
      <td class="mono">${esc(c.category)}</td>
      <td><b>${esc(c.name)}</b>${logHtml}</td>
      <td class="mono">${esc(c.summary || "")}</td>
      <td class="mono">${dur}</td>
    </tr>`;
  }).join("");
  el("checks-table").innerHTML =
    `<thead><tr><th>Status</th><th>Suite</th><th>Check</th><th>Summary</th><th>Time</th></tr></thead><tbody>${cRows}</tbody>`;
})();
</script>
</body>
</html>
"""


def generate_html_report(report_data: dict[str, Any], out_dir: Path) -> Path:
    """Write self-contained offline-safe index.html dashboard to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Escape closing script tags defensively when embedding JSON.
    safe_json = json.dumps(report_data, indent=2).replace("</", "<\\/")
    html = _HTML_TEMPLATE.replace("__QA_DATA_JSON__", safe_json)
    out_path = out_dir / "index.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path
