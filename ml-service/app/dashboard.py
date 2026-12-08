DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AI Stock Pattern Recognition — Interactive Dashboard</title>
  <style>
    :root {
      --bg: #0b111e;
      --card: #121a2b;
      --elevated: #19243a;
      --border: #24324d;
      --text: #eef2f8;
      --muted: #93a3bd;
      --blue: #3b82f6;
      --green: #10b981;
      --amber: #f59e0b;
      --red: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      background: var(--card);
      border-bottom: 1px solid var(--border);
      padding: 0.9rem 1.5rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
      position: sticky;
      top: 0;
      z-index: 20;
    }
    .container { max-width: 1420px; margin: 0 auto; padding: 1.25rem 1.5rem; }
    .grid-kpi { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 0.9rem; margin-bottom: 1.25rem; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 1.1rem; }
    .kpi-label { font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-val { font-size: 1.45rem; font-weight: 700; margin-top: 0.25rem; }
    .controls {
      display: grid;
      grid-template-columns: 1.4fr 160px 180px 160px auto;
      gap: 0.75rem;
      align-items: end;
      margin-bottom: 1.25rem;
    }
    label { display: block; font-size: 0.75rem; color: var(--muted); margin-bottom: 0.25rem; }
    input, select {
      width: 100%;
      background: var(--bg);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 6px;
      padding: 0.5rem 0.7rem;
      font-size: 0.875rem;
    }
    .btn {
      padding: 0.52rem 0.95rem;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: var(--elevated);
      color: var(--text);
      font-weight: 600;
      font-size: 0.85rem;
      cursor: pointer;
    }
    .btn-primary { background: var(--blue); border-color: var(--blue); color: #fff; }
    .btn:hover { opacity: 0.9; }
    .badge { display: inline-block; padding: 0.18rem 0.55rem; border-radius: 999px; font-size: 0.73rem; font-weight: 600; }
    .b-green { background: rgba(16,185,129,0.16); color: #34d399; }
    .b-amber { background: rgba(245,158,11,0.16); color: #fbbf24; }
    .b-red { background: rgba(239,68,68,0.16); color: #f87171; }
    .b-blue { background: rgba(59,130,246,0.16); color: #60a5fa; }
    .main-split { display: grid; grid-template-columns: 1.45fr 1fr; gap: 1.25rem; align-items: start; }
    @media (max-width: 1024px) { .main-split { grid-template-columns: 1fr; } .controls { grid-template-columns: 1fr 1fr; } }
    table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
    th, td { text-align: left; padding: 0.65rem 0.6rem; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; }
    tr { cursor: pointer; }
    tr:hover td, tr.selected td { background: rgba(59,130,246,0.1); }
    .gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 0.9rem; }
    .thumb-card { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; cursor: pointer; transition: border-color 0.15s; }
    .thumb-card:hover, .thumb-card.selected { border-color: var(--blue); }
    .thumb-card img { width: 100%; height: 145px; object-fit: cover; display: block; }
    .bar-track { height: 7px; background: var(--bg); border-radius: 99px; overflow: hidden; margin-top: 0.25rem; }
    .bar-fill { height: 100%; background: var(--blue); border-radius: 99px; }
    .upload-zone {
      border: 1px dashed var(--border);
      background: var(--bg);
      border-radius: 8px;
      padding: 0.9rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 0.75rem;
      margin-bottom: 1.25rem;
    }
  </style>
</head>
<body>
  <header>
    <div>
      <strong style="font-size:1.05rem;">AI Stock Pattern Recognition</strong>
      <span class="badge b-blue" style="margin-left:0.5rem;">Siamese Model v1 · NSE</span>
    </div>
    <div style="display:flex;gap:0.6rem;">
      <button class="btn" id="btnViewTable" onclick="setView('table')">Trained Table</button>
      <button class="btn" id="btnViewGrid" onclick="setView('grid')">Chart Grid</button>
      <button class="btn" id="btnViewUpstox" onclick="loadUpstoxView()">Live Upstox Scan</button>
      <button class="btn btn-primary" onclick="exportCsv()">Export CSV</button>
    </div>
  </header>

  <div class="container">
    <!-- KPIs -->
    <div class="grid-kpi" id="kpiRow"></div>

    <!-- Live Pattern Tester -->
    <div class="upload-zone">
      <div>
        <strong>Test New Stock Chart Image</strong>
        <div style="font-size:0.8rem;color:var(--muted);">Upload any PNG/JPG candlestick screenshot to score similarity against the trained Siamese model.</div>
      </div>
      <div style="display:flex;gap:0.5rem;align-items:center;">
        <input type="file" id="testFileInput" accept=".png,.jpg,.jpeg" style="width:240px;" />
        <button class="btn btn-primary" onclick="scoreUploadedImage()">Score Image</button>
      </div>
    </div>
    <div id="liveScoreBanner" class="card" style="display:none;margin-bottom:1.25rem;border-color:var(--green);"></div>

    <!-- Filters -->
    <div class="card controls">
      <div>
        <label>Search Symbol</label>
        <input id="searchInput" placeholder="e.g. RACLGEAR, BBOX, CARRARO..." oninput="render()" />
      </div>
      <div>
        <label>Trend Direction</label>
        <select id="trendFilter" onchange="render()">
          <option value="ALL">All Trends</option>
          <option value="UPTREND">UPTREND</option>
          <option value="SIDEWAYS">SIDEWAYS</option>
          <option value="DOWNTREND">DOWNTREND</option>
        </select>
      </div>
      <div>
        <label>Sort By</label>
        <select id="sortBy" onchange="render()">
          <option value="similarity_to_centroid_pct">Similarity %</option>
          <option value="consolidation_score">Consolidation</option>
          <option value="volume_expansion_ratio">Volume Expansion</option>
          <option value="trend_slope">Trend Slope</option>
          <option value="bullish_ratio">Bullish Ratio</option>
        </select>
      </div>
      <div>
        <label>Min Similarity %</label>
        <input id="minSim" type="number" step="0.05" value="87" oninput="render()" />
      </div>
      <button class="btn" onclick="resetFilters()">Reset</button>
    </div>

    <div class="main-split">
      <!-- Left: Table or Grid -->
      <div class="card" id="listContainer"></div>

      <!-- Right: Inspector & Side-by-Side Comparison -->
      <div style="display:flex;flex-direction:column;gap:1rem;">
        <div class="card" id="inspectorCard">
          <p style="color:var(--muted);margin:0;">Click any stock on the left to inspect its chart and 10-point pattern signature.</p>
        </div>
        <div class="card" id="compareCard">
          <h4 style="margin:0 0 0.6rem;">Compare With Another Stock</h4>
          <select id="compareSelect" onchange="renderCompare()"></select>
          <div id="compareBody" style="margin-top:0.75rem;"></div>
        </div>
      </div>
    </div>
  </div>
  <footer style="max-width:1420px;margin:0 auto;padding:1rem 1.5rem 2rem;color:var(--muted);font-size:0.78rem;border-top:1px solid var(--border);">
    <strong>Risk Disclaimer:</strong> This platform is for research and educational pattern analysis only. Similarity scores and pre-breakout readiness metrics are statistical outputs, not investment advice or guarantees of future returns. Always perform your own due diligence.
  </footer>
  <script>
    let report = null;
    let filtered = [];
    let selectedSymbol = null;
    let viewMode = 'table';

    async function init() {
      const res = await fetch('/api/v1/trained-report');
      report = await res.json();
      renderKpis();
      populateCompare();
      if (report.ranked_stocks.length > 0) {
        selectedSymbol = report.ranked_stocks[0].symbol;
      }
      render();
    }

    function renderKpis() {
      const sig = report.aggregate_pattern_signature;
      const vm = report.validation_metrics;
      const items = [
        ['Trained Stocks', report.total_stocks, 'var(--text)'],
        ['Validation Accuracy', (vm.accuracy * 100).toFixed(1) + '%', 'var(--green)'],
        ['Validation AUC / F1', vm.auc.toFixed(2) + ' / ' + vm.f1.toFixed(2), 'var(--blue)'],
        ['Avg Consolidation', (sig.avg_consolidation_score * 100).toFixed(1) + '%', 'var(--green)'],
        ['Avg Bullish Candles', (sig.avg_bullish_ratio * 100).toFixed(1) + '%', 'var(--amber)'],
        ['Avg Volume Expansion', sig.avg_volume_expansion.toFixed(2) + 'x', 'var(--blue)']
      ];
      document.getElementById('kpiRow').innerHTML = items.map(([k, v, c]) => `
        <div class="card">
          <div class="kpi-label">${k}</div>
          <div class="kpi-val" style="color:${c};">${v}</div>
        </div>
      `).join('');
    }

    function populateCompare() {
      const sel = document.getElementById('compareSelect');
      sel.innerHTML = report.ranked_stocks.map(s =>
        `<option value="${s.symbol}">${s.symbol} (${s.similarity_to_centroid_pct}%)</option>`
      ).join('');
      if (report.ranked_stocks.length > 1) sel.selectedIndex = 1;
    }

    function setView(mode) {
      viewMode = mode;
      render();
    }

    function resetFilters() {
      document.getElementById('searchInput').value = '';
      document.getElementById('trendFilter').value = 'ALL';
      document.getElementById('minSim').value = '87';
      render();
    }

    function chartUrl(stock) {
      if (stock.source === '8_th.zip') {
        const idx = String(stock.page - 20).padStart(2, '0');
        return `/api/v1/trained-charts/8TH_${idx}_chart.png`;
      }
      const page = String(stock.page).padStart(2, '0');
      return `/api/v1/trained-charts/${page}_${stock.symbol}_chart.png`;
    }

    function trendBadge(dir) {
      if (dir === 'UPTREND') return '<span class="badge b-green">UPTREND</span>';
      if (dir === 'DOWNTREND') return '<span class="badge b-red">DOWNTREND</span>';
      return '<span class="badge b-amber">SIDEWAYS</span>';
    }

    function render() {
      const q = document.getElementById('searchInput').value.trim().toUpperCase();
      const trend = document.getElementById('trendFilter').value;
      const sortBy = document.getElementById('sortBy').value;
      const minSim = parseFloat(document.getElementById('minSim').value || '0');

      filtered = report.ranked_stocks
        .filter(s => (!q || s.symbol.includes(q)) && (trend === 'ALL' || s.trend_direction === trend) && s.similarity_to_centroid_pct >= minSim)
        .sort((a, b) => b[sortBy] - a[sortBy]);

      const container = document.getElementById('listContainer');
      if (viewMode === 'table') {
        container.innerHTML = `
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>Symbol</th>
                <th>Similarity</th>
                <th>Trend</th>
                <th>Consol.</th>
                <th>Bullish</th>
                <th>Vol Exp</th>
              </tr>
            </thead>
            <tbody>
              ${filtered.map((s, idx) => `
                <tr class="${s.symbol === selectedSymbol ? 'selected' : ''}" onclick="selectStock('${s.symbol}')">
                  <td>${idx + 1}</td>
                  <td><strong>${s.symbol}</strong></td>
                  <td><span class="badge b-blue">${s.similarity_to_centroid_pct.toFixed(2)}%</span></td>
                  <td>${trendBadge(s.trend_direction)}</td>
                  <td>${(s.consolidation_score * 100).toFixed(0)}%</td>
                  <td>${(s.bullish_ratio * 100).toFixed(0)}%</td>
                  <td>${s.volume_expansion_ratio.toFixed(2)}x</td>
                </tr>
              `).join('')}
            </tbody>
          </table>
        `;
      } else {
        container.innerHTML = `<div class="gallery">
          ${filtered.map(s => `
            <div class="thumb-card ${s.symbol === selectedSymbol ? 'selected' : ''}" onclick="selectStock('${s.symbol}')">
              <img src="${chartUrl(s)}" alt="${s.symbol}" />
              <div style="padding:0.65rem;">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                  <strong>${s.symbol}</strong>
                  <span class="badge b-blue">${s.similarity_to_centroid_pct.toFixed(2)}%</span>
                </div>
                <div style="margin-top:0.35rem;font-size:0.75rem;color:var(--muted);">
                  ${trendBadge(s.trend_direction)} · Cons ${(s.consolidation_score * 100).toFixed(0)}%
                </div>
              </div>
            </div>
          `).join('')}
        </div>`;
      }
      renderInspector();
      renderCompare();
    }

    function selectStock(sym) {
      selectedSymbol = sym;
      render();
    }

    function metricBar(label, valPct, display) {
      const clamped = Math.max(0, Math.min(100, valPct));
      return `
        <div style="margin-bottom:0.55rem;">
          <div style="display:flex;justify-content:space-between;font-size:0.78rem;">
            <span style="color:var(--muted);">${label}</span>
            <strong>${display}</strong>
          </div>
          <div class="bar-track"><div class="bar-fill" style="width:${clamped}%"></div></div>
        </div>
      `;
    }

    function renderInspector() {
      const stock = report.ranked_stocks.find(s => s.symbol === selectedSymbol);
      if (!stock) return;
      document.getElementById('inspectorCard').innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.75rem;">
          <div>
            <h3 style="margin:0;">${stock.symbol} · NSE</h3>
            <div style="font-size:0.8rem;color:var(--muted);">PDF Page #${stock.page} · Cosine: ${stock.cosine_similarity}</div>
          </div>
          ${trendBadge(stock.trend_direction)}
        </div>
        <img src="${chartUrl(stock)}" style="width:100%;border-radius:8px;border:1px solid var(--border);margin-bottom:0.9rem;" />
        ${metricBar('Pattern Similarity to Centroid', stock.similarity_to_centroid_pct, stock.similarity_to_centroid_pct.toFixed(2) + '%')}
        ${metricBar('Consolidation Score', stock.consolidation_score * 100, (stock.consolidation_score * 100).toFixed(1) + '%')}
        ${metricBar('Bullish Candle Ratio', stock.bullish_ratio * 100, (stock.bullish_ratio * 100).toFixed(1) + '%')}
        ${metricBar('Higher Highs / Higher Lows', ((stock.hh_ratio + stock.hl_ratio) / 2) * 100, `HH ${(stock.hh_ratio*100).toFixed(0)}% / HL ${(stock.hl_ratio*100).toFixed(0)}%`)}
        ${metricBar('Volume Expansion', Math.min(100, stock.volume_expansion_ratio * 25), stock.volume_expansion_ratio.toFixed(2) + 'x')}
      `;
    }

    function renderCompare() {
      const a = report.ranked_stocks.find(s => s.symbol === selectedSymbol);
      const bSym = document.getElementById('compareSelect').value;
      const b = report.ranked_stocks.find(s => s.symbol === bSym);
      if (!a || !b) return;
      document.getElementById('compareBody').innerHTML = `
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.6rem;">
          <div>
            <div style="font-size:0.78rem;font-weight:600;margin-bottom:0.3rem;">${a.symbol} (${a.similarity_to_centroid_pct}%)</div>
            <img src="${chartUrl(a)}" style="width:100%;border-radius:6px;border:1px solid var(--border);" />
          </div>
          <div>
            <div style="font-size:0.78rem;font-weight:600;margin-bottom:0.3rem;">${b.symbol} (${b.similarity_to_centroid_pct}%)</div>
            <img src="${chartUrl(b)}" style="width:100%;border-radius:6px;border:1px solid var(--border);" />
          </div>
        </div>
      `;
    }

    async function scoreUploadedImage() {
      const input = document.getElementById('testFileInput');
      if (!input.files || input.files.length === 0) return;
      const fd = new FormData();
      fd.append('file', input.files[0]);
      const res = await fetch('/api/v1/score-image', { method: 'POST', body: fd });
      const data = await res.json();
      const banner = document.getElementById('liveScoreBanner');
      banner.style.display = 'block';
      banner.innerHTML = `
        <strong>Live Siamese Score for ${input.files[0].name}:</strong>
        <span class="badge b-green" style="margin:0 0.5rem;">${data.similarity_pct}% Similarity (${data.similarity_band})</span>
        <span style="font-size:0.82rem;color:var(--muted);">
          Trend: ${data.features.trend.direction} · Consolidation: ${(data.features.structure.consolidation_score * 100).toFixed(1)}% · Bullish: ${(data.features.candlestick.bullish_ratio * 100).toFixed(1)}%
        </span>
      `;
    }

    function exportCsv() {
      const headers = ['Symbol','Page','SimilarityPct','Cosine','Trend','Slope','BullishRatio','HH','HL','Consolidation','Breakout','VolumeExpansion'];
      const rows = filtered.map(s => [
        s.symbol, s.page, s.similarity_to_centroid_pct, s.cosine_similarity, s.trend_direction,
        s.trend_slope, s.bullish_ratio, s.hh_ratio, s.hl_ratio, s.consolidation_score, s.breakout_strength, s.volume_expansion_ratio
      ].join(','));
      const blob = new Blob([[headers.join(','), ...rows].join('\\n')], { type: 'text/csv' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'stocks_pattern_similarity.csv';
      a.click();
    }

    async function loadUpstoxView() {
      const container = document.getElementById('listContainer');
      container.innerHTML = '<p style="color:var(--muted);">Loading latest live Upstox NSE scan...</p>';
      const res = await fetch('/api/v1/upstox/latest-scan');
      const data = await res.json();
      const rows = data.results || [];
      if (rows.length === 0) {
        container.innerHTML = '<p style="color:var(--muted);">No Upstox scan cached yet.</p>';
        return;
      }
      container.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.75rem;">
          <strong>Live Upstox ${data.exchange} (${data.scanned_stocks}/${data.universe_total} scanned)</strong>
          <button class="btn btn-primary" onclick="triggerFreshUpstox()">Refresh Live Scan</button>
        </div>
        <table>
          <thead><tr><th>Symbol</th><th>Company</th><th>Price</th><th>Vol %</th><th>Similarity</th></tr></thead>
          <tbody>
            ${rows.map(r => `
              <tr onclick="inspectUpstox('${r.symbol}','${r.exchange}','${r.company_name.replace(/'/g, '')}',${r.current_price},${r.overall_similarity})">
                <td><strong>${r.symbol}</strong></td>
                <td style="font-size:0.78rem;">${r.company_name}</td>
                <td>&#8377;${Number(r.current_price).toFixed(2)}</td>
                <td>${r.volume_change_percent}%</td>
                <td><span class="badge b-blue">${r.overall_similarity}%</span></td>
              </tr>
            `).join('')}
          </tbody>
        </table>
      `;
      const first = rows[0];
      inspectUpstox(first.symbol, first.exchange, first.company_name, first.current_price, first.overall_similarity);
    }

    function inspectUpstox(sym, exch, name, price, sim) {
      document.getElementById('inspectorCard').innerHTML = `
        <h3 style="margin:0 0 0.25rem;">${sym} · ${exch} (Live Upstox)</h3>
        <div style="font-size:0.82rem;color:var(--muted);margin-bottom:0.75rem;">${name} · &#8377;${Number(price).toFixed(2)} · Similarity: <strong>${sim}%</strong></div>
        <img src="/api/v1/upstox/chart/${sym}_${exch}.png" style="width:100%;border-radius:8px;border:1px solid var(--border);" />
      `;
    }

    async function triggerFreshUpstox() {
      document.getElementById('listContainer').innerHTML = '<p style="color:var(--muted);">Fetching live NSE candles from Upstox...</p>';
      await fetch('/api/v1/upstox/scan', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ exchange: 'NSE', timeframe: '1d', limit: 30, min_similarity: 50 })
      });
      loadUpstoxView();
    }

    init();
  </script>
</body>
</html>
"""
