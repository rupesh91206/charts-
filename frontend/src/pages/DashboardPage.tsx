import { useEffect, useState } from 'react';
import { apiFetch } from '../api';

const ML_BASE = import.meta.env.VITE_ML_BASE || 'http://127.0.0.1:8003';

export default function DashboardPage() {
  const [upstoxData, setUpstoxData] = useState<any | null>(null);
  const [exchange, setExchange] = useState('NSE');
  const [timeframe, setTimeframe] = useState('1d');
  const [limit, setLimit] = useState(40);
  const [minSim, setMinSim] = useState(45);
  const [scanning, setScanning] = useState(false);
  const [selectedStock, setSelectedStock] = useState<any | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function loadLatestUpstox() {
    try {
      const res = await fetch(`${ML_BASE}/api/v1/upstox/latest-scan`);
      if (res.ok) {
        const data = await res.json();
        setUpstoxData(data);
        if (data.results?.length > 0 && !selectedStock) {
          setSelectedStock(data.results[0]);
        }
      }
    } catch {
      // Fall back to Rust backend scan history if ML service is on another host
      try {
        const scans = await apiFetch<any[]>('/scans');
        if (scans.length > 0) {
          const rows = await apiFetch<any[]>(`/scans/${scans[0].id}/results?minSimilarity=${minSim}`);
          setUpstoxData({ ...scans[0], results: rows });
        }
      } catch {}
    }
  }

  useEffect(() => {
    loadLatestUpstox();
  }, []);

  async function runUpstoxScan() {
    setError(null);
    setScanning(true);
    try {
      const res = await fetch(`${ML_BASE}/api/v1/upstox/scan`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ exchange, timeframe, limit, min_similarity: minSim }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data?.detail || 'Upstox scan failed');
      setUpstoxData(data);
      if (data.results?.length > 0) setSelectedStock(data.results[0]);
    } catch (e: any) {
      setError(e.message || 'Upstox scan failed');
    } finally {
      setScanning(false);
    }
  }

  const results = (upstoxData?.results || []).filter((r: any) => r.overall_similarity >= minSim);

  return (
    <div>
      {error && <div className="alert-error">{error}</div>}

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))', gap: '0.9rem', marginBottom: '1.25rem' }}>
        <div className="card">
          <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Upstox Universe</div>
          <div style={{ fontSize: '1.5rem', fontWeight: 700 }}>{upstoxData?.universe_total ?? 0}</div>
        </div>
        <div className="card">
          <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Stocks Scanned</div>
          <div style={{ fontSize: '1.5rem', fontWeight: 700 }}>{upstoxData?.scanned_stocks ?? 0}</div>
        </div>
        <div className="card">
          <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Matches (&ge;{minSim}%)</div>
          <div style={{ fontSize: '1.5rem', fontWeight: 700, color: 'var(--accent-blue)' }}>{results.length}</div>
        </div>
        <div className="card">
          <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>High Similarity (&ge;80%)</div>
          <div style={{ fontSize: '1.5rem', fontWeight: 700, color: 'var(--accent-emerald)' }}>{upstoxData?.high_similarity_matches ?? 0}</div>
        </div>
        <div className="card">
          <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Provider / Timeframe</div>
          <div style={{ fontSize: '1.1rem', fontWeight: 700, marginTop: '0.25rem' }}>{upstoxData?.provider ?? 'UPSTOX'} ({upstoxData?.timeframe ?? timeframe})</div>
        </div>
      </div>

      <div className="card" style={{ marginBottom: '1.25rem', display: 'grid', gridTemplateColumns: '120px 110px 120px 140px auto', gap: '0.75rem', alignItems: 'end' }}>
        <div>
          <label style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Exchange</label>
          <select value={exchange} onChange={(e) => setExchange(e.target.value)}>
            <option value="NSE">NSE</option>
            <option value="BSE">BSE</option>
          </select>
        </div>
        <div>
          <label style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Timeframe</label>
          <select value={timeframe} onChange={(e) => setTimeframe(e.target.value)}>
            <option value="1d">Daily (1d)</option>
            <option value="1wk">Weekly (1wk)</option>
            <option value="30m">30 min</option>
            <option value="15m">15 min</option>
          </select>
        </div>
        <div>
          <label style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Scan Batch Size</label>
          <input className="input" type="number" min={5} max={2500} value={limit} onChange={(e) => setLimit(Number(e.target.value))} />
        </div>
        <div>
          <label style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Min Similarity %</label>
          <input className="input" type="number" min={0} max={100} value={minSim} onChange={(e) => setMinSim(Number(e.target.value))} />
        </div>
        <button className="btn btn-primary" disabled={scanning} onClick={runUpstoxScan}>
          {scanning ? 'Scanning Upstox...' : 'Scan Live Upstox Market'}
        </button>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1.4fr 1fr', gap: '1.25rem', alignItems: 'start' }}>
        <div className="card" style={{ overflowX: 'auto' }}>
          <h3 style={{ margin: '0 0 0.75rem' }}>Live Upstox Ranked Matches</h3>
          <table>
            <thead>
              <tr>
                <th>Symbol</th>
                <th>Company</th>
                <th>Price</th>
                <th>Vol &Delta;%</th>
                <th>Overall Sim</th>
                <th>Candle / Struct / Trend</th>
              </tr>
            </thead>
            <tbody>
              {results.map((r: any) => (
                <tr key={r.symbol} onClick={() => setSelectedStock(r)} style={{ cursor: 'pointer', background: selectedStock?.symbol === r.symbol ? 'rgba(59,130,246,0.1)' : undefined }}>
                  <td><strong>{r.symbol}</strong></td>
                  <td style={{ fontSize: '0.8rem' }}>{r.company_name}</td>
                  <td>&#8377;{Number(r.current_price).toFixed(2)}</td>
                  <td style={{ color: r.volume_change_percent >= 0 ? 'var(--accent-emerald)' : 'var(--accent-rose)' }}>
                    {r.volume_change_percent >= 0 ? '+' : ''}{r.volume_change_percent}%
                  </td>
                  <td>
                    <span className={`badge ${r.overall_similarity >= 80 ? 'badge-green' : r.overall_similarity >= 70 ? 'badge-blue' : 'badge-amber'}`}>
                      {r.overall_similarity}%
                    </span>
                  </td>
                  <td style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                    {Math.round(r.candlestick_similarity)}% / {Math.round(r.price_structure_similarity)}% / {Math.round(r.trend_similarity)}%
                  </td>
                </tr>
              ))}
              {results.length === 0 && (
                <tr><td colSpan={6} style={{ textAlign: 'center', color: 'var(--text-muted)', padding: '2rem' }}>Click "Scan Live Upstox Market" or lower Min Similarity %.</td></tr>
              )}
            </tbody>
          </table>
        </div>

        <div className="card">
          {selectedStock ? (
            <>
              <h3 style={{ margin: '0 0 0.25rem' }}>{selectedStock.symbol} ({selectedStock.exchange})</h3>
              <p style={{ margin: '0 0 0.75rem', fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                {selectedStock.company_name} · &#8377;{Number(selectedStock.current_price).toFixed(2)} · Similarity: <strong>{selectedStock.overall_similarity}%</strong>
              </p>
              <img
                src={`${ML_BASE}/api/v1/upstox/chart/${selectedStock.symbol}_${selectedStock.exchange}.png`}
                alt={selectedStock.symbol}
                style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border-subtle)', marginBottom: '0.75rem' }}
              />
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.5rem', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                <div>Candlestick: <strong>{selectedStock.candlestick_similarity}%</strong></div>
                <div>Price Structure: <strong>{selectedStock.price_structure_similarity}%</strong></div>
                <div>Trend: <strong>{selectedStock.trend_similarity}%</strong></div>
                <div>Volume: <strong>{selectedStock.volume_similarity}%</strong></div>
              </div>
            </>
          ) : (
            <p style={{ color: 'var(--text-muted)', margin: 0 }}>Select a scanned stock to inspect its Upstox candlestick + MA20/MA50 + volume chart.</p>
          )}
        </div>
      </div>
    </div>
  );
}
