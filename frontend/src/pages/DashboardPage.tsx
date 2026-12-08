import { useEffect, useState } from 'react';
import { apiFetch } from '../api';
import CustomSelect from '../components/CustomSelect';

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
  const activeTfLabel = (upstoxData?.timeframe || timeframe) === '1d' ? 'Daily (1d)' : (upstoxData?.timeframe || timeframe);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
      {error && <div className="alert-error">{error}</div>}

      {/* Page Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', flexWrap: 'wrap', gap: '1rem' }}>
        <div>
          <div style={{ fontSize: '0.72rem', fontWeight: 700, letterSpacing: '0.06em', color: 'var(--accent-blue)', textTransform: 'uppercase', marginBottom: '0.25rem' }}>
            Market Workspace
          </div>
          <h1 style={{ margin: 0, fontSize: '1.75rem', fontWeight: 700, letterSpacing: '-0.02em' }}>Market Scanner</h1>
          <p style={{ margin: '0.2rem 0 0', fontSize: '0.9rem', color: 'var(--text-muted)' }}>
            Scan the NSE &amp; BSE universe and compare stocks by pattern similarity.
          </p>
        </div>
        <div className="card" style={{ padding: '0.45rem 0.9rem', borderRadius: 999, fontSize: '0.8rem', fontWeight: 500, color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
          <span style={{ color: 'var(--accent-blue)' }}>&#8605;</span> Upstox market feed
        </div>
      </div>

      {/* 5 KPI Summary Cards */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))', gap: '0.9rem' }}>
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', color: 'var(--text-muted)' }}>
            <span>Upstox Universe</span><span>&#9638;</span>
          </div>
          <div style={{ fontSize: '1.65rem', fontWeight: 700, marginTop: '0.45rem' }}>{(upstoxData?.universe_total ?? 0).toLocaleString()}</div>
        </div>
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', color: 'var(--text-muted)' }}>
            <span>Stocks Scanned</span><span>&#9974;</span>
          </div>
          <div style={{ fontSize: '1.65rem', fontWeight: 700, marginTop: '0.45rem' }}>{upstoxData?.scanned_stocks ?? 0}</div>
        </div>
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', color: 'var(--text-muted)' }}>
            <span>Matches (&ge;{minSim}%)</span><span>&#10003;</span>
          </div>
          <div style={{ fontSize: '1.65rem', fontWeight: 700, marginTop: '0.45rem', color: 'var(--accent-blue)' }}>{results.length}</div>
        </div>
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', color: 'var(--text-muted)' }}>
            <span>High Similarity (&ge;80%)</span><span>&#8599;</span>
          </div>
          <div style={{ fontSize: '1.65rem', fontWeight: 700, marginTop: '0.45rem' }}>{upstoxData?.high_similarity_matches ?? 0}</div>
        </div>
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', color: 'var(--text-muted)' }}>
            <span>Provider / Timeframe</span><span>&#9719;</span>
          </div>
          <div style={{ fontSize: '1.25rem', fontWeight: 700, marginTop: '0.6rem' }}>
            {upstoxData?.provider ?? 'UPSTOX'} ({upstoxData?.timeframe ?? timeframe})
          </div>
        </div>
      </div>

      {/* Scan Settings Card */}
      <div className="card">
        <div style={{ fontSize: '0.9rem', fontWeight: 600, marginBottom: '0.75rem' }}>Scan settings</div>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr 1fr auto', gap: '0.85rem', alignItems: 'end' }}>
          <div>
            <label style={{ display: 'block', fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: '0.3rem' }}>Exchange</label>
            <CustomSelect
              value={exchange}
              onChange={setExchange}
              options={[
                { value: 'NSE', label: 'NSE' },
                { value: 'BSE', label: 'BSE' },
              ]}
            />
          </div>
          <div>
            <label style={{ display: 'block', fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: '0.3rem' }}>Timeframe</label>
            <CustomSelect
              value={timeframe}
              onChange={setTimeframe}
              options={[
                { value: '1d', label: 'Daily (1d)' },
                { value: '1wk', label: 'Weekly (1wk)' },
                { value: '30m', label: '30 min' },
                { value: '15m', label: '15 min' },
              ]}
            />
          </div>
          <div>
            <label style={{ display: 'block', fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: '0.3rem' }}>Scan Batch Size</label>
            <input className="input" type="number" min={5} max={2500} value={limit} onChange={(e) => setLimit(Number(e.target.value))} />
          </div>
          <div>
            <label style={{ display: 'block', fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: '0.3rem' }}>Min Similarity %</label>
            <input className="input" type="number" min={0} max={100} value={minSim} onChange={(e) => setMinSim(Number(e.target.value))} />
          </div>
          <button className="btn btn-primary" disabled={scanning} onClick={runUpstoxScan} style={{ height: 38 }}>
            &#9889; {scanning ? 'Scanning Upstox...' : 'Scan Live Upstox Market'}
          </button>
        </div>
      </div>

      {/* Main 2-Column Split */}
      <div style={{ display: 'grid', gridTemplateColumns: '1.35fr 1fr', gap: '1.25rem', alignItems: 'start' }}>
        {/* Left: Ranked Table */}
        <div className="card" style={{ overflowX: 'auto' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '0.85rem' }}>
            <div>
              <h3 style={{ margin: 0, fontSize: '1.05rem', fontWeight: 700 }}>Live Upstox Ranked Matches</h3>
              <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: '0.15rem' }}>Ranked by overall pattern similarity</div>
            </div>
            <span className="badge badge-blue">{results.length} matches</span>
          </div>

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
              {results.map((r: any) => {
                const isSelected = selectedStock?.symbol === r.symbol;
                return (
                  <tr
                    key={r.symbol}
                    onClick={() => setSelectedStock(r)}
                    style={{
                      cursor: 'pointer',
                      background: isSelected ? 'var(--bg-selected)' : undefined,
                      boxShadow: isSelected ? 'inset 3px 0 0 var(--accent-blue)' : undefined,
                    }}
                  >
                    <td><strong>{r.symbol}</strong></td>
                    <td style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>{r.company_name}</td>
                    <td style={{ fontWeight: 600 }}>&#8377;{Number(r.current_price).toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</td>
                    <td style={{ fontWeight: 600, color: r.volume_change_percent >= 0 ? 'var(--accent-emerald)' : 'var(--accent-rose)' }}>
                      {r.volume_change_percent >= 0 ? '+' : ''}{r.volume_change_percent}%
                    </td>
                    <td>
                      <span className="badge badge-blue">{Math.round(r.overall_similarity)}%</span>
                    </td>
                    <td style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                      {Math.round(r.candlestick_similarity)}% / {Math.round(r.price_structure_similarity)}% / {Math.round(r.trend_similarity)}%
                    </td>
                  </tr>
                );
              })}
              {results.length === 0 && (
                <tr>
                  <td colSpan={6} style={{ textAlign: 'center', color: 'var(--text-muted)', padding: '2.5rem' }}>
                    Click "Scan Live Upstox Market" or lower Min Similarity %.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        {/* Right: Stock Inspector */}
        <div className="card">
          {selectedStock ? (
            <>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '1rem' }}>
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                    <h2 style={{ margin: 0, fontSize: '1.25rem', fontWeight: 700 }}>{selectedStock.symbol}</h2>
                    <span className="badge badge-gray">{selectedStock.exchange}</span>
                  </div>
                  <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)', marginTop: '0.2rem' }}>{selectedStock.company_name}</div>
                </div>
                <div style={{ textAlign: 'right' }}>
                  <div style={{ fontSize: '1.25rem', fontWeight: 700 }}>
                    &#8377;{Number(selectedStock.current_price).toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                  </div>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Price</div>
                </div>
              </div>

              <div style={{ border: '1px solid var(--border-subtle)', borderRadius: 10, padding: '0.85rem', marginBottom: '0.9rem', background: '#ffffff' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.6rem' }}>
                  <span style={{ fontSize: '0.8rem', fontWeight: 600 }}>Price &amp; volume</span>
                  <span className="badge badge-gray">{activeTfLabel}</span>
                </div>
                <img
                  src={`${ML_BASE}/api/v1/upstox/chart/${selectedStock.symbol}_${selectedStock.exchange}.png`}
                  alt={selectedStock.symbol}
                  style={{ width: '100%', borderRadius: 6, display: 'block' }}
                />
              </div>

              {/* Overall Similarity Bar */}
              <div style={{ border: '1px solid var(--border-subtle)', borderRadius: 10, padding: '0.75rem 0.9rem', background: '#f8fafc', marginBottom: '0.75rem', display: 'flex', alignItems: 'center', gap: '1rem' }}>
                <span style={{ fontSize: '0.82rem', fontWeight: 500, color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>Overall similarity</span>
                <div className="progress-track" style={{ flex: 1 }}>
                  <div className="progress-fill" style={{ width: `${Math.min(100, Math.max(0, selectedStock.overall_similarity))}%` }} />
                </div>
                <strong style={{ color: 'var(--accent-blue)', fontSize: '0.95rem' }}>{selectedStock.overall_similarity}%</strong>
              </div>

              {/* 2x2 Sub-Score Grid */}
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.6rem' }}>
                <div style={{ border: '1px solid var(--border-subtle)', borderRadius: 8, padding: '0.6rem 0.8rem', display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem' }}>
                  <span style={{ color: 'var(--text-muted)' }}>Candlestick</span>
                  <strong>{selectedStock.candlestick_similarity}%</strong>
                </div>
                <div style={{ border: '1px solid var(--border-subtle)', borderRadius: 8, padding: '0.6rem 0.8rem', display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem' }}>
                  <span style={{ color: 'var(--text-muted)' }}>Price Structure</span>
                  <strong>{selectedStock.price_structure_similarity}%</strong>
                </div>
                <div style={{ border: '1px solid var(--border-subtle)', borderRadius: 8, padding: '0.6rem 0.8rem', display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem' }}>
                  <span style={{ color: 'var(--text-muted)' }}>Trend</span>
                  <strong>{selectedStock.trend_similarity}%</strong>
                </div>
                <div style={{ border: '1px solid var(--border-subtle)', borderRadius: 8, padding: '0.6rem 0.8rem', display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem' }}>
                  <span style={{ color: 'var(--text-muted)' }}>Volume</span>
                  <strong>{selectedStock.volume_similarity}%</strong>
                </div>
              </div>
            </>
          ) : (
            <p style={{ color: 'var(--text-muted)', margin: 0 }}>Select a scanned stock to inspect its chart and similarity breakdown.</p>
          )}
        </div>
      </div>
    </div>
  );
}
