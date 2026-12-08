import { useEffect, useState } from 'react';
import { apiFetch } from '../api';

export default function DashboardPage() {
  const [patterns, setPatterns] = useState<any[]>([]);
  const [scans, setScans] = useState<any[]>([]);
  const [activeScan, setActiveScan] = useState<any | null>(null);
  const [results, setResults] = useState<any[]>([]);
  const [patternId, setPatternId] = useState('');
  const [timeframe, setTimeframe] = useState('1d');
  const [exchangeScope, setExchangeScope] = useState('ALL');
  const [minSim, setMinSim] = useState(70);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiFetch<any[]>('/patterns').then((list) => {
      setPatterns(list);
      const trained = list.find((p) => p.status === 'TRAINED') || list[0];
      if (trained) {
        setPatternId(trained.id);
        setTimeframe(trained.timeframe);
      }
    }).catch(() => {});
    loadScans();
  }, []);

  async function loadScans() {
    try {
      const list = await apiFetch<any[]>('/scans');
      setScans(list);
      if (list.length > 0) {
        setActiveScan(list[0]);
        const res = await apiFetch<any[]>(`/scans/${list[0].id}/results?minSimilarity=${minSim}`);
        setResults(res);
      }
    } catch {}
  }

  async function startScan() {
    setError(null);
    try {
      const job = await apiFetch<any>('/scans', {
        method: 'POST',
        body: JSON.stringify({ patternId, timeframe, exchangeScope, minSimilarityThreshold: minSim }),
      });
      setScans((prev) => [job, ...prev]);
      setActiveScan(job);
    } catch (e: any) {
      setError(e.message);
    }
  }

  return (
    <div>
      {error && <div className="alert-error">{error}</div>}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))', gap: '0.9rem', marginBottom: '1.25rem' }}>
        <div className="card"><div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Total Stocks Scanned</div><div style={{ fontSize: '1.5rem', fontWeight: 700 }}>{activeScan?.scannedStocks ?? 0} / {activeScan?.totalStocks ?? 0}</div></div>
        <div className="card"><div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Matching Stocks</div><div style={{ fontSize: '1.5rem', fontWeight: 700, color: 'var(--accent-blue)' }}>{activeScan?.matchedStocks ?? 0}</div></div>
        <div className="card"><div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>High-Similarity (&ge;80%)</div><div style={{ fontSize: '1.5rem', fontWeight: 700, color: 'var(--accent-emerald)' }}>{activeScan?.highSimilarityMatches ?? 0}</div></div>
        <div className="card"><div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Scan Status</div><div style={{ fontSize: '1.1rem', fontWeight: 700, marginTop: '0.3rem' }}>{activeScan?.status ?? 'IDLE'}</div></div>
      </div>

      <div className="card" style={{ marginBottom: '1.25rem', display: 'grid', gridTemplateColumns: '1.4fr 110px 110px 140px auto', gap: '0.75rem', alignItems: 'end' }}>
        <div>
          <label style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Pattern</label>
          <select value={patternId} onChange={(e) => setPatternId(e.target.value)}>
            {patterns.map((p) => <option key={p.id} value={p.id}>{p.name} ({p.status})</option>)}
          </select>
        </div>
        <div>
          <label style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Timeframe</label>
          <select value={timeframe} onChange={(e) => setTimeframe(e.target.value)}>
            <option value="5m">5m</option><option value="15m">15m</option><option value="30m">30m</option>
            <option value="1h">1h</option><option value="1d">Daily</option><option value="1wk">Weekly</option>
          </select>
        </div>
        <div>
          <label style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Exchange</label>
          <select value={exchangeScope} onChange={(e) => setExchangeScope(e.target.value)}>
            <option value="ALL">NSE + BSE</option><option value="NSE">NSE</option><option value="BSE">BSE</option>
          </select>
        </div>
        <div>
          <label style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Min Sim %</label>
          <select value={minSim} onChange={(e) => setMinSim(Number(e.target.value))}>
            <option value={90}>90–100%</option><option value={80}>80–89%+</option><option value={70}>70–79%+</option>
          </select>
        </div>
        <button className="btn btn-primary" disabled={!patternId} onClick={startScan}>Scan Entire Market</button>
      </div>

      <div className="card">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.75rem' }}>
          <h3 style={{ margin: 0 }}>Ranked Matching Stocks</h3>
          {scans.length > 0 && (
            <select style={{ width: 280 }} value={activeScan?.id || ''} onChange={(e) => {
              const found = scans.find((s) => s.id === e.target.value);
              setActiveScan(found || null);
            }}>
              {scans.map((s) => <option key={s.id} value={s.id}>{s.timeframe} · {s.status} ({s.matchedStocks} matches)</option>)}
            </select>
          )}
        </div>
        <table>
          <thead><tr><th>Symbol</th><th>Company</th><th>Exch</th><th>Price</th><th>Similarity</th><th>Confidence</th><th>TF</th></tr></thead>
          <tbody>
            {results.map((r) => (
              <tr key={r.id}>
                <td><strong>{r.symbol}</strong></td>
                <td>{r.companyName}</td>
                <td><span className="badge badge-blue">{r.exchange}</span></td>
                <td>&#8377;{r.currentPrice}</td>
                <td><span className="badge badge-green">{r.overallSimilarity}% ({r.similarityBand})</span></td>
                <td>{r.patternConfidence}%</td>
                <td>{r.timeframe}</td>
              </tr>
            ))}
            {results.length === 0 && (
              <tr><td colSpan={7} style={{ textAlign: 'center', color: 'var(--text-muted)', padding: '2rem' }}>No matching stocks yet.</td></tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
