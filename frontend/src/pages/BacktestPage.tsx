import { useEffect, useState } from 'react';
import { apiFetch } from '../api';

export default function BacktestPage() {
  const [patterns, setPatterns] = useState<any[]>([]);
  const [result, setResult] = useState<any | null>(null);
  const [patternId, setPatternId] = useState('');
  const [timeframe, setTimeframe] = useState('1d');
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiFetch<any[]>('/patterns').then((list) => {
      setPatterns(list);
      if (list.length > 0) {
        setPatternId(list[0].id);
        setTimeframe(list[0].timeframe);
      }
    }).catch(() => {});
    apiFetch<any[]>('/backtests').then((bts) => {
      if (bts.length > 0) setResult(bts[0]);
    }).catch(() => {});
  }, []);

  async function run() {
    setError(null);
    try {
      const res = await apiFetch<any>('/backtests', {
        method: 'POST',
        body: JSON.stringify({ patternId, timeframe, benchmarkSymbol: '^NSEI', minSimilarityThreshold: 75, transactionCostBps: 10, slippageBps: 5 }),
      });
      setResult(res);
    } catch (e: any) {
      setError(e.message);
    }
  }

  return (
    <div>
      {error && <div className="alert-error">{error}</div>}
      <div className="card" style={{ marginBottom: '1.25rem', display: 'flex', gap: '0.75rem', alignItems: 'end' }}>
        <div style={{ flex: 1 }}>
          <label style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Pattern</label>
          <select value={patternId} onChange={(e) => setPatternId(e.target.value)}>
            {patterns.map((p) => <option key={p.id} value={p.id}>{p.name} ({p.timeframe})</option>)}
          </select>
        </div>
        <button className="btn btn-primary" disabled={!patternId} onClick={run}>Run Backtest</button>
      </div>
      {result && (
        <div className="card">
          <h3 style={{ margin: '0 0 0.75rem' }}>Backtest Summary (Detections: {result.totalDetections})</h3>
          <div style={{ display: 'flex', gap: '2rem', color: 'var(--text-muted)' }}>
            <span>1D Avg: <strong>{result.avgReturn1d ?? '—'}%</strong></span>
            <span>5D Avg: <strong>{result.avgReturn5d ?? '—'}%</strong></span>
            <span>10D Avg: <strong>{result.avgReturn10d ?? '—'}%</strong></span>
            <span>Win Rate 5D: <strong>{result.winRate5d ?? '—'}%</strong></span>
          </div>
        </div>
      )}
    </div>
  );
}
