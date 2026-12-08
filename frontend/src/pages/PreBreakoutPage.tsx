import { useEffect, useState } from 'react';
import CustomSelect from '../components/CustomSelect';

const ML_BASE = import.meta.env.VITE_ML_BASE || 'http://127.0.0.1:8003';

export default function PreBreakoutPage() {
  const [report, setReport] = useState<any | null>(null);
  const [scanData, setScanData] = useState<any | null>(null);
  const [backtest, setBacktest] = useState<any | null>(null);
  const [selected, setSelected] = useState<any | null>(null);

  const [exchange, setExchange] = useState('NSE');
  const [limit, setLimit] = useState(0);
  const [minReadiness, setMinReadiness] = useState(25);
  const [minPrice, setMinPrice] = useState(20);
  const [minVol, setMinVol] = useState(50000);
  const [strictFourSignal, setStrictFourSignal] = useState(true);
  const [marketOpenIst, setMarketOpenIst] = useState(false);
  const [scanning, setScanning] = useState(false);
  const [discovering, setDiscovering] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function loadAll() {
    try {
      const [repRes, scanRes] = await Promise.all([
        fetch(`${ML_BASE}/api/v1/prebreakout/report`),
        fetch(`${ML_BASE}/api/v1/prebreakout/latest-scan`),
      ]);
      if (repRes.ok) setReport(await repRes.json());
      if (scanRes.ok) {
        const sd = await scanRes.json();
        setScanData(sd);
        setMarketOpenIst(Boolean(sd.market_open_ist));
        if (sd.results?.length > 0 && !selected) setSelected(sd.results[0]);
      }
    } catch {}
  }

  useEffect(() => {
    loadAll();
    const timer = setInterval(() => {
      loadAll();
    }, 300_000); // Auto-refresh every 5 minutes
    return () => clearInterval(timer);
  }, []);

  async function runDiscovery() {
    setError(null);
    setDiscovering(true);
    try {
      const res = await fetch(`${ML_BASE}/api/v1/prebreakout/discover`, { method: 'POST' });
      const data = await res.json();
      if (!res.ok) throw new Error(data?.detail || 'Discovery failed');
      setReport(data);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setDiscovering(false);
    }
  }

  async function runScan() {
    setError(null);
    setScanning(true);
    try {
      const res = await fetch(`${ML_BASE}/api/v1/prebreakout/scan`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          exchange,
          limit,
          min_readiness: minReadiness,
          min_price: minPrice,
          min_avg_volume: minVol,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data?.detail || 'Scan failed');
      setScanData(data);
      if (data.results?.length > 0) setSelected(data.results[0]);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setScanning(false);
    }
  }

  async function runBacktest() {
    setError(null);
    try {
      const res = await fetch(`${ML_BASE}/api/v1/prebreakout/backtest?min_readiness=${minReadiness}`, { method: 'POST' });
      const data = await res.json();
      if (!res.ok) throw new Error(data?.detail || 'Backtest failed');
      setBacktest(data);
    } catch (e: any) {
      setError(e.message);
    }
  }

  function exportCsv() {
    const rows = scanData?.results || [];
    if (rows.length === 0) return;
    const headers = ['Symbol', 'Company', 'Exchange', 'Price', 'ReadinessPct', 'Resistance', 'DistToResPct', 'VolChangePct', 'Drivers'];
    const csvRows = rows.map((r: any) => [
      r.symbol,
      `"${r.company_name}"`,
      r.exchange,
      r.current_price,
      r.setup_readiness_score,
      r.resistance_level,
      r.dist_to_resistance_pct,
      r.volume_change_percent,
      `"${(r.triggered_drivers || []).join('; ')}"`,
    ].join(','));
    const blob = new Blob([[headers.join(','), ...csvRows].join('\n')], { type: 'text/csv' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'prebreakout_candidates.csv';
    a.click();
  }

  const drivers = (report?.hidden_drivers_ranked || []).slice(0, 6);
  const rawResults = scanData?.results || [];
  const results = strictFourSignal
    ? rawResults.filter((r: any) => {
        const f = r.features || {};
        const squeeze = f.atr_compression_ratio < 0.85 && f.bb_squeeze_percentile >= 65 && f.base_range_15d_pct < 10;
        const accum = f.vol_dryup_ratio < 0.75 && f.obv_slope_norm > 0 && f.higher_low_count >= 2;
        const nearRes = r.dist_to_resistance_pct >= 0.5 && r.dist_to_resistance_pct <= 4.0;
        const rsPos = f.rs_vs_nifty_20d > 0;
        return squeeze && accum && nearRes && rsPos;
      })
    : rawResults;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
      {error && <div className="alert-error">{error}</div>}

      {/* Hidden Driver Discovery Summary */}
      <div className="card">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.75rem' }}>
          <div>
            <h3 style={{ margin: 0 }}>Discovered Hidden Pre-Breakout Drivers (20 Winning Stocks)</h3>
            <p style={{ margin: '0.2rem 0 0', fontSize: '0.82rem', color: 'var(--text-muted)' }}>
              Trained strictly on T-60..T-1 bars before +7%–20% surges vs. non-breakout control windows (ROC-AUC: {report?.validation_metrics?.cv_roc_auc ?? '—'}).
            </p>
          </div>
          <div style={{ display: 'flex', gap: '0.5rem' }}>
            <button className="btn btn-ghost" disabled={discovering} onClick={runDiscovery}>
              {discovering ? 'Analyzing...' : 'Re-Run Discovery'}
            </button>
            <button className="btn btn-ghost" onClick={runBacktest}>Run Backtest</button>
          </div>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: '0.75rem' }}>
          {drivers.map((d: any) => (
            <div key={d.feature} style={{ background: 'var(--bg-primary)', border: '1px solid var(--border-subtle)', borderRadius: 8, padding: '0.75rem' }}>
              <div style={{ fontSize: '0.8rem', fontWeight: 600 }}>{d.feature}</div>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: '0.25rem' }}>
                Winners: <strong>{d.winners_prebreakout_mean}</strong> vs Ctrl: {d.control_mean}
              </div>
              <div style={{ fontSize: '0.72rem', color: 'var(--accent-blue)', marginTop: '0.2rem' }}>
                AUC Importance: {d.importance_auc_drop}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Backtest Summary Banner */}
      {backtest && (
        <div className="card" style={{ borderColor: 'var(--accent-blue)' }}>
          <h4 style={{ margin: '0 0 0.5rem' }}>Historical Backtest ({backtest.total_signals} signals, after costs &amp; slippage)</h4>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '1.5rem', fontSize: '0.85rem' }}>
            <span>1D Net: <strong>{backtest.avg_return_1d}%</strong></span>
            <span>3D Net: <strong>{backtest.avg_return_3d}%</strong></span>
            <span>5D Net: <strong>{backtest.avg_return_5d}%</strong></span>
            <span>10D Net: <strong>{backtest.avg_return_10d}%</strong></span>
            <span>MFE: <strong style={{ color: 'var(--accent-emerald)' }}>+{backtest.avg_mfe}%</strong></span>
            <span>MAE: <strong style={{ color: 'var(--accent-rose)' }}>{backtest.avg_mae}%</strong></span>
            <span>5D Win Rate: <strong>{backtest.win_rate_5d}%</strong></span>
            <span>FP Rate: <strong>{backtest.false_positive_rate}%</strong></span>
          </div>
        </div>
      )}

      {/* Scanner Controls */}
      <div className="card" style={{ display: 'grid', gridTemplateColumns: '100px 110px 110px 110px 120px auto auto', gap: '0.75rem', alignItems: 'end' }}>
        <div>
          <label style={{ fontSize: '0.75rem', color: 'var(--text-muted)', display: 'block', marginBottom: '0.3rem' }}>Exchange</label>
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
          <label style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Stocks (0=All)</label>
          <input className="input" type="number" value={limit} onChange={(e) => setLimit(Number(e.target.value))} />
        </div>
        <div>
          <label style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Min Readiness %</label>
          <input className="input" type="number" value={minReadiness} onChange={(e) => setMinReadiness(Number(e.target.value))} />
        </div>
        <div>
          <label style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Min Price &#8377;</label>
          <input className="input" type="number" value={minPrice} onChange={(e) => setMinPrice(Number(e.target.value))} />
        </div>
        <div>
          <label style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Min Avg Vol</label>
          <input className="input" type="number" value={minVol} onChange={(e) => setMinVol(Number(e.target.value))} />
        </div>
        <button className="btn btn-primary" disabled={scanning} onClick={runScan}>
          {scanning ? 'Scanning...' : 'Scan Pre-Breakout Setups'}
        </button>
        <button className="btn btn-ghost" onClick={exportCsv}>Export CSV</button>
      </div>

      <div className="card" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.75rem', padding: '0.75rem 1rem' }}>
        <label style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', cursor: 'pointer', fontSize: '0.875rem' }}>
          <input
            type="checkbox"
            checked={strictFourSignal}
            onChange={(e) => setStrictFourSignal(e.target.checked)}
            style={{ width: 16, height: 16 }}
          />
          <span>
            <strong>Strict 4-Signal Filter</strong> (ATR &lt;0.85x + BB &ge;65th + Base &lt;10% + Vol Dry-Up &lt;0.75x + OBV &gt;0 + HL &ge;2 + Dist to Res 0.5–4.0% + RS &gt;0%)
          </span>
        </label>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
          <span className={`badge ${marketOpenIst ? 'badge-green' : 'badge-gray'}`}>
            {marketOpenIst ? 'Market Open (IST) · Auto-scan 5m' : 'Market Closed · Auto-scan at 09:15 IST'}
          </span>
          <span className="badge badge-blue">{results.length} shown</span>
        </div>
      </div>

      {/* Results & Annotated Chart */}
      <div style={{ display: 'grid', gridTemplateColumns: '1.45fr 1fr', gap: '1.25rem', alignItems: 'start' }}>
        <div className="card" style={{ overflowX: 'auto' }}>
          <h3 style={{ margin: '0 0 0.75rem' }}>
            Pre-Breakout Candidates ({results.length} matched / {scanData?.scanned_stocks ?? 0} scanned)
          </h3>
          <table>
            <thead>
              <tr>
                <th>Symbol</th>
                <th>Price</th>
                <th>Readiness</th>
                <th>Resistance</th>
                <th>Dist to Res</th>
                <th>Triggered Drivers</th>
              </tr>
            </thead>
            <tbody>
              {results.map((r: any) => (
                <tr key={r.symbol} onClick={() => setSelected(r)} style={{ cursor: 'pointer', background: selected?.symbol === r.symbol ? 'rgba(59,130,246,0.1)' : undefined }}>
                  <td>
                    <strong>{r.symbol}</strong>
                    <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>{r.company_name}</div>
                  </td>
                  <td>&#8377;{r.current_price}</td>
                  <td><span className="badge badge-blue">{r.setup_readiness_score}%</span></td>
                  <td>&#8377;{r.resistance_level}</td>
                  <td>{r.dist_to_resistance_pct}%</td>
                  <td style={{ fontSize: '0.74rem' }}>
                    {(r.triggered_drivers || []).slice(0, 3).map((d: string) => (
                      <span key={d} className="badge badge-green" style={{ marginRight: 4, marginBottom: 2 }}>{d}</span>
                    ))}
                  </td>
                </tr>
              ))}
              {results.length === 0 && (
                <tr><td colSpan={6} style={{ textAlign: 'center', color: 'var(--text-muted)', padding: '2rem' }}>Click "Scan Pre-Breakout Setups" to scan NSE/BSE.</td></tr>
              )}
            </tbody>
          </table>
        </div>

        <div className="card">
          {selected ? (
            <>
              <h3 style={{ margin: '0 0 0.25rem' }}>{selected.symbol} ({selected.exchange})</h3>
              <p style={{ margin: '0 0 0.75rem', fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                Readiness: <strong>{selected.setup_readiness_score}%</strong> · Sup: &#8377;{selected.support_level} · Res: &#8377;{selected.resistance_level}
              </p>
              <img
                src={`${ML_BASE}/api/v1/prebreakout/chart/${selected.chart_filename}`}
                alt={selected.symbol}
                style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border-subtle)', marginBottom: '0.75rem' }}
              />
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                {(selected.triggered_drivers || []).map((d: string) => (
                  <span key={d} className="badge badge-blue">{d}</span>
                ))}
              </div>
            </>
          ) : (
            <p style={{ color: 'var(--text-muted)', margin: 0 }}>Select a candidate stock to view its annotated Support/Resistance/MA20/MA50 chart.</p>
          )}
        </div>
      </div>
    </div>
  );
}
