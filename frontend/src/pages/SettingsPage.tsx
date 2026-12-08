import { useEffect, useState } from 'react';
import { apiFetch } from '../api';

export default function SettingsPage() {
  const [providers, setProviders] = useState<any[]>([]);
  const [universeCount, setUniverseCount] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);

  async function load() {
    try {
      const res = await apiFetch<{ providers: any[]; universeCount: number }>('/market/providers');
      setProviders(res.providers);
      setUniverseCount(res.universeCount);
    } catch (e: any) {
      setError(e.message);
    }
  }

  useEffect(() => {
    load();
  }, []);

  async function selectProvider(provider: string) {
    await apiFetch('/market/providers/select', { method: 'POST', body: JSON.stringify({ provider }) });
    load();
  }

  async function sync(exchange: string) {
    setError(null);
    setMsg(null);
    try {
      const res = await apiFetch<{ synced: number; exchange: string }>(`/market/universe/sync?exchange=${exchange}`, { method: 'POST' });
      setMsg(`Synced ${res.synced} ${res.exchange} instruments.`);
      load();
    } catch (e: any) {
      setError(e.message);
    }
  }

  return (
    <div className="card">
      {error && <div className="alert-error">{error}</div>}
      {msg && <div className="card" style={{ borderColor: 'var(--accent-emerald)', marginBottom: '1rem' }}>{msg}</div>}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.75rem' }}>
        <h3 style={{ margin: 0 }}>NSE / BSE Market Data Providers</h3>
        <span className="badge badge-blue">Universe: {universeCount} stocks</span>
      </div>
      <table>
        <thead><tr><th>Provider</th><th>Credentials</th><th>Status</th><th>Action</th></tr></thead>
        <tbody>
          {providers.map((p) => (
            <tr key={p.name}>
              <td><strong>{p.name}</strong></td>
              <td><span className={`badge ${p.configured ? 'badge-green' : 'badge-red'}`}>{p.configured ? 'Configured' : 'Missing Credentials'}</span></td>
              <td>{p.active ? 'Active' : 'Standby'}</td>
              <td><button className="btn btn-ghost" disabled={p.active} onClick={() => selectProvider(p.name)}>Use</button></td>
            </tr>
          ))}
        </tbody>
      </table>
      <div style={{ marginTop: '1rem', display: 'flex', gap: '0.6rem' }}>
        <button className="btn btn-primary" onClick={() => sync('ALL')}>Sync Full NSE + BSE Universe</button>
        <button className="btn btn-ghost" onClick={() => sync('NSE')}>Sync NSE</button>
        <button className="btn btn-ghost" onClick={() => sync('BSE')}>Sync BSE</button>
      </div>
    </div>
  );
}
