import { FormEvent, useEffect, useState } from 'react';
import { apiFetch, fetchProtectedBlobUrl } from '../api';

export default function PatternsPage() {
  const [patterns, setPatterns] = useState<any[]>([]);
  const [selected, setSelected] = useState<any | null>(null);
  const [images, setImages] = useState<any[]>([]);
  const [previews, setPreviews] = useState<Record<string, string>>({});
  const [runs, setRuns] = useState<any[]>([]);
  const [error, setError] = useState<string | null>(null);

  const [name, setName] = useState('');
  const [category, setCategory] = useState('Continuation');
  const [timeframe, setTimeframe] = useState('1d');
  const [description, setDescription] = useState('');

  const [files, setFiles] = useState<File[]>([]);
  const [label, setLabel] = useState<'POSITIVE' | 'NEGATIVE'>('POSITIVE');
  const [notes, setNotes] = useState('');

  const [arch, setArch] = useState('RESNET18');
  const [epochs, setEpochs] = useState(15);
  const [lr, setLr] = useState(0.0005);

  async function loadPatterns() {
    try {
      const list = await apiFetch<any[]>('/patterns');
      setPatterns(list);
      if (list.length > 0 && !selected) selectPattern(list[0]);
    } catch (e: any) {
      setError(e.message);
    }
  }

  async function selectPattern(p: any) {
    setSelected(p);
    const [imgs, trRuns] = await Promise.all([
      apiFetch<any[]>(`/patterns/${p.id}/images`),
      apiFetch<any[]>(`/patterns/${p.id}/training-runs`),
    ]);
    setImages(imgs);
    setRuns(trRuns);
    imgs.forEach(async (img) => {
      if (!previews[img.id]) {
        try {
          const url = await fetchProtectedBlobUrl(`/patterns/${p.id}/images/${img.id}/file`);
          setPreviews((prev) => ({ ...prev, [img.id]: url }));
        } catch {}
      }
    });
  }

  useEffect(() => {
    loadPatterns();
  }, []);

  async function createPattern(e: FormEvent) {
    e.preventDefault();
    setError(null);
    try {
      const created = await apiFetch<any>('/patterns', {
        method: 'POST',
        body: JSON.stringify({ name, category, description, timeframe }),
      });
      setName('');
      setDescription('');
      setPatterns((prev) => [created, ...prev]);
      selectPattern(created);
    } catch (e: any) {
      setError(e.message);
    }
  }

  async function upload() {
    if (!selected || files.length === 0) return;
    setError(null);
    try {
      const fd = new FormData();
      files.forEach((f) => fd.append('files', f));
      await apiFetch(`/patterns/${selected.id}/images?label=${label}&timeframe=${selected.timeframe}&notes=${encodeURIComponent(notes)}`, {
        method: 'POST',
        body: fd,
      });
      setFiles([]);
      setNotes('');
      selectPattern(selected);
    } catch (e: any) {
      setError(e.message);
    }
  }

  async function train() {
    if (!selected) return;
    setError(null);
    try {
      await apiFetch(`/patterns/${selected.id}/train`, {
        method: 'POST',
        body: JSON.stringify({ architecture: arch, epochs, learningRate: lr }),
      });
      await loadPatterns();
      selectPattern(selected);
    } catch (e: any) {
      setError(e.message);
    }
  }

  return (
    <div style={{ display: 'grid', gridTemplateColumns: '340px 1fr', gap: '1.25rem', alignItems: 'start' }}>
      <div className="card">
        <h3 style={{ margin: '0 0 0.75rem' }}>Reference Patterns</h3>
        <form onSubmit={createPattern} style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem', marginBottom: '1rem', paddingBottom: '1rem', borderBottom: '1px solid var(--border-subtle)' }}>
          <input className="input" placeholder="Pattern Name" value={name} onChange={(e) => setName(e.target.value)} required />
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.5rem' }}>
            <input className="input" placeholder="Category" value={category} onChange={(e) => setCategory(e.target.value)} required />
            <select value={timeframe} onChange={(e) => setTimeframe(e.target.value)}>
              <option value="5m">5 min</option>
              <option value="15m">15 min</option>
              <option value="30m">30 min</option>
              <option value="1h">1 hour</option>
              <option value="1d">Daily</option>
              <option value="1wk">Weekly</option>
            </select>
          </div>
          <textarea className="input" rows={2} placeholder="Description" value={description} onChange={(e) => setDescription(e.target.value)} />
          <button className="btn btn-primary" type="submit">Create Pattern</button>
        </form>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
          {patterns.map((p) => (
            <div
              key={p.id}
              onClick={() => selectPattern(p)}
              style={{
                padding: '0.75rem',
                borderRadius: 8,
                cursor: 'pointer',
                border: `1px solid ${selected?.id === p.id ? 'var(--accent-blue)' : 'var(--border-subtle)'}`,
                background: selected?.id === p.id ? 'var(--bg-elevated)' : 'transparent',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <strong>{p.name}</strong>
                <span className={`badge ${p.status === 'TRAINED' ? 'badge-green' : p.status === 'FAILED' ? 'badge-red' : 'badge-amber'}`}>{p.status}</span>
              </div>
              <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: '0.25rem' }}>{p.category} · {p.timeframe}</div>
            </div>
          ))}
        </div>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
        {error && <div className="alert-error">{error}</div>}
        {selected ? (
          <>
            <div className="card">
              <h3 style={{ margin: '0 0 0.75rem' }}>{selected.name} ({selected.timeframe})</h3>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 150px 1fr auto', gap: '0.6rem', alignItems: 'center', marginBottom: '1rem' }}>
                <input type="file" multiple accept=".png,.jpg,.jpeg" onChange={(e) => setFiles(e.target.files ? Array.from(e.target.files) : [])} />
                <select value={label} onChange={(e) => setLabel(e.target.value as any)}>
                  <option value="POSITIVE">POSITIVE</option>
                  <option value="NEGATIVE">NEGATIVE</option>
                </select>
                <input className="input" placeholder="Notes" value={notes} onChange={(e) => setNotes(e.target.value)} />
                <button className="btn btn-primary" disabled={files.length === 0} onClick={upload}>Upload ({files.length})</button>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(220px, 1fr))', gap: '0.9rem' }}>
                {images.map((img) => (
                  <div key={img.id} style={{ background: 'var(--bg-primary)', border: '1px solid var(--border-subtle)', borderRadius: 8, overflow: 'hidden' }}>
                    {previews[img.id] ? (
                      <img src={previews[img.id]} alt={img.originalFilename} style={{ width: '100%', height: 140, objectFit: 'cover', display: 'block' }} />
                    ) : (
                      <div style={{ height: 140, display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-muted)' }}>Loading...</div>
                    )}
                    <div style={{ padding: '0.65rem' }}>
                      <span className={`badge ${img.label === 'POSITIVE' ? 'badge-green' : 'badge-red'}`}>{img.label}</span>
                      <div style={{ fontSize: '0.78rem', marginTop: '0.3rem' }}>{img.originalFilename}</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="card">
              <h3 style={{ margin: '0 0 0.75rem' }}>AI Pattern Learning Engine</h3>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 100px 120px auto', gap: '0.75rem', alignItems: 'end', marginBottom: '1rem' }}>
                <div>
                  <label style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Architecture</label>
                  <select value={arch} onChange={(e) => setArch(e.target.value)}>
                    <option value="RESNET18">ResNet-18</option>
                    <option value="EFFICIENTNET_B0">EfficientNet-B0</option>
                    <option value="SIAMESE">Siamese Network</option>
                    <option value="CUSTOM_CNN">Custom CNN</option>
                  </select>
                </div>
                <div>
                  <label style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Epochs</label>
                  <input className="input" type="number" value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} />
                </div>
                <div>
                  <label style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Learning Rate</label>
                  <input className="input" type="number" step="0.0001" value={lr} onChange={(e) => setLr(Number(e.target.value))} />
                </div>
                <button className="btn btn-success" onClick={train}>Train AI Model</button>
              </div>
              {runs.length > 0 && (
                <table>
                  <thead><tr><th>Arch</th><th>Status</th><th>Val Acc</th><th>Val F1</th><th>Val AUC</th></tr></thead>
                  <tbody>
                    {runs.map((r) => (
                      <tr key={r.id}>
                        <td>{r.architecture}</td>
                        <td><span className="badge badge-green">{r.status}</span></td>
                        <td>{r.metrics?.validation_accuracy ?? '—'}</td>
                        <td>{r.metrics?.validation_f1 ?? '—'}</td>
                        <td>{r.metrics?.validation_auc ?? '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </>
        ) : (
          <div className="card"><p style={{ color: 'var(--text-muted)', margin: 0 }}>Create or select a pattern on the left.</p></div>
        )}
      </div>
    </div>
  );
}
