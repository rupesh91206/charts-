import { useState } from 'react';
import { BrowserRouter, Link, Navigate, Route, Routes } from 'react-router-dom';
import { clearSession, getStoredUser, getToken, UserInfo } from './api';
import LoginPage from './pages/LoginPage';
import DashboardPage from './pages/DashboardPage';
import PreBreakoutPage from './pages/PreBreakoutPage';
import PatternsPage from './pages/PatternsPage';
import BacktestPage from './pages/BacktestPage';
import SettingsPage from './pages/SettingsPage';

export default function App() {
  const [user, setUser] = useState<UserInfo | null>(() => (getToken() ? getStoredUser() : null));

  function logout() {
    clearSession();
    setUser(null);
  }

  return (
    <BrowserRouter>
      {user ? (
        <>
          <header style={{ background: 'var(--bg-card)', borderBottom: '1px solid var(--border-subtle)', padding: '0.75rem 1.5rem', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '2rem' }}>
              <strong>AI Pattern Scanner <span style={{ color: 'var(--accent-blue)', fontSize: '0.8rem' }}>React + Rust + PyTorch</span></strong>
              <nav style={{ display: 'flex', gap: '1.25rem', fontSize: '0.875rem' }}>
                <Link to="/dashboard" style={{ color: 'var(--text-primary)', textDecoration: 'none' }}>Market Scanner</Link>
                <Link to="/prebreakout" style={{ color: 'var(--text-primary)', textDecoration: 'none' }}>Hidden Pre-Breakout</Link>
                <Link to="/patterns" style={{ color: 'var(--text-primary)', textDecoration: 'none' }}>Patterns &amp; AI Training</Link>
                <Link to="/backtest" style={{ color: 'var(--text-primary)', textDecoration: 'none' }}>Backtesting</Link>
                <Link to="/settings" style={{ color: 'var(--text-primary)', textDecoration: 'none' }}>Providers &amp; Alerts</Link>
              </nav>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
              <span style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>{user.username}</span>
              <button className="btn btn-ghost" style={{ padding: '0.35rem 0.75rem', fontSize: '0.8rem' }} onClick={logout}>Logout</button>
            </div>
          </header>
          <main style={{ maxWidth: 1400, margin: '0 auto', padding: '1.25rem 1.5rem' }}>
            <Routes>
              <Route path="/dashboard" element={<DashboardPage />} />
              <Route path="/prebreakout" element={<PreBreakoutPage />} />
              <Route path="/patterns" element={<PatternsPage />} />
              <Route path="/backtest" element={<BacktestPage />} />
              <Route path="/settings" element={<SettingsPage />} />
              <Route path="*" element={<Navigate to="/dashboard" replace />} />
            </Routes>
          </main>
          <footer style={{ maxWidth: 1400, margin: '0 auto', padding: '1rem 1.5rem 2rem', color: 'var(--text-muted)', fontSize: '0.78rem', borderTop: '1px solid var(--border-subtle)' }}>
            <strong>Risk Disclaimer:</strong> For research and educational use only. Pattern similarity and readiness scores do not constitute financial advice or guarantee future market performance.
          </footer>
        </>
      ) : (
        <Routes>
          <Route path="/login" element={<LoginPage onLogin={setUser} />} />
          <Route path="*" element={<Navigate to="/login" replace />} />
        </Routes>
      )}
    </BrowserRouter>
  );
}
