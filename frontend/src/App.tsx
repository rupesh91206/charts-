import { useState } from 'react';
import { BrowserRouter, NavLink, Navigate, Route, Routes } from 'react-router-dom';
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
          <header style={{ background: '#ffffff', borderBottom: '1px solid var(--border-subtle)', padding: '0.7rem 1.75rem', display: 'flex', justifyContent: 'space-between', alignItems: 'center', position: 'sticky', top: 0, zIndex: 20 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '2rem' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem' }}>
                <div style={{ width: 32, height: 32, borderRadius: 8, background: 'var(--accent-blue)', color: '#fff', display: 'flex', alignItems: 'center', justifyContent: 'center', fontWeight: 700, fontSize: '0.95rem' }}>
                  &#9641;
                </div>
                <div>
                  <div style={{ fontWeight: 700, fontSize: '0.95rem', lineHeight: 1.2 }}>AI Pattern Scanner</div>
                  <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>React + Rust + PyTorch</div>
                </div>
              </div>
              <nav style={{ display: 'flex', gap: '0.4rem', flexWrap: 'wrap' }}>
                <NavLink to="/dashboard" className={({ isActive }) => `nav-pill ${isActive ? 'active' : ''}`}>Market Scanner</NavLink>
                <NavLink to="/prebreakout" className={({ isActive }) => `nav-pill ${isActive ? 'active' : ''}`}>Hidden Pre-Breakout</NavLink>
                <NavLink to="/patterns" className={({ isActive }) => `nav-pill ${isActive ? 'active' : ''}`}>Patterns &amp; AI Training</NavLink>
                <NavLink to="/backtest" className={({ isActive }) => `nav-pill ${isActive ? 'active' : ''}`}>Backtesting</NavLink>
                <NavLink to="/settings" className={({ isActive }) => `nav-pill ${isActive ? 'active' : ''}`}>Providers &amp; Alerts</NavLink>
              </nav>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.85rem' }}>
              <span style={{ fontSize: '0.84rem', color: 'var(--text-muted)', fontWeight: 500 }}>{user.username}</span>
              <button className="btn btn-ghost" style={{ padding: '0.38rem 0.85rem', fontSize: '0.82rem' }} onClick={logout}>Logout</button>
            </div>
          </header>
          <main style={{ maxWidth: 1380, margin: '0 auto', padding: '1.5rem 1.75rem' }}>
            <Routes>
              <Route path="/dashboard" element={<DashboardPage />} />
              <Route path="/prebreakout" element={<PreBreakoutPage />} />
              <Route path="/patterns" element={<PatternsPage />} />
              <Route path="/backtest" element={<BacktestPage />} />
              <Route path="/settings" element={<SettingsPage />} />
              <Route path="*" element={<Navigate to="/dashboard" replace />} />
            </Routes>
          </main>
          <footer style={{ maxWidth: 1380, margin: '0 auto', padding: '1rem 1.75rem 2rem', color: 'var(--text-muted)', fontSize: '0.78rem', borderTop: '1px solid var(--border-subtle)' }}>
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
