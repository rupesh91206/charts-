# AI Stock Pattern Recognition & Full Market Scanner (NSE / BSE)

An AI-powered stock chart pattern recognition and full Indian market (NSE & BSE) scanning platform built with **React + TypeScript**, **Rust (Axum + SQLx)**, **Python (FastAPI + PyTorch + OpenCV)**, and **PostgreSQL 17**.

## Architecture

```
React + TypeScript + Vite (frontend/)
   │  REST + JWT
   ▼
Rust Axum + SQLx (backend/)
   ├──► PostgreSQL 17 (charts_ai)
   └──► Python FastAPI + PyTorch ML Service (ml-service/)
```

## Project Structure

- `frontend/` — React 18 + TypeScript + Vite UI (Login, Market Scanner Dashboard, Reference Pattern Upload & AI Training, Backtesting, Broker Provider & Alert Settings)
- `backend/` — Rust Axum + SQLx API server (JWT auth, image upload validation, NSE/BSE broker provider abstraction for Kite Connect / Upstox / Angel One, market scanner, backtesting, CSV export, audit logs)
- `ml-service/` — Python FastAPI + PyTorch + OpenCV service (chart region detection, 10-point structural feature extraction, ResNet-18 / EfficientNet-B0 / Siamese / Custom CNN training, similarity scoring, and interactive pattern dashboard)

## Prerequisites (Local Development)

- **PostgreSQL 17** (with database `charts_ai` and user `charts_user` created)
- **Python 3.11** (virtual environment at `ml-service/.venv`)
- **Node.js 20+** (`npm`)
- **Rust (`rustup` / `cargo`)** — install on Windows with `winget install Rustlang.Rustup` (or use Docker Compose)

## Environment Setup

1. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Update `.env` with your PostgreSQL password, a 64+ character `JWT_SECRET`, `ML_SERVICE_API_KEY`, and your broker API credentials (`KITE_API_KEY`/`KITE_ACCESS_TOKEN`, `UPSTOX_ACCESS_TOKEN`, or `ANGEL_API_KEY`/`ANGEL_JWT_TOKEN`).

## Running Locally (Windows PowerShell)

1. **Python ML Service** (includes the interactive Siamese pattern dashboard):
   ```powershell
   cd ml-service
   .\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8001
   ```
   - Interactive Pattern Explorer Dashboard: `http://127.0.0.1:8001/dashboard`

2. **Rust Backend API**:
   ```powershell
   cd backend
   cargo run
   ```
   - API Base URL: `http://localhost:8080/api`

3. **React Frontend**:
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```
   - Web App URL: `http://localhost:5173`

## Training From `stocks.pdf`

To extract stock chart screenshots from `ml-service/data/stocks.pdf`, train the Siamese similarity model, and generate `ml-service/data/stocks_pdf/pattern_training_report.json`:

```powershell
cd ml-service
.\.venv\Scripts\python.exe train_from_pdf.py
```

## Running With Docker Compose

```powershell
docker compose up --build
```

- **React Frontend**: `http://localhost:5173`
- **Rust Backend API**: `http://localhost:8080`
- **Python ML Service & Dashboard**: `http://localhost:8001/dashboard`

## Risk Disclaimer

> This software is provided strictly for **research, technical analysis, and educational purposes**. Pattern similarity scores, pre-breakout readiness probabilities, and historical backtests are **not** financial or investment advice and do not guarantee future price performance. Equity trading involves substantial risk of loss.
