from __future__ import annotations

import asyncio
import json
import os
import tempfile
from contextlib import asynccontextmanager
from datetime import datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from .config import settings
from .dashboard import DASHBOARD_HTML
from .models import load_trained_model, preprocess_for_tensor, train_pattern_model
from .preprocessing import extract_visual_features
from .similarity import _similarity_band, render_ohlcv_chart_image, score_stock_batch
from .prebreakout_discovery import DISCOVERY_REPORT_PATH, run_prebreakout_discovery
from .prebreakout_scanner import (
    PREBREAKOUT_CHARTS_DIR,
    PREBREAKOUT_SCAN_PATH,
    PREBREAKOUT_STRICT_ALERTS_PATH,
    backtest_prebreakout_model,
    matches_strict_four_signals,
    scan_market_prebreakout,
    send_strict_alerts_via_resend,
)
from .upstox_scanner import LIVE_SCAN_PATH, RENDERED_UPSTOX_DIR, fetch_upstox_ltp_batch, get_upstox_universe, _load_upstox_token, run_live_upstox_scan

IST = timezone(timedelta(hours=5, minutes=30))


def is_nse_market_hours(now_utc: Optional[datetime] = None) -> bool:
    now_ist = (now_utc or datetime.now(timezone.utc)).astimezone(IST)
    if now_ist.weekday() >= 5:  # Sat/Sun
        return False
    return dt_time(9, 15) <= now_ist.time() <= dt_time(15, 30)


async def _market_hours_scheduler():
    while True:
        try:
            if is_nse_market_hours():
                scan_res = await asyncio.to_thread(scan_market_prebreakout, "NSE", 0, 25.0, 20.0, 50000.0)
                strict_matches = [c for c in scan_res.get("results", []) if matches_strict_four_signals(c)]
                if strict_matches:
                    await asyncio.to_thread(send_strict_alerts_via_resend, strict_matches, False)
        except Exception:
            pass
        await asyncio.sleep(300)  # refresh every 5 minutes during market hours (09:15-15:30 IST)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(_market_hours_scheduler())
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(title="AI Stock Pattern ML Service", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def verify_api_key(x_ml_api_key: Optional[str] = Header(default=None)) -> None:
    if settings.ml_service_api_key and x_ml_api_key != settings.ml_service_api_key:
        raise HTTPException(status_code=401, detail="Invalid ML Service API key")


class PreprocessRequest(BaseModel):
    image_path: str


class TrainRequest(BaseModel):
    pattern_id: str
    version_tag: str
    architecture: str = Field(default="RESNET18", pattern="^(RESNET18|EFFICIENTNET_B0|SIAMESE|CUSTOM_CNN)$")
    positive_image_paths: List[str]
    negative_image_paths: List[str]
    epochs: int = Field(default=15, ge=3, le=100)
    learning_rate: float = Field(default=0.0005, gt=0.0, le=0.1)


class OhlcvBar(BaseModel):
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: float


class CandidateStock(BaseModel):
    stock_id: Optional[str] = None
    symbol: str
    exchange: str = "NSE"
    bars: List[OhlcvBar]


class ScoreBatchRequest(BaseModel):
    artifact_path: str
    reference_features: Dict[str, Any]
    candidates: List[CandidateStock]
    render_charts: bool = True
    scan_job_id: Optional[str] = None


class RenderChartRequest(BaseModel):
    symbol: str
    exchange: str = "NSE"
    bars: List[OhlcvBar]
    output_path: str


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": "ml-service"}


@app.get("/dashboard", response_class=HTMLResponse)
def interactive_dashboard() -> HTMLResponse:
    return HTMLResponse(content=DASHBOARD_HTML)


@app.get("/api/v1/trained-report")
def get_trained_report() -> Dict[str, Any]:
    report_path = Path(__file__).resolve().parent.parent / "data" / "stocks_pdf" / "pattern_training_report.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Trained report not found. Run train_from_pdf.py first.")
    with open(report_path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/v1/trained-charts/{filename}")
def get_trained_chart(filename: str) -> FileResponse:
    safe_name = os.path.basename(filename)
    base_data = Path(__file__).resolve().parent.parent / "data"
    for folder in (base_data / "stocks_pdf" / "charts", base_data / "8th_top_movers" / "charts"):
        p = folder / safe_name
        if p.exists():
            return FileResponse(path=str(p), media_type="image/png")
    raise HTTPException(status_code=404, detail=f"Chart image not found: {safe_name}")


class UpstoxScanRequest(BaseModel):
    exchange: str = "NSE"
    timeframe: str = "1d"
    limit: int = Field(default=40, ge=1, le=2500)
    min_similarity: float = Field(default=60.0, ge=0.0, le=100.0)


@app.post("/api/v1/upstox/scan")
def upstox_live_scan(req: UpstoxScanRequest) -> Dict[str, Any]:
    try:
        return run_live_upstox_scan(
            exchange=req.exchange,
            timeframe=req.timeframe,
            limit=req.limit,
            min_similarity=req.min_similarity,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Upstox scan failed: {exc}") from exc


@app.get("/api/v1/upstox/latest-scan")
def upstox_latest_scan() -> Dict[str, Any]:
    if not LIVE_SCAN_PATH.exists():
        return {"provider": "UPSTOX", "scanned_stocks": 0, "matched_stocks": 0, "results": []}
    with open(LIVE_SCAN_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/v1/upstox/universe")
def upstox_universe(exchange: str = "NSE", count_only: bool = False) -> Dict[str, Any]:
    try:
        exchanges = ["NSE", "BSE"] if exchange.upper() == "ALL" else [exchange.upper()]
        items: List[Dict[str, Any]] = []
        for ex in exchanges:
            items.extend(get_upstox_universe(ex))
        if count_only:
            return {"exchange": exchange.upper(), "count": len(items), "instruments": []}
        return {"exchange": exchange.upper(), "count": len(items), "instruments": items}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Upstox universe fetch failed: {exc}") from exc


@app.get("/api/v1/upstox/ltp-batch")
def upstox_ltp_batch(exchange: str = "NSE", limit: int = 50) -> Dict[str, Any]:
    try:
        token = _load_upstox_token()
        universe = get_upstox_universe(exchange)[:limit]
        keys = [u["instrument_key"] for u in universe]
        prices = fetch_upstox_ltp_batch(keys, token)
        return {"exchange": exchange, "market_open_ist": is_nse_market_hours(), "count": len(prices), "prices": prices}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Upstox LTP batch failed: {exc}") from exc


@app.get("/api/v1/upstox/chart/{filename}")
def upstox_candidate_chart(filename: str) -> FileResponse:
    safe_name = os.path.basename(filename)
    p = RENDERED_UPSTOX_DIR / safe_name
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"Candidate chart not found: {safe_name}")
    return FileResponse(path=str(p), media_type="image/png")


@app.post("/api/v1/prebreakout/discover")
def prebreakout_discover() -> Dict[str, Any]:
    try:
        return run_prebreakout_discovery()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Discovery failed: {exc}") from exc


@app.get("/api/v1/prebreakout/report")
def prebreakout_report() -> Dict[str, Any]:
    if not DISCOVERY_REPORT_PATH.exists():
        raise HTTPException(status_code=404, detail="Discovery report not found.")
    with open(DISCOVERY_REPORT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


class PreBreakoutScanRequest(BaseModel):
    exchange: str = "NSE"
    limit: int = Field(default=150, ge=0, le=5000)
    min_readiness: float = Field(default=55.0, ge=0.0, le=100.0)
    min_price: float = Field(default=20.0, ge=0.0)
    min_avg_volume: float = Field(default=50000.0, ge=0.0)


@app.post("/api/v1/prebreakout/scan")
def prebreakout_scan(req: PreBreakoutScanRequest) -> Dict[str, Any]:
    try:
        return scan_market_prebreakout(
            exchange=req.exchange,
            limit=req.limit,
            min_readiness=req.min_readiness,
            min_price=req.min_price,
            min_avg_volume=req.min_avg_volume,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Pre-breakout scan failed: {exc}") from exc


@app.get("/api/v1/prebreakout/latest-scan")
def prebreakout_latest_scan() -> Dict[str, Any]:
    if not PREBREAKOUT_SCAN_PATH.exists():
        return {"provider": "UPSTOX", "scanned_stocks": 0, "matched_count": 0, "market_open_ist": is_nse_market_hours(), "results": []}
    with open(PREBREAKOUT_SCAN_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["market_open_ist"] = is_nse_market_hours()
    return data


@app.get("/api/v1/prebreakout/strict-alerts")
def prebreakout_strict_alerts() -> Dict[str, Any]:
    market_open = is_nse_market_hours()
    if PREBREAKOUT_STRICT_ALERTS_PATH.exists():
        with open(PREBREAKOUT_STRICT_ALERTS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["market_open_ist"] = market_open
        data["refresh_interval_seconds"] = 300
        return data
    if PREBREAKOUT_SCAN_PATH.exists():
        with open(PREBREAKOUT_SCAN_PATH, "r", encoding="utf-8") as f:
            scan = json.load(f)
        strict = [c for c in scan.get("results", []) if matches_strict_four_signals(c)]
        return {
            "market_open_ist": market_open,
            "refresh_interval_seconds": 300,
            "scanned_at": scan.get("scanned_at"),
            "strict_count": len(strict),
            "strict_symbols": [c["symbol"] for c in strict],
            "strict_matches": strict,
        }
    return {"market_open_ist": market_open, "refresh_interval_seconds": 300, "strict_count": 0, "strict_symbols": [], "strict_matches": []}


class SendAlertRequest(BaseModel):
    force: bool = True
    to_email: Optional[str] = None


@app.post("/api/v1/prebreakout/send-alert")
def prebreakout_send_alert(req: Optional[SendAlertRequest] = None) -> Dict[str, Any]:
    alerts = prebreakout_strict_alerts()
    strict_matches = alerts.get("strict_matches", [])
    force = req.force if req is not None else True
    to_email = req.to_email if req is not None else None
    try:
        return send_strict_alerts_via_resend(strict_matches, force=force, to_email=to_email)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Resend delivery failed: {exc}") from exc


@app.get("/api/v1/prebreakout/chart/{filename}")
def prebreakout_chart(filename: str) -> FileResponse:
    safe_name = os.path.basename(filename)
    p = PREBREAKOUT_CHARTS_DIR / safe_name
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"Chart not found: {safe_name}")
    return FileResponse(path=str(p), media_type="image/png")


@app.post("/api/v1/prebreakout/backtest")
def prebreakout_backtest(
    min_readiness: float = 60.0,
    transaction_cost_bps: float = 10.0,
    slippage_bps: float = 5.0,
) -> Dict[str, Any]:
    try:
        return backtest_prebreakout_model(min_readiness, transaction_cost_bps, slippage_bps)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Backtest failed: {exc}") from exc


@app.post("/api/v1/score-image")
async def score_uploaded_image(file: UploadFile = File(...)) -> Dict[str, Any]:
    artifact_path = Path(__file__).resolve().parent.parent / "artifacts" / "stocks_pdf_pattern_v1_siamese.pt"
    if not artifact_path.exists():
        raise HTTPException(status_code=404, detail="Trained Siamese model artifact not found.")
    suffix = Path(file.filename or "chart.png").suffix or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        features = extract_visual_features(tmp_path)
        model, centroid, _ = load_trained_model(str(artifact_path), device_str=settings.device)
        tensor = torch.tensor(np.expand_dims(preprocess_for_tensor(tmp_path), 0), dtype=torch.float32)
        with torch.no_grad():
            logits, emb = model(tensor)
            prob = float(torch.sigmoid(logits).item())
            cos = float(torch.matmul(emb, centroid.T).item())
        sim_pct = round(100.0 * (0.65 * ((cos + 1.0) / 2.0) + 0.35 * prob), 2)
        return {
            "similarity_pct": sim_pct,
            "cosine_similarity": round(cos, 4),
            "similarity_band": _similarity_band(sim_pct),
            "features": features,
        }
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


@app.post("/api/v1/preprocess", dependencies=[Depends(verify_api_key)])
def preprocess_image(req: PreprocessRequest) -> Dict[str, Any]:
    if not os.path.exists(req.image_path):
        raise HTTPException(status_code=404, detail=f"Image file not found: {req.image_path}")
    try:
        features = extract_visual_features(req.image_path)
        return {"status": "PROCESSED", "features": features}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Preprocessing failed: {exc}") from exc


@app.post("/api/v1/train", dependencies=[Depends(verify_api_key)])
def train_model(req: TrainRequest) -> Dict[str, Any]:
    missing = [p for p in req.positive_image_paths + req.negative_image_paths if not os.path.exists(p)]
    if missing:
        raise HTTPException(status_code=404, detail=f"Missing training images: {missing[:3]}")
    try:
        result = train_pattern_model(
            pattern_id=req.pattern_id,
            version_tag=req.version_tag,
            architecture=req.architecture,
            positive_paths=req.positive_image_paths,
            negative_paths=req.negative_image_paths,
            artifacts_dir=settings.model_artifacts_dir,
            epochs=req.epochs,
            learning_rate=req.learning_rate,
            device_str=settings.device,
        )
        return {"status": "COMPLETED", **result}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Training error: {exc}") from exc


@app.post("/api/v1/score-batch", dependencies=[Depends(verify_api_key)])
def score_batch(req: ScoreBatchRequest) -> Dict[str, Any]:
    if not os.path.exists(req.artifact_path):
        raise HTTPException(status_code=404, detail=f"Model artifact not found: {req.artifact_path}")
    render_dir = None
    if req.render_charts:
        sub = req.scan_job_id or "ad_hoc"
        render_dir = os.path.join(settings.rendered_charts_dir, sub)
    try:
        candidates_dict = [c.model_dump() for c in req.candidates]
        scores = score_stock_batch(
            artifact_path=req.artifact_path,
            reference_features=req.reference_features,
            candidates=candidates_dict,
            render_dir=render_dir,
            device_str=settings.device,
        )
        return {"results": scores}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Scoring failed: {exc}") from exc


@app.post("/api/v1/render-chart", dependencies=[Depends(verify_api_key)])
def render_chart(req: RenderChartRequest) -> Dict[str, str]:
    try:
        render_ohlcv_chart_image([b.model_dump() for b in req.bars], output_path=req.output_path)
        return {"output_path": req.output_path}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Chart rendering failed: {exc}") from exc
