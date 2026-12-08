from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from .config import settings
from .dashboard import DASHBOARD_HTML
from .models import load_trained_model, preprocess_for_tensor, train_pattern_model
from .preprocessing import extract_visual_features
from .similarity import _similarity_band, render_ohlcv_chart_image, score_stock_batch

app = FastAPI(title="AI Stock Pattern ML Service", version="1.0.0")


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
    chart_path = Path(__file__).resolve().parent.parent / "data" / "stocks_pdf" / "charts" / safe_name
    if not chart_path.exists():
        raise HTTPException(status_code=404, detail=f"Chart image not found: {safe_name}")
    return FileResponse(path=str(chart_path), media_type="image/png")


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
