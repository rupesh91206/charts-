import os
from pathlib import Path

os.environ.setdefault("ML_SERVICE_API_KEY", "test-ml-secret-key")

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.preprocessing import extract_visual_features
from app.similarity import render_ohlcv_chart_image


def _make_synthetic_ohlcv(trend: float = 0.5, n: int = 40):
    bars = []
    price = 100.0
    for i in range(n):
        delta = trend + (0.8 if i % 3 == 0 else -0.3)
        o = price
        c = max(10.0, price + delta)
        h = max(o, c) + 0.9
        l = min(o, c) - 0.8
        bars.append(
            {
                "timestamp": f"2026-01-{(i % 28) + 1:02d}T09:15:00Z",
                "open": round(o, 2),
                "high": round(h, 2),
                "low": round(l, 2),
                "close": round(c, 2),
                "volume": 10000 + i * 250,
            }
        )
        price = c
    return bars


def test_preprocess_and_train_and_score_end_to_end(tmp_path: Path):
    settings.model_artifacts_dir = str(tmp_path / "artifacts")
    settings.rendered_charts_dir = str(tmp_path / "rendered")
    headers = {"X-ML-API-KEY": settings.ml_service_api_key}
    client = TestClient(app)

    pos_paths = []
    neg_paths = []
    for i in range(3):
        p = str(tmp_path / f"pos_{i}.png")
        render_ohlcv_chart_image(_make_synthetic_ohlcv(trend=1.2 + i * 0.1), output_path=p)
        pos_paths.append(p)

    for i in range(2):
        p = str(tmp_path / f"neg_{i}.png")
        render_ohlcv_chart_image(_make_synthetic_ohlcv(trend=-1.1 - i * 0.1), output_path=p)
        neg_paths.append(p)

    # 1. Preprocess
    resp = client.post("/api/v1/preprocess", json={"image_path": pos_paths[0]}, headers=headers)
    assert resp.status_code == 200
    features = resp.json()["features"]
    assert "candlestick" in features
    assert "structure" in features
    assert "trend" in features
    assert len(features["price_curve"]) == 48

    # 2. Train Custom CNN
    train_resp = client.post(
        "/api/v1/train",
        json={
            "pattern_id": "test-pat-1",
            "version_tag": "v1",
            "architecture": "CUSTOM_CNN",
            "positive_image_paths": pos_paths,
            "negative_image_paths": neg_paths,
            "epochs": 4,
            "learning_rate": 0.001,
        },
        headers=headers,
    )
    assert train_resp.status_code == 200
    train_data = train_resp.json()
    assert train_data["status"] == "COMPLETED"
    assert os.path.exists(train_data["artifact_path"])

    # 3. Score Batch
    score_resp = client.post(
        "/api/v1/score-batch",
        json={
            "artifact_path": train_data["artifact_path"],
            "reference_features": features,
            "candidates": [
                {"stock_id": "1", "symbol": "RELIANCE", "exchange": "NSE", "bars": _make_synthetic_ohlcv(trend=1.3)},
                {"stock_id": "2", "symbol": "TCS", "exchange": "NSE", "bars": _make_synthetic_ohlcv(trend=-1.2)},
            ],
            "render_charts": True,
            "scan_job_id": "job-1",
        },
        headers=headers,
    )
    assert score_resp.status_code == 200
    results = score_resp.json()["results"]
    assert len(results) == 2
    for r in results:
        assert 0.0 <= r["overall_similarity"] <= 100.0
        assert r["similarity_band"] in {"VERY_HIGH", "HIGH", "MODERATE", "BELOW_THRESHOLD"}
        assert os.path.exists(r["candidate_chart_path"])


def test_unauthorized_ml_request_rejected():
    client = TestClient(app)
    resp = client.post("/api/v1/preprocess", json={"image_path": "nonexistent.png"})
    assert resp.status_code == 401


def test_ocr_parser_and_market_hours():
    from datetime import datetime, timezone
    from app.main import is_nse_market_hours
    from app.ocr_ingest import parse_header_metadata

    parsed = parse_header_metadata("ROSSTECH • NSE Rossell Techsys Ltd. ₹1,709.80 +139.00 (8.85%) 1D")
    assert parsed is not None
    assert parsed["symbol"] == "ROSSTECH"
    assert parsed["price"] == 1709.80
    assert parsed["day_change_pct"] == 8.85

    assert is_nse_market_hours(datetime(2026, 12, 8, 5, 0, tzinfo=timezone.utc)) is True   # 10:30 IST Tue
    assert is_nse_market_hours(datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)) is False # 17:30 IST Tue


def test_send_strict_alerts_via_resend(tmp_path: Path, monkeypatch):
    import json
    from unittest.mock import MagicMock
    from app import prebreakout_scanner as ps

    monkeypatch.setattr(ps, "PREBREAKOUT_RESEND_STATE_PATH", tmp_path / "resend_state.json")
    monkeypatch.setattr(ps, "PREBREAKOUT_STRICT_ALERTS_PATH", tmp_path / "strict_alerts.json")

    sample = [
        {
            "symbol": "DELHIVERY",
            "company_name": "DELHIVERY LIMITED",
            "price": 463.9,
            "setup_readiness_score": 25.8,
            "resistance_level": 470.8,
            "dist_to_resistance_pct": 1.49,
            "triggered_drivers": ["ATR Squeeze (0.80x)", "BB Squeeze (100th pct)"],
        }
    ]
    (tmp_path / "strict_alerts.json").write_text(json.dumps({"strict_matches": sample}), encoding="utf-8")

    # Missing credentials returns sent=False cleanly
    monkeypatch.delenv("RESEND_API_KEY", raising=False)
    monkeypatch.delenv("ALERT_TO_EMAIL", raising=False)
    monkeypatch.setattr(ps, "_ROOT_ENV_PATH", tmp_path / ".env.missing")
    res_missing = ps.send_strict_alerts_via_resend(sample)
    assert res_missing["sent"] is False
    assert "RESEND_API_KEY" in res_missing["reason"]

    # Configured credentials sends via Resend and deduplicates on repeat
    monkeypatch.setenv("RESEND_API_KEY", "re_test_12345")
    monkeypatch.setenv("ALERT_TO_EMAIL", "trader@example.com")
    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {"id": "email_123"}
    mock_post = MagicMock(return_value=mock_resp)
    monkeypatch.setattr(ps.httpx, "post", mock_post)

    res1 = ps.send_strict_alerts_via_resend(sample, force=False)
    assert res1["sent"] is True
    assert res1["symbols"] == ["DELHIVERY"]
    assert mock_post.call_count == 1
    assert mock_post.call_args[0][0] == "https://api.resend.com/emails"

    res2 = ps.send_strict_alerts_via_resend(sample, force=False)
    assert res2["sent"] is False
    assert "already emailed" in res2["reason"]

    client = TestClient(app)
    res_ep = client.post("/api/v1/prebreakout/send-alert", json={"force": True})
    assert res_ep.status_code == 200
    assert res_ep.json()["sent"] is True
    assert mock_post.call_count == 2
