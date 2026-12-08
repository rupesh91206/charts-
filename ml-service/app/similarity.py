from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import torch

from .models import IMAGENET_MEAN, IMAGENET_STD, load_trained_model
from .preprocessing import normalize_chart_image


def render_ohlcv_chart_image(
    bars: List[Dict[str, Any]],
    output_path: Optional[str] = None,
    width: int = 640,
    height: int = 420,
    include_ma: bool = False,
) -> np.ndarray:
    """
    Renders OHLCV bars into a crisp BGR candlestick + Volume chart image.
    Uses identical styling (no MA20/MA50 overlay by default) for both training and scanning.
    """
    if len(bars) < 5:
        raise ValueError("At least 5 OHLCV bars are required to render a chart.")

    df = pd.DataFrame(bars)
    closes = df["close"].astype(float).values
    opens = df["open"].astype(float).values
    highs = df["high"].astype(float).values
    lows = df["low"].astype(float).values
    vols = df["volume"].astype(float).values

    # Dark canvas matching common trading chart screenshots
    canvas = np.full((height, width, 3), (22, 26, 34), dtype=np.uint8)

    price_top = 16
    price_bottom = int(height * 0.74)
    vol_top = int(height * 0.78)
    vol_bottom = height - 12
    left_pad = 12
    right_pad = 12

    p_min = float(np.min(lows))
    p_max = float(np.max(highs))
    p_span = max(1e-6, p_max - p_min)

    v_max = max(1.0, float(np.max(vols)))

    n = len(df)
    plot_w = width - left_pad - right_pad
    step = plot_w / max(1, n)
    body_w = max(2, int(step * 0.62))

    def y_price(val: float) -> int:
        norm = (val - p_min) / p_span
        return int(price_bottom - norm * (price_bottom - price_top))

    # Subtle grid lines
    for frac in (0.25, 0.5, 0.75):
        gy = int(price_top + frac * (price_bottom - price_top))
        cv2.line(canvas, (left_pad, gy), (width - right_pad, gy), (38, 44, 56), 1)

    # Optional Moving Averages (disabled by default to match raw candlestick training style)
    if include_ma:
        s_close = pd.Series(closes)
        ma20 = s_close.rolling(min(20, n), min_periods=1).mean().values
        ma50 = s_close.rolling(min(50, n), min_periods=1).mean().values
        pts20 = [(int(left_pad + (i + 0.5) * step), y_price(ma20[i])) for i in range(n)]
        pts50 = [(int(left_pad + (i + 0.5) * step), y_price(ma50[i])) for i in range(n)]
        for i in range(1, n):
            cv2.line(canvas, pts20[i - 1], pts20[i], (230, 190, 60), 1, cv2.LINE_AA)
            cv2.line(canvas, pts50[i - 1], pts50[i], (60, 175, 245), 1, cv2.LINE_AA)

    # Draw candles & volume bars
    for i in range(n):
        cx = int(left_pad + (i + 0.5) * step)
        bullish = closes[i] >= opens[i]
        color = (120, 200, 38) if bullish else (80, 83, 239)  # BGR: green / red

        yh = y_price(highs[i])
        yl = y_price(lows[i])
        yo = y_price(opens[i])
        yc = y_price(closes[i])

        # Wick
        cv2.line(canvas, (cx, yh), (cx, yl), color, 1)
        # Body
        top_b = min(yo, yc)
        bot_b = max(yo, yc)
        if bot_b == top_b:
            bot_b += 1
        cv2.rectangle(canvas, (cx - body_w // 2, top_b), (cx + body_w // 2, bot_b), color, -1)

        # Volume bar
        vh = int((vols[i] / v_max) * (vol_bottom - vol_top))
        cv2.rectangle(canvas, (cx - body_w // 2, vol_bottom - vh), (cx + body_w // 2, vol_bottom), color, -1)

    if output_path:
        Path(os.path.dirname(output_path)).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(output_path, canvas)

    return canvas


def extract_ohlcv_structural_features(bars: List[Dict[str, Any]]) -> Dict[str, Any]:
    df = pd.DataFrame(bars)
    opens = df["open"].astype(float).values
    highs = df["high"].astype(float).values
    lows = df["low"].astype(float).values
    closes = df["close"].astype(float).values
    vols = df["volume"].astype(float).values

    n = len(df)
    p_min = float(np.min(lows))
    p_max = float(np.max(highs))
    p_span = max(1e-6, p_max - p_min)
    norm_close = (closes - p_min) / p_span

    bullish_ratio = float(np.mean(closes >= opens))
    ranges = np.maximum(1e-6, highs - lows)
    bodies = np.abs(closes - opens)
    doji_ratio = float(np.mean((bodies / ranges) < 0.15))
    tall_body_ratio = float(np.mean((bodies / ranges) > 0.65))

    # HH/HL and LH/LL across 6 segments
    segs = np.array_split(norm_close, 6)
    seg_h = np.array([float(np.max(s)) for s in segs])
    seg_l = np.array([float(np.min(s)) for s in segs])
    hh_ratio = float(np.mean(np.diff(seg_h) > 0.01))
    hl_ratio = float(np.mean(np.diff(seg_l) > 0.01))
    lh_ratio = float(np.mean(np.diff(seg_h) < -0.01))
    ll_ratio = float(np.mean(np.diff(seg_l) < -0.01))

    # Breakout/breakdown in recent 15% bars
    split_idx = max(3, int(n * 0.85))
    prior_high = float(np.max(norm_close[:split_idx]))
    prior_low = float(np.min(norm_close[:split_idx]))
    recent_max = float(np.max(norm_close[split_idx:]))
    recent_min = float(np.min(norm_close[split_idx:]))
    breakout_strength = max(0.0, recent_max - prior_high)
    breakdown_strength = max(0.0, prior_low - recent_min)

    # Consolidation
    win = max(5, n // 6)
    win_ranges = [float(np.max(norm_close[i : i + win]) - np.min(norm_close[i : i + win])) for i in range(0, n - win + 1, max(1, win // 2))]
    consolidation_score = float(1.0 - min(1.0, min(win_ranges) if win_ranges else 1.0))

    # Volume expansion
    half = max(1, n // 2)
    vol_early = float(np.mean(vols[:half])) + 1e-6
    vol_late = float(np.mean(vols[half:])) + 1e-6
    volume_expansion_ratio = min(5.0, vol_late / vol_early)

    # Trend slope & R^2
    x_idx = np.arange(n, dtype=np.float32)
    slope, intercept = np.polyfit(x_idx, norm_close, 1)
    y_hat = slope * x_idx + intercept
    ss_res = float(np.sum((norm_close - y_hat) ** 2))
    ss_tot = float(np.sum((norm_close - np.mean(norm_close)) ** 2)) + 1e-6
    r_squared = max(0.0, 1.0 - ss_res / ss_tot)

    # Resample norm_close to 48 points to compare directly with visual price curve
    resampled_curve = np.interp(np.linspace(0, n - 1, 48), np.arange(n), norm_close)

    return {
        "bullish_ratio": bullish_ratio,
        "doji_ratio": doji_ratio,
        "tall_body_ratio": tall_body_ratio,
        "hh_ratio": hh_ratio,
        "hl_ratio": hl_ratio,
        "lh_ratio": lh_ratio,
        "ll_ratio": ll_ratio,
        "breakout_strength": breakout_strength,
        "breakdown_strength": breakdown_strength,
        "consolidation_score": consolidation_score,
        "volume_expansion_ratio": volume_expansion_ratio,
        "slope": float(slope) * (n / 48.0),
        "r_squared": r_squared,
        "price_curve": resampled_curve,
    }


def _bounded_sim(a: float, b: float, scale: float = 1.0) -> float:
    return max(0.0, 1.0 - min(1.0, abs(a - b) / max(1e-6, scale)))


def _calibrate_score(raw_01: float, calibration: Dict[str, Any]) -> float:
    s_min = float(calibration.get("scale_min", 0.25))
    s_max = float(calibration.get("scale_max", 0.95))
    if s_max <= s_min + 1e-4:
        return round(max(0.0, min(100.0, raw_01 * 100.0)), 2)
    scaled = (raw_01 - s_min) / (s_max - s_min)
    # Map calibrated range smoothly into [15, 99]
    pct = 15.0 + max(0.0, min(1.0, scaled)) * 84.0
    return round(pct, 2)


def _similarity_band(score: float) -> str:
    if score >= 90.0:
        return "VERY_HIGH"
    if score >= 80.0:
        return "HIGH"
    if score >= 70.0:
        return "MODERATE"
    return "BELOW_THRESHOLD"


def score_stock_batch(
    artifact_path: str,
    reference_features: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    render_dir: Optional[str] = None,
    device_str: str = "cpu",
) -> List[Dict[str, Any]]:
    model, centroid, calibration = load_trained_model(artifact_path, device_str=device_str)
    device = torch.device(device_str)

    ref_candle = reference_features.get("candlestick", {})
    ref_struct = reference_features.get("structure", {})
    ref_vol = reference_features.get("volume", {})
    ref_trend = reference_features.get("trend", {})
    ref_curve = np.array(reference_features.get("price_curve", [0.5] * 48), dtype=np.float32)

    results = []
    tensors = []
    cand_structs = []
    chart_paths = []

    for cand in candidates:
        symbol = cand["symbol"]
        bars = cand["bars"]
        out_path = os.path.join(render_dir, f"{symbol}_{cand.get('exchange', 'NSE')}.png") if render_dir else None
        bgr = render_ohlcv_chart_image(bars, output_path=out_path)
        chart_paths.append(out_path)

        rgb = normalize_chart_image(bgr, size=224)
        norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        chw = np.transpose(norm, (2, 0, 1)).astype(np.float32)
        tensors.append(chw)
        cand_structs.append(extract_ohlcv_structural_features(bars))

    if not tensors:
        return []

    batch_t = torch.tensor(np.stack(tensors), dtype=torch.float32).to(device)
    with torch.no_grad():
        logits, embs = model(batch_t)
        probs = torch.sigmoid(logits).cpu().numpy()
        cos_sims = torch.matmul(embs, centroid.T).squeeze(-1).cpu().numpy()

    for i, cand in enumerate(candidates):
        st = cand_structs[i]
        # Sub-score 1: Candlestick similarity
        c_sim = 100.0 * (
            0.5 * _bounded_sim(st["bullish_ratio"], float(ref_candle.get("bullish_ratio", 0.5)), 0.6)
            + 0.25 * _bounded_sim(st["doji_ratio"], float(ref_candle.get("doji_ratio", 0.1)), 0.4)
            + 0.25 * _bounded_sim(st["tall_body_ratio"], float(ref_candle.get("tall_body_ratio", 0.3)), 0.5)
        )

        # Sub-score 2: Price structure similarity (curve correlation + HH/HL/LH/LL + breakout)
        cand_curve = st["price_curve"]
        if np.std(ref_curve) > 1e-4 and np.std(cand_curve) > 1e-4:
            corr = float(np.corrcoef(ref_curve, cand_curve)[0, 1])
            corr_01 = (corr + 1.0) / 2.0
        else:
            corr_01 = 0.5

        hh_sim = _bounded_sim(st["hh_ratio"], float(ref_struct.get("hh_ratio", 0.4)), 1.0)
        hl_sim = _bounded_sim(st["hl_ratio"], float(ref_struct.get("hl_ratio", 0.4)), 1.0)
        cons_sim = _bounded_sim(st["consolidation_score"], float(ref_struct.get("consolidation_score", 0.5)), 1.0)
        p_struct_sim = 100.0 * (0.45 * corr_01 + 0.2 * hh_sim + 0.2 * hl_sim + 0.15 * cons_sim)

        # Sub-score 3: Trend similarity
        slope_sim = _bounded_sim(st["slope"], float(ref_trend.get("slope", 0.0)), 0.03)
        r2_sim = _bounded_sim(st["r_squared"], float(ref_trend.get("r_squared", 0.5)), 1.0)
        t_sim = 100.0 * (0.65 * slope_sim + 0.35 * r2_sim)

        # Sub-score 4: Volume similarity
        v_sim = 100.0 * _bounded_sim(
            st["volume_expansion_ratio"],
            float(ref_vol.get("expansion_ratio", 1.0)),
            2.5,
        )

        # Visual embedding + classifier confidence
        visual_raw = 0.6 * ((float(cos_sims[i]) + 1.0) / 2.0) + 0.4 * float(probs[i])
        calibrated_visual = _calibrate_score(visual_raw, calibration)

        overall = round(
            0.45 * calibrated_visual
            + 0.25 * p_struct_sim
            + 0.15 * t_sim
            + 0.10 * c_sim
            + 0.05 * v_sim,
            2,
        )
        overall = max(0.0, min(100.0, overall))

        results.append(
            {
                "stock_id": cand.get("stock_id"),
                "symbol": cand["symbol"],
                "exchange": cand.get("exchange", "NSE"),
                "overall_similarity": overall,
                "candlestick_similarity": round(c_sim, 2),
                "price_structure_similarity": round(p_struct_sim, 2),
                "trend_similarity": round(t_sim, 2),
                "volume_similarity": round(v_sim, 2),
                "pattern_confidence": round(float(probs[i]) * 100.0, 2),
                "similarity_band": _similarity_band(overall),
                "candidate_chart_path": chart_paths[i],
                "feature_summary": {
                    "hh_ratio": round(st["hh_ratio"], 3),
                    "hl_ratio": round(st["hl_ratio"], 3),
                    "consolidation_score": round(st["consolidation_score"], 3),
                    "volume_expansion_ratio": round(st["volume_expansion_ratio"], 3),
                    "trend_slope": round(st["slope"], 5),
                },
            }
        )

    return results
