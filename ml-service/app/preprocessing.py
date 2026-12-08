from __future__ import annotations

import cv2
import numpy as np
from typing import Any, Dict, Tuple


def load_image_bgr(image_path: str) -> np.ndarray:
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Unable to read image at path: {image_path}")
    return img


def detect_chart_region(img_bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Detects the primary candlestick chart plotting region by finding the dense
    interior bounding box of price/candle activity, excluding outer axes & toolbars.
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Edge map highlights gridlines, candles, and indicators
    edges = cv2.Canny(gray, 40, 140)

    # Compute row and column edge densities
    row_density = edges.mean(axis=1)
    col_density = edges.mean(axis=0)

    # Ignore extreme outer 3% margins (window borders)
    y_start_min = int(h * 0.03)
    y_end_max = int(h * 0.94)
    x_start_min = int(w * 0.02)
    x_end_max = int(w * 0.92)  # right side often has price axis

    active_rows = np.where(row_density[y_start_min:y_end_max] > np.percentile(row_density, 25))[0]
    active_cols = np.where(col_density[x_start_min:x_end_max] > np.percentile(col_density, 25))[0]

    if len(active_rows) > 10 and len(active_cols) > 10:
        y1 = max(0, y_start_min + int(active_rows[0]))
        y2 = min(h, y_start_min + int(active_rows[-1]))
        x1 = max(0, x_start_min + int(active_cols[0]))
        x2 = min(w, x_start_min + int(active_cols[-1]))
        if (y2 - y1) > h * 0.35 and (x2 - x1) > w * 0.35:
            cropped = img_bgr[y1:y2, x1:x2]
            return cropped, {"x1": x1, "y1": y1, "x2": x2, "y2": y2}

    return img_bgr, {"x1": 0, "y1": 0, "x2": w, "y2": h}


def normalize_chart_image(chart_bgr: np.ndarray, size: int = 224) -> np.ndarray:
    """Resize and normalize chart region to RGB float32 [0, 1] of shape (size, size, 3)."""
    resized = cv2.resize(chart_bgr, (size, size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb


def _extract_candle_masks(chart_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Segment bullish (green/teal) and bearish (red/orange) candle pixels in HSV."""
    hsv = cv2.cvtColor(chart_bgr, cv2.COLOR_BGR2HSV)

    # Bullish green/cyan range
    bull_mask = cv2.inRange(hsv, np.array([35, 45, 45]), np.array([95, 255, 255]))

    # Bearish red wraps around 0/180 in HSV
    red1 = cv2.inRange(hsv, np.array([0, 45, 45]), np.array([15, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([165, 45, 45]), np.array([180, 255, 255]))
    bear_mask = cv2.bitwise_or(red1, red2)
    return bull_mask, bear_mask


def _estimate_price_curve(chart_bgr: np.ndarray, bull_mask: np.ndarray, bear_mask: np.ndarray) -> np.ndarray:
    """
    Estimate normalized price trajectory (0 = bottom, 1 = top) across horizontal bins
    using candle pixel centroids in the upper 78% price pane.
    """
    h, w = chart_bgr.shape[:2]
    price_h = int(h * 0.78)
    combined = cv2.bitwise_or(bull_mask[:price_h, :], bear_mask[:price_h, :])

    # Fallback to high-contrast foreground if chart is monochrome
    if np.count_nonzero(combined) < (price_h * w * 0.003):
        gray = cv2.cvtColor(chart_bgr[:price_h, :], cv2.COLOR_BGR2GRAY)
        bg_val = np.median(gray)
        combined = (np.abs(gray.astype(np.float32) - bg_val) > 25).astype(np.uint8) * 255

    bins = 48
    bin_w = max(1, w // bins)
    series = []
    for i in range(bins):
        xs = i * bin_w
        xe = min(w, (i + 1) * bin_w)
        ys = np.where(combined[:, xs:xe] > 0)[0]
        if len(ys) > 0:
            # Invert y so higher price = higher value
            norm_y = 1.0 - (float(np.median(ys)) / max(1, price_h - 1))
            series.append(norm_y)
        elif series:
            series.append(series[-1])
        else:
            series.append(0.5)
    return np.array(series, dtype=np.float32)


def extract_visual_features(image_path: str) -> Dict[str, Any]:
    """
    Extracts the 10 required chart structure & pattern features from a chart screenshot.
    """
    raw = load_image_bgr(image_path)
    chart_bgr, bbox = detect_chart_region(raw)
    bull_mask, bear_mask = _extract_candle_masks(chart_bgr)

    h, w = chart_bgr.shape[:2]
    price_h = int(h * 0.78)

    bull_pixels = float(np.count_nonzero(bull_mask[:price_h, :]))
    bear_pixels = float(np.count_nonzero(bear_mask[:price_h, :]))
    total_candle_px = max(1.0, bull_pixels + bear_pixels)

    bullish_ratio = bull_pixels / total_candle_px
    bearish_ratio = bear_pixels / total_candle_px

    # 1. Candlestick formations (contour aspect ratios -> body vs wick/doji proxy)
    combined_price = cv2.bitwise_or(bull_mask[:price_h, :], bear_mask[:price_h, :])
    contours, _ = cv2.findContours(combined_price, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candle_count = 0
    tall_bodies = 0
    doji_like = 0
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if ch >= 4 and cw >= 1:
            candle_count += 1
            if ch / max(1, cw) >= 2.2:
                tall_bodies += 1
            elif ch <= 3:
                doji_like += 1

    # Price trajectory across 48 horizontal bins
    curve = _estimate_price_curve(chart_bgr, bull_mask, bear_mask)
    x_idx = np.arange(len(curve), dtype=np.float32)

    # 2 & 3. Higher highs / higher lows & Lower highs / lower lows
    segments = np.array_split(curve, 6)
    seg_highs = np.array([float(np.max(s)) for s in segments])
    seg_lows = np.array([float(np.min(s)) for s in segments])
    hh_ratio = float(np.mean(np.diff(seg_highs) > 0.01))
    hl_ratio = float(np.mean(np.diff(seg_lows) > 0.01))
    lh_ratio = float(np.mean(np.diff(seg_highs) < -0.01))
    ll_ratio = float(np.mean(np.diff(seg_lows) < -0.01))

    # 4. Support & resistance (horizontal density clustering in upper/lower quartiles)
    q_low = float(np.percentile(curve, 15))
    q_high = float(np.percentile(curve, 85))
    support_touches = float(np.sum(np.abs(curve - q_low) < 0.04)) / len(curve)
    resistance_touches = float(np.sum(np.abs(curve - q_high) < 0.04)) / len(curve)

    # 5. Breakouts & breakdowns (last 15% of chart vs prior 85% range)
    prior = curve[:-7]
    recent = curve[-7:]
    prior_high = float(np.max(prior))
    prior_low = float(np.min(prior))
    breakout_strength = float(max(0.0, np.max(recent) - prior_high))
    breakdown_strength = float(max(0.0, prior_low - np.min(recent)))

    # 6. Consolidation zones (rolling window range compression)
    win_ranges = [float(np.max(curve[i:i + 8]) - np.min(curve[i:i + 8])) for i in range(0, len(curve) - 8, 4)]
    consolidation_score = float(1.0 - min(1.0, np.min(win_ranges) / max(1e-4, float(np.max(curve) - np.min(curve)))))

    # 7. Volume expansion & contraction (bottom 22% pane)
    vol_pane = cv2.bitwise_or(bull_mask[price_h:, :], bear_mask[price_h:, :])
    vol_early = float(np.count_nonzero(vol_pane[:, : w // 2])) + 1.0
    vol_late = float(np.count_nonzero(vol_pane[:, w // 2 :])) + 1.0
    volume_expansion_ratio = min(5.0, vol_late / vol_early)

    # 8. Moving average relationship (price vs 10-bin & 20-bin smoothed curve)
    ma_fast = np.convolve(curve, np.ones(5) / 5.0, mode="same")
    ma_slow = np.convolve(curve, np.ones(12) / 12.0, mode="same")
    above_ma_fast = float(np.mean(curve > ma_fast))
    ma_alignment = float(np.mean(ma_fast > ma_slow))

    # 9. Trend direction (linear regression slope & R^2)
    slope, intercept = np.polyfit(x_idx, curve, 1)
    y_hat = slope * x_idx + intercept
    ss_res = float(np.sum((curve - y_hat) ** 2))
    ss_tot = float(np.sum((curve - np.mean(curve)) ** 2)) + 1e-6
    r_squared = max(0.0, 1.0 - ss_res / ss_tot)

    # 10. Price structure & volatility
    volatility = float(np.std(np.diff(curve)))
    price_range = float(np.max(curve) - np.min(curve))

    return {
        "bbox": bbox,
        "candlestick": {
            "detected_candles": candle_count,
            "bullish_ratio": round(bullish_ratio, 4),
            "bearish_ratio": round(bearish_ratio, 4),
            "tall_body_ratio": round(tall_bodies / max(1, candle_count), 4),
            "doji_ratio": round(doji_like / max(1, candle_count), 4),
        },
        "structure": {
            "hh_ratio": round(hh_ratio, 4),
            "hl_ratio": round(hl_ratio, 4),
            "lh_ratio": round(lh_ratio, 4),
            "ll_ratio": round(ll_ratio, 4),
            "support_touch_density": round(support_touches, 4),
            "resistance_touch_density": round(resistance_touches, 4),
            "breakout_strength": round(breakout_strength, 4),
            "breakdown_strength": round(breakdown_strength, 4),
            "consolidation_score": round(consolidation_score, 4),
        },
        "volume": {
            "expansion_ratio": round(volume_expansion_ratio, 4),
        },
        "moving_averages": {
            "price_above_fast_ma_ratio": round(above_ma_fast, 4),
            "fast_above_slow_ma_ratio": round(ma_alignment, 4),
        },
        "trend": {
            "slope": round(float(slope), 5),
            "r_squared": round(r_squared, 4),
            "direction": "UPTREND" if slope > 0.002 else ("DOWNTREND" if slope < -0.002 else "SIDEWAYS"),
        },
        "volatility": {
            "step_volatility": round(volatility, 4),
            "normalized_range": round(price_range, 4),
        },
        "price_curve": [round(float(v), 4) for v in curve],
    }
