from __future__ import annotations

import json
import os
import pickle
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import httpx
import numpy as np
import pandas as pd
from dotenv import dotenv_values

from .prebreakout_discovery import (
    DATA_DIR,
    FEATURE_NAMES,
    OHLCV_CACHE_DIR,
    PREBREAKOUT_MODEL_PATH,
    compute_prebreakout_features,
    fetch_long_ohlcv,
)
from .upstox_scanner import _load_upstox_token, get_upstox_universe

PREBREAKOUT_SCAN_PATH = DATA_DIR / "prebreakout_live_scan.json"
PREBREAKOUT_STRICT_ALERTS_PATH = DATA_DIR / "prebreakout_strict_alerts.json"
PREBREAKOUT_RESEND_STATE_PATH = DATA_DIR / "prebreakout_resend_state.json"
PREBREAKOUT_CHARTS_DIR = DATA_DIR / "prebreakout_charts"
_ROOT_ENV_PATH = Path(__file__).resolve().parent.parent.parent / ".env"
_IST = timezone(timedelta(hours=5, minutes=30))


def matches_strict_four_signals(item: Dict[str, Any]) -> bool:
    f = item.get("features", {})
    squeeze = f.get("atr_compression_ratio", 99) < 0.85 and f.get("bb_squeeze_percentile", 0) >= 65 and f.get("base_range_15d_pct", 99) < 10
    accum = f.get("vol_dryup_ratio", 99) < 0.75 and f.get("obv_slope_norm", -1) > 0 and f.get("higher_low_count", 0) >= 2
    dist = item.get("dist_to_resistance_pct", 99)
    near_res = 0.5 <= dist <= 4.0
    rs_pos = f.get("rs_vs_nifty_20d", -99) > 0
    return bool(squeeze and accum and near_res and rs_pos)


def render_annotated_prebreakout_chart(df: pd.DataFrame, output_path: str, width: int = 720, height: int = 440) -> None:
    """Renders OHLCV + MA20/MA50 + Volume + Support & Resistance levels."""
    sub = df.tail(60).reset_index(drop=True)
    opens = sub["open"].values.astype(float)
    highs = sub["high"].values.astype(float)
    lows = sub["low"].values.astype(float)
    closes = sub["close"].values.astype(float)
    vols = sub["volume"].values.astype(float)

    canvas = np.full((height, width, 3), (18, 23, 33), dtype=np.uint8)
    p_top, p_bot = 22, int(height * 0.72)
    v_top, v_bot = int(height * 0.77), height - 14
    l_pad, r_pad = 14, 14

    p_min = float(np.min(lows))
    p_max = float(np.max(highs))
    p_span = max(1e-6, p_max - p_min)
    v_max = max(1.0, float(np.max(vols)))

    n = len(sub)
    step = (width - l_pad - r_pad) / max(1, n)
    body_w = max(2, int(step * 0.62))

    def yp(val: float) -> int:
        return int(p_bot - ((val - p_min) / p_span) * (p_bot - p_top))

    # Grid lines
    for f in (0.25, 0.5, 0.75):
        gy = int(p_top + f * (p_bot - p_top))
        cv2.line(canvas, (l_pad, gy), (width - r_pad, gy), (35, 42, 54), 1)

    # Support (15d low) & Resistance (20d high)
    res_lvl = float(np.max(highs[-20:]))
    sup_lvl = float(np.min(lows[-15:]))
    yr, ys = yp(res_lvl), yp(sup_lvl)
    cv2.line(canvas, (l_pad, yr), (width - r_pad, yr), (110, 100, 250), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Res {res_lvl:.2f}", (l_pad + 4, max(14, yr - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (130, 125, 255), 1)
    cv2.line(canvas, (l_pad, ys), (width - r_pad, ys), (90, 210, 130), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Sup {sup_lvl:.2f}", (l_pad + 4, min(p_bot - 4, ys + 13)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 210, 130), 1)

    s_close = pd.Series(closes)
    ma20 = s_close.rolling(min(20, n), min_periods=1).mean().values
    ma50 = s_close.rolling(min(50, n), min_periods=1).mean().values

    for i in range(n):
        cx = int(l_pad + (i + 0.5) * step)
        bull = closes[i] >= opens[i]
        col = (120, 205, 45) if bull else (80, 83, 239)
        cv2.line(canvas, (cx, yp(highs[i])), (cx, yp(lows[i])), col, 1)
        t_b, b_b = min(yp(opens[i]), yp(closes[i])), max(yp(opens[i]), yp(closes[i]))
        if b_b == t_b:
            b_b += 1
        cv2.rectangle(canvas, (cx - body_w // 2, t_b), (cx + body_w // 2, b_b), col, -1)
        vh = int((vols[i] / v_max) * (v_bot - v_top))
        cv2.rectangle(canvas, (cx - body_w // 2, v_bot - vh), (cx + body_w // 2, v_bot), col, -1)

    pts20 = [(int(l_pad + (i + 0.5) * step), yp(ma20[i])) for i in range(n)]
    pts50 = [(int(l_pad + (i + 0.5) * step), yp(ma50[i])) for i in range(n)]
    for i in range(1, n):
        cv2.line(canvas, pts20[i - 1], pts20[i], (235, 195, 65), 1, cv2.LINE_AA)
        cv2.line(canvas, pts50[i - 1], pts50[i], (60, 170, 245), 1, cv2.LINE_AA)

    Path(os.path.dirname(output_path)).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, canvas)


def _describe_triggered_drivers(feats: Dict[str, float]) -> List[str]:
    drivers = []
    if feats["atr_compression_ratio"] < 0.85:
        drivers.append(f"ATR Squeeze ({feats['atr_compression_ratio']:.2f}x)")
    if feats["bb_squeeze_percentile"] >= 65.0:
        drivers.append(f"BB Squeeze ({feats['bb_squeeze_percentile']:.0f}th pct)")
    if feats["vol_dryup_ratio"] < 0.75:
        drivers.append(f"Vol Dry-Up ({feats['vol_dryup_ratio']:.2f}x)")
    if feats["obv_slope_norm"] > 0.03:
        drivers.append("OBV Accumulation")
    if feats["base_range_15d_pct"] < 10.0:
        drivers.append(f"Tight 15D Base ({feats['base_range_15d_pct']:.1f}%)")
    if feats["higher_low_count"] >= 2:
        drivers.append(f"Higher Lows ({int(feats['higher_low_count'])})")
    if feats["ma_convergence_pct"] < 4.5:
        drivers.append(f"MA Squeeze ({feats['ma_convergence_pct']:.1f}%)")
    if feats["rs_vs_nifty_20d"] > 2.0:
        drivers.append(f"RS vs Nifty (+{feats['rs_vs_nifty_20d']:.1f}%)")
    return drivers


def scan_market_prebreakout(
    exchange: str = "NSE",
    limit: int = 150,
    min_readiness: float = 55.0,
    min_price: float = 20.0,
    min_avg_volume: float = 50000.0,
) -> Dict[str, Any]:
    if not PREBREAKOUT_MODEL_PATH.exists():
        raise FileNotFoundError("Pre-breakout model not trained yet. Run discovery first.")

    with open(PREBREAKOUT_MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)
    model = bundle["model"]

    token = _load_upstox_token()
    universe = get_upstox_universe(exchange)
    subset = universe[:limit] if limit > 0 else universe

    nifty_df = fetch_long_ohlcv("NSE_INDEX|Nifty 50", token, days=120)
    PREBREAKOUT_CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    candidates = []
    scanned = 0
    eligible = 0

    for inst in subset:
        df = fetch_long_ohlcv(inst["instrument_key"], token, days=120)
        scanned += 1
        if len(df) < 40:
            continue

        last_close = float(df["close"].iloc[-1])
        avg_vol_20 = float(df["volume"].tail(20).mean())
        if last_close < min_price or avg_vol_20 < min_avg_volume:
            continue

        eligible += 1
        feats = compute_prebreakout_features(df.tail(60), nifty_df.tail(60) if not nifty_df.empty else None)
        if not feats:
            continue

        X_row = pd.DataFrame([feats])[FEATURE_NAMES]
        prob = float(model.predict_proba(X_row)[0, 1])
        readiness = round(prob * 100.0, 2)

        if readiness >= min_readiness:
            res_lvl = float(df["high"].tail(20).max())
            sup_lvl = float(df["low"].tail(15).min())
            dist_res = round(((res_lvl - last_close) / max(1e-6, last_close)) * 100.0, 2)
            prev_vol = float(df["volume"].iloc[-2]) if len(df) > 1 else 1.0
            vol_chg = ((float(df["volume"].iloc[-1]) - prev_vol) / max(1.0, prev_vol)) * 100.0

            chart_file = f"{inst['symbol']}_{inst['exchange']}.png"
            render_annotated_prebreakout_chart(df, str(PREBREAKOUT_CHARTS_DIR / chart_file))

            candidates.append({
                "symbol": inst["symbol"],
                "company_name": inst["company_name"],
                "exchange": inst["exchange"],
                "current_price": round(last_close, 2),
                "volume_change_percent": round(vol_chg, 2),
                "avg_volume_20d": int(avg_vol_20),
                "setup_readiness_score": readiness,
                "resistance_level": round(res_lvl, 2),
                "support_level": round(sup_lvl, 2),
                "dist_to_resistance_pct": dist_res,
                "triggered_drivers": _describe_triggered_drivers(feats),
                "features": feats,
                "chart_filename": chart_file,
                "last_bar_date": df["timestamp"].iloc[-1].strftime("%Y-%m-%d"),
            })

    candidates.sort(key=lambda x: x["setup_readiness_score"], reverse=True)

    res = {
        "provider": "UPSTOX",
        "exchange": exchange,
        "universe_total": len(universe),
        "scanned_stocks": scanned,
        "liquid_eligible": eligible,
        "matched_count": len(candidates),
        "high_readiness_count": sum(1 for c in candidates if c["setup_readiness_score"] >= 75.0),
        "scanned_at": datetime.now(timezone.utc).isoformat(),
        "results": candidates,
    }
    with open(PREBREAKOUT_SCAN_PATH, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    strict_matches = [c for c in candidates if matches_strict_four_signals(c)]
    strict_payload = {
        "scanned_at": res["scanned_at"],
        "universe_total": res["universe_total"],
        "scanned_stocks": res["scanned_stocks"],
        "strict_count": len(strict_matches),
        "strict_symbols": [c["symbol"] for c in strict_matches],
        "strict_matches": strict_matches,
    }
    with open(PREBREAKOUT_STRICT_ALERTS_PATH, "w", encoding="utf-8") as f:
        json.dump(strict_payload, f, indent=2)

    return res


def _get_resend_config(to_email_override: Optional[str] = None) -> Dict[str, str]:
    file_env = dotenv_values(_ROOT_ENV_PATH) if _ROOT_ENV_PATH.exists() else {}
    api_key = (os.getenv("RESEND_API_KEY") or file_env.get("RESEND_API_KEY") or "").strip()
    from_email = (os.getenv("RESEND_FROM_EMAIL") or file_env.get("RESEND_FROM_EMAIL") or "onboarding@resend.dev").strip()
    to_email = (to_email_override or os.getenv("ALERT_TO_EMAIL") or file_env.get("ALERT_TO_EMAIL") or "").strip()
    return {"api_key": api_key, "from_email": from_email, "to_email": to_email}


def _load_resend_state() -> Dict[str, Any]:
    if PREBREAKOUT_RESEND_STATE_PATH.exists():
        try:
            with open(PREBREAKOUT_RESEND_STATE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"date_ist": "", "notified_symbols": []}


def _save_resend_state(state: Dict[str, Any]) -> None:
    PREBREAKOUT_RESEND_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PREBREAKOUT_RESEND_STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def send_strict_alerts_via_resend(
    strict_matches: List[Dict[str, Any]],
    force: bool = False,
    to_email: Optional[str] = None,
) -> Dict[str, Any]:
    """Send strict 4-signal pre-breakout stock alerts via Resend API, deduplicating per IST day."""
    if not strict_matches:
        return {"sent": False, "reason": "No strict 4-signal matches to send.", "symbols": []}

    cfg = _get_resend_config(to_email_override=to_email)
    if not cfg["api_key"]:
        return {"sent": False, "reason": "RESEND_API_KEY is not configured in .env.", "symbols": []}
    if not cfg["to_email"]:
        return {"sent": False, "reason": "ALERT_TO_EMAIL is not configured in .env.", "symbols": []}

    today_ist = datetime.now(timezone.utc).astimezone(_IST).strftime("%Y-%m-%d")
    state = _load_resend_state()
    already_sent = set(state.get("notified_symbols", [])) if state.get("date_ist") == today_ist else set()

    to_notify = strict_matches if force else [m for m in strict_matches if m.get("symbol") not in already_sent]
    if not to_notify:
        return {
            "sent": False,
            "reason": "All current strict 4-signal stocks were already emailed today.",
            "symbols": [],
        }

    symbols = [m["symbol"] for m in to_notify]
    now_ist_str = datetime.now(timezone.utc).astimezone(_IST).strftime("%d %b %Y, %I:%M %p IST")
    subject = f"Pre-Breakout Strict 4-Signal Alert ({len(symbols)}): {', '.join(symbols[:5])}"
    if len(symbols) > 5:
        subject += f" +{len(symbols) - 5} more"

    rows_html = []
    lines_txt = [f"Strict 4-Signal Pre-Breakout Matches ({now_ist_str}):", ""]
    for m in to_notify:
        drivers = ", ".join(m.get("triggered_drivers", []))
        rows_html.append(
            f"<tr>"
            f"<td style='padding:8px 12px;border-bottom:1px solid #e2e8f0;'><b>{m['symbol']}</b><br>"
            f"<span style='color:#64748b;font-size:12px;'>{m.get('company_name', '')}</span></td>"
            f"<td style='padding:8px 12px;border-bottom:1px solid #e2e8f0;'>&#8377;{m.get('price', '')}</td>"
            f"<td style='padding:8px 12px;border-bottom:1px solid #e2e8f0;'><b>{m.get('setup_readiness_score', '')}%</b></td>"
            f"<td style='padding:8px 12px;border-bottom:1px solid #e2e8f0;'>&#8377;{m.get('resistance_level', '')}</td>"
            f"<td style='padding:8px 12px;border-bottom:1px solid #e2e8f0;'>{m.get('dist_to_resistance_pct', '')}%</td>"
            f"<td style='padding:8px 12px;border-bottom:1px solid #e2e8f0;font-size:12px;'>{drivers}</td>"
            f"</tr>"
        )
        lines_txt.append(
            f"- {m['symbol']} | Price: Rs.{m.get('price', '')} | Readiness: {m.get('setup_readiness_score', '')}% | "
            f"Res: Rs.{m.get('resistance_level', '')} ({m.get('dist_to_resistance_pct', '')}%) | {drivers}"
        )

    html = (
        f"<div style='font-family:Inter,Arial,sans-serif;color:#0f172a;max-width:760px;'>"
        f"<h2 style='margin:0 0 6px;'>Strict 4-Signal Pre-Breakout Alert</h2>"
        f"<p style='margin:0 0 14px;color:#475569;font-size:14px;'>Scanned at {now_ist_str} &middot; {len(symbols)} match(es)</p>"
        f"<table style='width:100%;border-collapse:collapse;border:1px solid #e2e8f0;font-size:14px;'>"
        f"<thead><tr style='background:#f8fafc;text-align:left;color:#475569;font-size:12px;'>"
        f"<th style='padding:8px 12px;'>SYMBOL</th><th style='padding:8px 12px;'>PRICE</th>"
        f"<th style='padding:8px 12px;'>READINESS</th><th style='padding:8px 12px;'>RESISTANCE</th>"
        f"<th style='padding:8px 12px;'>DIST TO RES</th><th style='padding:8px 12px;'>DRIVERS</th>"
        f"</tr></thead><tbody>{''.join(rows_html)}</tbody></table></div>"
    )

    resp = httpx.post(
        "https://api.resend.com/emails",
        headers={"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"},
        json={
            "from": cfg["from_email"],
            "to": [e.strip() for e in cfg["to_email"].split(",") if e.strip()],
            "subject": subject,
            "html": html,
            "text": "\n".join(lines_txt),
        },
        timeout=15.0,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Resend API error {resp.status_code}: {resp.text}")

    updated = sorted(already_sent.union(symbols))
    _save_resend_state({"date_ist": today_ist, "notified_symbols": updated, "last_sent_at": datetime.now(timezone.utc).isoformat()})
    return {"sent": True, "symbols": symbols, "count": len(symbols), "resend_response": resp.json()}


def backtest_prebreakout_model(
    min_readiness: float = 65.0,
    transaction_cost_bps: float = 10.0,
    slippage_bps: float = 5.0,
) -> Dict[str, Any]:
    """
    Backtests cached NSE historical OHLCV with zero look-ahead bias:
    evaluates signals at bar T and measures strictly forward 1D, 3D, 5D, 10D net returns, MFE, MAE.
    """
    if not PREBREAKOUT_MODEL_PATH.exists():
        raise FileNotFoundError("Pre-breakout model not trained yet.")

    with open(PREBREAKOUT_MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)
    model = bundle["model"]

    cost_pct = ((transaction_cost_bps * 2.0) + (slippage_bps * 2.0)) / 100.0
    trades = []

    cache_files = list(OHLCV_CACHE_DIR.glob("NSE_EQ_*.json"))[:80]
    for cf in cache_files:
        with open(cf, "r", encoding="utf-8") as f:
            bars = json.load(f)
        if len(bars) < 75:
            continue
        df = pd.DataFrame(bars)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)

        # Evaluate at 3 historical checkpoints (avoiding overlapping windows)
        for idx in (len(df) - 15, len(df) - 35, len(df) - 55):
            if idx < 45 or idx + 10 >= len(df):
                continue
            win = df.iloc[max(0, idx - 60) : idx + 1]
            if float(win["close"].iloc[-1]) < 20.0 or float(win["volume"].tail(20).mean()) < 50000:
                continue
            feats = compute_prebreakout_features(win, None)
            if not feats:
                continue
            prob = float(model.predict_proba(pd.DataFrame([feats])[FEATURE_NAMES])[0, 1]) * 100.0
            if prob < min_readiness:
                continue

            entry = float(df["close"].iloc[idx])
            r1 = round(((float(df["close"].iloc[idx + 1]) - entry) / entry) * 100.0 - cost_pct, 2)
            r3 = round(((float(df["close"].iloc[idx + 3]) - entry) / entry) * 100.0 - cost_pct, 2)
            r5 = round(((float(df["close"].iloc[idx + 5]) - entry) / entry) * 100.0 - cost_pct, 2)
            r10 = round(((float(df["close"].iloc[idx + 10]) - entry) / entry) * 100.0 - cost_pct, 2)
            mfe = round(((float(df["high"].iloc[idx + 1 : idx + 11].max()) - entry) / entry) * 100.0, 2)
            mae = round(((float(df["low"].iloc[idx + 1 : idx + 11].min()) - entry) / entry) * 100.0, 2)
            trades.append({
                "instrument": cf.stem.replace("_1d", ""),
                "signal_date": df["timestamp"].iloc[idx].strftime("%Y-%m-%d"),
                "readiness_score": round(prob, 2),
                "entry_price": round(entry, 2),
                "return_1d": r1,
                "return_3d": r3,
                "return_5d": r5,
                "return_10d": r10,
                "mfe": mfe,
                "mae": mae,
            })

    if not trades:
        return {"total_signals": 0, "trades": []}

    return {
        "total_signals": len(trades),
        "avg_return_1d": round(float(np.mean([t["return_1d"] for t in trades])), 2),
        "avg_return_3d": round(float(np.mean([t["return_3d"] for t in trades])), 2),
        "avg_return_5d": round(float(np.mean([t["return_5d"] for t in trades])), 2),
        "avg_return_10d": round(float(np.mean([t["return_10d"] for t in trades])), 2),
        "avg_mfe": round(float(np.mean([t["mfe"] for t in trades])), 2),
        "avg_mae": round(float(np.mean([t["mae"] for t in trades])), 2),
        "win_rate_5d": round(float(np.mean([t["return_5d"] > 0 for t in trades]) * 100.0), 2),
        "false_positive_rate": round(float(np.mean([t["return_5d"] <= 0 for t in trades]) * 100.0), 2),
        "trades": trades,
    }
