from __future__ import annotations

import gzip
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import quote

import httpx
from dotenv import load_dotenv

from .similarity import score_stock_batch

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
UPSTOX_CACHE_NSE = DATA_DIR / "upstox_nse_eq.json"
UPSTOX_CACHE_BSE = DATA_DIR / "upstox_bse_eq.json"
LIVE_SCAN_PATH = DATA_DIR / "upstox_live_scan.json"
RENDERED_UPSTOX_DIR = DATA_DIR / "upstox_charts"


def _load_upstox_token() -> str:
    root_env = Path(__file__).resolve().parent.parent.parent / ".env"
    if root_env.exists():
        load_dotenv(root_env, override=True)
    token = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        raise ValueError("UPSTOX_ACCESS_TOKEN is not configured in .env")
    return token


def get_upstox_universe(exchange: str = "NSE") -> List[Dict[str, str]]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    exch = exchange.upper()
    cache_file = UPSTOX_CACHE_NSE if exch == "NSE" else UPSTOX_CACHE_BSE

    if cache_file.exists() and (time.time() - cache_file.stat().st_mtime) < 86400:
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    url = f"https://assets.upstox.com/market-quote/instruments/exchange/{exch}.json.gz"
    resp = httpx.get(url, timeout=60.0)
    resp.raise_for_status()
    raw_items = json.loads(gzip.decompress(resp.content).decode("utf-8"))

    eq_list = []
    segment_match = f"{exch}_EQ"
    for item in raw_items:
        if item.get("segment") == segment_match and item.get("instrument_type") == "EQ":
            sym = item.get("trading_symbol", "")
            cname = item.get("name", sym)
            if "ETF" in sym.upper() or "BEES" in sym.upper() or " ETF" in cname.upper():
                continue
            eq_list.append(
                {
                    "symbol": sym,
                    "company_name": cname,
                    "exchange": exch,
                    "instrument_key": item.get("instrument_key", ""),
                }
            )

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(eq_list, f)
    return eq_list


def _map_interval(timeframe: str) -> str:
    return {
        "5m": "1minute",
        "15m": "30minute",
        "30m": "30minute",
        "1h": "30minute",
        "1d": "day",
        "1wk": "week",
    }.get(timeframe, "day")


def _get_with_backoff(url: str, headers: Dict[str, str], params: Optional[Dict[str, str]] = None, max_retries: int = 4) -> httpx.Response:
    """HTTP GET with exponential backoff on HTTP 429 / 503."""
    for attempt in range(max_retries):
        resp = httpx.get(url, headers=headers, params=params, timeout=15.0)
        if resp.status_code not in (429, 503):
            return resp
        wait_s = (2 ** attempt) + 0.25
        time.sleep(wait_s)
    return resp


def fetch_upstox_ltp_batch(instrument_keys: List[str], token: str) -> Dict[str, float]:
    """Batch-polls Upstox /v2/market-quote/ltp (up to 400 keys per call) with 429 backoff."""
    prices: Dict[str, float] = {}
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    for i in range(0, len(instrument_keys), 400):
        chunk = instrument_keys[i : i + 400]
        resp = _get_with_backoff(
            "https://api.upstox.com/v2/market-quote/ltp",
            headers=headers,
            params={"instrument_key": ",".join(chunk)},
        )
        if resp.status_code != 200:
            continue
        data = resp.json().get("data", {})
        for k, v in data.items():
            if isinstance(v, dict) and "last_price" in v:
                prices[k] = float(v["last_price"])
    return prices


def fetch_upstox_candles(instrument_key: str, timeframe: str, token: str, lookback_days: int = 120) -> List[Dict[str, Any]]:
    now = datetime.now(timezone.utc)
    to_date = now.strftime("%Y-%m-%d")
    from_date = (now - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    interval = _map_interval(timeframe)
    encoded_key = quote(instrument_key, safe="")
    url = f"https://api.upstox.com/v2/historical-candle/{encoded_key}/{interval}/{to_date}/{from_date}"

    resp = _get_with_backoff(url, headers={"Authorization": f"Bearer {token}", "Accept": "application/json"})
    if resp.status_code != 200:
        return []
    payload = resp.json()
    raw_candles = payload.get("data", {}).get("candles", [])
    # Upstox returns newest first -> reverse to chronological order
    raw_candles.reverse()
    bars = []
    for c in raw_candles:
        bars.append(
            {
                "timestamp": c[0],
                "open": float(c[1]),
                "high": float(c[2]),
                "low": float(c[3]),
                "close": float(c[4]),
                "volume": float(c[5]),
            }
        )
    return bars[-60:]


def run_live_upstox_scan(
    exchange: str = "NSE",
    timeframe: str = "1d",
    limit: int = 50,
    min_similarity: float = 70.0,
) -> Dict[str, Any]:
    token = _load_upstox_token()
    universe = get_upstox_universe(exchange)
    subset = universe[:limit] if limit > 0 else universe

    artifact_path = Path(__file__).resolve().parent.parent / "artifacts" / "stocks_pdf_pattern_v1_siamese.pt"
    if not artifact_path.exists():
        raise FileNotFoundError("Trained Siamese model artifact not found.")

    # Reference signature from trained stocks.pdf report
    report_path = DATA_DIR / "stocks_pdf" / "pattern_training_report.json"
    ref_features: Dict[str, Any] = {
        "candlestick": {"bullish_ratio": 0.645, "doji_ratio": 0.1, "tall_body_ratio": 0.35},
        "structure": {"hh_ratio": 0.47, "hl_ratio": 0.53, "consolidation_score": 0.956},
        "volume": {"expansion_ratio": 1.067},
        "trend": {"slope": 0.00693, "r_squared": 0.6},
        "price_curve": [min(1.0, 0.2 + i * 0.015) for i in range(48)],
    }
    if report_path.exists():
        with open(report_path, "r", encoding="utf-8") as f:
            rep = json.load(f)
            sig = rep.get("aggregate_pattern_signature", {})
            ref_features["candlestick"]["bullish_ratio"] = sig.get("avg_bullish_ratio", 0.645)
            ref_features["structure"]["hh_ratio"] = sig.get("avg_hh_ratio", 0.47)
            ref_features["structure"]["hl_ratio"] = sig.get("avg_hl_ratio", 0.53)
            ref_features["structure"]["consolidation_score"] = sig.get("avg_consolidation_score", 0.956)
            ref_features["volume"]["expansion_ratio"] = sig.get("avg_volume_expansion", 1.067)
            ref_features["trend"]["slope"] = sig.get("avg_trend_slope", 0.00693)

    candidates = []
    meta_map = {}
    for inst in subset:
        bars = fetch_upstox_candles(inst["instrument_key"], timeframe, token)
        if len(bars) >= 15:
            sym = inst["symbol"]
            candidates.append({"stock_id": sym, "symbol": sym, "exchange": inst["exchange"], "bars": bars})
            latest = bars[-1]
            prev = bars[-2]
            vol_chg = ((latest["volume"] - prev["volume"]) / prev["volume"] * 100.0) if prev["volume"] > 0 else 0.0
            meta_map[sym] = {
                "company_name": inst["company_name"],
                "current_price": latest["close"],
                "volume_change_percent": round(vol_chg, 2),
                "last_bar_timestamp": latest["timestamp"],
            }
        time.sleep(0.08)  # gentle rate-limit spacing

    RENDERED_UPSTOX_DIR.mkdir(parents=True, exist_ok=True)
    scored = score_stock_batch(
        artifact_path=str(artifact_path),
        reference_features=ref_features,
        candidates=candidates,
        render_dir=str(RENDERED_UPSTOX_DIR),
    )

    enriched = []
    for item in scored:
        sym = item["symbol"]
        m = meta_map.get(sym, {})
        item["company_name"] = m.get("company_name", sym)
        item["current_price"] = m.get("current_price", 0.0)
        item["volume_change_percent"] = m.get("volume_change_percent", 0.0)
        item["last_bar_timestamp"] = m.get("last_bar_timestamp", "")
        item["timeframe"] = timeframe
        if item["overall_similarity"] >= min_similarity:
            enriched.append(item)

    enriched.sort(key=lambda x: x["overall_similarity"], reverse=True)

    result = {
        "provider": "UPSTOX",
        "exchange": exchange,
        "timeframe": timeframe,
        "universe_total": len(universe),
        "scanned_stocks": len(candidates),
        "matched_stocks": len(enriched),
        "high_similarity_matches": sum(1 for x in enriched if x["overall_similarity"] >= 80.0),
        "scanned_at": datetime.now(timezone.utc).isoformat(),
        "results": enriched,
    }
    with open(LIVE_SCAN_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result
