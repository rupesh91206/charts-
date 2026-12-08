from __future__ import annotations

import json
import os
import pickle
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .upstox_scanner import _load_upstox_token, fetch_upstox_candles, get_upstox_universe

TARGET_20_SYMBOLS = [
    "ENNATURE", "SOMICONVEY", "SOMATEX", "KAPSTON", "NACLIND",
    "SHIVAMILLS", "DELTACORP", "SAKSOFT", "UMAEXPORTS", "REGAAL",
    "MILKFOOD", "SHUKRAMED", "INTELLECT", "VASCONEQ", "RACLGEAR",
    "CARRARO", "BBOX", "GULFPETRO", "SUDARSHAN", "DOLLEX",
]

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
DISCOVERY_REPORT_PATH = DATA_DIR / "prebreakout_discovery_report.json"
PREBREAKOUT_MODEL_PATH = ARTIFACTS_DIR / "prebreakout_model.pkl"
OHLCV_CACHE_DIR = DATA_DIR / "ohlcv_cache"

FEATURE_NAMES = [
    "atr_compression_ratio",
    "bb_width_pct",
    "bb_squeeze_percentile",
    "candle_range_contraction",
    "vol_dryup_ratio",
    "vol_5d_vs_50d",
    "up_down_vol_ratio",
    "obv_slope_norm",
    "dist_from_20d_high_pct",
    "dist_from_60d_high_pct",
    "dist_from_52w_high_pct",
    "base_range_15d_pct",
    "higher_low_count",
    "resistance_touches",
    "ma_convergence_pct",
    "price_above_ma20_pct",
    "price_above_ma50_pct",
    "rs_vs_nifty_20d",
    "close_near_high_of_day",
    "gap_up_pct",
    "upper_circuit_lock_ratio",
]


def fetch_long_ohlcv(instrument_key: str, token: str, days: int = 240) -> pd.DataFrame:
    OHLCV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe_key = instrument_key.replace("|", "_").replace(":", "_")
    cache_path = OHLCV_CACHE_DIR / f"{safe_key}_1d.json"

    if cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < 21600:
        with open(cache_path, "r", encoding="utf-8") as f:
            bars = json.load(f)
    else:
        # fetch_upstox_candles slices [-60:], so call Upstox directly for full 240d window
        from urllib.parse import quote
        import httpx

        now = datetime.now(timezone.utc)
        to_date = now.strftime("%Y-%m-%d")
        from_date = (now - timedelta(days=days)).strftime("%Y-%m-%d")
        url = f"https://api.upstox.com/v2/historical-candle/{quote(instrument_key, safe='')}/day/{to_date}/{from_date}"
        resp = httpx.get(url, headers={"Authorization": f"Bearer {token}", "Accept": "application/json"}, timeout=15.0)
        if resp.status_code != 200:
            return pd.DataFrame()
        raw = resp.json().get("data", {}).get("candles", [])
        raw.reverse()
        bars = [
            {
                "timestamp": c[0],
                "open": float(c[1]),
                "high": float(c[2]),
                "low": float(c[3]),
                "close": float(c[4]),
                "volume": float(c[5]),
            }
            for c in raw
        ]
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(bars, f)

    if not bars:
        return pd.DataFrame()
    df = pd.DataFrame(bars)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def compute_prebreakout_features(df_window: pd.DataFrame, nifty_window: Optional[pd.DataFrame] = None) -> Optional[Dict[str, float]]:
    """
    Computes 18 strictly causal pre-breakout features from a trailing window (e.g. 60 bars ending at T-1).
    Zero look-ahead bias: never inspects bars after df_window.iloc[-1].
    """
    if len(df_window) < 35:
        return None

    o = df_window["open"].values.astype(float)
    h = df_window["high"].values.astype(float)
    l = df_window["low"].values.astype(float)
    c = df_window["close"].values.astype(float)
    v = df_window["volume"].values.astype(float)

    last_close = c[-1]
    if last_close <= 0:
        return None

    # True Range & ATR
    prev_c = np.roll(c, 1)
    prev_c[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr5 = float(np.mean(tr[-5:]))
    atr20 = float(np.mean(tr[-20:])) + 1e-6
    atr_compression_ratio = atr5 / atr20

    # Bollinger Band Width (20)
    s_close = pd.Series(c)
    ma20_s = s_close.rolling(20).mean()
    std20_s = s_close.rolling(20).std()
    bb_width_s = (4.0 * std20_s) / (ma20_s + 1e-6) * 100.0
    bb_width_pct = float(bb_width_s.iloc[-1]) if not np.isnan(bb_width_s.iloc[-1]) else 10.0
    valid_bb = bb_width_s.dropna().values
    if len(valid_bb) >= 10:
        bb_squeeze_percentile = float(np.mean(valid_bb >= bb_width_pct) * 100.0)  # higher = tighter squeeze
    else:
        bb_squeeze_percentile = 50.0

    # Candle range contraction (last 5d vs prior 15d)
    ranges_pct = (h - l) / np.maximum(1e-6, c)
    r_last5 = float(np.mean(ranges_pct[-5:]))
    r_prior15 = float(np.mean(ranges_pct[-20:-5])) + 1e-6
    candle_range_contraction = r_last5 / r_prior15

    # Volume Dry-Up & Accumulation
    v20 = float(np.mean(v[-20:])) + 1.0
    v50 = float(np.mean(v[-min(50, len(v)):])) + 1.0
    v5 = float(np.mean(v[-5:]))
    vol_dryup_ratio = v5 / v20
    vol_5d_vs_50d = v5 / v50

    up_mask = c[-20:] >= o[-20:]
    down_mask = ~up_mask
    up_vol = float(np.mean(v[-20:][up_mask])) if np.any(up_mask) else 1.0
    down_vol = float(np.mean(v[-20:][down_mask])) if np.any(down_mask) else 1.0
    up_down_vol_ratio = min(5.0, up_vol / max(1.0, down_vol))

    # OBV slope over last 20 bars
    signs = np.where(np.diff(c[-21:]) >= 0, 1.0, -1.0)
    obv = np.cumsum(signs * v[-20:])
    obv_std = float(np.std(obv)) + 1e-6
    obv_norm = (obv - np.mean(obv)) / obv_std
    obv_slope_norm = float(np.polyfit(np.arange(len(obv_norm)), obv_norm, 1)[0])

    # Base & Price Structure
    high_20d = float(np.max(h[-20:]))
    high_60d = float(np.max(h[-min(60, len(h)):]))
    high_52w = float(np.max(h[-min(252, len(h)):]))
    dist_from_20d_high_pct = ((high_20d - last_close) / max(1e-6, high_20d)) * 100.0
    dist_from_60d_high_pct = ((high_60d - last_close) / max(1e-6, high_60d)) * 100.0
    dist_from_52w_high_pct = ((high_52w - last_close) / max(1e-6, high_52w)) * 100.0
    base_range_15d_pct = ((float(np.max(h[-15:])) - float(np.min(l[-15:]))) / last_close) * 100.0

    # Higher Lows across 4 5-day segments in last 20 bars
    segs = np.array_split(l[-20:], 4)
    seg_lows = [float(np.min(s)) for s in segs]
    higher_low_count = float(sum(1 for i in range(1, len(seg_lows)) if seg_lows[i] > seg_lows[i - 1]))

    # Resistance touches near 20d high (within 2%)
    resistance_touches = float(np.sum(h[-20:] >= high_20d * 0.98))

    # Moving Average Compression (MA10, MA20, MA50)
    ma10 = float(np.mean(c[-10:]))
    ma20 = float(np.mean(c[-20:]))
    ma50 = float(np.mean(c[-min(50, len(c)):]))
    ma_convergence_pct = ((max(ma10, ma20, ma50) - min(ma10, ma20, ma50)) / last_close) * 100.0
    price_above_ma20_pct = ((last_close - ma20) / max(1e-6, ma20)) * 100.0
    price_above_ma50_pct = ((last_close - ma50) / max(1e-6, ma50)) * 100.0

    # Relative Strength vs Nifty 50 (20d)
    stock_ret_20d = ((last_close - c[-20]) / max(1e-6, c[-20])) * 100.0
    if nifty_window is not None and len(nifty_window) >= 20:
        nc = nifty_window["close"].values.astype(float)
        nifty_ret_20d = ((nc[-1] - nc[-20]) / max(1e-6, nc[-20])) * 100.0
    else:
        nifty_ret_20d = 0.0
    rs_vs_nifty_20d = stock_ret_20d - nifty_ret_20d

    # Close strength in daily range over last 3 days
    day_spans = np.maximum(1e-6, h[-3:] - l[-3:])
    close_near_high_of_day = float(np.mean((c[-3:] - l[-3:]) / day_spans))

    # Gap-up % (max overnight gap in last 3 bars)
    gaps = ((o[-3:] - c[-4:-1]) / np.maximum(1e-6, c[-4:-1])) * 100.0 if len(c) >= 4 else np.array([0.0])
    gap_up_pct = float(np.max(gaps))

    # Upper-circuit lock ratio (last 10 bars: near-zero intraday spread with non-negative close)
    spreads_10 = (h[-10:] - l[-10:]) / np.maximum(1e-6, c[-10:])
    locked_10 = (spreads_10 < 0.005) & (c[-10:] >= o[-10:])
    upper_circuit_lock_ratio = float(np.mean(locked_10))

    return {
        "atr_compression_ratio": round(atr_compression_ratio, 4),
        "bb_width_pct": round(bb_width_pct, 4),
        "bb_squeeze_percentile": round(bb_squeeze_percentile, 2),
        "candle_range_contraction": round(candle_range_contraction, 4),
        "vol_dryup_ratio": round(vol_dryup_ratio, 4),
        "vol_5d_vs_50d": round(vol_5d_vs_50d, 4),
        "up_down_vol_ratio": round(up_down_vol_ratio, 4),
        "obv_slope_norm": round(obv_slope_norm, 4),
        "dist_from_20d_high_pct": round(dist_from_20d_high_pct, 4),
        "dist_from_60d_high_pct": round(dist_from_60d_high_pct, 4),
        "dist_from_52w_high_pct": round(dist_from_52w_high_pct, 4),
        "base_range_15d_pct": round(base_range_15d_pct, 4),
        "higher_low_count": higher_low_count,
        "resistance_touches": resistance_touches,
        "ma_convergence_pct": round(ma_convergence_pct, 4),
        "price_above_ma20_pct": round(price_above_ma20_pct, 4),
        "price_above_ma50_pct": round(price_above_ma50_pct, 4),
        "rs_vs_nifty_20d": round(rs_vs_nifty_20d, 4),
        "close_near_high_of_day": round(close_near_high_of_day, 4),
        "gap_up_pct": round(gap_up_pct, 4),
        "upper_circuit_lock_ratio": round(upper_circuit_lock_ratio, 4),
    }


def run_prebreakout_discovery() -> Dict[str, Any]:
    token = _load_upstox_token()
    universe = get_upstox_universe("NSE")
    sym_map = {u["symbol"]: u for u in universe}

    # Fetch Nifty 50 benchmark
    nifty_df = fetch_long_ohlcv("NSE_INDEX|Nifty 50", token, days=240)

    positive_rows = []
    positive_meta = []
    negative_rows = []

    # 1. Collect pre-breakout windows (T-60 .. T-1) for the 20 target stocks
    for sym in TARGET_20_SYMBOLS:
        inst = sym_map.get(sym)
        if not inst:
            continue
        df = fetch_long_ohlcv(inst["instrument_key"], token, days=240)
        if len(df) < 55:
            continue

        # Locate largest +7%..+25% 1-day surge bar after index 45
        rets = df["close"].pct_change() * 100.0
        candidate_idxs = [i for i in range(45, len(df)) if rets.iloc[i] >= 6.5]
        if not candidate_idxs:
            # Fallback to max 1-day return bar after index 45
            idx = int(rets.iloc[45:].idxmax())
        else:
            # Pick the most recent or strongest surge
            idx = max(candidate_idxs, key=lambda i: rets.iloc[i])

        win = df.iloc[max(0, idx - 60) : idx].copy()
        n_win = None
        if not nifty_df.empty:
            n_win = nifty_df[nifty_df["timestamp"] <= win["timestamp"].iloc[-1]].tail(60)

        feats = compute_prebreakout_features(win, n_win)
        if feats:
            end_dt = win["timestamp"].iloc[-1].strftime("%Y-%m-%d")
            positive_rows.append({"_date": end_dt, "_symbol": sym, **feats})
            positive_meta.append({
                "symbol": sym,
                "breakout_date": df["timestamp"].iloc[idx].strftime("%Y-%m-%d"),
                "pre_breakout_end_date": end_dt,
                "breakout_1d_pct": round(float(rets.iloc[idx]), 2),
                "pre_breakout_close": round(float(win["close"].iloc[-1]), 2),
                **feats,
            })

        # Also sample 2 non-breakout control windows from earlier quiet/down periods of this stock
        for offset in (40, 65):
            c_idx = idx - offset
            if c_idx >= 40 and c_idx + 5 < len(df):
                fwd_5d = (df["close"].iloc[c_idx + 5] - df["close"].iloc[c_idx]) / df["close"].iloc[c_idx] * 100.0
                if fwd_5d < 3.0:
                    c_win = df.iloc[max(0, c_idx - 60) : c_idx].copy()
                    c_feats = compute_prebreakout_features(c_win, None)
                    if c_feats:
                        c_dt = c_win["timestamp"].iloc[-1].strftime("%Y-%m-%d")
                        negative_rows.append({"_date": c_dt, "_symbol": sym, **c_feats})
        time.sleep(0.06)

    # 2. Sample additional control windows from liquid NSE stocks that did NOT surge >= 6%
    control_count = 0
    for inst in universe[:120]:
        if inst["symbol"] in TARGET_20_SYMBOLS:
            continue
        if control_count >= 45:
            break
        df = fetch_long_ohlcv(inst["instrument_key"], token, days=200)
        if len(df) < 80:
            continue
        for c_idx in (len(df) - 25, len(df) - 50):
            if c_idx < 45 or c_idx + 5 >= len(df):
                continue
            max_fwd_5d = (df["high"].iloc[c_idx : c_idx + 6].max() - df["close"].iloc[c_idx - 1]) / df["close"].iloc[c_idx - 1] * 100.0
            if max_fwd_5d < 4.5:
                c_win = df.iloc[max(0, c_idx - 60) : c_idx].copy()
                c_feats = compute_prebreakout_features(c_win, None)
                if c_feats:
                    c_dt = c_win["timestamp"].iloc[-1].strftime("%Y-%m-%d")
                    negative_rows.append({"_date": c_dt, "_symbol": inst["symbol"], **c_feats})
                    control_count += 1
        time.sleep(0.05)

    if len(positive_rows) < 5 or len(negative_rows) < 10:
        raise RuntimeError(f"Insufficient samples: pos={len(positive_rows)}, neg={len(negative_rows)}")

    df_pos = pd.DataFrame(positive_rows)
    df_neg = pd.DataFrame(negative_rows)
    df_pos["_y"] = 1
    df_neg["_y"] = 0
    df_all = pd.concat([df_pos, df_neg], ignore_index=True).sort_values("_date").reset_index(drop=True)

    X = df_all[FEATURE_NAMES]
    y = df_all["_y"].values.astype(int)
    X_pos = df_pos[FEATURE_NAMES]
    X_neg = df_neg[FEATURE_NAMES]

    # 3. Walk-forward (time-ordered) cross-validation only
    base_clf = HistGradientBoostingClassifier(
        max_iter=50,
        max_depth=2,
        learning_rate=0.06,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
    )
    n_total = len(df_all)
    wf_probs = []
    wf_targets = []
    for frac_start in (0.45, 0.63, 0.80):
        tr_end = int(n_total * frac_start)
        va_end = min(n_total, int(n_total * (frac_start + 0.18)))
        if va_end <= tr_end or len(np.unique(y[:tr_end])) < 2 or len(np.unique(y[tr_end:va_end])) < 2:
            continue
        clf_fold = CalibratedClassifierCV(
            HistGradientBoostingClassifier(
                max_iter=50,
                max_depth=2,
                learning_rate=0.06,
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=42,
            ),
            method="sigmoid",
            cv=min(3, int(np.sum(y[:tr_end] == 1))),
        )
        clf_fold.fit(X.iloc[:tr_end], y[:tr_end])
        probs = clf_fold.predict_proba(X.iloc[tr_end:va_end])[:, 1]
        wf_probs.extend(probs.tolist())
        wf_targets.extend(y[tr_end:va_end].tolist())

    wf_probs_arr = np.array(wf_probs, dtype=float)
    wf_targets_arr = np.array(wf_targets, dtype=int)
    base_rate = float(np.mean(wf_targets_arr)) if len(wf_targets_arr) > 0 else float(np.mean(y))
    roc_auc = float(roc_auc_score(wf_targets_arr, wf_probs_arr)) if len(np.unique(wf_targets_arr)) > 1 else 0.5

    order = np.argsort(wf_probs_arr)[::-1]
    p_at_10 = float(np.mean(wf_targets_arr[order[: min(10, len(order))]])) if len(order) > 0 else 0.0
    p_at_50 = float(np.mean(wf_targets_arr[order[: min(50, len(order))]])) if len(order) > 0 else 0.0

    preds = (wf_probs_arr >= 0.5).astype(int)
    neg_probs = wf_probs_arr[wf_targets_arr == 0]
    fp_rate = float(np.mean(neg_probs >= 0.5)) if len(neg_probs) > 0 else 0.0

    if roc_auc >= 0.65 and p_at_10 > base_rate + 0.10:
        verdict = (
            f"YES (modest edge): Walk-forward AUC={roc_auc:.3f} and Precision@10={p_at_10:.2%} "
            f"outperform the {base_rate:.2%} base rate."
        )
    elif roc_auc > 0.52 or p_at_10 > base_rate:
        verdict = (
            f"MARGINAL: Walk-forward AUC={roc_auc:.3f}, Precision@10={p_at_10:.2%} vs base rate {base_rate:.2%}. "
            "Signal is weak on OHLCV alone; combine with liquidity/catalyst filters."
        )
    else:
        verdict = (
            f"NO: Walk-forward AUC={roc_auc:.3f} and Precision@10={p_at_10:.2%} do NOT beat the {base_rate:.2%} base rate. "
            "Do not trade this model standalone."
        )

    metrics = {
        "cv_method": "walk_forward_time_ordered",
        "positive_samples": int(len(X_pos)),
        "control_samples": int(len(X_neg)),
        "walk_forward_eval_samples": int(len(wf_targets_arr)),
        "base_rate": round(base_rate, 4),
        "cv_roc_auc": round(roc_auc, 4),
        "precision_at_top_10": round(p_at_10, 4),
        "precision_at_top_50": round(p_at_50, 4),
        "cv_accuracy": round(float(accuracy_score(wf_targets_arr, preds)), 4) if len(wf_targets_arr) else 0.0,
        "false_positive_rate": round(fp_rate, 4),
        "verdict": verdict,
    }

    # Fit final calibrated model on all samples
    final_model = CalibratedClassifierCV(base_clf, method="sigmoid", cv=min(5, len(X_pos)))
    final_model.fit(X, y)

    # 4. KMeans sub-pattern discovery on positive samples
    n_clusters = min(3, len(X_pos))
    scaler = StandardScaler()
    X_pos_scaled = scaler.fit_transform(X_pos)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_ids = kmeans.fit_predict(X_pos_scaled)

    sub_patterns = []
    for cid in range(n_clusters):
        mask = cluster_ids == cid
        sub_df = df_pos[mask]
        c_syms = sub_df["_symbol"].tolist()
        mean_circuit = float(sub_df["upper_circuit_lock_ratio"].mean())
        mean_atr = float(sub_df["atr_compression_ratio"].mean())
        mean_vol = float(sub_df["vol_dryup_ratio"].mean())
        mean_dist52 = float(sub_df["dist_from_52w_high_pct"].mean())
        if mean_circuit >= 0.15:
            label = "Upper-Circuit / Tight-Lock Base"
        elif mean_atr < 0.90 and mean_vol < 1.0:
            label = "Low-Vol Squeeze & Volume Dry-Up"
        else:
            label = "Momentum Pullback / Volume Expansion"
        sub_patterns.append({
            "cluster_id": cid,
            "label": label,
            "count": int(np.sum(mask)),
            "symbols": c_syms,
            "avg_atr_contraction": round(mean_atr, 3),
            "avg_vol_dryup_ratio": round(mean_vol, 3),
            "avg_upper_circuit_lock_ratio": round(mean_circuit, 3),
            "avg_dist_from_52w_high_pct": round(mean_dist52, 2),
        })

    # Feature importance & statistical comparison (Positive vs Control)
    perm = permutation_importance(final_model, X, y, n_repeats=10, random_state=42, scoring="roc_auc")
    driver_analysis = []
    for idx_f, fname in enumerate(FEATURE_NAMES):
        pos_mean = float(X_pos[fname].mean())
        neg_mean = float(X_neg[fname].mean())
        driver_analysis.append({
            "feature": fname,
            "importance_auc_drop": round(float(perm.importances_mean[idx_f]), 4),
            "winners_prebreakout_mean": round(pos_mean, 4),
            "control_mean": round(neg_mean, 4),
            "diff": round(pos_mean - neg_mean, 4),
        })
    driver_analysis.sort(key=lambda d: d["importance_auc_drop"], reverse=True)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(PREBREAKOUT_MODEL_PATH, "wb") as f:
        pickle.dump({"model": final_model, "features": FEATURE_NAMES, "metrics": metrics, "sub_patterns": sub_patterns}, f)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_artifact": str(PREBREAKOUT_MODEL_PATH),
        "validation_metrics": metrics,
        "sub_patterns": sub_patterns,
        "hidden_drivers_ranked": driver_analysis,
        "analyzed_20_stocks": positive_meta,
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DISCOVERY_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report
