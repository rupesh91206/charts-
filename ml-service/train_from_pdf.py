from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
import torch
from pypdf import PdfReader

from app.models import load_trained_model, preprocess_for_tensor, train_pattern_model
from app.prebreakout_discovery import fetch_long_ohlcv
from app.preprocessing import extract_visual_features
from app.similarity import render_ohlcv_chart_image
from app.upstox_scanner import _load_upstox_token, get_upstox_universe

STOCK_SYMBOLS = [
    "ENNATURE", "SOMICONVEY", "SOMATEX", "KAPSTON", "NACLIND",
    "SHIVAMILLS", "DELTACORP", "SAKSOFT", "UMAEXPORTS", "REGAAL",
    "MILKFOOD", "SHUKRAMED", "INTELLECT", "VASCONEQ", "RACLGEAR",
    "CARRARO", "BBOX", "GULFPETRO", "SUDARSHAN", "DOLLEX",
]


def extract_pdf_charts(pdf_path: str, out_dir: str) -> list[dict]:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    reader = PdfReader(pdf_path)
    extracted = []
    for idx, page in enumerate(reader.pages):
        symbol = STOCK_SYMBOLS[idx] if idx < len(STOCK_SYMBOLS) else f"STOCK_{idx + 1}"
        if not page.images:
            continue
        largest = max(page.images, key=lambda im: len(im.data))
        raw_path = os.path.join(out_dir, f"{idx + 1:02d}_{symbol}_raw.png")
        with open(raw_path, "wb") as f:
            f.write(largest.data)
        img = cv2.imread(raw_path)
        h, w = img.shape[:2]
        chart_crop = img[int(h * 0.31) : int(h * 0.68), int(w * 0.04) : int(w * 0.96)]
        crop_path = os.path.join(out_dir, f"{idx + 1:02d}_{symbol}_chart.png")
        cv2.imwrite(crop_path, chart_crop)
        extracted.append({"page": idx + 1, "symbol": symbol, "raw_path": raw_path, "chart_path": crop_path})
    return extracted


def _df_to_bars(df: pd.DataFrame) -> List[Dict]:
    return [
        {
            "timestamp": str(row["timestamp"]),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": float(row["volume"]),
        }
        for _, row in df.iterrows()
    ]


def build_real_upstox_datasets(pos_render_dir: str, neg_render_dir: str) -> tuple[list[dict], list[dict]]:
    """
    Builds BOTH positive and negative chart datasets from real Upstox OHLCV
    rendered in the EXACT same style (no MA20/MA50 overlay, 640x420).
    Negatives are >= 3x positives from NSE stocks that did NOT gain 7%+ on the day.
    """
    Path(pos_render_dir).mkdir(parents=True, exist_ok=True)
    Path(neg_render_dir).mkdir(parents=True, exist_ok=True)

    token = _load_upstox_token()
    universe = get_upstox_universe("NSE")
    sym_map = {u["symbol"]: u for u in universe}

    pos_records = []
    for sym in STOCK_SYMBOLS:
        inst = sym_map.get(sym)
        if not inst:
            continue
        df = fetch_long_ohlcv(inst["instrument_key"], token, days=240)
        if len(df) < 50:
            continue
        rets = df["close"].pct_change() * 100.0
        surge_idxs = [i for i in range(44, len(df)) if rets.iloc[i] >= 6.5]
        idx = max(surge_idxs, key=lambda i: rets.iloc[i]) if surge_idxs else int(rets.iloc[44:].idxmax())

        win = df.iloc[idx - 44 : idx + 1]
        end_date = df["timestamp"].iloc[idx].strftime("%Y-%m-%d")
        out_path = os.path.join(pos_render_dir, f"pos_{sym}_{end_date}.png")
        render_ohlcv_chart_image(_df_to_bars(win), output_path=out_path, include_ma=False)
        pos_records.append({"symbol": sym, "date": end_date, "path": out_path})

    target_neg_count = max(len(pos_records) * 3, 54)
    neg_records = []
    for inst in universe[:200]:
        sym = inst["symbol"]
        if sym in STOCK_SYMBOLS:
            continue
        if len(neg_records) >= target_neg_count:
            break
        df = fetch_long_ohlcv(inst["instrument_key"], token, days=240)
        if len(df) < 60:
            continue
        rets = df["close"].pct_change() * 100.0
        # Pick windows ending on a day where 1d gain < 7% (and no 7%+ surge in last 5 days)
        for end_idx in (len(df) - 1, len(df) - 30):
            if end_idx < 45:
                continue
            if float(rets.iloc[end_idx - 4 : end_idx + 1].max()) < 7.0:
                win = df.iloc[end_idx - 44 : end_idx + 1]
                end_date = df["timestamp"].iloc[end_idx].strftime("%Y-%m-%d")
                out_path = os.path.join(neg_render_dir, f"neg_{sym}_{end_date}.png")
                render_ohlcv_chart_image(_df_to_bars(win), output_path=out_path, include_ma=False)
                neg_records.append({"symbol": sym, "date": end_date, "path": out_path})
                if len(neg_records) >= target_neg_count:
                    break

    return pos_records, neg_records


def main():
    local_pdf = os.path.join(os.path.dirname(__file__), "data", "stocks.pdf")
    pdf_path = local_pdf if os.path.exists(local_pdf) else r"C:\Users\rupes\Downloads\stocks.pdf"
    base_dir = os.path.join(os.path.dirname(__file__), "data", "stocks_pdf")
    charts_dir = os.path.join(base_dir, "charts")
    pos_render_dir = os.path.join(base_dir, "pos_rendered")
    neg_render_dir = os.path.join(base_dir, "negatives_real")
    artifacts_dir = os.path.join(os.path.dirname(__file__), "artifacts")

    if os.path.exists(pdf_path):
        extract_pdf_charts(pdf_path, charts_dir)

    print("1. Building real Upstox positive & >=3x negative datasets (identical render style, no MA)...")
    pos_recs, neg_recs = build_real_upstox_datasets(pos_render_dir, neg_render_dir)
    print(f"   Positives: {len(pos_recs)}, Real Negatives: {len(neg_recs)}")

    # Held-out split strictly by DATE & SYMBOL (latest 25% of positive dates + disjoint negative symbols)
    pos_sorted = sorted(pos_recs, key=lambda r: r["date"])
    split_p = max(2, int(len(pos_sorted) * 0.75))
    train_pos = pos_sorted[:split_p]
    val_pos = pos_sorted[split_p:]
    cutoff_date = val_pos[0]["date"] if val_pos else "9999-12-31"
    val_syms = {r["symbol"] for r in val_pos}

    # Negatives split by symbol (disjoint symbols)
    neg_syms = sorted({r["symbol"] for r in neg_recs})
    split_ns = max(1, int(len(neg_syms) * 0.75))
    train_neg_syms = set(neg_syms[:split_ns]) - val_syms
    val_neg_syms = set(neg_syms[split_ns:]) - {r["symbol"] for r in train_pos}

    train_neg = [r for r in neg_recs if r["symbol"] in train_neg_syms]
    val_neg = [r for r in neg_recs if r["symbol"] in val_neg_syms]

    print(f"   Train: {len(train_pos)} pos, {len(train_neg)} neg | Held-out (cutoff {cutoff_date}): {len(val_pos)} pos, {len(val_neg)} neg")

    siamese_res = train_pattern_model(
        pattern_id="stocks_pdf_pattern",
        version_tag="v1",
        architecture="SIAMESE",
        positive_paths=[r["path"] for r in train_pos],
        negative_paths=[r["path"] for r in train_neg],
        val_positive_paths=[r["path"] for r in val_pos],
        val_negative_paths=[r["path"] for r in val_neg],
        artifacts_dir=artifacts_dir,
        epochs=18,
        learning_rate=0.0007,
    )

    print("\n=== HELD-OUT (SYMBOL + DATE) SIAMESE EVALUATION ===")
    print(f"AUC: {siamese_res['validation_auc']} | Precision@10: {siamese_res['precision_at_10']} | Acc: {siamese_res['validation_accuracy']} | F1: {siamese_res['validation_f1']}")

    # Score all positive stocks for report
    model, centroid, _ = load_trained_model(siamese_res["artifact_path"])
    all_pos_paths = [r["path"] for r in pos_sorted]
    tensors = torch.tensor(np.stack([preprocess_for_tensor(p) for p in all_pos_paths]), dtype=torch.float32)
    with torch.no_grad():
        logits, embs = model(tensors)
        probs = torch.sigmoid(logits).numpy()
        cos_sims = torch.matmul(embs, centroid.T).squeeze(-1).numpy()

    ranked = []
    for i, r in enumerate(pos_sorted):
        f = extract_visual_features(r["path"])
        cos_01 = (float(cos_sims[i]) + 1.0) / 2.0
        sim_pct = round(100.0 * (0.65 * cos_01 + 0.35 * float(probs[i])), 2)
        ranked.append({
            "symbol": r["symbol"],
            "page": i + 1,
            "date": r["date"],
            "similarity_to_centroid_pct": sim_pct,
            "cosine_similarity": round(float(cos_sims[i]), 4),
            "trend_direction": f["trend"]["direction"],
            "trend_slope": f["trend"]["slope"],
            "bullish_ratio": f["candlestick"]["bullish_ratio"],
            "hh_ratio": f["structure"]["hh_ratio"],
            "hl_ratio": f["structure"]["hl_ratio"],
            "consolidation_score": f["structure"]["consolidation_score"],
            "breakout_strength": f["structure"]["breakout_strength"],
            "volume_expansion_ratio": f["volume"]["expansion_ratio"],
        })
    ranked.sort(key=lambda x: x["similarity_to_centroid_pct"], reverse=True)

    summary = {
        "total_stocks": len(pos_sorted),
        "negative_samples": len(neg_recs),
        "model_artifact": siamese_res["artifact_path"],
        "validation_metrics": {
            "split": "held_out_by_symbol_and_date",
            "accuracy": siamese_res["validation_accuracy"],
            "f1": siamese_res["validation_f1"],
            "auc": siamese_res["validation_auc"],
            "precision_at_10": siamese_res["precision_at_10"],
            "false_positive_rate": siamese_res["false_positive_rate"],
        },
        "aggregate_pattern_signature": {
            "avg_bullish_ratio": round(float(np.mean([r["bullish_ratio"] for r in ranked])), 3),
            "avg_trend_slope": round(float(np.mean([r["trend_slope"] for r in ranked])), 5),
            "avg_hh_ratio": round(float(np.mean([r["hh_ratio"] for r in ranked])), 3),
            "avg_hl_ratio": round(float(np.mean([r["hl_ratio"] for r in ranked])), 3),
            "avg_consolidation_score": round(float(np.mean([r["consolidation_score"] for r in ranked])), 3),
            "avg_breakout_strength": round(float(np.mean([r["breakout_strength"] for r in ranked])), 3),
            "avg_volume_expansion": round(float(np.mean([r["volume_expansion_ratio"] for r in ranked])), 3),
        },
        "ranked_stocks": ranked,
    }
    report_path = os.path.join(base_dir, "pattern_training_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
