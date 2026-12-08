from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from pypdf import PdfReader

from app.models import preprocess_for_tensor, load_trained_model, train_pattern_model
from app.preprocessing import extract_visual_features
from app.similarity import render_ohlcv_chart_image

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
        # Take largest image on page (the phone screenshot)
        largest = max(page.images, key=lambda im: len(im.data))
        raw_path = os.path.join(out_dir, f"{idx + 1:02d}_{symbol}_raw.png")
        with open(raw_path, "wb") as f:
            f.write(largest.data)

        # Crop specifically to the candlestick + volume chart region (31%..68% height, 4%..96% width)
        img = cv2.imread(raw_path)
        h, w = img.shape[:2]
        chart_crop = img[int(h * 0.31) : int(h * 0.68), int(w * 0.04) : int(w * 0.96)]
        crop_path = os.path.join(out_dir, f"{idx + 1:02d}_{symbol}_chart.png")
        cv2.imwrite(crop_path, chart_crop)
        extracted.append({"page": idx + 1, "symbol": symbol, "raw_path": raw_path, "chart_path": crop_path})
    return extracted


def generate_negative_charts(neg_dir: str, count: int = 8) -> list[str]:
    """Generate contrasting bearish / distribution / breakdown OHLCV charts for negative calibration."""
    Path(neg_dir).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    paths = []
    for i in range(count):
        bars = []
        price = 200.0
        for t in range(45):
            # Downtrend or breakdown
            drift = -1.8 if i % 2 == 0 else (0.3 if t < 25 else -3.2)
            delta = drift + float(rng.normal(0, 1.4))
            o = price
            c = max(15.0, price + delta)
            h = max(o, c) + float(rng.uniform(0.3, 1.5))
            l = min(o, c) - float(rng.uniform(0.3, 1.5))
            bars.append({
                "timestamp": f"2026-01-{(t % 28) + 1:02d}T09:15:00Z",
                "open": round(o, 2),
                "high": round(h, 2),
                "low": round(l, 2),
                "close": round(c, 2),
                "volume": int(10000 + rng.integers(500, 8000)),
            })
            price = c
        p = os.path.join(neg_dir, f"neg_{i + 1:02d}.png")
        render_ohlcv_chart_image(bars, output_path=p)
        paths.append(p)
    return paths


def main():
    local_pdf = os.path.join(os.path.dirname(__file__), "data", "stocks.pdf")
    pdf_path = local_pdf if os.path.exists(local_pdf) else r"C:\Users\rupes\Downloads\stocks.pdf"
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Place stocks.pdf at {local_pdf} to run training.")
    base_dir = os.path.join(os.path.dirname(__file__), "data", "stocks_pdf")
    charts_dir = os.path.join(base_dir, "charts")
    neg_dir = os.path.join(base_dir, "negatives")
    artifacts_dir = os.path.join(os.path.dirname(__file__), "artifacts")

    print("1. Extracting 20 stock charts from PDF...")
    items = extract_pdf_charts(pdf_path, charts_dir)
    print(f"   Extracted {len(items)} charts.")

    print("2. Extracting 10-point visual & structural features for each stock...")
    features_list = []
    for item in items:
        feats = extract_visual_features(item["chart_path"])
        item["features"] = feats
        features_list.append(feats)

    print("3. Training Siamese & ResNet18 similarity models...")
    pos_paths = [it["chart_path"] for it in items]
    neg_paths = generate_negative_charts(neg_dir, count=8)

    siamese_res = train_pattern_model(
        pattern_id="stocks_pdf_pattern",
        version_tag="v1",
        architecture="SIAMESE",
        positive_paths=pos_paths,
        negative_paths=neg_paths,
        artifacts_dir=artifacts_dir,
        epochs=18,
        learning_rate=0.0007,
    )

    # Score all 20 stocks against the learned Siamese centroid embedding
    model, centroid, calibration = load_trained_model(siamese_res["artifact_path"])
    tensors = torch.tensor(np.stack([preprocess_for_tensor(p) for p in pos_paths]), dtype=torch.float32)
    with torch.no_grad():
        logits, embs = model(tensors)
        probs = torch.sigmoid(logits).numpy()
        cos_sims = torch.matmul(embs, centroid.T).squeeze(-1).numpy()

    ranked = []
    for i, it in enumerate(items):
        cos_01 = (float(cos_sims[i]) + 1.0) / 2.0
        sim_pct = round(100.0 * (0.65 * cos_01 + 0.35 * float(probs[i])), 2)
        f = it["features"]
        ranked.append({
            "symbol": it["symbol"],
            "page": it["page"],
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
        "total_stocks": len(items),
        "model_artifact": siamese_res["artifact_path"],
        "validation_metrics": {
            "accuracy": siamese_res["validation_accuracy"],
            "f1": siamese_res["validation_f1"],
            "auc": siamese_res["validation_auc"],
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

    print("\n=== TRAINING COMPLETE ===")
    print(f"Model saved to: {siamese_res['artifact_path']}")
    print(f"Report saved to: {report_path}")
    print(f"Validation Accuracy={siamese_res['validation_accuracy']}, F1={siamese_res['validation_f1']}, AUC={siamese_res['validation_auc']}")
    print("\nAggregate Pattern Signature:")
    print(json.dumps(summary["aggregate_pattern_signature"], indent=2))
    print("\nTop Ranked Stocks by Pattern Similarity:")
    for r in ranked:
        print(f"  {r['symbol']:12s} | Sim: {r['similarity_to_centroid_pct']:6.2f}% | Cos: {r['cosine_similarity']:6.4f} | Trend: {r['trend_direction']:9s} | Cons: {r['consolidation_score']:.2f} | Bull: {r['bullish_ratio']:.2f}")


if __name__ == "__main__":
    main()
