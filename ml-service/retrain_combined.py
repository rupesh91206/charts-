from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import torch

from app.models import load_trained_model, preprocess_for_tensor, train_pattern_model
from app.ocr_ingest import ingest_pdf_charts, ingest_zip_charts
from app.preprocessing import extract_visual_features

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def main():
    parser = argparse.ArgumentParser(description="Ingest PDF and/or ZIP stock charts via OCR and retrain Siamese model.")
    parser.add_argument("--pdf", default="data/stocks.pdf", help="Path to PDF of stock charts")
    parser.add_argument(
        "--zip",
        default=r"C:\Users\rupes\.gemini\antigravity\brain\fced3359-095b-4a43-80a5-87502fc8eaf0\.user_uploaded\media_1796742368691_a8ca52a7.zip",
        help="Path to ZIP of stock chart images",
    )
    args = parser.parse_args()

    items = []
    if args.pdf and Path(args.pdf).exists():
        pdf_items = ingest_pdf_charts(args.pdf, "data/ocr_ingested/pdf")
        print(f"OCR ingested from PDF: {len(pdf_items)} charts")
        items.extend(pdf_items)
    if args.zip and Path(args.zip).exists():
        zip_items = ingest_zip_charts(args.zip, "data/ocr_ingested/zip")
        print(f"OCR ingested from ZIP: {len(zip_items)} charts")
        items.extend(zip_items)

    if len(items) < 2:
        raise RuntimeError(f"Too few OCR-ingested charts ({len(items)}) to train.")

    print(f"Total OCR-labeled positive charts: {len(items)}")
    for it in items:
        print(f"  {it['symbol']:12s} | Price: {it['price']} | 1D%: {it['day_change_pct']} | {it['source']}")
        it["features"] = extract_visual_features(it["chart_path"])

    neg_dir = Path("data/stocks_pdf/negatives_real")
    neg_paths = sorted([str(p) for p in neg_dir.glob("*.png")])
    if not neg_paths:
        raise RuntimeError("Real negative charts not found in data/stocks_pdf/negatives_real. Run train_from_pdf.py first.")

    pos_paths = [it["chart_path"] for it in items]
    res = train_pattern_model(
        pattern_id="stocks_pdf_pattern",
        version_tag="v2",
        architecture="SIAMESE",
        positive_paths=pos_paths,
        negative_paths=neg_paths,
        artifacts_dir="artifacts",
        epochs=18,
        learning_rate=0.0006,
    )
    shutil.copyfile(res["artifact_path"], "artifacts/stocks_pdf_pattern_v1_siamese.pt")

    model, centroid, _ = load_trained_model(res["artifact_path"])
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
            "price": it["price"],
            "day_change_pct": it["day_change_pct"],
            "source": it["source"],
            "page": i + 1,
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
        "model_artifact": res["artifact_path"],
        "validation_metrics": {
            "accuracy": res["validation_accuracy"],
            "f1": res["validation_f1"],
            "auc": res["validation_auc"],
            "precision_at_10": res["precision_at_10"],
            "false_positive_rate": res["false_positive_rate"],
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
    Path("data/stocks_pdf").mkdir(parents=True, exist_ok=True)
    with open("data/stocks_pdf/pattern_training_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("OCR-INGESTED RETRAIN COMPLETE:", summary["validation_metrics"])


if __name__ == "__main__":
    main()
