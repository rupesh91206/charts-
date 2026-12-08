from __future__ import annotations

import logging
import os
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
from pypdf import PdfReader

logger = logging.getLogger(__name__)
WIN_OCR_PS1 = Path(__file__).resolve().parent / "win_ocr.ps1"


def run_header_ocr(image_path: str) -> str:
    """Runs Windows built-in WinRT OCR on the header region (upscaled 2x for crisp digits)."""
    img = cv2.imread(image_path)
    if img is None:
        return ""
    h, w = img.shape[:2]
    hdr = img[int(h * 0.14) : int(h * 0.32), 0:w]
    hdr_big = cv2.resize(hdr, (w * 2, hdr.shape[0] * 2), interpolation=cv2.INTER_CUBIC)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
        tmp_path = tmp.name
    try:
        cv2.imwrite(tmp_path, hdr_big)
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(WIN_OCR_PS1), "-ImagePath", tmp_path],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return proc.stdout.strip()
    except Exception as exc:
        logger.warning("OCR execution failed for %s: %s", image_path, exc)
        return ""
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def parse_header_metadata(ocr_text: str) -> Optional[Dict[str, Any]]:
    """
    Parses SYMBOL, price, and day_change_pct from OCR text like:
    'ROSSTECH • NSE Rossell Techsys Ltd. ₹1,709.80 +139.00 (8.85%) 1D'
    Returns None if symbol cannot be extracted reliably.
    """
    if not ocr_text:
        return None
    cleaned = ocr_text.replace("\n", " ").strip()

    # Match symbol before NSE/BSE separator
    sym_match = re.search(r"\b([A-Z0-9&-]{2,20})\s*[•·\.\|\-\s]+\s*(NSE|BSE)\b", cleaned)
    if not sym_match:
        return None
    symbol = sym_match.group(1).strip()
    exchange = sym_match.group(2).strip()

    # Match day % change inside parentheses e.g. (8.85%) or (+13.30%)
    pct_match = re.search(r"\(([+-]?\d+(?:\.\d+)?)\s*%\)", cleaned)
    day_change_pct = float(pct_match.group(1)) if pct_match else None

    # Match price (either ₹1,709.80 or standalone number before +/- change)
    price_match = re.search(r"[₹\?R]\s*([\d,]+\.\d{1,2})", cleaned)
    if not price_match:
        price_match = re.search(r"\b([\d,]+\.\d{2})\s+[+-]\d+\.\d{2}\b", cleaned)
    price = float(price_match.group(1).replace(",", "")) if price_match else None

    return {
        "symbol": symbol,
        "exchange": exchange,
        "price": price,
        "day_change_pct": day_change_pct,
        "raw_ocr": cleaned,
    }


def ingest_zip_charts(zip_path: str, out_dir: str) -> List[Dict[str, Any]]:
    """Extracts images directly from a .zip archive, OCRs headers, and skips unparseable images."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    ingested = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in sorted(zf.namelist()):
            if not member.lower().endswith((".png", ".jpg", ".jpeg")) or member.endswith("/"):
                continue
            raw_bytes = zf.read(member)
            base_name = os.path.basename(member)
            raw_path = os.path.join(out_dir, f"raw_{base_name}")
            with open(raw_path, "wb") as f:
                f.write(raw_bytes)

            img = cv2.imread(raw_path)
            if img is None:
                logger.warning("Skipping unreadable image in zip: %s", member)
                continue

            ocr_text = run_header_ocr(raw_path)
            meta = parse_header_metadata(ocr_text)
            if not meta:
                logger.warning("OCR failed to extract symbol for %s (text=%r); skipping.", member, ocr_text)
                continue

            h, w = img.shape[:2]
            chart_crop = img[int(h * 0.31) : int(h * 0.68), int(w * 0.04) : int(w * 0.96)]
            crop_path = os.path.join(out_dir, f"{meta['symbol']}_{base_name}.png")
            cv2.imwrite(crop_path, chart_crop)
            ingested.append({**meta, "source": os.path.basename(zip_path), "raw_path": raw_path, "chart_path": crop_path})
    return ingested


def ingest_pdf_charts(pdf_path: str, out_dir: str) -> List[Dict[str, Any]]:
    """Extracts images from a PDF, OCRs headers, and skips unparseable pages."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    reader = PdfReader(pdf_path)
    ingested = []
    for idx, page in enumerate(reader.pages, start=1):
        if not page.images:
            logger.warning("PDF page %d has no images; skipping.", idx)
            continue
        largest = max(page.images, key=lambda im: len(im.data))
        raw_path = os.path.join(out_dir, f"page_{idx:02d}_raw.png")
        with open(raw_path, "wb") as f:
            f.write(largest.data)

        img = cv2.imread(raw_path)
        if img is None:
            logger.warning("PDF page %d image unreadable; skipping.", idx)
            continue

        ocr_text = run_header_ocr(raw_path)
        meta = parse_header_metadata(ocr_text)
        if not meta:
            logger.warning("OCR failed to extract symbol on PDF page %d (text=%r); skipping.", idx, ocr_text)
            continue

        h, w = img.shape[:2]
        chart_crop = img[int(h * 0.31) : int(h * 0.68), int(w * 0.04) : int(w * 0.96)]
        crop_path = os.path.join(out_dir, f"{idx:02d}_{meta['symbol']}_chart.png")
        cv2.imwrite(crop_path, chart_crop)
        ingested.append({**meta, "page": idx, "source": os.path.basename(pdf_path), "raw_path": raw_path, "chart_path": crop_path})
    return ingested
