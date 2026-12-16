"""OCR, text cleaning and output handling."""
import logging
import re
from datetime import datetime
from pathlib import Path

import easyocr
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TEXT_DIR = ROOT / "outputs" / "text_files"
LOG_DIR = ROOT / "outputs" / "logs"


def get_logger() -> logging.Logger:
    """Return a logger that writes to outputs/logs/app.log."""
    logger = logging.getLogger("notes_ocr")
    if not logger.handlers:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(LOG_DIR / "app.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def create_reader() -> easyocr.Reader:
    """Load the pretrained English model (downloads on first run)."""
    return easyocr.Reader(["en"], gpu=False, verbose=False)


def group_rows(results: list) -> list[list[tuple]]:
    """Group EasyOCR detections into text lines in reading order."""
    if not results:
        return []

    words = []
    for box, text, confidence in results:
        xs = [point[0] for point in box]
        ys = [point[1] for point in box]
        words.append((sum(ys) / 4, min(xs), max(ys) - min(ys), text, confidence, max(xs), min(ys), max(ys)))

    # Boxes whose centres are close vertically belong to the same line.
    words.sort(key=lambda w: w[0])
    rows = [[words[0]]]
    for word in words[1:]:
        previous = rows[-1][-1]
        if abs(word[0] - previous[0]) <= 0.5 * max(word[2], previous[2]):
            rows[-1].append(word)
        else:
            rows.append([word])

    return [sorted(row, key=lambda w: w[1]) for row in rows]


def extract_lines(reader: easyocr.Reader, image: np.ndarray) -> tuple[list[str], float]:
    """Run EasyOCR and return text lines plus mean confidence."""
    rows = group_rows(reader.readtext(image, decoder="beamsearch", mag_ratio=1.5))
    if not rows:
        return [], 0.0
    lines = [" ".join(w[3] for w in row) for row in rows]
    return lines, float(np.mean([w[4] for row in rows for w in row]))


def create_trocr():
    """Load Microsoft's free pretrained handwriting model (runs locally)."""
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    name = "microsoft/trocr-base-handwritten"
    model = VisionEncoderDecoderModel.from_pretrained(name)
    return TrOCRProcessor.from_pretrained(name), model.eval()


def extract_lines_trocr(reader: easyocr.Reader, trocr, image: np.ndarray) -> list[str]:
    """Find lines with EasyOCR, then read each line with TrOCR."""
    processor, model = trocr
    height, width = image.shape[:2]
    lines = []
    for row in group_rows(reader.readtext(image)):
        top = min(w[6] for w in row)
        bottom = max(w[7] for w in row)
        pad = int(0.15 * (bottom - top)) + 2
        left = max(0, int(min(w[1] for w in row)) - pad)
        right = min(width, int(max(w[5] for w in row)) + pad)
        crop = image[max(0, int(top) - pad):min(height, int(bottom) + pad), left:right]
        rgb = np.stack([crop] * 3, axis=-1)  # input is grayscale
        pixels = processor(images=rgb, return_tensors="pt").pixel_values
        ids = model.generate(pixels, num_beams=4, max_new_tokens=128)
        lines.append(processor.batch_decode(ids, skip_special_tokens=True)[0])
    return lines


def clean_text(lines: list[str]) -> str:
    """Tidy spacing and drop empty lines without changing the words."""
    cleaned = []
    for line in lines:
        line = re.sub(r"\s+", " ", line).strip()
        line = re.sub(r" ([,.;:!?])(?=\s|$)", r"\1", line)
        if line:
            cleaned.append(line)
    return "\n".join(cleaned)


def save_text(text: str, source_name: str, folder: Path = TEXT_DIR) -> Path:
    """Save text to a uniquely named UTF-8 file and return its path."""
    folder.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^\w-]+", "_", Path(source_name).stem)[:50] or "note"
    path = folder / f"{stem}_{datetime.now():%Y%m%d_%H%M%S_%f}.txt"
    path.write_text(text + "\n", encoding="utf-8")
    return path
