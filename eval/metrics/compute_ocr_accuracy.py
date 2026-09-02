"""
Compute OCR recognition accuracy on inpainted regions (digit-only protocol).

Ground truth is encoded in the image filename: `idx_num.ext`, where `num` is
the ground truth number (e.g., "001_30.png" means the GT number is "30").

Protocol (v2, digit-only match-any):
  1. Crop the mask bounding box (with padding) from the result image.
  2. Run PaddleOCR; for every detected text line, split into tokens and keep
     only purely numeric tokens (digits/dots normalized, e.g. "5.0" -> "5").
  3. Exact match: the GT number is correct if it appears among the numeric
     tokens (robust to multi-sign scenes and background text).
  4. Char accuracy / NED use the numeric token with min edit distance to GT.

Rationale: the previous protocol concatenated ALL recognized text before
matching, which penalized correct generations when adjacent signs or
background text entered the crop (GT ceiling was only 71.9%). Under this
digit-only protocol the GT ceiling is 97.75%.

Reports:
  - Overall accuracy (exact match)
  - Char accuracy (character-level, 1 - ed/len(gt))
  - NED (normalized edit distance, 1 - ed/max(len(pred), len(gt)))
  - Mean confidence for correct / incorrect predictions
  - Per-image details

Requires: paddleocr, paddlepaddle (pip install paddlepaddle paddleocr)
"""

import os
import re
import glob
import numpy as np
from PIL import Image


def _parse_gt_from_filename(filename: str) -> str:
    """
    Parse ground truth number from filename.
    Expected format: idx_num.ext  (e.g., "001_30.png" -> "30")
    """
    stem = os.path.splitext(filename)[0]
    parts = stem.rsplit("_", 1)
    if len(parts) != 2:
        return None
    return parts[1]


def _load_mask(path: str, shape: tuple) -> np.ndarray:
    """Load mask as boolean array."""
    mask = Image.open(path).convert("L")
    mask = mask.resize((shape[1], shape[0]), Image.NEAREST)
    return np.asarray(mask) > 0


def _crop_by_mask(image: np.ndarray, mask: np.ndarray, padding: int = 10) -> np.ndarray:
    """
    Crop the bounding box of the mask region from the image, with padding.
    """
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any() or not cols.any():
        return image

    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    h, w = image.shape[:2]
    rmin = max(0, rmin - padding)
    rmax = min(h - 1, rmax + padding)
    cmin = max(0, cmin - padding)
    cmax = min(w - 1, cmax + padding)

    return image[rmin:rmax + 1, cmin:cmax + 1]


def _normalize_number(text: str) -> str:
    """
    Extract and normalize number string from OCR output.
    Keeps only digits and decimal points.
    """
    # Remove all non-digit and non-dot characters
    cleaned = re.sub(r"[^\d.]", "", text)
    # Remove leading/trailing dots
    cleaned = cleaned.strip(".")
    # Try to normalize: "5.0" -> "5", "30.0" -> "30"
    if cleaned:
        try:
            val = float(cleaned)
            if val == int(val):
                cleaned = str(int(val))
            else:
                cleaned = str(val)
        except ValueError:
            pass
    return cleaned


def _edit_distance(a: str, b: str) -> int:
    """Standard Levenshtein edit distance (DP, O(len(a)*len(b)))."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (0 if ca == cb else 1),
            ))
        previous = current
    return previous[-1]


def compute_ocr_accuracy(
    data_dir: str,
    use_mask: bool = True,
    padding: int = 10,
    lang: str = "en",
    shard_id: int = 0,
    num_shards: int = 1,
) -> dict:
    """
    Compute OCR recognition accuracy on inpainted result images.

    Args:
        data_dir: Root folder containing subfolders:
                  - inpaint_pics/  (inpainted result images, filenames: idx_num.ext)
                  - mask_pics/     (mask images, used when use_mask=True)
        use_mask: Whether to use masks for cropping. If True and mask_pics/
                  exists, the mask bounding box region (with padding) is
                  cropped before OCR. Default True.
        padding: Padding pixels around the mask bounding box. Default 10.
        lang: OCR language. Default "en" (numbers are language-independent,
              but "en" works well for digit recognition).

    Returns:
        dict with keys:
            - "accuracy": overall exact-match accuracy (0~1).
            - "total": total number of evaluated images.
            - "correct": number of correctly recognized images.
            - "mean_confidence_correct": mean OCR confidence for correct cases.
            - "mean_confidence_incorrect": mean OCR confidence for incorrect cases.
            - "confidence_gap": difference between correct and incorrect confidence.
            - "per_image": list of dicts with per-image details:
                {filename, gt, ocr_raw, ocr_normalized, confidence, is_correct}
    """
    from paddleocr import PaddleOCR

    result_dir = os.path.join(data_dir, "inpaint_pics")
    mask_dir = os.path.join(data_dir, "mask_pics") if use_mask else None
    if mask_dir and not os.path.isdir(mask_dir):
        print("[OCR] Warning: mask_pics/ not found, running OCR on full images.")
        mask_dir = None

    import paddle
    device = "gpu" if paddle.device.is_compiled_with_cuda() else "cpu"
    # enable_mkldnn=False: paddlepaddle 3.3.x CPU 版 oneDNN + PIR 有 bug
    # (ConvertPirAttribute2RuntimeAttribute not support ArrayAttribute<DoubleAttribute>)
    ocr_engine = PaddleOCR(lang=lang, use_doc_orientation_classify=False,
                           use_doc_unwarping=False, device=device,
                           enable_mkldnn=False)

    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
    result_paths = sorted([
        os.path.join(result_dir, f)
        for f in os.listdir(result_dir)
        if os.path.splitext(f)[1].lower() in extensions
    ])

    if num_shards > 1:
        result_paths = [p for i, p in enumerate(result_paths) if i % num_shards == shard_id]
        print(f"[OCR] Shard {shard_id}/{num_shards}: {len(result_paths)} images")

    if not result_paths:
        raise FileNotFoundError(f"No images found in {result_dir}")

    per_image = []
    correct_confidences = []
    incorrect_confidences = []

    for result_path in result_paths:
        fname = os.path.basename(result_path)
        name_no_ext = os.path.splitext(fname)[0]

        # Parse ground truth from filename
        gt_str = _parse_gt_from_filename(fname)
        if gt_str is None:
            print(f"[OCR] Warning: cannot parse GT from filename '{fname}', skipping.")
            continue

        # Load result image
        img = Image.open(result_path).convert("RGB")
        img_np = np.asarray(img)

        # Crop by mask if provided
        if mask_dir is not None:
            mask_path = os.path.join(mask_dir, fname)
            if not os.path.exists(mask_path):
                candidates = glob.glob(os.path.join(mask_dir, name_no_ext + ".*"))
                candidates = [c for c in candidates
                              if os.path.splitext(c)[1].lower() in extensions]
                mask_path = candidates[0] if candidates else None
            if mask_path is not None:
                mask = _load_mask(mask_path, img_np.shape[:2])
                img_np = _crop_by_mask(img_np, mask, padding=padding)
            else:
                print(f"[OCR] Warning: no matching mask for {fname}, using full image.")

        # Run OCR (PaddleOCR 3.x uses predict())
        ocr_results = ocr_engine.predict(img_np)

        # Digit-only protocol: keep purely numeric tokens from every text line.
        # A detection box may contain space-separated numbers -> per-token extract.
        digit_tokens = []
        all_confs = []
        if ocr_results:
            for res in ocr_results:
                texts = res.get("rec_texts", [])
                scores = res.get("rec_scores", [])
                for text, score in zip(texts, scores):
                    for tok in text.split():
                        d = _normalize_number(tok)
                        if d:
                            digit_tokens.append(d)
                            all_confs.append(score)

        raw_text = " ".join(digit_tokens) if digit_tokens else ""
        mean_conf = float(np.mean(all_confs)) if all_confs else 0.0

        gt_normalized = _normalize_number(gt_str)

        # Exact match: GT appears among the numeric tokens (match-any)
        is_correct = gt_normalized in digit_tokens

        # Char-level metrics on the numeric token closest to GT
        if digit_tokens:
            best = min(digit_tokens, key=lambda d: _edit_distance(d, gt_normalized))
        else:
            best = ""
        normalized = best
        ed = _edit_distance(normalized, gt_normalized)
        len_pred = len(normalized)
        len_gt = len(gt_normalized)
        ned = 1.0 - ed / max(len_pred, len_gt, 1)
        char_acc = max(0.0, 1.0 - ed / max(len_gt, 1))

        record = {
            "filename": fname,
            "gt": gt_str,
            "ocr_raw": raw_text,
            "ocr_normalized": normalized,
            "confidence": round(mean_conf, 4),
            "is_correct": is_correct,
            "edit_distance": ed,
            "ned": round(ned, 4),
            "char_acc": round(char_acc, 4),
        }
        per_image.append(record)
        if len(per_image) % 10 == 0:
            print(f"[OCR] progress: {len(per_image)} images", flush=True)

        if is_correct:
            correct_confidences.append(mean_conf)
        else:
            incorrect_confidences.append(mean_conf)

    total = len(per_image)
    correct = sum(1 for r in per_image if r["is_correct"])
    accuracy = correct / total if total > 0 else 0.0

    mean_conf_correct = float(np.mean(correct_confidences)) if correct_confidences else None
    mean_conf_incorrect = float(np.mean(incorrect_confidences)) if incorrect_confidences else None

    if mean_conf_correct is not None and mean_conf_incorrect is not None:
        conf_gap = mean_conf_correct - mean_conf_incorrect
    else:
        conf_gap = None

    mean_ned = float(np.mean([r["ned"] for r in per_image])) if per_image else 0.0
    mean_char_acc = float(np.mean([r["char_acc"] for r in per_image])) if per_image else 0.0

    return {
        "accuracy": round(accuracy, 4),
        "char_acc": round(mean_char_acc, 4),
        "ned": round(mean_ned, 4),
        "total": total,
        "correct": correct,
        "incorrect": total - correct,
        "mean_confidence_correct": round(mean_conf_correct, 4) if mean_conf_correct is not None else None,
        "mean_confidence_incorrect": round(mean_conf_incorrect, 4) if mean_conf_incorrect is not None else None,
        "confidence_gap": round(conf_gap, 4) if conf_gap is not None else None,
        "per_image": per_image,
    }


def print_report(result: dict):
    """Print a formatted evaluation report."""
    print("=" * 60)
    print("  OCR Recognition Accuracy Report")
    print("=" * 60)
    print(f"  Total images:     {result['total']}")
    print(f"  Correct:          {result['correct']}")
    print(f"  Incorrect:        {result['incorrect']}")
    print(f"  Accuracy:         {result['accuracy'] * 100:.2f}%")
    print(f"  Char Accuracy:    {result['char_acc'] * 100:.2f}%")
    print(f"  NED:              {result['ned']:.4f}")
    print("-" * 60)

    if result["mean_confidence_correct"] is not None:
        print(f"  Mean confidence (correct):   {result['mean_confidence_correct']:.4f}")
    if result["mean_confidence_incorrect"] is not None:
        print(f"  Mean confidence (incorrect): {result['mean_confidence_incorrect']:.4f}")
    if result["confidence_gap"] is not None:
        print(f"  Confidence gap (corr - incorr): {result['confidence_gap']:.4f}")
    print("-" * 60)

    # Show incorrect cases
    incorrect_cases = [r for r in result["per_image"] if not r["is_correct"]]
    if incorrect_cases:
        print(f"\n  Incorrect cases ({len(incorrect_cases)}):")
        for r in incorrect_cases:
            print(f"    {r['filename']}: GT='{r['gt']}', OCR='{r['ocr_raw']}' "
                  f"(normalized='{r['ocr_normalized']}'), conf={r['confidence']:.4f}")
    else:
        print("\n  All predictions are correct!")
    print("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compute OCR accuracy for inpainting evaluation.")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Root folder with inpaint_pics/, mask_pics/ subfolders.")
    parser.add_argument("--no_mask", action="store_true", help="Disable mask-based cropping.")
    parser.add_argument("--padding", type=int, default=10,
                        help="Padding around mask bounding box (default: 10).")
    parser.add_argument("--lang", type=str, default="en",
                        help="OCR language (default: en).")
    parser.add_argument("--save_json", type=str, default=None,
                        help="Save full results to a JSON file.")
    parser.add_argument("--shard_id", type=int, default=0,
                        help="Shard index for multi-GPU parallel runs.")
    parser.add_argument("--num_shards", type=int, default=1,
                        help="Total number of shards.")
    args = parser.parse_args()

    result = compute_ocr_accuracy(args.data_dir, use_mask=not args.no_mask,
                                  padding=args.padding, lang=args.lang,
                                  shard_id=args.shard_id, num_shards=args.num_shards)
    print_report(result)

    if args.save_json:
        import json
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to {args.save_json}")
