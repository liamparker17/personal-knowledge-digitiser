"""
Personal Knowledge Digitiser
=============================
Extracts structured text and layout information from local images
(business cards, menus, handwritten notes) using Azure AI Vision OCR.

Output is structured JSON preserving the document hierarchy:
  image → blocks → lines → { text, polygon, words[] with confidence }

Usage:
  python digitiser.py <image_or_folder> [--output-dir results] [--recursive] [--verbose]

Requires:
  pip install azure-ai-vision-imageanalysis python-dotenv
  A .env file with AZURE_VISION_ENDPOINT and AZURE_VISION_KEY
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from azure.ai.vision.imageanalysis import ImageAnalysisClient
from azure.ai.vision.imageanalysis.models import VisualFeatures
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import HttpResponseError

# ---------------------------------------------------------------------------
# Custom exceptions — raised instead of sys.exit() so callers can catch them
# ---------------------------------------------------------------------------

class ConfigError(Exception):
    """Raised when Azure credentials are missing or invalid."""


class ValidationError(Exception):
    """Raised when no valid images are found to process."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_FILE_SIZE_MB = 4
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

# Magic bytes for verifying actual file content matches the extension.
MAGIC_BYTES = {
    "jpeg": b"\xff\xd8\xff",
    "png": b"\x89PNG",
}

# Rate-limit: minimum seconds between API calls.
REQUEST_DELAY_SECONDS = 1.0

# Retry settings for transient API errors (429 / 503).
MAX_RETRIES = 3
INITIAL_BACKOFF_SECONDS = 2.0

# Words below this confidence are flagged as uncertain.
LOW_CONFIDENCE_THRESHOLD = 0.7

logger = logging.getLogger("digitiser")


def load_config() -> tuple[str, str]:
    """Load Azure credentials from environment / .env file.

    Raises ConfigError instead of calling sys.exit() so the function is
    testable and reusable as a library.
    """
    load_dotenv()
    endpoint = os.getenv("AZURE_VISION_ENDPOINT")
    key = os.getenv("AZURE_VISION_KEY")
    if not endpoint or not key:
        raise ConfigError(
            "Set AZURE_VISION_ENDPOINT and AZURE_VISION_KEY in your "
            "environment or in a .env file."
        )
    return endpoint, key


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _check_magic_bytes(path: Path) -> str | None:
    """Verify the file's magic bytes match its declared extension.

    Returns an error string on mismatch, None on success.
    """
    ext = path.suffix.lower()
    if ext in {".jpg", ".jpeg"}:
        expected = MAGIC_BYTES["jpeg"]
    elif ext == ".png":
        expected = MAGIC_BYTES["png"]
    else:
        return None  # unknown extension — skip magic check

    try:
        with open(path, "rb") as f:
            header = f.read(len(expected))
    except OSError as exc:
        return f"Cannot read file header: {exc}"

    if header != expected:
        return (
            f"File header does not match {ext} format (possible rename or corruption): {path}"
        )
    return None


def validate_image(path: Path) -> str | None:
    """Return an error message if the file is not a valid image, else None."""
    if not path.is_file():
        return f"Not a file: {path}"
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return f"Unsupported type '{path.suffix}' (need JPEG/PNG): {path}"
    size = path.stat().st_size
    if size == 0:
        return f"File is empty: {path}"
    if size > MAX_FILE_SIZE_BYTES:
        return f"File too large ({size / 1024 / 1024:.1f} MB > {MAX_FILE_SIZE_MB} MB): {path}"

    # Verify magic bytes to catch renamed or corrupted files before wasting
    # an API call.
    magic_err = _check_magic_bytes(path)
    if magic_err:
        return magic_err

    return None


def collect_images(target: Path, recursive: bool = False) -> list[Path]:
    """Collect valid image paths from a file or folder.

    Raises ValidationError instead of calling sys.exit().
    """
    if target.is_file():
        candidates = [target]
    elif target.is_dir():
        glob_fn = target.rglob if recursive else target.iterdir
        candidates = sorted(
            p for p in glob_fn("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not candidates:
            raise ValidationError(f"No JPEG/PNG images found in {target}")
    else:
        raise ValidationError(f"Path does not exist: {target}")

    valid = []
    for img in candidates:
        err = validate_image(img)
        if err:
            logger.warning("[SKIP] %s", err)
        else:
            valid.append(img)

    if not valid:
        raise ValidationError("No valid images to process.")
    return valid


# ---------------------------------------------------------------------------
# OCR extraction — preserving document layout
# ---------------------------------------------------------------------------

def _call_with_retry(client: ImageAnalysisClient, image_data: bytes) -> object:
    """Call the Azure Vision API with exponential backoff on transient errors.

    Retries on HTTP 429 (rate limit) and 503 (service unavailable).
    Raises immediately on permanent errors (401, 400, etc.).
    """
    backoff = INITIAL_BACKOFF_SECONDS
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return client.analyze(
                image_data=image_data,
                visual_features=[VisualFeatures.READ],
            )
        except HttpResponseError as exc:
            retryable = exc.status_code in (429, 503)
            if not retryable or attempt == MAX_RETRIES:
                raise

            # Respect the Retry-After header if the server provides one.
            retry_after = None
            if exc.response and exc.response.headers:
                retry_after_str = exc.response.headers.get("Retry-After")
                if retry_after_str:
                    try:
                        retry_after = float(retry_after_str)
                    except ValueError:
                        pass

            wait = retry_after if retry_after else backoff
            logger.info(
                "Retryable %s on attempt %d/%d — waiting %.1fs",
                exc.status_code, attempt, MAX_RETRIES, wait,
            )
            time.sleep(wait)
            backoff *= 2  # exponential backoff

    # Should not reach here, but satisfy the type checker.
    raise RuntimeError("Exceeded max retries")


def analyse_image(client: ImageAnalysisClient, image_path: Path) -> dict:
    """
    Send an image to Azure AI Vision and return structured OCR results.

    Azure's Read result is organised as:
        ReadResult → blocks[] → lines[] → words[]

    Each line has a bounding polygon (list of Point objects with x, y)
    that describes where the text sits on the page.  By preserving the
    block → line hierarchy *and* the polygon coordinates we retain enough
    information to reconstruct the original spatial layout later (e.g.
    for overlaying text on the image or building a searchable map).

    Word-level confidence scores are included so downstream consumers
    can flag or discard uncertain readings (common with handwriting).
    """
    with open(image_path, "rb") as f:
        image_data = f.read()

    result = _call_with_retry(client, image_data)

    # Free the raw bytes now that the API call is done.
    del image_data

    if result.read is None or not result.read.blocks:
        return {"image": image_path.name, "blocks": [], "text_summary": ""}

    blocks_out = []
    all_text_lines: list[str] = []
    low_confidence_words: list[str] = []

    for block in result.read.blocks:
        lines_out = []
        for line in block.lines:
            # Each polygon point is an object with .x and .y attributes.
            # Convert to a plain list of [x, y] pairs for JSON output.
            polygon = [[pt.x, pt.y] for pt in line.bounding_polygon]

            # Capture per-word confidence so callers can gauge OCR quality.
            words_out = []
            for word in line.words:
                words_out.append({
                    "text": word.text,
                    "confidence": round(word.confidence, 4),
                })
                if word.confidence < LOW_CONFIDENCE_THRESHOLD:
                    low_confidence_words.append(word.text)

            lines_out.append({
                "text": line.text,
                "polygon": polygon,
                "words": words_out,
            })
            all_text_lines.append(line.text)

        blocks_out.append({"lines": lines_out})

    result_dict = {
        "image": image_path.name,
        "blocks": blocks_out,
        "text_summary": "\n".join(all_text_lines),
    }

    if low_confidence_words:
        result_dict["low_confidence_words"] = low_confidence_words
        logger.info(
            "%s: %d word(s) below %.0f%% confidence: %s",
            image_path.name, len(low_confidence_words),
            LOW_CONFIDENCE_THRESHOLD * 100,
            ", ".join(low_confidence_words[:10]),
        )

    return result_dict


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def _safe_stem(image_name: str) -> str:
    """Produce a collision-resistant output filename stem.

    Replaces the dot before the extension with an underscore so that
    'card.jpg' → 'card_jpg' and 'card.png' → 'card_png', avoiding
    overwrites when two source files share the same stem.
    """
    p = Path(image_name)
    return f"{p.stem}_{p.suffix.lstrip('.')}"


def save_result(result: dict, output_dir: Path) -> Path:
    """Write a single image's result to a JSON file and return the path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_name = _safe_stem(result["image"])
    out_path = output_dir / f"{safe_name}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return out_path


def print_summary(result: dict) -> None:
    """Print a short summary of detected text for quick verification."""
    name = result["image"]
    blocks = result["blocks"]
    line_count = sum(len(b["lines"]) for b in blocks)
    print(f"\n  {name}: {len(blocks)} block(s), {line_count} line(s)")

    summary = result.get("text_summary", "")
    if summary:
        for line in summary.split("\n"):
            print(f"    | {line}")
    else:
        print("    (no text detected)")

    low = result.get("low_confidence_words")
    if low:
        print(f"    ⚠ {len(low)} low-confidence word(s): {', '.join(low[:10])}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(target: Path, output_dir: Path, recursive: bool = False) -> list[dict]:
    """Core pipeline — usable programmatically without argparse.

    Returns the list of result dicts. Raises ConfigError or ValidationError
    on setup problems.
    """
    endpoint, key = load_config()
    client = ImageAnalysisClient(
        endpoint=endpoint,
        credential=AzureKeyCredential(key),
    )

    images = collect_images(target, recursive=recursive)
    total = len(images)
    print(f"Processing {total} image(s)...\n")

    results: list[dict] = []
    for idx, img in enumerate(images, start=1):
        print(f"  [{idx}/{total}] Analysing {img.name} ...", end="", flush=True)
        try:
            result = analyse_image(client, img)
            results.append(result)

            out_path = save_result(result, output_dir)
            print(f" saved → {out_path}")
            print_summary(result)

        except HttpResponseError as exc:
            # Permanent API error (auth, bad request, quota, etc.).
            logger.error("Azure API error for %s: %s (HTTP %s)", img.name, exc.message, exc.status_code)
            print(f" API ERROR ({exc.status_code}): {exc.message}")
        except OSError as exc:
            # File I/O error (permissions, disk full, etc.).
            logger.error("I/O error for %s: %s", img.name, exc)
            print(f" I/O ERROR: {exc}")

        # Throttle requests to stay within Azure rate limits.
        if idx < total:
            time.sleep(REQUEST_DELAY_SECONDS)

    # Write combined output.
    if results:
        output_dir.mkdir(parents=True, exist_ok=True)
        combined_path = output_dir / "_all_results.json"
        with open(combined_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nCombined JSON → {combined_path}")

    print(f"\nDone. {len(results)}/{total} image(s) processed successfully.")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Personal Knowledge Digitiser — OCR with layout preservation"
    )
    parser.add_argument(
        "target",
        help="Path to a single image or a folder of images",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory to save JSON results (default: ./results)",
    )
    parser.add_argument(
        "--recursive", "-r",
        action="store_true",
        help="Scan subfolders recursively for images",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose/debug logging",
    )
    args = parser.parse_args()

    # --- logging ---
    level = logging.DEBUG if args.verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    target = Path(args.target).resolve()
    output_dir = Path(args.output_dir).resolve()

    try:
        run(target, output_dir, recursive=args.recursive)
    except (ConfigError, ValidationError) as exc:
        logger.error(str(exc))
        sys.exit(f"Error: {exc}")


if __name__ == "__main__":
    main()
