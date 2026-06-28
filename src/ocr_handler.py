from __future__ import annotations

import gc
import math
import os
import re
import tempfile
import threading
import time
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Any

import easyocr
from PIL import Image, ImageEnhance, ImageFilter, ImageOps, UnidentifiedImageError

from src.language_detector import detect_language_preview
from src.script_detector import analyze_script


MAX_IMAGE_SIZE_MB = 12
MAX_DETECTION_CHARS = 30000
PREVIEW_CHARS = 1800
MAX_CACHED_READERS = int(os.getenv("LINGUALENS_MAX_CACHED_OCR_READERS", "3"))
MAX_TROCR_REGIONS = int(os.getenv("LINGUALENS_MAX_TROCR_REGIONS", "8"))
TROCR_BATCH_SIZE = int(os.getenv("LINGUALENS_TROCR_BATCH_SIZE", "4"))
FAST_IMAGE_TARGET_EDGE = int(os.getenv("LINGUALENS_IMAGE_TARGET_EDGE", "900"))
FAST_IMAGE_MAX_EDGE = int(os.getenv("LINGUALENS_IMAGE_MAX_EDGE", "1400"))
OCR_BATCH_SIZE = int(os.getenv("LINGUALENS_OCR_BATCH_SIZE", "1"))
HANDWRITING_PROFILE = "English Handwriting (Slower)"
HANDWRITING_CONFIDENCE_ADVANTAGE = 0.15
WEAK_PRINTED_OCR_CONFIDENCE = 0.40
STRONG_HANDWRITING_CONFIDENCE = 0.52

MIN_OCR_CONFIDENCE = 0.14
MIN_MEANINGFUL_CHARACTERS = 3
MIN_DISTINCTIVE_SCRIPT_CHARACTERS = 4

ENABLE_HANDWRITING_FALLBACK = os.getenv(
    "LINGUALENS_ENABLE_HANDWRITING",
    "1",
).strip().lower() not in {"0", "false", "no", "off"}

TROCR_MODEL_ID = os.getenv(
    "LINGUALENS_TROCR_MODEL",
    "microsoft/trocr-small-handwritten",
).strip() or "microsoft/trocr-small-handwritten"


SUPPORTED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
}

OCR_PROFILES: dict[str, list[str]] = {
    "English / General Latin": ["en"],
    "French": ["fr", "en"],
    "Spanish": ["es", "en"],
    "German": ["de", "en"],
    "Italian": ["it", "en"],
    "Portuguese": ["pt", "en"],
    "Dutch": ["nl", "en"],
    "Polish": ["pl", "en"],
    "Turkish": ["tr", "en"],
    "Vietnamese": ["vi", "en"],
    "Arabic": ["ar", "en"],
    "Urdu": ["ur", "en"],
    "Persian": ["fa", "en"],
    "Hindi": ["hi", "en"],
    "Russian": ["ru", "en"],
    "Bulgarian": ["bg", "en"],
    "Chinese": ["ch_sim", "en"],
    "Japanese": ["ja", "en"],
    "Korean": ["ko", "en"],
    "Thai": ["th", "en"],
}

# Automatic mode deliberately uses more than one reader for script families in
# which OCR ambiguity is common. The final selector compares script validity,
# OCR quality and cross-profile agreement rather than raw confidence alone.
AUTOMATIC_PROFILES = [
    # Bounded automatic mode uses one EasyOCR reader only. The Simplified
    # Chinese reader also includes English recognition, so it can distinguish
    # the two most common scripts without loading eight independent readers.
    # Other scripts remain available through the explicit profile selector.
    "Chinese",
]

OCR_PROFILE_CHOICES = ["Automatic", *OCR_PROFILES.keys(), HANDWRITING_PROFILE]

PROFILE_SCRIPTS: dict[str, set[str]] = {
    "English / General Latin": {"Latin"},
    "French": {"Latin"},
    "Spanish": {"Latin"},
    "German": {"Latin"},
    "Italian": {"Latin"},
    "Portuguese": {"Latin"},
    "Dutch": {"Latin"},
    "Polish": {"Latin"},
    "Turkish": {"Latin"},
    "Vietnamese": {"Latin"},
    "Arabic": {"Arabic"},
    "Urdu": {"Arabic"},
    "Persian": {"Arabic"},
    "Hindi": {"Devanagari"},
    "Russian": {"Cyrillic"},
    "Bulgarian": {"Cyrillic"},
    "Chinese": {"Chinese"},
    "Japanese": {"Japanese", "Chinese"},
    "Korean": {"Korean"},
    "Thai": {"Thai"},
}

DISTINCTIVE_SCRIPTS = {
    "Arabic",
    "Cyrillic",
    "Devanagari",
    "Bengali",
    "Gurmukhi",
    "Gujarati",
    "Tamil",
    "Telugu",
    "Kannada",
    "Malayalam",
    "Thai",
    "Greek",
    "Hebrew",
    "Armenian",
    "Georgian",
    "Chinese",
    "Japanese",
    "Korean",
}

_READERS: OrderedDict[str, Any] = OrderedDict()
_READER_LOCK = threading.Lock()
_OCR_LOCK = threading.Lock()

_TROCR_PROCESSOR: Any | None = None
_TROCR_MODEL: Any | None = None
_TROCR_ERROR: str = ""
_TROCR_LOCK = threading.Lock()


def normalize_image_path(image_path: Any) -> str:
    if image_path is None:
        return ""
    if isinstance(image_path, Path):
        return str(image_path)
    if isinstance(image_path, dict):
        return str(image_path.get("path") or image_path.get("name") or "")
    if hasattr(image_path, "name"):
        return str(image_path.name)
    return str(image_path)


def get_image_extension(image_path: str) -> str:
    return os.path.splitext(image_path)[1].lower()


def validate_image(image_path: Any) -> tuple[bool, str, str]:
    path = normalize_image_path(image_path)

    if not path:
        return False, "Please upload, paste, or capture an image first.", ""
    if not os.path.exists(path):
        return False, "The uploaded image could not be found.", ""

    extension = get_image_extension(path)
    if extension not in SUPPORTED_EXTENSIONS:
        return (
            False,
            "Supported image formats are PNG, JPG, JPEG, WEBP, BMP, TIF and TIFF.",
            "",
        )

    image_size_mb = os.path.getsize(path) / (1024 * 1024)
    if image_size_mb <= 0:
        return False, "The uploaded image is empty.", ""
    if image_size_mb > MAX_IMAGE_SIZE_MB:
        return (
            False,
            f"Image is too large. Maximum allowed size is {MAX_IMAGE_SIZE_MB} MB.",
            "",
        )

    try:
        with Image.open(path) as image:
            image.verify()
    except (UnidentifiedImageError, OSError):
        return False, "The uploaded file is not a readable image.", ""

    return True, "", path


def _normalise_pil_image(source: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(source)

    if image.mode in {"RGBA", "LA"}:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        background.alpha_composite(rgba)
        image = background.convert("RGB")
    else:
        image = image.convert("RGB")

    # OCR engines are substantially more reliable on dark text over a light
    # background. Detect dark-theme screenshots cheaply and invert only when
    # most pixels are dark. The supplied Chinese sample has a dark-pixel ratio
    # above 0.90, so this turns its white glyphs into normal black-on-white text.
    grayscale_probe = ImageOps.grayscale(image)
    histogram = grayscale_probe.histogram()
    total_pixels = max(sum(histogram), 1)
    dark_ratio = sum(histogram[:128]) / total_pixels
    mean_brightness = sum(i * count for i, count in enumerate(histogram)) / total_pixels
    if dark_ratio >= 0.68 and mean_brightness < 110:
        image = ImageOps.invert(image)

    largest = max(image.size)
    target = max(700, FAST_IMAGE_TARGET_EDGE)
    maximum = max(target, FAST_IMAGE_MAX_EDGE)

    # The earlier implementation enlarged every small image to 1600 px and
    # allowed 3600 px inputs. On CPU this made CRAFT/EasyOCR unnecessarily
    # expensive. A 900-1100 px long edge is normally enough for language ID.
    if largest < target:
        scale = target / max(largest, 1)
        image = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
            Image.Resampling.LANCZOS,
        )
    elif largest > maximum:
        scale = maximum / largest
        image = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
            Image.Resampling.LANCZOS,
        )

    return image


def _save_temp_image(image: Image.Image, suffix: str = ".png") -> str:
    handle = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    path = handle.name
    handle.close()
    image.save(path, format="PNG", optimize=True)
    return path


def prepare_image_variants(image_path: Any) -> dict[str, str]:
    """Create complementary OCR views and return temporary file paths."""
    path = normalize_image_path(image_path)

    with Image.open(path) as source:
        base = _normalise_pil_image(source)

    enhanced = ImageOps.autocontrast(base, cutoff=1)
    enhanced = ImageEnhance.Sharpness(enhanced).enhance(1.35)
    enhanced = ImageEnhance.Contrast(enhanced).enhance(1.12)

    gray = ImageOps.grayscale(base)
    gray = ImageOps.autocontrast(gray, cutoff=1)
    gray = ImageEnhance.Contrast(gray).enhance(1.35)
    gray = gray.filter(ImageFilter.UnsharpMask(radius=1.2, percent=150, threshold=3))

    # The threshold variant is useful for faint scans and handwriting. The
    # adaptive-looking threshold is based on the image's own mean brightness.
    histogram = gray.histogram()
    pixel_count = max(sum(histogram), 1)
    mean_value = sum(index * count for index, count in enumerate(histogram)) / pixel_count
    threshold = int(max(105, min(205, mean_value * 0.90)))
    binary = gray.point(lambda value: 255 if value > threshold else 0, mode="1").convert("L")

    return {
        "enhanced": _save_temp_image(enhanced),
        "grayscale": _save_temp_image(gray),
        "threshold": _save_temp_image(binary),
    }


def prepare_image(image_path: Any) -> str:
    """Backward-compatible helper that returns the primary enhanced image."""
    variants = prepare_image_variants(image_path)
    primary = variants.pop("enhanced")
    for path in variants.values():
        try:
            os.remove(path)
        except OSError:
            pass
    return primary


def cleanup_paths(paths: Any) -> None:
    if isinstance(paths, dict):
        values = paths.values()
    elif isinstance(paths, (list, tuple, set)):
        values = paths
    else:
        values = [paths]

    for value in values:
        path = str(value or "")
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass


def get_reader(profile_name: str) -> Any:
    if profile_name not in OCR_PROFILES:
        raise ValueError(f"Unknown OCR profile: {profile_name}")

    with _READER_LOCK:
        if profile_name in _READERS:
            reader = _READERS.pop(profile_name)
            _READERS[profile_name] = reader
            return reader

        reader = easyocr.Reader(
            OCR_PROFILES[profile_name],
            gpu=False,
            verbose=False,
        )
        _READERS[profile_name] = reader

        while len(_READERS) > MAX_CACHED_READERS:
            _READERS.popitem(last=False)
            gc.collect()

        return reader


def meaningful_character_count(text: str) -> int:
    return sum(character.isalpha() or character.isdigit() for character in str(text or ""))


def _visible_character_count(text: str) -> int:
    return sum(not character.isspace() for character in str(text or ""))


def _repetition_ratio(text: str) -> float:
    compact = [character for character in str(text or "") if character.isalnum()]
    if len(compact) < 5:
        return 0.0

    repeated = sum(
        compact[index] == compact[index - 1] == compact[index - 2]
        for index in range(2, len(compact))
    )
    return repeated / len(compact)


def _text_quality(text: str) -> float:
    text = str(text or "").strip()
    if not text:
        return 0.0

    visible = _visible_character_count(text)
    meaningful = meaningful_character_count(text)
    if visible == 0:
        return 0.0

    meaningful_ratio = meaningful / visible
    control_or_symbol = sum(
        not character.isalnum()
        and not character.isspace()
        and character not in ".,;:!?()[]{}'\"-_/،۔؟"
        for character in text
    )
    symbol_ratio = control_or_symbol / visible
    repetition = _repetition_ratio(text)

    quality = meaningful_ratio
    quality -= min(symbol_ratio * 0.75, 0.35)
    quality -= min(repetition * 1.8, 0.35)

    if meaningful < MIN_MEANINGFUL_CHARACTERS:
        quality *= 0.35

    return max(0.0, min(quality, 1.0))


def sort_ocr_results(results: list) -> list:
    def position(result: Any) -> tuple[float, float]:
        box = result[0]
        minimum_y = min(float(point[1]) for point in box)
        minimum_x = min(float(point[0]) for point in box)
        return minimum_y, minimum_x

    return sorted(results, key=position)


def calculate_weighted_confidence(results: list) -> float:
    total_weight = 0
    weighted_total = 0.0

    for result in results:
        text = str(result[1]).strip()
        confidence = float(result[2])
        weight = max(meaningful_character_count(text), 1)
        total_weight += weight
        weighted_total += confidence * weight

    return weighted_total / total_weight if total_weight else 0.0


def _ocr_options(variant_name: str) -> dict[str, Any]:
    # Greedy decoding is much faster than beam search and is sufficient because
    # LinguaLens needs script/language evidence, not publication-grade OCR.
    common = {
        "detail": 1,
        "paragraph": False,
        "decoder": "greedy",
        "beamWidth": 1,
        "batch_size": max(1, OCR_BATCH_SIZE),
        "workers": 0,
        "text_threshold": 0.55,
        "low_text": 0.30,
        "link_threshold": 0.40,
        "contrast_ths": 0.10,
        "adjust_contrast": 0.60,
        "canvas_size": 1280,
        "mag_ratio": 1.0,
    }

    if variant_name == "threshold":
        common.update(
            {
                "text_threshold": 0.45,
                "low_text": 0.22,
                "link_threshold": 0.34,
                "adjust_contrast": 0.50,
            }
        )

    return common


def _profile_script_match(profile_name: str, script_analysis: dict[str, Any]) -> tuple[float, int]:
    expected = PROFILE_SCRIPTS.get(profile_name, set())
    counts = dict(script_analysis.get("counts", {}))
    total = int(script_analysis.get("total_script_characters", 0) or 0)
    expected_count = sum(int(counts.get(script, 0)) for script in expected)
    ratio = expected_count / total if total else 0.0
    return ratio, expected_count


def _candidate_score(
    *,
    profile_name: str,
    text: str,
    confidence: float,
    script_analysis: dict[str, Any],
    segment_count: int,
    box_coverage: float = 0.0,
) -> tuple[float, dict[str, float]]:
    primary_script = str(script_analysis.get("primary") or "Unknown")
    primary_ratio = float(script_analysis.get("ratios", {}).get(primary_script, 0.0) or 0.0)
    expected_ratio, expected_count = _profile_script_match(profile_name, script_analysis)
    expected_scripts = PROFILE_SCRIPTS.get(profile_name, set())
    quality = _text_quality(text)
    meaningful = meaningful_character_count(text)

    script_match = 1.0 if primary_script in expected_scripts else expected_ratio
    length_strength = min(math.log1p(max(meaningful, 0)) / math.log(81), 1.0)
    segment_strength = min(segment_count / 8.0, 1.0)
    coverage_strength = min(max(box_coverage, 0.0) / 0.35, 1.0)

    score = (
        confidence * 0.38
        + script_match * 0.34
        + quality * 0.13
        + length_strength * 0.07
        + segment_strength * 0.04
        + coverage_strength * 0.04
    )

    if primary_script in DISTINCTIVE_SCRIPTS and expected_count >= MIN_DISTINCTIVE_SCRIPT_CHARACTERS:
        score += 0.20 * min(primary_ratio / 0.70, 1.0)

    if primary_script not in expected_scripts and primary_ratio >= 0.55:
        score -= 0.42

    if meaningful < MIN_MEANINGFUL_CHARACTERS:
        score -= 0.25

    if _repetition_ratio(text) > 0.18:
        score -= 0.18

    components = {
        "script_match": script_match,
        "expected_script_ratio": expected_ratio,
        "expected_script_characters": float(expected_count),
        "text_quality": quality,
        "meaningful_characters": float(meaningful),
        "primary_script_ratio": primary_ratio,
        "box_coverage": max(0.0, min(box_coverage, 1.0)),
    }
    return score, components


def run_ocr_profile(
    image_path: Any,
    profile_name: str,
    variant_name: str = "enhanced",
) -> dict[str, Any] | None:
    reader = get_reader(profile_name)
    normalized_path = normalize_image_path(image_path)

    with _OCR_LOCK:
        results = reader.readtext(
            normalized_path,
            **_ocr_options(variant_name),
        )

    expected_scripts = PROFILE_SCRIPTS.get(profile_name, set())
    distinctive_profile = bool(expected_scripts & DISTINCTIVE_SCRIPTS)
    minimum_segment_confidence = 0.02 if distinctive_profile else 0.06

    valid_results: list = []
    for result in results:
        if len(result) < 3:
            continue
        text = str(result[1]).strip()
        confidence = float(result[2])
        if text and confidence >= minimum_segment_confidence:
            valid_results.append(result)

    if not valid_results:
        return None

    sorted_results = sort_ocr_results(valid_results)
    extracted_text = "\n".join(
        str(result[1]).strip()
        for result in sorted_results
        if str(result[1]).strip()
    ).strip()

    if not extracted_text:
        return None

    confidence = calculate_weighted_confidence(sorted_results)
    script_analysis = analyze_script(extracted_text)

    try:
        with Image.open(normalized_path) as image:
            image_area = max(image.width * image.height, 1)
        total_box_area = 0.0
        for result in sorted_results:
            box = result[0]
            xs = [float(point[0]) for point in box]
            ys = [float(point[1]) for point in box]
            total_box_area += max(max(xs) - min(xs), 0.0) * max(max(ys) - min(ys), 0.0)
        box_coverage = min(total_box_area / image_area, 1.0)
    except Exception:
        box_coverage = 0.0

    score, components = _candidate_score(
        profile_name=profile_name,
        text=extracted_text,
        confidence=confidence,
        script_analysis=script_analysis,
        segment_count=len(sorted_results),
        box_coverage=box_coverage,
    )

    return {
        "profile": profile_name,
        "text": extracted_text,
        "confidence": confidence,
        "script": script_analysis.get("primary", "Unknown"),
        "script_analysis": script_analysis,
        "segments": len(sorted_results),
        "base_score": score,
        "score": score,
        "variant": variant_name,
        "boxes": [result[0] for result in sorted_results],
        "raw_results": sorted_results,
        "recognition_mode": "EasyOCR fast printed/general text",
        **components,
    }


def _add_script_consensus(candidates: list[dict[str, Any]]) -> None:
    """Apply script consensus once without inflating scores on repeated selection."""
    strong_scripts = Counter()

    for candidate in candidates:
        script = str(candidate.get("script") or "Unknown")
        ratio = float(candidate.get("primary_script_ratio", 0.0) or 0.0)
        meaningful = int(candidate.get("meaningful_characters", 0) or 0)
        if script != "Unknown" and ratio >= 0.50 and meaningful >= 3:
            strong_scripts[script] += 1

    for candidate in candidates:
        script = str(candidate.get("script") or "Unknown")
        count = strong_scripts.get(script, 0)
        bonus = min(max(count - 1, 0) * 0.055, 0.14)
        base_score = float(candidate.get("base_score", candidate.get("score", 0.0)) or 0.0)
        candidate["base_score"] = base_score
        candidate["script_consensus"] = count
        candidate["score"] = base_score + bonus


def _candidate_is_usable(candidate: dict[str, Any] | None) -> bool:
    if not candidate:
        return False
    meaningful = int(candidate.get("meaningful_characters", 0) or 0)
    confidence = float(candidate.get("confidence", 0.0) or 0.0)
    quality = float(candidate.get("text_quality", 0.0) or 0.0)
    return (
        meaningful >= MIN_MEANINGFUL_CHARACTERS
        and confidence >= 0.06
        and quality >= 0.25
    )


def _select_best_candidate(candidates: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    usable = [candidate for candidate in candidates if _candidate_is_usable(candidate)]
    if not usable:
        raise ValueError("OCR did not produce enough reliable characters.")

    _add_script_consensus(usable)

    distinctive = [
        candidate
        for candidate in usable
        if candidate.get("script") in DISTINCTIVE_SCRIPTS
        and int(candidate.get("expected_script_characters", 0) or 0)
        >= MIN_DISTINCTIVE_SCRIPT_CHARACTERS
        and float(candidate.get("expected_script_ratio", 0.0) or 0.0) >= 0.55
        and (
            # A blurred CJK page may have low OCR confidence but dozens of
            # correctly-scripted native characters. Native script evidence must
            # beat a tiny Latin hallucination.
            (
                int(candidate.get("expected_script_characters", 0) or 0) >= 8
                and float(candidate.get("confidence", 0.0) or 0.0) >= 0.04
            )
            or float(candidate.get("confidence", 0.0) or 0.0) >= 0.18
            or int(candidate.get("script_consensus", 0) or 0) >= 2
        )
    ]

    pool = distinctive if distinctive else usable
    ordered = sorted(pool, key=lambda item: float(item.get("score", 0.0)), reverse=True)
    winner = ordered[0]

    all_ordered = sorted(
        usable,
        key=lambda item: float(item.get("score", 0.0)),
        reverse=True,
    )
    return winner, all_ordered


def _strong_native_candidate(candidate: dict[str, Any] | None) -> bool:
    if not candidate or candidate.get("script") not in DISTINCTIVE_SCRIPTS:
        return False
    return (
        int(candidate.get("expected_script_characters", 0) or 0) >= 8
        and float(candidate.get("expected_script_ratio", 0.0) or 0.0) >= 0.60
        and float(candidate.get("text_quality", 0.0) or 0.0) >= 0.40
        and float(candidate.get("confidence", 0.0) or 0.0) >= 0.04
    )


def _strong_latin_candidate(candidate: dict[str, Any] | None) -> bool:
    if not candidate or candidate.get("script") != "Latin":
        return False
    return (
        float(candidate.get("confidence", 0.0) or 0.0) >= 0.62
        and float(candidate.get("text_quality", 0.0) or 0.0) >= 0.70
        and int(candidate.get("meaningful_characters", 0) or 0) >= 14
        and int(candidate.get("segments", 0) or 0) >= 3
    )


def _bbox_to_rectangle(box: Any, image_size: tuple[int, int], padding: int = 10) -> tuple[int, int, int, int]:
    width, height = image_size
    xs = [float(point[0]) for point in box]
    ys = [float(point[1]) for point in box]
    left = max(0, int(min(xs)) - padding)
    top = max(0, int(min(ys)) - padding)
    right = min(width, int(max(xs)) + padding)
    bottom = min(height, int(max(ys)) + padding)
    return left, top, right, bottom


def _merge_boxes_into_lines(
    boxes: list[Any],
    image_size: tuple[int, int],
) -> list[tuple[int, int, int, int]]:
    """Merge word/fragment boxes into line regions suitable for TrOCR."""
    rectangles: list[tuple[int, int, int, int]] = []
    for box in boxes:
        try:
            left, top, right, bottom = _bbox_to_rectangle(box, image_size, padding=2)
        except Exception:
            continue
        if right - left >= 10 and bottom - top >= 8:
            rectangles.append((left, top, right, bottom))

    if not rectangles:
        return []

    rectangles.sort(key=lambda rect: ((rect[1] + rect[3]) / 2.0, rect[0]))
    lines: list[dict[str, Any]] = []

    for rect in rectangles:
        left, top, right, bottom = rect
        center_y = (top + bottom) / 2.0
        height = max(bottom - top, 1)
        best_index = -1
        best_distance = float("inf")

        for index, line in enumerate(lines):
            line_top = int(line["top"])
            line_bottom = int(line["bottom"])
            line_center = (line_top + line_bottom) / 2.0
            line_height = max(line_bottom - line_top, 1)
            overlap = max(0, min(bottom, line_bottom) - max(top, line_top))
            overlap_ratio = overlap / max(min(height, line_height), 1)
            distance = abs(center_y - line_center)
            same_line = overlap_ratio >= 0.28 or distance <= 0.58 * max(height, line_height)

            if same_line and distance < best_distance:
                best_index = index
                best_distance = distance

        if best_index < 0:
            lines.append(
                {
                    "left": left,
                    "top": top,
                    "right": right,
                    "bottom": bottom,
                    "items": [rect],
                }
            )
        else:
            line = lines[best_index]
            line["left"] = min(int(line["left"]), left)
            line["top"] = min(int(line["top"]), top)
            line["right"] = max(int(line["right"]), right)
            line["bottom"] = max(int(line["bottom"]), bottom)
            line["items"].append(rect)

    width, height = image_size
    merged: list[tuple[int, int, int, int]] = []
    for line in lines:
        line_height = max(int(line["bottom"]) - int(line["top"]), 1)
        horizontal_padding = max(12, int(line_height * 0.45))
        vertical_padding = max(6, int(line_height * 0.20))
        left = max(0, int(line["left"]) - horizontal_padding)
        top = max(0, int(line["top"]) - vertical_padding)
        right = min(width, int(line["right"]) + horizontal_padding)
        bottom = min(height, int(line["bottom"]) + vertical_padding)
        if right - left >= 24 and bottom - top >= 12:
            merged.append((left, top, right, bottom))

    merged.sort(key=lambda rect: (rect[1], rect[0]))
    return merged[:MAX_TROCR_REGIONS]


def _prepare_trocr_crop(crop: Image.Image) -> Image.Image:
    """Improve a single handwriting line without destroying stroke shape."""
    gray = ImageOps.grayscale(crop)
    gray = ImageOps.autocontrast(gray, cutoff=1)
    gray = ImageEnhance.Contrast(gray).enhance(1.18)
    gray = gray.filter(ImageFilter.UnsharpMask(radius=0.8, percent=115, threshold=3))

    if gray.height < 64:
        scale = 64 / max(gray.height, 1)
        gray = gray.resize(
            (max(1, round(gray.width * scale)), 64),
            Image.Resampling.LANCZOS,
        )

    if gray.width > 1800:
        scale = 1800 / gray.width
        gray = gray.resize(
            (1800, max(1, round(gray.height * scale))),
            Image.Resampling.LANCZOS,
        )

    padded = Image.new("L", (gray.width + 24, gray.height + 16), 255)
    padded.paste(gray, (12, 8))
    return padded.convert("RGB")


def _prefer_handwriting_candidate(
    current_winner: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Prefer credible TrOCR text when printed OCR is clearly less confident."""
    if str(current_winner.get("script") or "") != "Latin":
        return current_winner

    handwriting_candidates = [
        item for item in candidates
        if bool(item.get("handwriting_fallback")) and item.get("script") == "Latin"
    ]
    printed_candidates = [
        item for item in candidates
        if not bool(item.get("handwriting_fallback"))
        and item.get("script") == "Latin"
        and item.get("profile") == "English / General Latin"
    ]
    if not handwriting_candidates or not printed_candidates:
        return current_winner

    handwriting = max(
        handwriting_candidates,
        key=lambda item: (
            float(item.get("confidence", 0.0) or 0.0),
            float(item.get("score", 0.0) or 0.0),
        ),
    )
    printed = max(
        printed_candidates,
        key=lambda item: float(item.get("score", 0.0) or 0.0),
    )

    handwriting_confidence = float(handwriting.get("confidence", 0.0) or 0.0)
    printed_confidence = float(printed.get("confidence", 0.0) or 0.0)
    handwriting_quality = float(handwriting.get("text_quality", 0.0) or 0.0)
    printed_quality = float(printed.get("text_quality", 0.0) or 0.0)
    handwriting_characters = int(handwriting.get("meaningful_characters", 0) or 0)
    printed_characters = int(printed.get("meaningful_characters", 0) or 0)
    handwriting_score = float(handwriting.get("score", 0.0) or 0.0)
    printed_score = float(printed.get("score", 0.0) or 0.0)

    enough_text = handwriting_characters >= max(12, int(printed_characters * 0.45))
    quality_is_plausible = handwriting_quality >= max(0.35, printed_quality - 0.20)
    score_is_competitive = handwriting_score >= printed_score - 0.14
    clear_confidence_advantage = (
        handwriting_confidence >= printed_confidence + HANDWRITING_CONFIDENCE_ADVANTAGE
    )
    weak_printed_strong_handwriting = (
        printed_confidence < WEAK_PRINTED_OCR_CONFIDENCE
        and handwriting_confidence >= STRONG_HANDWRITING_CONFIDENCE
    )

    if (
        enough_text
        and quality_is_plausible
        and score_is_competitive
        and (clear_confidence_advantage or weak_printed_strong_handwriting)
    ):
        handwriting["selection_override"] = "handwriting_confidence_advantage"
        handwriting["selection_reason"] = (
            "Segmented handwriting OCR was selected because its confidence was "
            "substantially higher than the printed/general OCR result."
        )
        return handwriting

    return current_winner


def _load_trocr() -> tuple[Any | None, Any | None, str]:
    global _TROCR_PROCESSOR, _TROCR_MODEL, _TROCR_ERROR

    if _TROCR_PROCESSOR is not None and _TROCR_MODEL is not None:
        return _TROCR_PROCESSOR, _TROCR_MODEL, ""
    if _TROCR_ERROR:
        return None, None, _TROCR_ERROR

    with _TROCR_LOCK:
        if _TROCR_PROCESSOR is not None and _TROCR_MODEL is not None:
            return _TROCR_PROCESSOR, _TROCR_MODEL, ""

        try:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel

            _TROCR_PROCESSOR = TrOCRProcessor.from_pretrained(TROCR_MODEL_ID)
            _TROCR_MODEL = VisionEncoderDecoderModel.from_pretrained(TROCR_MODEL_ID)
            _TROCR_MODEL.eval()
        except Exception as error:
            _TROCR_ERROR = str(error)
            return None, None, _TROCR_ERROR

    return _TROCR_PROCESSOR, _TROCR_MODEL, ""


def _trocr_confidence(generation_output: Any, batch_size: int) -> list[float]:
    try:
        import torch

        scores = list(getattr(generation_output, "scores", []) or [])
        if not scores:
            return [0.0] * batch_size

        totals = [0.0] * batch_size
        counts = [0] * batch_size
        for step_scores in scores:
            probabilities = torch.softmax(step_scores.detach().cpu(), dim=-1)
            maxima = probabilities.max(dim=-1).values.tolist()
            for index in range(min(batch_size, len(maxima))):
                totals[index] += float(maxima[index])
                counts[index] += 1

        return [
            totals[index] / counts[index] if counts[index] else 0.0
            for index in range(batch_size)
        ]
    except Exception:
        return [0.0] * batch_size


def run_handwriting_fallback(
    image_path: Any,
    boxes: list[Any] | None = None,
) -> dict[str, Any] | None:
    """Run line-segmented TrOCR for low-confidence Latin handwriting."""
    if not ENABLE_HANDWRITING_FALLBACK:
        return None

    processor, model, error = _load_trocr()
    if processor is None or model is None:
        return None

    try:
        import torch

        with Image.open(normalize_image_path(image_path)) as source:
            image = _normalise_pil_image(source)

        line_rectangles = _merge_boxes_into_lines(list(boxes or []), image.size)
        crops: list[Image.Image] = []
        for left, top, right, bottom in line_rectangles:
            crop = image.crop((left, top, right, bottom)).convert("RGB")
            if crop.width < 24 or crop.height < 12:
                continue
            crops.append(_prepare_trocr_crop(crop))

        if not crops:
            # TrOCR is a line recogniser. Only use a whole image when it already
            # looks like one line or one short text region.
            aspect = image.width / max(image.height, 1)
            if image.height <= 420 or aspect >= 2.4:
                crops = [_prepare_trocr_crop(image.convert("RGB"))]
            else:
                return None

        recognised: list[str] = []
        confidences: list[float] = []
        confidence_weights: list[int] = []

        for start in range(0, len(crops), TROCR_BATCH_SIZE):
            batch = crops[start : start + TROCR_BATCH_SIZE]
            pixel_values = processor(images=batch, return_tensors="pt").pixel_values

            with torch.inference_mode():
                generated = model.generate(
                    pixel_values,
                    max_new_tokens=96,
                    num_beams=1,
                    do_sample=False,
                    return_dict_in_generate=True,
                    output_scores=True,
                )

            texts = processor.batch_decode(
                generated.sequences,
                skip_special_tokens=True,
            )
            batch_confidences = _trocr_confidence(generated, len(batch))

            for raw_text, confidence in zip(texts, batch_confidences):
                cleaned = re.sub(r"\s+", " ", str(raw_text or "")).strip()
                meaningful = meaningful_character_count(cleaned)
                if meaningful < 2 or _text_quality(cleaned) < 0.35:
                    continue
                if recognised and cleaned.casefold() == recognised[-1].casefold():
                    continue
                recognised.append(cleaned)
                confidences.append(float(confidence))
                confidence_weights.append(max(meaningful, 1))

        text = "\n".join(recognised).strip()
        if meaningful_character_count(text) < 6:
            return None

        weighted_total = sum(
            confidence * weight
            for confidence, weight in zip(confidences, confidence_weights)
        )
        total_weight = sum(confidence_weights)
        average_confidence = weighted_total / total_weight if total_weight else 0.28

        script_analysis = analyze_script(text)
        if script_analysis.get("primary") != "Latin":
            return None

        score, components = _candidate_score(
            profile_name="English / General Latin",
            text=text,
            confidence=max(average_confidence, 0.20),
            script_analysis=script_analysis,
            segment_count=len(recognised),
            box_coverage=0.0,
        )
        score += 0.10

        return {
            "profile": "English / General Latin",
            "text": text,
            "confidence": max(average_confidence, 0.20),
            "script": "Latin",
            "script_analysis": script_analysis,
            "segments": len(recognised),
            "base_score": score,
            "score": score,
            "variant": "handwriting",
            "boxes": boxes or [],
            "raw_results": [],
            "recognition_mode": f"TrOCR segmented Latin handwriting ({TROCR_MODEL_ID})",
            "handwriting_fallback": True,
            "line_regions": len(crops),
            **components,
        }
    except Exception:
        return None

def _rerun_best_profile(
    variants: dict[str, str],
    winner: dict[str, Any],
) -> list[dict[str, Any]]:
    profile = str(winner.get("profile") or "")
    if not profile or profile not in OCR_PROFILES:
        return []

    # Only one additional pass is allowed. The old implementation reran two
    # profiles on two variants, which could add four expensive OCR calls.
    variant_name = "grayscale"
    if float(winner.get("text_quality", 0.0) or 0.0) < 0.42:
        variant_name = "threshold"

    try:
        result = run_ocr_profile(
            variants[variant_name],
            profile,
            variant_name=variant_name,
        )
        return [result] if result else []
    except Exception:
        return []


def _finalize_ocr_result(
    winner: dict[str, Any],
    ordered: list[dict[str, Any]],
    *,
    selected_profile: str,
    profiles_attempted: list[str],
    started_at: float,
) -> dict[str, Any]:
    ordered_by_score = sorted(
        ordered,
        key=lambda item: float(item.get("score", 0.0)),
        reverse=True,
    )
    ordered = [winner] + [item for item in ordered_by_score if item is not winner]
    winner = dict(winner)

    runner = ordered[1] if len(ordered) > 1 else None
    runner_score = float(runner.get("score", 0.0)) if runner else 0.0
    winner_score = float(winner.get("score", 0.0))
    selection_margin = max(winner_score - runner_score, 0.0)

    winner["selection_margin"] = selection_margin
    winner["profiles_attempted"] = profiles_attempted
    winner["processing_seconds"] = round(time.perf_counter() - started_at, 2)
    winner["candidates"] = [
        {
            "profile": item.get("profile"),
            "script": item.get("script"),
            "confidence": round(float(item.get("confidence", 0.0)) * 100.0, 2),
            "score": round(float(item.get("score", 0.0)), 4),
            "variant": item.get("variant"),
            "recognition_mode": item.get("recognition_mode"),
            "characters": int(item.get("meaningful_characters", 0) or 0),
            "selected": index == 0,
        }
        for index, item in enumerate(ordered[:6])
    ]

    automatic_unverified = (
        selected_profile == "Automatic"
        and not _strong_native_candidate(winner)
        and not _strong_latin_candidate(winner)
    )
    weak_auto_latin = automatic_unverified and winner.get("script") == "Latin"
    winner["weak_automatic_latin"] = weak_auto_latin
    winner["automatic_unverified"] = automatic_unverified

    if automatic_unverified:
        winner["quality_warning"] = (
            "Fast Automatic could not verify strong Chinese or Latin text. "
            "The result is stopped before the language models to avoid classifying OCR garbage."
        )
    elif float(winner.get("confidence", 0.0)) < MIN_OCR_CONFIDENCE:
        winner["quality_warning"] = (
            "OCR confidence is low. The language result is restricted or may be marked uncertain."
        )
    elif selection_margin < 0.025 and selected_profile == "Automatic":
        winner["quality_warning"] = (
            "The best OCR profiles were close. Review the extracted text or select a profile manually."
        )
    else:
        winner["quality_warning"] = ""

    return winner


def extract_text_from_image(
    image_path: Any,
    profile_name: str = "Automatic",
) -> dict[str, Any]:
    valid, error, path = validate_image(image_path)
    if not valid:
        raise ValueError(error)

    selected_profile = str(profile_name or "Automatic").strip()
    if selected_profile not in OCR_PROFILE_CHOICES:
        selected_profile = "Automatic"

    started_at = time.perf_counter()
    variants = prepare_image_variants(path)
    candidates: list[dict[str, Any]] = []
    profiles_attempted: list[str] = []
    errors: list[str] = []

    try:
        # Handwriting is deliberately an explicit slower mode. Automatic mode
        # never invokes TrOCR, because a blurred Chinese page can otherwise be
        # hallucinated into plausible English text.
        if selected_profile == HANDWRITING_PROFILE:
            profiles_attempted.append("English / General Latin")
            printed = run_ocr_profile(
                variants["enhanced"],
                "English / General Latin",
                variant_name="enhanced",
            )
            if printed:
                candidates.append(printed)

            handwriting = run_handwriting_fallback(
                variants["grayscale"],
                boxes=list(printed.get("boxes", [])) if printed else [],
            )
            if handwriting:
                candidates.append(handwriting)

            if not candidates:
                raise ValueError("No readable Latin handwriting was found.")

            winner, ordered = _select_best_candidate(candidates)
            if handwriting:
                winner = _prefer_handwriting_candidate(winner, ordered)
            return _finalize_ocr_result(
                winner,
                ordered,
                selected_profile=selected_profile,
                profiles_attempted=profiles_attempted,
                started_at=started_at,
            )

        if selected_profile != "Automatic":
            profiles_attempted.append(selected_profile)
            result = run_ocr_profile(
                variants["enhanced"],
                selected_profile,
                variant_name="enhanced",
            )
            if result:
                candidates.append(result)
            if not candidates:
                raise ValueError("No readable text was found with the selected OCR profile.")

            winner, ordered = _select_best_candidate(candidates)
            if not _strong_native_candidate(winner) and not _strong_latin_candidate(winner):
                candidates.extend(_rerun_best_profile(variants, winner))
                winner, ordered = _select_best_candidate(candidates)

            return _finalize_ocr_result(
                winner,
                ordered,
                selected_profile=selected_profile,
                profiles_attempted=profiles_attempted,
                started_at=started_at,
            )

        # Bounded automatic mode: one multilingual Chinese+English reader and
        # at most one retry on a complementary preprocessed view. This prevents
        # the previous 8-reader cascade from taking several minutes on CPU.
        profile = AUTOMATIC_PROFILES[0]
        profiles_attempted.append(f"{profile} (includes English)")
        try:
            result = run_ocr_profile(
                variants["enhanced"],
                profile,
                variant_name="enhanced",
            )
            if result:
                result["recognition_mode"] = "EasyOCR bounded Chinese + English automatic"
                candidates.append(result)
        except Exception as exc:
            errors.append(f"{profile}: {exc}")

        if candidates:
            provisional = max(
                candidates,
                key=lambda item: float(item.get("score", 0.0) or 0.0),
            )
            if not _strong_native_candidate(provisional) and not _strong_latin_candidate(provisional):
                retry_variant = "grayscale"
                if float(provisional.get("text_quality", 0.0) or 0.0) < 0.42:
                    retry_variant = "threshold"
                try:
                    retry = run_ocr_profile(
                        variants[retry_variant],
                        profile,
                        variant_name=retry_variant,
                    )
                    if retry:
                        retry["recognition_mode"] = "EasyOCR bounded Chinese + English automatic"
                        candidates.append(retry)
                except Exception as exc:
                    errors.append(f"{profile}/{retry_variant}: {exc}")

        if not candidates:
            detail = "; ".join(errors[:3])
            raise ValueError(
                "No readable text was found in the image."
                + (f" OCR details: {detail}" if detail else "")
            )

        winner, ordered = _select_best_candidate(candidates)

        return _finalize_ocr_result(
            winner,
            ordered,
            selected_profile=selected_profile,
            profiles_attempted=profiles_attempted,
            started_at=started_at,
        )
    finally:
        cleanup_paths(variants)


def create_ocr_preview(text: str) -> str:
    preview = str(text or "")[:PREVIEW_CHARS]
    if len(str(text or "")) > PREVIEW_CHARS:
        preview += "\n\n... [Preview shortened]"
    return preview.replace("```", "` ` `")


def _candidate_table(candidates: list[dict[str, Any]]) -> str:
    if not candidates:
        return "No alternate OCR candidates were retained."

    rows = [
        "| OCR candidate | Script | OCR confidence | Internal ranking score | Characters | Variant | Selected |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for item in candidates:
        rows.append(
            f"| {item.get('profile', 'Unknown')} | {item.get('script', 'Unknown')} | "
            f"{float(item.get('confidence', 0.0)):.2f}% | "
            f"{float(item.get('score', 0.0)):.4f} | "
            f"{int(item.get('characters', 0) or 0)} | {item.get('variant', 'unknown')} | "
            f"{'Yes' if item.get('selected') else 'No'} |"
        )
    return "\n".join(rows)


def detect_image_language(
    image_path: Any,
    profile_name: str = "Automatic",
) -> str:
    valid, error, path = validate_image(image_path)
    if not valid:
        return f"## Image Detection Error\n\n{error}"

    try:
        with Image.open(path) as image:
            original_width, original_height = image.size

        ocr_result = extract_text_from_image(path, profile_name or "Automatic")
        extracted_text = str(ocr_result.get("text") or "").strip()

        if meaningful_character_count(extracted_text) < MIN_MEANINGFUL_CHARACTERS:
            return (
                "## Image Detection Uncertain\n\n"
                "OCR could not recover enough reliable characters. Try a sharper image, "
                "select the likely OCR profile manually, or crop the text region."
            )

        if bool(ocr_result.get("automatic_unverified")):
            warning = str(ocr_result.get("quality_warning") or "")
            attempted = ", ".join(ocr_result.get("profiles_attempted", [])) or "None"
            return f"""
## Image Detection Uncertain

Fast Automatic could not verify reliable Chinese or Latin text. LinguaLens stopped before running the language models so OCR garbage could not become a confident language prediction.

**Profiles Attempted:** {attempted}  
**OCR Processing Time:** {float(ocr_result.get('processing_seconds', 0.0)):.2f} seconds  
**Review Note:** {warning}

For Arabic, Urdu, Hindi, Russian, Japanese, Korean or Thai images, select that OCR profile manually. Fast Automatic is intentionally bounded to Chinese plus English for predictable CPU latency.
"""

        detection_text = extracted_text[:MAX_DETECTION_CHARS]
        source_hint = {
            "source": "ocr",
            "profile": ocr_result.get("profile"),
            "ocr_confidence": float(ocr_result.get("confidence", 0.0) or 0.0),
            "ocr_script": ocr_result.get("script"),
            "selection_margin": float(ocr_result.get("selection_margin", 0.0) or 0.0),
        }
        detection_result = detect_language_preview(
            detection_text,
            source_hint=source_hint,
        )

        warning = str(ocr_result.get("quality_warning") or "")
        warning_block = f"\n\n> **OCR review note:** {warning}" if warning else ""
        preview_text = create_ocr_preview(extracted_text)

        return f"""
# Image Language Detection Result

## Uploaded Image

**File Name:** {os.path.basename(path)}  
**Image Size:** {original_width} × {original_height} pixels  
**Requested OCR Mode:** {profile_name or 'Automatic'}  
**Selected OCR Profile:** {ocr_result.get('profile', 'Unknown')}  
**Recognition Mode:** {ocr_result.get('recognition_mode', 'EasyOCR')}  
**Detected OCR Script:** {ocr_result.get('script', 'Unknown')}  
**Detected Text Segments:** {int(ocr_result.get('segments', 0) or 0)}  
**OCR Profiles Attempted:** {", ".join(ocr_result.get("profiles_attempted", [])) or "None"}  
**OCR Processing Time:** {float(ocr_result.get("processing_seconds", 0.0)):.2f} seconds  
**OCR Confidence:** {float(ocr_result.get('confidence', 0.0)) * 100.0:.2f}%  
**OCR Profile Margin:** {float(ocr_result.get('selection_margin', 0.0)):.4f}  
**Characters Used for Detection:** {len(detection_text)}{warning_block}

---

## Extracted Text Preview

{preview_text}

---

## OCR Candidate Audit

{_candidate_table(list(ocr_result.get('candidates', [])))}

---

{detection_result}
"""
    except Exception as exc:
        return f"""
## Image Processing Error

The system could not extract reliable text from this image.

**Error:** {exc}

For handwriting, the automatic fallback supports mainly Latin handwriting. Non-Latin handwriting should be treated as uncertain unless a dedicated script-specific handwriting model is added.
"""
