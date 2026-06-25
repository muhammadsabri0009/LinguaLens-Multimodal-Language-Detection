from __future__ import annotations

import gc
import os
import re
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

# Keep OCR responsive on modest CPU-only laptops.
_CPU_THREADS = max(1, min(4, os.cpu_count() or 2))
os.environ.setdefault("OMP_NUM_THREADS", str(_CPU_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(_CPU_THREADS))

import easyocr
from PIL import (
    Image,
    ImageEnhance,
    ImageFilter,
    ImageOps,
    UnidentifiedImageError,
)

from src.language_detector import detect_language_preview


MAX_IMAGE_SIZE_MB = 12
MAX_DETECTION_CHARS = 30000
PREVIEW_CHARS = 1500
MAX_CACHED_READERS = 3

SUPPORTED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
}

# These are OCR character profiles, not final language answers.
OCR_PROFILES = {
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

OCR_PROFILE_CHOICES = [
    "Automatic",
    *OCR_PROFILES.keys(),
]

PROFILE_SCRIPTS = {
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

_READERS: OrderedDict[str, easyocr.Reader] = OrderedDict()
_READER_LOCK = threading.Lock()
_OCR_LOCK = threading.Lock()


def normalize_image_path(image_path: Any) -> str:
    if image_path is None:
        return ""

    if isinstance(image_path, Path):
        return str(image_path)

    if isinstance(image_path, dict):
        return str(
            image_path.get("path")
            or image_path.get("name")
            or ""
        )

    if hasattr(image_path, "name"):
        return str(image_path.name)

    return str(image_path)


def get_image_extension(image_path: str) -> str:
    return os.path.splitext(image_path)[1].lower()


def validate_image(
    image_path: Any,
) -> tuple[bool, str, str]:
    normalized_path = normalize_image_path(image_path)

    if not normalized_path:
        return (
            False,
            "Please upload, paste, or capture an image first.",
            "",
        )

    if not os.path.exists(normalized_path):
        return (
            False,
            "The uploaded image could not be found.",
            "",
        )

    extension = get_image_extension(normalized_path)

    if extension not in SUPPORTED_EXTENSIONS:
        return (
            False,
            (
                "Supported image formats are PNG, JPG, JPEG, "
                "WEBP, BMP, TIFF, and TIF."
            ),
            "",
        )

    image_size_mb = (
        os.path.getsize(normalized_path)
        / (1024 * 1024)
    )

    if image_size_mb <= 0:
        return (
            False,
            "The uploaded image is empty.",
            "",
        )

    if image_size_mb > MAX_IMAGE_SIZE_MB:
        return (
            False,
            (
                f"Image is too large. Maximum allowed size is "
                f"{MAX_IMAGE_SIZE_MB} MB."
            ),
            "",
        )

    try:
        with Image.open(normalized_path) as image:
            image.verify()

    except (UnidentifiedImageError, OSError):
        return (
            False,
            "The uploaded file is not a readable image.",
            "",
        )

    return True, "", normalized_path


def image_metadata(image_path: Any) -> dict:
    path = normalize_image_path(image_path)

    with Image.open(path) as image:
        width, height = image.size

    megapixels = (
        width * height
    ) / 1_000_000

    return {
        "width": width,
        "height": height,
        "megapixels": round(
            megapixels,
            4,
        ),
        "low_resolution": (
            max(width, height) < 700
            or megapixels < 0.20
        ),
    }


def flatten_transparency(
    image: Image.Image,
) -> Image.Image:
    if image.mode not in {
        "RGBA",
        "LA",
        "P",
    }:
        return image.convert("RGB")

    rgba = image.convert("RGBA")

    background = Image.new(
        "RGBA",
        rgba.size,
        (255, 255, 255, 255),
    )

    background.alpha_composite(rgba)

    return background.convert("RGB")


def prepare_image(
    image_path: Any,
    performance_mode: str = "quality",
    variant: str = "normal",
) -> str:
    """
    Prepare an image for OCR.

    fast:
        Used for scanned PDFs.

    quality:
        Used by the Image Detection tab.

    enhanced:
        A second preprocessing attempt using the same loaded OCR reader.
    """

    normalized_path = normalize_image_path(
        image_path
    )

    with Image.open(
        normalized_path
    ) as source_image:

        image = ImageOps.exif_transpose(
            source_image
        )

        image = flatten_transparency(
            image
        )

        largest_dimension = max(
            image.size
        )

        if performance_mode == "fast":
            minimum_dimension = 1250
            maximum_dimension = 2200
        else:
            minimum_dimension = 1500
            maximum_dimension = 3000

        if largest_dimension < minimum_dimension:
            scale = (
                minimum_dimension
                / max(
                    largest_dimension,
                    1,
                )
            )

            image = image.resize(
                (
                    max(
                        1,
                        int(
                            image.width
                            * scale
                        ),
                    ),
                    max(
                        1,
                        int(
                            image.height
                            * scale
                        ),
                    ),
                ),
                Image.Resampling.LANCZOS,
            )

        elif largest_dimension > maximum_dimension:
            scale = (
                maximum_dimension
                / largest_dimension
            )

            image = image.resize(
                (
                    max(
                        1,
                        int(
                            image.width
                            * scale
                        ),
                    ),
                    max(
                        1,
                        int(
                            image.height
                            * scale
                        ),
                    ),
                ),
                Image.Resampling.LANCZOS,
            )

        grayscale = ImageOps.grayscale(
            image
        )

        grayscale = ImageOps.autocontrast(
            grayscale,
            cutoff=1,
        )

        if variant == "enhanced":
            grayscale = ImageEnhance.Contrast(
                grayscale
            ).enhance(
                1.35
            )

            grayscale = grayscale.filter(
                ImageFilter.UnsharpMask(
                    radius=1.6,
                    percent=150,
                    threshold=3,
                )
            )

        else:
            grayscale = grayscale.filter(
                ImageFilter.UnsharpMask(
                    radius=1.0,
                    percent=80,
                    threshold=4,
                )
            )

        image = grayscale.convert(
            "RGB"
        )

        temporary_file = (
            tempfile.NamedTemporaryFile(
                suffix=".png",
                delete=False,
            )
        )

        temporary_path = (
            temporary_file.name
        )

        temporary_file.close()

        image.save(
            temporary_path,
            format="PNG",
            optimize=False,
            compress_level=3,
        )

    return temporary_path


def get_reader(
    profile_name: str,
) -> easyocr.Reader:
    if profile_name not in OCR_PROFILES:
        raise ValueError(
            f"Unknown OCR profile: {profile_name}"
        )

    with _READER_LOCK:
        if profile_name in _READERS:
            reader = _READERS.pop(
                profile_name
            )

            _READERS[
                profile_name
            ] = reader

            return reader

        reader = easyocr.Reader(
            OCR_PROFILES[
                profile_name
            ],
            gpu=False,
            verbose=False,
        )

        _READERS[
            profile_name
        ] = reader

        while (
            len(_READERS)
            > MAX_CACHED_READERS
        ):
            _READERS.popitem(
                last=False
            )

            gc.collect()

        return reader


def clear_reader_cache() -> None:
    with _READER_LOCK:
        _READERS.clear()
        gc.collect()


def script_counts(
    text: str,
) -> dict[str, int]:
    counts = {
        "Latin": 0,
        "Arabic": 0,
        "Devanagari": 0,
        "Cyrillic": 0,
        "Chinese": 0,
        "Japanese": 0,
        "Korean": 0,
        "Thai": 0,
    }

    for character in text:
        code = ord(character)

        if (
            0x0041 <= code <= 0x024F
            or 0x1E00 <= code <= 0x1EFF
        ):
            counts["Latin"] += 1

        elif (
            0x0600 <= code <= 0x06FF
            or 0x0750 <= code <= 0x077F
            or 0x08A0 <= code <= 0x08FF
        ):
            counts["Arabic"] += 1

        elif 0x0900 <= code <= 0x097F:
            counts[
                "Devanagari"
            ] += 1

        elif (
            0x0400 <= code <= 0x04FF
            or 0x0500 <= code <= 0x052F
        ):
            counts[
                "Cyrillic"
            ] += 1

        elif 0x3040 <= code <= 0x30FF:
            counts[
                "Japanese"
            ] += 1

        elif 0x4E00 <= code <= 0x9FFF:
            counts[
                "Chinese"
            ] += 1

        elif 0xAC00 <= code <= 0xD7AF:
            counts[
                "Korean"
            ] += 1

        elif 0x0E00 <= code <= 0x0E7F:
            counts[
                "Thai"
            ] += 1

    return counts


def detect_text_script(
    text: str,
) -> str:
    counts = script_counts(
        text
    )

    if sum(
        counts.values()
    ) == 0:
        return "Unknown"

    return max(
        counts,
        key=counts.get,
    )


def script_ratio(
    text: str,
    script: str,
) -> float:
    counts = script_counts(
        text
    )

    total = sum(
        counts.values()
    )

    if total == 0:
        return 0.0

    return (
        counts.get(
            script,
            0,
        )
        / total
    )


def meaningful_character_count(
    text: str,
) -> int:
    return sum(
        character.isalpha()
        or character.isdigit()
        for character in text
    )


def garbage_ratio(
    text: str,
) -> float:
    visible = [
        character
        for character in text
        if not character.isspace()
    ]

    if not visible:
        return 1.0

    acceptable_punctuation = set(
        ".,!?;:'\"-–—()[]/%+&@#"
    )

    garbage = sum(
        (
            not character.isalnum()
            and character
            not in acceptable_punctuation
        )
        for character in visible
    )

    return (
        garbage
        / len(visible)
    )


def token_quality(
    text: str,
) -> float:
    tokens = re.findall(
        r"[^\W\d_]+",
        text,
        flags=re.UNICODE,
    )

    if not tokens:
        return 0.0

    useful = 0

    for token in tokens:
        lowered = token.casefold()

        unique_ratio = (
            len(set(lowered))
            / max(
                len(lowered),
                1,
            )
        )

        if (
            len(lowered) >= 2
            and unique_ratio >= 0.25
        ):
            useful += 1

    return useful / len(tokens)


def sort_ocr_results(
    results: list,
) -> list:
    def get_position(
        result: Any,
    ) -> tuple[float, float]:

        bounding_box = result[0]

        minimum_y = min(
            float(point[1])
            for point
            in bounding_box
        )

        minimum_x = min(
            float(point[0])
            for point
            in bounding_box
        )

        return (
            minimum_y,
            minimum_x,
        )

    return sorted(
        results,
        key=get_position,
    )


def calculate_weighted_confidence(
    results: list,
) -> float:
    total_weight = 0
    weighted_total = 0.0

    for result in results:
        text = str(
            result[1]
        ).strip()

        confidence = float(
            result[2]
        )

        weight = max(
            meaningful_character_count(
                text
            ),
            1,
        )

        total_weight += weight

        weighted_total += (
            confidence
            * weight
        )

    if total_weight == 0:
        return 0.0

    return (
        weighted_total
        / total_weight
    )


def calculate_ocr_quality(
    text: str,
    confidence: float,
    detected_script: str,
    expected_scripts: set[str],
) -> dict:
    meaningful = (
        meaningful_character_count(
            text
        )
    )

    detected_ratio = (
        script_ratio(
            text,
            detected_script,
        )
    )

    garbage = garbage_ratio(
        text
    )

    token_score = token_quality(
        text
    )

    length_score = min(
        meaningful / 180,
        1.0,
    )

    script_match = (
        detected_script
        in expected_scripts
    )

    score = (
        confidence * 52
        + detected_ratio * 16
        + token_score * 14
        + length_score * 12
        + (
            6
            if script_match
            else 0
        )
        - garbage * 28
    )

    score = max(
        0.0,
        min(
            score,
            100.0,
        ),
    )

    if score >= 72:
        level = "High"

    elif score >= 48:
        level = "Medium"

    else:
        level = "Low"

    return {
        "quality_score": round(
            score,
            2,
        ),
        "quality_level": level,
        "script_ratio": round(
            detected_ratio,
            4,
        ),
        "garbage_ratio": round(
            garbage,
            4,
        ),
        "token_quality": round(
            token_score,
            4,
        ),
    }


def run_ocr_profile(
    image_path: Any,
    profile_name: str,
    performance_mode: str = "quality",
) -> dict | None:
    """
    Run exactly one EasyOCR reader.
    """

    reader = get_reader(
        profile_name
    )

    started = time.perf_counter()

    if performance_mode == "fast":
        options = {
            "detail": 1,
            "paragraph": False,
            "decoder": "greedy",
            "batch_size": 1,
            "workers": 0,
            "text_threshold": 0.57,
            "low_text": 0.28,
            "link_threshold": 0.38,
            "contrast_ths": 0.10,
            "adjust_contrast": 0.65,
            "canvas_size": 2200,
            "mag_ratio": 1.0,
            "min_size": 8,
        }

    else:
        options = {
            "detail": 1,
            "paragraph": False,
            "decoder": "greedy",
            "batch_size": 1,
            "workers": 0,
            "text_threshold": 0.53,
            "low_text": 0.25,
            "link_threshold": 0.37,
            "contrast_ths": 0.10,
            "adjust_contrast": 0.70,
            "canvas_size": 2800,
            "mag_ratio": 1.05,
            "min_size": 7,
        }

    with _OCR_LOCK:
        results = reader.readtext(
            normalize_image_path(
                image_path
            ),
            **options,
        )

    valid_results = []

    for result in results:
        if len(result) < 3:
            continue

        text = str(
            result[1]
        ).strip()

        confidence = float(
            result[2]
        )

        if (
            text
            and confidence >= 0.08
        ):
            valid_results.append(
                result
            )

    if not valid_results:
        return None

    sorted_results = sort_ocr_results(
        valid_results
    )

    extracted_text = "\n".join(
        str(result[1]).strip()
        for result
        in sorted_results
        if str(
            result[1]
        ).strip()
    ).strip()

    if not extracted_text:
        return None

    confidence = (
        calculate_weighted_confidence(
            sorted_results
        )
    )

    detected_script = (
        detect_text_script(
            extracted_text
        )
    )

    expected_scripts = (
        PROFILE_SCRIPTS.get(
            profile_name,
            set(),
        )
    )

    quality = calculate_ocr_quality(
        extracted_text,
        confidence,
        detected_script,
        expected_scripts,
    )

    return {
        "profile": profile_name,
        "text": extracted_text,
        "confidence": confidence,
        "script": detected_script,
        "segments": len(
            sorted_results
        ),
        "score": quality[
            "quality_score"
        ],
        "elapsed_seconds": round(
            time.perf_counter()
            - started,
            2,
        ),
        **quality,
    }


def candidate_has_script_evidence(
    candidate: dict | None,
    expected_script: str,
) -> bool:
    if not candidate:
        return False

    text = str(
        candidate.get(
            "text",
            "",
        )
    )

    meaningful = (
        meaningful_character_count(
            text
        )
    )

    ratio = script_ratio(
        text,
        expected_script,
    )

    minimum_characters = (
        24
        if expected_script == "Latin"
        else 18
    )

    confidence = float(
        candidate.get(
            "confidence",
            0.0,
        )
        or 0.0
    )

    return (
        candidate.get(
            "script"
        )
        == expected_script
        and meaningful
        >= minimum_characters
        and ratio >= 0.62
        and (
            confidence >= 0.16
            or float(
                candidate.get(
                    "quality_score",
                    0.0,
                )
            )
            >= 32
        )
    )


def candidate_is_strong(
    candidate: dict | None,
) -> bool:
    if not candidate:
        return False

    return (
        float(
            candidate.get(
                "quality_score",
                0.0,
            )
        )
        >= 68
        and float(
            candidate.get(
                "confidence",
                0.0,
            )
        )
        >= 0.42
        and meaningful_character_count(
            str(
                candidate.get(
                    "text",
                    "",
                )
            )
        )
        >= 24
    )


def best_candidate(
    candidates: list[dict],
) -> dict:
    if not candidates:
        raise ValueError(
            (
                "No OCR candidate "
                "produced readable text."
            )
        )

    return max(
        candidates,
        key=lambda item: (
            float(
                item.get(
                    "quality_score",
                    0.0,
                )
            ),
            float(
                item.get(
                    "confidence",
                    0.0,
                )
            ),
            meaningful_character_count(
                str(
                    item.get(
                        "text",
                        "",
                    )
                )
            ),
        ),
    )


def run_enhanced_same_profile(
    source_image_path: Any,
    profile_name: str,
    current: dict,
    performance_mode: str,
) -> dict:
    enhanced_path = ""

    try:
        enhanced_path = prepare_image(
            source_image_path,
            performance_mode=(
                performance_mode
            ),
            variant="enhanced",
        )

        enhanced = run_ocr_profile(
            enhanced_path,
            profile_name,
            performance_mode=(
                performance_mode
            ),
        )

        if (
            enhanced
            and float(
                enhanced.get(
                    "quality_score",
                    0.0,
                )
            )
            > float(
                current.get(
                    "quality_score",
                    0.0,
                )
            )
        ):
            enhanced[
                "preprocessing_variant"
            ] = "Enhanced"

            return enhanced

    except Exception:
        pass

    finally:
        if (
            enhanced_path
            and os.path.exists(
                enhanced_path
            )
        ):
            try:
                os.remove(
                    enhanced_path
                )

            except OSError:
                pass

    current[
        "preprocessing_variant"
    ] = current.get(
        "preprocessing_variant",
        "Standard",
    )

    return current


def auto_select_ocr_profile(
    prepared_image_path: Any,
    source_image_path: Any | None = None,
    performance_mode: str = "quality",
) -> dict:
    """
    Automatically select the likely OCR script profile.

    It starts with Latin. If enough Latin characters are found, the
    system stops instead of loading unrelated OCR models.

    Non-Latin models are tried only when the previous family does not
    provide enough script evidence.
    """

    started = time.perf_counter()

    attempted_profiles: list[
        str
    ] = []

    all_candidates: list[
        dict
    ] = []

    latin = run_ocr_profile(
        prepared_image_path,
        "English / General Latin",
        performance_mode=(
            performance_mode
        ),
    )

    attempted_profiles.append(
        "English / General Latin"
    )

    if latin:
        latin[
            "routing_method"
        ] = (
            "Automatic script routing"
        )

        all_candidates.append(
            latin
        )

        if candidate_has_script_evidence(
            latin,
            "Latin",
        ):
            source_for_enhancement = (
                source_image_path
                or prepared_image_path
            )

            if float(
                latin.get(
                    "quality_score",
                    0.0,
                )
            ) < 58:
                latin = (
                    run_enhanced_same_profile(
                        source_for_enhancement,
                        (
                            "English / "
                            "General Latin"
                        ),
                        latin,
                        performance_mode,
                    )
                )

            latin[
                "attempted_profiles"
            ] = attempted_profiles

            latin[
                "routing_seconds"
            ] = round(
                time.perf_counter()
                - started,
                2,
            )

            latin[
                "routing_reason"
            ] = (
                "The first pass contained "
                "enough Latin-script characters."
            )

            return latin

    arabic_candidates = []

    for profile in (
        "Urdu",
        "Arabic",
    ):
        candidate = run_ocr_profile(
            prepared_image_path,
            profile,
            performance_mode=(
                performance_mode
            ),
        )

        attempted_profiles.append(
            profile
        )

        if candidate:
            candidate[
                "routing_method"
            ] = (
                "Automatic script routing"
            )

            all_candidates.append(
                candidate
            )

            arabic_candidates.append(
                candidate
            )

            if (
                candidate_is_strong(
                    candidate
                )
                and candidate_has_script_evidence(
                    candidate,
                    "Arabic",
                )
            ):
                break

    if arabic_candidates:
        best_arabic = best_candidate(
            arabic_candidates
        )

        if candidate_has_script_evidence(
            best_arabic,
            "Arabic",
        ):
            best_arabic[
                "attempted_profiles"
            ] = attempted_profiles

            best_arabic[
                "routing_seconds"
            ] = round(
                time.perf_counter()
                - started,
                2,
            )

            best_arabic[
                "routing_reason"
            ] = (
                "Arabic-script characters "
                "were detected automatically."
            )

            return best_arabic

    remaining_routes = [
        (
            "Hindi",
            "Devanagari",
        ),
        (
            "Russian",
            "Cyrillic",
        ),
        (
            "Chinese",
            "Chinese",
        ),
        (
            "Japanese",
            "Japanese",
        ),
        (
            "Korean",
            "Korean",
        ),
        (
            "Thai",
            "Thai",
        ),
    ]

    for (
        profile,
        expected_script,
    ) in remaining_routes:

        candidate = run_ocr_profile(
            prepared_image_path,
            profile,
            performance_mode=(
                performance_mode
            ),
        )

        attempted_profiles.append(
            profile
        )

        if candidate:
            candidate[
                "routing_method"
            ] = (
                "Automatic script routing"
            )

            all_candidates.append(
                candidate
            )

            if candidate_has_script_evidence(
                candidate,
                expected_script,
            ):
                candidate[
                    "attempted_profiles"
                ] = attempted_profiles

                candidate[
                    "routing_seconds"
                ] = round(
                    time.perf_counter()
                    - started,
                    2,
                )

                candidate[
                    "routing_reason"
                ] = (
                    f"{expected_script}-script "
                    "characters were detected "
                    "automatically."
                )

                return candidate

    selected = best_candidate(
        all_candidates
    )

    selected[
        "attempted_profiles"
    ] = attempted_profiles

    selected[
        "routing_seconds"
    ] = round(
        time.perf_counter()
        - started,
        2,
    )

    selected[
        "routing_method"
    ] = (
        "Automatic best-candidate "
        "fallback"
    )

    selected[
        "routing_reason"
    ] = (
        "No script family passed the "
        "routing threshold, so the "
        "highest-quality OCR candidate "
        "was selected."
    )

    return selected


def extract_text_from_image(
    image_path: Any,
    profile_name: str = "Automatic",
    performance_mode: str = "quality",
    source_image_path: Any | None = None,
) -> dict:
    selected_profile = str(
        profile_name
        or "Automatic"
    ).strip()

    if selected_profile != "Automatic":
        if (
            selected_profile
            not in OCR_PROFILES
        ):
            raise ValueError(
                (
                    "Unknown OCR profile: "
                    f"{selected_profile}"
                )
            )

        result = run_ocr_profile(
            image_path,
            selected_profile,
            performance_mode=(
                performance_mode
            ),
        )

        if result is None:
            raise ValueError(
                (
                    "No readable text was "
                    "found using the "
                    f"{selected_profile} "
                    "OCR profile."
                )
            )

        result[
            "routing_method"
        ] = (
            "Manual advanced override"
        )

        result[
            "routing_reason"
        ] = (
            "The user selected a "
            "specific OCR profile."
        )

        result[
            "attempted_profiles"
        ] = [
            selected_profile
        ]

        result[
            "routing_seconds"
        ] = result.get(
            "elapsed_seconds",
            0.0,
        )

        result[
            "preprocessing_variant"
        ] = "Standard"

        return result

    return auto_select_ocr_profile(
        image_path,
        source_image_path=(
            source_image_path
        ),
        performance_mode=(
            performance_mode
        ),
    )


def create_ocr_preview(
    text: str,
) -> str:
    preview = text[
        :PREVIEW_CHARS
    ]

    if (
        len(text)
        > PREVIEW_CHARS
    ):
        preview += (
            "\n\n"
            "... [Preview shortened]"
        )

    return preview.replace(
        "```",
        "` ` `",
    )


def detect_image_language(
    image_path: Any,
    profile_name: str = "Automatic",
) -> str:
    (
        valid,
        error_message,
        normalized_path,
    ) = validate_image(
        image_path
    )

    if not valid:
        return f"""
## Image Detection Error

{error_message}
"""

    prepared_path = ""

    started = (
        time.perf_counter()
    )

    try:
        metadata = image_metadata(
            normalized_path
        )

        prepared_path = prepare_image(
            normalized_path,
            performance_mode="quality",
        )

        ocr_result = (
            extract_text_from_image(
                prepared_path,
                profile_name
                or "Automatic",
                performance_mode="quality",
                source_image_path=(
                    normalized_path
                ),
            )
        )

        extracted_text = str(
            ocr_result.get(
                "text",
                "",
            )
        ).strip()

        if not extracted_text:
            return """
## Image Detection Error

No readable text was found in the uploaded image.
"""

        preview_text = (
            create_ocr_preview(
                extracted_text
            )
        )

        file_name = (
            os.path.basename(
                normalized_path
            )
        )

        total_elapsed = (
            time.perf_counter()
            - started
        )

        quality_score = float(
            ocr_result.get(
                "quality_score",
                0.0,
            )
        )

        quality_warning = ""

        if metadata[
            "low_resolution"
        ]:
            quality_warning += (
                "\n\n> **Low-resolution warning:** "
                "The source image is very small. "
                "Upscaling can improve readability "
                "but cannot restore missing letter detail."
            )

        if quality_score < 45:
            return f"""
# Image OCR Result

## Uploaded Image

**File Name:** {file_name}  
**Image Size:** {metadata["width"]} × {metadata["height"]} pixels  
**OCR Mode:** {profile_name or "Automatic"}  
**Automatically Selected OCR Profile:** {ocr_result.get("profile", "Unknown")}  
**Detected Script:** {ocr_result.get("script", "Unknown")}  
**OCR Quality:** {ocr_result.get("quality_level", "Low")} — {quality_score:.2f}%  
**OCR Confidence:** {float(ocr_result.get("confidence", 0.0)) * 100:.2f}%  
**Routing Method:** {ocr_result.get("routing_method", "Automatic")}  
**Total Processing Time:** {total_elapsed:.2f} seconds
{quality_warning}

---

## Extracted Text Preview

{preview_text}

---

## Language Detection Withheld

The OCR text is too unreliable for a trustworthy language prediction. Upload a clearer image or the original high-resolution document.

LinguaLens intentionally avoids producing a confident but false language from corrupted OCR text.
"""

        detection_text = (
            extracted_text[
                :MAX_DETECTION_CHARS
            ]
        )

        detection_result = (
            detect_language_preview(
                detection_text
            )
        )

        return f"""
# Image Language Detection Result

## Uploaded Image

**File Name:** {file_name}  
**Image Size:** {metadata["width"]} × {metadata["height"]} pixels  
**OCR Mode:** {profile_name or "Automatic"}  
**Automatically Selected OCR Profile:** {ocr_result.get("profile", "Unknown")}  
**Detected OCR Script:** {ocr_result.get("script", "Unknown")}  
**OCR Quality:** {ocr_result.get("quality_level", "Unknown")} — {quality_score:.2f}%  
**OCR Confidence:** {float(ocr_result.get("confidence", 0.0)) * 100:.2f}%  
**Detected Text Segments:** {ocr_result.get("segments", 0)}  
**Routing Method:** {ocr_result.get("routing_method", "Automatic")}  
**OCR Processing Time:** {float(ocr_result.get("routing_seconds", 0.0)):.2f} seconds  
**Total Processing Time:** {total_elapsed:.2f} seconds  
**Characters Used for Detection:** {len(detection_text)}
{quality_warning}

---

## Extracted Text Preview

{preview_text}

---

{detection_result}
"""

    except Exception as error:
        return f"""
## Image Processing Error

The system could not extract readable text from this image.

**Error:** {error}
"""

    finally:
        if (
            prepared_path
            and os.path.exists(
                prepared_path
            )
        ):
            try:
                os.remove(
                    prepared_path
                )

            except OSError:
                pass