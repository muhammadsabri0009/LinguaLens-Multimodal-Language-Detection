from __future__ import annotations

from collections import Counter
from typing import Any


SCRIPT_LANGUAGE_CANDIDATES: dict[str, set[str]] = {
    "Latin": {
        "af", "ca", "cs", "cy", "da", "de", "en", "es", "et", "fi",
        "fr", "gl", "hr", "hu", "id", "is", "it", "la", "lt", "lv",
        "ms", "nl", "no", "pl", "pt", "ro", "sk", "sl", "so", "sq",
        "sv", "sw", "tl", "tr", "vi",
    },
    "Arabic": {"ar", "fa", "ur"},
    "Cyrillic": {"bg", "kk", "mk", "ru", "uk"},
    "Devanagari": {"hi", "mr", "ne"},
    "Bengali": {"bn"},
    "Gurmukhi": {"pa"},
    "Gujarati": {"gu"},
    "Tamil": {"ta"},
    "Telugu": {"te"},
    "Kannada": {"kn"},
    "Malayalam": {"ml"},
    "Thai": {"th"},
    "Greek": {"el"},
    "Hebrew": {"he"},
    "Armenian": {"hy"},
    "Georgian": {"ka"},
    "Japanese": {"ja"},
    "Chinese": {"zh", "ja"},
    "Korean": {"ko"},
}


DISTINCTIVE_SCRIPT_CODES: dict[str, str] = {
    "Bengali": "bn",
    "Gurmukhi": "pa",
    "Gujarati": "gu",
    "Tamil": "ta",
    "Telugu": "te",
    "Kannada": "kn",
    "Malayalam": "ml",
    "Thai": "th",
    "Greek": "el",
    "Hebrew": "he",
    "Armenian": "hy",
    "Georgian": "ka",
    "Japanese": "ja",
    "Korean": "ko",
}


URDU_DISTINCTIVE_CHARACTERS = set("ٹڈڑںھہےۓےگچپژکئؤ")
PERSIAN_DISTINCTIVE_CHARACTERS = set("پچژگکی")
UKRAINIAN_DISTINCTIVE_CHARACTERS = set("іїєґІЇЄҐ")


def _script_for_character(character: str) -> str | None:
    code = ord(character)

    if (
        0x0041 <= code <= 0x024F
        or 0x1E00 <= code <= 0x1EFF
        or 0x2C60 <= code <= 0x2C7F
        or 0xA720 <= code <= 0xA7FF
    ):
        return "Latin"

    if (
        0x0600 <= code <= 0x06FF
        or 0x0750 <= code <= 0x077F
        or 0x08A0 <= code <= 0x08FF
        or 0xFB50 <= code <= 0xFDFF
        or 0xFE70 <= code <= 0xFEFF
    ):
        return "Arabic"

    if 0x0400 <= code <= 0x052F or 0x2DE0 <= code <= 0x2DFF:
        return "Cyrillic"

    if 0x0900 <= code <= 0x097F:
        return "Devanagari"

    if 0x0980 <= code <= 0x09FF:
        return "Bengali"

    if 0x0A00 <= code <= 0x0A7F:
        return "Gurmukhi"

    if 0x0A80 <= code <= 0x0AFF:
        return "Gujarati"

    if 0x0B80 <= code <= 0x0BFF:
        return "Tamil"

    if 0x0C00 <= code <= 0x0C7F:
        return "Telugu"

    if 0x0C80 <= code <= 0x0CFF:
        return "Kannada"

    if 0x0D00 <= code <= 0x0D7F:
        return "Malayalam"

    if 0x0E00 <= code <= 0x0E7F:
        return "Thai"

    if 0x0370 <= code <= 0x03FF or 0x1F00 <= code <= 0x1FFF:
        return "Greek"

    if 0x0590 <= code <= 0x05FF:
        return "Hebrew"

    if 0x0530 <= code <= 0x058F:
        return "Armenian"

    if 0x10A0 <= code <= 0x10FF or 0x2D00 <= code <= 0x2D2F:
        return "Georgian"

    if 0x3040 <= code <= 0x30FF or 0x31F0 <= code <= 0x31FF:
        return "Japanese"

    if (
        0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
    ):
        return "Chinese"

    if (
        0x1100 <= code <= 0x11FF
        or 0x3130 <= code <= 0x318F
        or 0xAC00 <= code <= 0xD7AF
    ):
        return "Korean"

    return None


def count_scripts(text: str) -> dict[str, int]:
    counts: Counter[str] = Counter()

    for character in str(text or ""):
        script = _script_for_character(character)
        if script:
            counts[script] += 1

    return dict(counts)


def _script_priors(text: str, primary_script: str, counts: dict[str, int]) -> dict[str, float]:
    priors: dict[str, float] = {}

    if primary_script in DISTINCTIVE_SCRIPT_CODES:
        priors[DISTINCTIVE_SCRIPT_CODES[primary_script]] = 1.0

    if primary_script == "Chinese":
        kana_count = counts.get("Japanese", 0)
        hangul_count = counts.get("Korean", 0)
        han_count = counts.get("Chinese", 0)

        if kana_count > 0:
            priors = {"ja": 1.0}
        elif hangul_count > 0:
            priors = {"ko": 1.0}
        elif han_count > 0:
            priors = {"zh": 0.92, "ja": 0.08}

    elif primary_script == "Arabic":
        urdu_hits = sum(character in URDU_DISTINCTIVE_CHARACTERS for character in text)
        persian_hits = sum(character in PERSIAN_DISTINCTIVE_CHARACTERS for character in text)

        if urdu_hits >= 2:
            priors = {"ur": 0.78, "fa": 0.14, "ar": 0.08}
        elif persian_hits >= 2:
            priors = {"fa": 0.58, "ur": 0.25, "ar": 0.17}
        else:
            priors = {"ar": 0.50, "ur": 0.28, "fa": 0.22}

    elif primary_script == "Cyrillic":
        if any(character in UKRAINIAN_DISTINCTIVE_CHARACTERS for character in text):
            priors = {"uk": 0.78, "ru": 0.16, "bg": 0.06}
        else:
            priors = {"ru": 0.55, "bg": 0.22, "uk": 0.15, "mk": 0.08}

    elif primary_script == "Devanagari":
        priors = {"hi": 0.58, "mr": 0.24, "ne": 0.18}

    return priors


def analyze_script(text: str) -> dict[str, Any]:
    text = str(text or "")
    counts = count_scripts(text)
    total = sum(counts.values())

    if total == 0:
        return {
            "primary": "Unknown",
            "counts": {},
            "ratios": {},
            "total_script_characters": 0,
            "candidates": set(),
            "priors": {},
            "strong_code": None,
            "is_mixed_script": False,
        }

    primary = max(counts, key=counts.get)
    ratios = {script: count / total for script, count in counts.items()}
    candidates = set(SCRIPT_LANGUAGE_CANDIDATES.get(primary, set()))
    priors = _script_priors(text, primary, counts)

    strong_code: str | None = None
    primary_ratio = ratios.get(primary, 0.0)

    if primary in DISTINCTIVE_SCRIPT_CODES and primary_ratio >= 0.50:
        strong_code = DISTINCTIVE_SCRIPT_CODES[primary]

    if primary == "Chinese" and primary_ratio >= 0.50 and counts.get("Japanese", 0) == 0:
        strong_code = "zh"

    if counts.get("Japanese", 0) > 0:
        primary = "Japanese"
        candidates = {"ja"}
        priors = {"ja": 1.0}
        strong_code = "ja"
        # Kana identifies Japanese even when most visible characters are Kanji.
        ratios["Japanese"] = (
            counts.get("Japanese", 0) + counts.get("Chinese", 0)
        ) / total

    if counts.get("Korean", 0) > 0 and counts.get("Korean", 0) / total >= 0.40:
        primary = "Korean"
        candidates = {"ko"}
        priors = {"ko": 1.0}
        strong_code = "ko"
        ratios["Korean"] = (
            counts.get("Korean", 0) + counts.get("Chinese", 0)
        ) / total

    mixed_scripts = [script for script, ratio in ratios.items() if ratio >= 0.20]

    return {
        "primary": primary,
        "counts": counts,
        "ratios": ratios,
        "total_script_characters": total,
        "candidates": candidates,
        "priors": priors,
        "strong_code": strong_code,
        "is_mixed_script": len(mixed_scripts) > 1,
    }


def detect_script(text: str) -> str:
    return str(analyze_script(text)["primary"])


def compatible_language_codes(text: str) -> set[str]:
    return set(analyze_script(text)["candidates"])
