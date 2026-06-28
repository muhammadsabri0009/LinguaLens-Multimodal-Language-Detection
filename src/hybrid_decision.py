from __future__ import annotations

import math
from collections import defaultdict
from typing import Any


LANGUAGE_NAMES: dict[str, str] = {
    "af": "Afrikaans", "ar": "Arabic", "bg": "Bulgarian", "bn": "Bengali",
    "ca": "Catalan", "cs": "Czech", "cy": "Welsh", "da": "Danish",
    "de": "German", "el": "Greek", "en": "English", "es": "Spanish",
    "et": "Estonian", "fa": "Persian", "fi": "Finnish", "fr": "French",
    "gl": "Galician", "gu": "Gujarati", "he": "Hebrew", "hi": "Hindi",
    "hr": "Croatian", "hu": "Hungarian", "hy": "Armenian", "id": "Indonesian",
    "is": "Icelandic", "it": "Italian", "ja": "Japanese", "ka": "Georgian",
    "kk": "Kazakh", "kn": "Kannada", "ko": "Korean", "la": "Latin",
    "lt": "Lithuanian", "lv": "Latvian", "mk": "Macedonian", "ml": "Malayalam",
    "mr": "Marathi", "ms": "Malay", "ne": "Nepali", "nl": "Dutch",
    "no": "Norwegian", "pa": "Punjabi", "pl": "Polish", "pt": "Portuguese",
    "ro": "Romanian", "ru": "Russian", "sk": "Slovak", "sl": "Slovenian",
    "so": "Somali", "sq": "Albanian", "sv": "Swedish", "sw": "Swahili",
    "ta": "Tamil", "te": "Telugu", "th": "Thai", "tl": "Tagalog",
    "tr": "Turkish", "uk": "Ukrainian", "ur": "Urdu", "vi": "Vietnamese",
    "zh": "Chinese",
}


PROFILE_LANGUAGE_PRIORS: dict[str, dict[str, float]] = {
    "English / General Latin": {"en": 0.38},
    "French": {"fr": 0.75},
    "Spanish": {"es": 0.75},
    "German": {"de": 0.75},
    "Italian": {"it": 0.75},
    "Portuguese": {"pt": 0.75},
    "Dutch": {"nl": 0.75},
    "Polish": {"pl": 0.75},
    "Turkish": {"tr": 0.75},
    "Vietnamese": {"vi": 0.75},
    "Arabic": {"ar": 0.75},
    "Urdu": {"ur": 0.75},
    "Persian": {"fa": 0.75},
    "Hindi": {"hi": 0.75},
    "Russian": {"ru": 0.70},
    "Bulgarian": {"bg": 0.70},
    "Chinese": {"zh": 0.95},
    "Japanese": {"ja": 0.95},
    "Korean": {"ko": 0.95},
    "Thai": {"th": 0.95},
}


MODEL_WEIGHTS = {
    "transformer": 0.48,
    "custom": 0.28,
    "lexical": 0.24,
    "baseline": 0.04,
}

RANK_WEIGHTS = (1.00, 0.62, 0.38, 0.22, 0.12)


def canonical_code(code: Any) -> str:
    value = str(code or "").strip().lower().replace("_", "-")

    aliases = {
        "zh-cn": "zh",
        "zh-tw": "zh",
        "ch-sim": "zh",
        "ch_sim": "zh",
        "ch-tra": "zh",
        "ch_tra": "zh",
        "jp": "ja",
        "kr": "ko",
        "ua": "uk",
        "per": "fa",
        "fas": "fa",
        "urd": "ur",
        "eng": "en",
    }

    return aliases.get(value, value)


def language_name(code: str) -> str:
    return LANGUAGE_NAMES.get(canonical_code(code), canonical_code(code).upper())


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(float(value), maximum))


def _prediction_strength(confidence: float) -> float:
    """
    Convert a raw model probability into bounded evidence strength.

    The floor prevents a correct top-ranked custom prediction from becoming
    meaningless only because its probability is spread over many classes.
    """
    probability = clamp(confidence / 100.0, 0.0, 1.0)
    return 0.55 + 0.45 * math.sqrt(probability)


def _normalise_predictions(predictions: list[dict] | None) -> list[dict]:
    normalised: list[dict] = []

    for item in predictions or []:
        code = canonical_code(item.get("code"))
        if not code:
            continue

        normalised.append(
            {
                "code": code,
                "language": item.get("language") or language_name(code),
                "confidence": clamp(safe_float(item.get("confidence")), 0.0, 100.0),
            }
        )

    return normalised


def _roman_urdu_result(roman_analysis: dict[str, Any], script: str) -> dict | None:
    if script != "Latin":
        return None

    strong_score = safe_float(roman_analysis.get("strong_roman_score"))
    roman_score = safe_float(roman_analysis.get("roman_score"))
    english_score = safe_float(roman_analysis.get("english_score"))
    is_code_mixed = bool(roman_analysis.get("is_code_mixed"))
    is_roman_urdu = bool(roman_analysis.get("is_roman_urdu"))

    # Require multiple strong clues. This prevents one ambiguous word such as
    # "main" or "kal" from overriding reliable English evidence.
    if is_code_mixed and strong_score >= 2 and roman_score >= 3 and english_score >= 1:
        confidence = clamp(72 + strong_score * 4 + min(english_score, 4) * 2, 72, 94)
        return {
            "code": "ur-latn+en",
            "language": "Roman Urdu + English",
            "confidence": round(confidence, 2),
            "confidence_level": "High" if confidence >= 82 else "Medium",
            "decision_margin": 0.0,
            "type": "Code-mixed text",
            "model": "Roman Urdu Rule Layer + Script Gate",
            "reason": (
                "The input uses Latin script and contains multiple strong Roman Urdu "
                "patterns together with English vocabulary."
            ),
            "status": "Reliable" if confidence >= 82 else "Review",
            "scores": [],
        }

    if is_roman_urdu and strong_score >= 2 and roman_score >= 3:
        confidence = clamp(70 + strong_score * 5, 70, 92)
        return {
            "code": "ur-latn",
            "language": "Roman Urdu",
            "confidence": round(confidence, 2),
            "confidence_level": "High" if confidence >= 82 else "Medium",
            "decision_margin": 0.0,
            "type": "Roman Urdu text",
            "model": "Roman Urdu Rule Layer + Script Gate",
            "reason": (
                "The input uses Latin script and contains several strong Roman Urdu "
                "words or phrase patterns."
            ),
            "status": "Reliable" if confidence >= 82 else "Review",
            "scores": [],
        }

    return None


def fuse_language_evidence(
    *,
    text: str,
    script_analysis: dict[str, Any],
    transformer_predictions: list[dict] | None,
    custom_predictions: list[dict] | None,
    baseline_predictions: list[dict] | None,
    lexical_predictions: list[dict] | None = None,
    roman_analysis: dict[str, Any] | None = None,
    source_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    roman_analysis = roman_analysis or {}
    source_hint = source_hint or {}

    script = str(script_analysis.get("primary") or "Unknown")
    compatible = {
        canonical_code(code)
        for code in script_analysis.get("candidates", set())
        if canonical_code(code)
    }
    priors = {
        canonical_code(code): safe_float(value)
        for code, value in dict(script_analysis.get("priors", {})).items()
        if canonical_code(code)
    }
    strong_code = canonical_code(script_analysis.get("strong_code"))
    script_ratios = dict(script_analysis.get("ratios", {}))
    primary_ratio = safe_float(script_ratios.get(script))
    script_character_count = int(script_analysis.get("total_script_characters", 0) or 0)

    roman_result = _roman_urdu_result(roman_analysis, script)
    if roman_result:
        return roman_result

    transformer = _normalise_predictions(transformer_predictions)
    custom = _normalise_predictions(custom_predictions)
    lexical = _normalise_predictions(lexical_predictions)
    baseline = _normalise_predictions(baseline_predictions)

    evidence_by_code: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            "transformer": 0.0,
            "custom": 0.0,
            "lexical": 0.0,
            "baseline": 0.0,
            "script": 0.0,
            "profile": 0.0,
            "agreement": 0.0,
        }
    )

    candidate_codes: set[str] = set(priors)
    candidate_codes.update(compatible)

    model_groups = {
        "transformer": transformer,
        "custom": custom,
        "lexical": lexical,
        "baseline": baseline,
    }

    top_codes: list[str] = []

    for model_name, predictions in model_groups.items():
        if predictions:
            top_codes.append(predictions[0]["code"])

        for rank, prediction in enumerate(predictions[: len(RANK_WEIGHTS)]):
            code = prediction["code"]
            candidate_codes.add(code)

            # A strong script match is a gate, not a small bonus. For example,
            # Latin candidates cannot defeat visible Han, Hangul or Arabic text.
            if compatible and primary_ratio >= 0.45 and code not in compatible:
                continue

            rank_weight = RANK_WEIGHTS[rank]
            strength = _prediction_strength(prediction["confidence"])
            contribution = MODEL_WEIGHTS[model_name] * rank_weight * strength
            evidence_by_code[code][model_name] += contribution

    # Script prior. Distinctive scripts receive enough weight to prevent an
    # overconfident incompatible model from winning.
    for code, prior in priors.items():
        evidence_by_code[code]["script"] += 0.30 * clamp(prior, 0.0, 1.0)

    if strong_code and script_character_count >= 3 and primary_ratio >= 0.50:
        candidate_codes.add(strong_code)
        evidence_by_code[strong_code]["script"] += 0.18

    # OCR profile evidence is used only when the extracted script is compatible.
    profile = str(source_hint.get("profile") or "").strip()
    ocr_confidence = clamp(safe_float(source_hint.get("ocr_confidence")), 0.0, 1.0)
    profile_priors = PROFILE_LANGUAGE_PRIORS.get(profile, {})

    for code, prior in profile_priors.items():
        canonical = canonical_code(code)
        if compatible and canonical not in compatible:
            continue
        candidate_codes.add(canonical)
        evidence_by_code[canonical]["profile"] += (
            0.18 * clamp(prior, 0.0, 1.0) * (0.55 + 0.45 * ocr_confidence)
        )

    # Agreement is based on ranks, not on comparing incompatible probability scales.
    top_counts: dict[str, int] = defaultdict(int)
    for code in top_codes:
        if not compatible or code in compatible or primary_ratio < 0.45:
            top_counts[code] += 1

    for code, count in top_counts.items():
        if count >= 2:
            evidence_by_code[code]["agreement"] += 0.08 if count == 2 else 0.14

    scored: list[dict[str, Any]] = []

    for code in candidate_codes:
        if not code:
            continue

        # Remove script-incompatible candidates when the script is sufficiently clear.
        if compatible and primary_ratio >= 0.45 and code not in compatible:
            continue

        components = evidence_by_code[code]
        final_score = sum(components.values())

        if final_score <= 0:
            continue

        scored.append(
            {
                "code": code,
                "language": language_name(code),
                "final_score": final_score,
                **components,
            }
        )

    scored.sort(key=lambda item: item["final_score"], reverse=True)

    if not scored:
        return {
            "code": "unknown",
            "language": "Unable to determine reliably",
            "confidence": 0.0,
            "confidence_level": "Low",
            "decision_margin": 0.0,
            "type": "Uncertain",
            "model": "Evidence Fusion",
            "reason": "No compatible language received enough reliable evidence.",
            "status": "Uncertain",
            "scores": [],
        }

    winner = scored[0]
    runner_up = scored[1] if len(scored) > 1 else None
    winner_score = safe_float(winner["final_score"])
    runner_score = safe_float(runner_up["final_score"]) if runner_up else 0.0
    margin = max(winner_score - runner_score, 0.0)
    total_top = winner_score + runner_score
    relative_margin = margin / total_top if total_top > 0 else 1.0

    strong_script_win = (
        strong_code == winner["code"]
        and script_character_count >= 3
        and primary_ratio >= 0.50
    )

    model_top_codes = {
        name: predictions[0]["code"] if predictions else ""
        for name, predictions in model_groups.items()
    }
    top_support_count = sum(
        code == winner["code"] for code in model_top_codes.values() if code
    )
    winner_top_confidences = [
        safe_float(predictions[0].get("confidence"))
        for predictions in model_groups.values()
        if predictions and predictions[0]["code"] == winner["code"]
    ]
    strongest_top_support = max(winner_top_confidences, default=0.0)

    # This is an explainable decision confidence, not an uncalibrated model probability.
    confidence = 42.0
    confidence += clamp(winner_score / 0.95, 0.0, 1.0) * 34.0
    confidence += clamp(relative_margin / 0.55, 0.0, 1.0) * 18.0
    confidence += 5.0 if strong_script_win else 0.0

    if strong_script_win and (
        top_support_count == 0
        or (top_support_count == 1 and strongest_top_support < 35.0)
    ):
        # Script can correctly rescue a case where probabilistic models are weak
        # or wrong, but the displayed certainty should remain honest.
        confidence = min(confidence, 88.0)

    if source_hint.get("source") == "ocr":
        if ocr_confidence < 0.25:
            confidence = min(confidence, 48.0)
        elif ocr_confidence < 0.40:
            confidence = min(confidence, 60.0)

    confidence = clamp(confidence, 1.0, 97.0)

    too_weak = winner_score < 0.22
    too_close = relative_margin < 0.07 and not strong_script_win
    too_little_text = script_character_count < 3 and len(str(text).strip()) < 8
    low_ocr = (
        source_hint.get("source") == "ocr"
        and ocr_confidence < 0.18
        and not (
            strong_script_win
            and script_character_count >= 8
            and primary_ratio >= 0.72
        )
    )

    if too_weak or too_close or too_little_text or low_ocr:
        reason_parts = []
        if too_weak:
            reason_parts.append("the combined evidence was weak")
        if too_close:
            reason_parts.append("the two best candidates were too close")
        if too_little_text:
            reason_parts.append("too little useful text was available")
        if low_ocr:
            reason_parts.append("OCR quality was too low")

        return {
            "code": "unknown",
            "language": "Unable to determine reliably",
            "confidence": round(min(confidence, 49.0), 2),
            "confidence_level": "Low",
            "decision_margin": round(relative_margin * 100.0, 2),
            "type": "Uncertain",
            "model": "Script-Constrained Evidence Fusion",
            "reason": "The system did not force a language because " + ", ".join(reason_parts) + ".",
            "status": "Uncertain",
            "scores": scored[:5],
        }

    status = "Reliable" if confidence >= 78 and relative_margin >= 0.15 else "Review"
    confidence_level = "High" if confidence >= 80 else "Medium" if confidence >= 60 else "Low"

    reasons: list[str] = []
    if strong_script_win:
        reasons.append(f"the visible {script} script strongly supports {winner['language']}")

    model_labels = {
        "transformer": "Transformer",
        "custom": "custom ML model",
        "lexical": "lexical detector",
        "baseline": "diagnostic baseline",
    }
    top_supporters = [
        model_labels[name]
        for name, code in model_top_codes.items()
        if code == winner["code"]
    ]
    disagreeing_models = [
        (model_labels[name], language_name(code))
        for name, code in model_top_codes.items()
        if code and code != winner["code"]
    ]

    if len(top_supporters) == 1:
        reasons.append(f"the {top_supporters[0]} ranks {winner['language']} first")
    elif len(top_supporters) == 2:
        reasons.append(
            f"the {top_supporters[0]} and {top_supporters[1]} independently rank "
            f"{winner['language']} first"
        )
    elif len(top_supporters) >= 3:
        supporter_text = ", ".join(top_supporters[:-1]) + f", and {top_supporters[-1]}"
        reasons.append(
            f"the {supporter_text} independently rank {winner['language']} first"
        )
    else:
        ranked_supporters = [
            model_labels[name]
            for name in model_labels
            if safe_float(winner.get(name)) > 0
        ]
        if ranked_supporters:
            reasons.append(
                f"ranked evidence from {', '.join(ranked_supporters)} supports "
                f"{winner['language']}"
            )

    if disagreeing_models:
        disagreement_text = ", ".join(
            f"the {label} instead ranks {language} first"
            for label, language in disagreeing_models
        )
        reasons.append(disagreement_text)

    if winner["profile"] > 0:
        reasons.append("the OCR profile and extracted script are consistent")

    if not reasons:
        reasons.append("it received the strongest compatible combined evidence")

    return {
        "code": winner["code"],
        "language": winner["language"],
        "confidence": round(confidence, 2),
        "confidence_level": confidence_level,
        "decision_margin": round(relative_margin * 100.0, 2),
        "type": "Single-language text",
        "model": "Script-Constrained Evidence Fusion",
        "reason": "Selected because " + "; ".join(reasons) + ".",
        "status": status,
        "scores": scored[:5],
    }
