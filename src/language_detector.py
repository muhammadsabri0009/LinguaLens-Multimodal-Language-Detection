from __future__ import annotations

import copy
import hashlib
import os
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException

from src.hybrid_decision import fuse_language_evidence
from src.lexical_detector import get_lexical_predictions
from src.script_detector import analyze_script

try:
    from src.preprocessing import preprocess_text as _project_preprocess_text
except Exception:
    _project_preprocess_text = None

try:
    from src.roman_urdu_detector import analyze_roman_urdu as _project_roman_urdu
except Exception:
    _project_roman_urdu = None

try:
    from src.transformer_detector import (
        get_transformer_predictions as _external_transformer_predictions,
    )
except Exception:
    _external_transformer_predictions = None


DetectorFactory.seed = 0

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CUSTOM_MODEL_PATH = PROJECT_ROOT / "models" / "custom_language_model.joblib"
TRANSFORMER_MODEL_ID = os.getenv(
    "LINGUALENS_TRANSFORMER_MODEL",
    "papluca/xlm-roberta-base-language-detection",
).strip() or "papluca/xlm-roberta-base-language-detection"

MAX_MODEL_CHARACTERS = int(os.getenv("LINGUALENS_MAX_MODEL_CHARACTERS", "6000"))
MAX_TRANSFORMER_INPUT_CHARACTERS = int(
    os.getenv("LINGUALENS_MAX_TRANSFORMER_INPUT_CHARACTERS", "2500")
)
MAX_TRANSFORMER_TOKENS = int(os.getenv("LINGUALENS_MAX_TRANSFORMER_TOKENS", "256"))
RESULT_CACHE_SIZE = int(os.getenv("LINGUALENS_RESULT_CACHE_SIZE", "256"))
MIN_USEFUL_CHARACTERS = 3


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
    "zh": "Chinese", "zh-cn": "Chinese", "zh-tw": "Chinese",
}


_CUSTOM_MODEL: Any | None = None
_CUSTOM_MODEL_ERROR: str = ""
_CUSTOM_MODEL_LOCK = threading.Lock()

_TRANSFORMER_TOKENIZER: Any | None = None
_TRANSFORMER_MODEL: Any | None = None
_TRANSFORMER_ERROR: str = ""
_TRANSFORMER_LOCK = threading.Lock()

_RESULT_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_RESULT_CACHE_LOCK = threading.Lock()

DISTINCTIVE_FAST_SCRIPTS = {
    "Arabic", "Cyrillic", "Devanagari", "Bengali", "Gurmukhi",
    "Gujarati", "Tamil", "Telugu", "Kannada", "Malayalam", "Thai",
    "Greek", "Hebrew", "Armenian", "Georgian", "Chinese",
    "Japanese", "Korean",
}


def canonical_code(code: Any) -> str:
    value = str(code or "").strip().lower().replace("_", "-")
    aliases = {
        "zh-cn": "zh", "zh-tw": "zh", "ch-sim": "zh", "ch_sim": "zh",
        "ch-tra": "zh", "ch_tra": "zh", "jp": "ja", "kr": "ko",
        "ua": "uk", "fas": "fa", "per": "fa", "urd": "ur", "eng": "en",
    }
    return aliases.get(value, value)


def get_language_name(code: str) -> str:
    canonical = canonical_code(code)
    return LANGUAGE_NAMES.get(canonical, canonical.upper())


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _fallback_preprocess(text: Any) -> str:
    value = str(text or "").replace("\x00", " ")
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n[ \t]+", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def preprocess_text(text: Any) -> str:
    original = str(text or "")

    if _project_preprocess_text is not None:
        try:
            processed = str(_project_preprocess_text(original) or "").strip()
            # Do not accept a preprocessing result that accidentally removes nearly
            # all non-Latin Unicode text.
            original_letters = sum(character.isalpha() for character in original)
            processed_letters = sum(character.isalpha() for character in processed)
            if processed and (original_letters == 0 or processed_letters >= min(3, original_letters)):
                return processed
        except Exception:
            pass

    return _fallback_preprocess(original)


def _empty_roman_analysis() -> dict[str, Any]:
    return {
        "roman_score": 0,
        "strong_roman_score": 0,
        "ambiguous_score": 0,
        "english_score": 0,
        "strong_roman_matches": [],
        "ambiguous_matches": [],
        "roman_matches": [],
        "english_matches": [],
        "is_roman_urdu": False,
        "is_code_mixed": False,
    }


def get_roman_urdu_analysis(text: str) -> dict[str, Any]:
    result = _empty_roman_analysis()

    if _project_roman_urdu is None:
        return result

    try:
        project_result = _project_roman_urdu(text)
        if isinstance(project_result, dict):
            result.update(project_result)
    except Exception:
        pass

    for list_key in (
        "strong_roman_matches",
        "ambiguous_matches",
        "roman_matches",
        "english_matches",
    ):
        if not isinstance(result.get(list_key), list):
            result[list_key] = []

    return result


def load_custom_model() -> Any | None:
    global _CUSTOM_MODEL, _CUSTOM_MODEL_ERROR

    if _CUSTOM_MODEL is not None:
        return _CUSTOM_MODEL

    if _CUSTOM_MODEL_ERROR:
        return None

    with _CUSTOM_MODEL_LOCK:
        if _CUSTOM_MODEL is not None:
            return _CUSTOM_MODEL

        if not CUSTOM_MODEL_PATH.exists():
            _CUSTOM_MODEL_ERROR = f"Custom model not found: {CUSTOM_MODEL_PATH}"
            return None

        try:
            _CUSTOM_MODEL = joblib.load(CUSTOM_MODEL_PATH)
        except Exception as error:
            _CUSTOM_MODEL_ERROR = str(error)
            _CUSTOM_MODEL = None

    return _CUSTOM_MODEL


def get_custom_ml_predictions(text: str, limit: int = 5) -> list[dict]:
    model = load_custom_model()
    if model is None:
        return []

    try:
        probabilities = np.asarray(model.predict_proba([text])[0], dtype=float)
        classes = list(model.classes_)
        top_indices = np.argsort(probabilities)[::-1][: max(int(limit), 1)]

        results: list[dict] = []
        for index in top_indices:
            code = canonical_code(classes[int(index)])
            results.append(
                {
                    "code": code,
                    "language": get_language_name(code),
                    "confidence": round(float(probabilities[int(index)]) * 100.0, 2),
                }
            )
        return results
    except Exception:
        return []


def get_baseline_predictions(text: str, limit: int = 5) -> list[dict]:
    if sum(character.isalpha() for character in text) < MIN_USEFUL_CHARACTERS:
        return []

    try:
        predictions = detect_langs(text)
    except LangDetectException:
        return []
    except Exception:
        return []

    results: list[dict] = []
    for prediction in predictions[: max(int(limit), 1)]:
        code = canonical_code(prediction.lang)
        results.append(
            {
                "code": code,
                "language": get_language_name(code),
                "confidence": round(float(prediction.prob) * 100.0, 2),
            }
        )
    return results


def _load_local_transformer() -> tuple[Any | None, Any | None, str]:
    global _TRANSFORMER_TOKENIZER, _TRANSFORMER_MODEL, _TRANSFORMER_ERROR

    if _TRANSFORMER_TOKENIZER is not None and _TRANSFORMER_MODEL is not None:
        return _TRANSFORMER_TOKENIZER, _TRANSFORMER_MODEL, ""

    if _TRANSFORMER_ERROR:
        return None, None, _TRANSFORMER_ERROR

    with _TRANSFORMER_LOCK:
        if _TRANSFORMER_TOKENIZER is not None and _TRANSFORMER_MODEL is not None:
            return _TRANSFORMER_TOKENIZER, _TRANSFORMER_MODEL, ""

        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            try:
                import torch

                torch.set_num_threads(max(1, min(int(os.getenv("LINGUALENS_TORCH_THREADS", "4")), os.cpu_count() or 1)))
            except Exception:
                pass

            _TRANSFORMER_TOKENIZER = AutoTokenizer.from_pretrained(TRANSFORMER_MODEL_ID)
            _TRANSFORMER_MODEL = AutoModelForSequenceClassification.from_pretrained(
                TRANSFORMER_MODEL_ID
            )
            _TRANSFORMER_MODEL.eval()
        except Exception as error:
            _TRANSFORMER_ERROR = str(error)
            return None, None, _TRANSFORMER_ERROR

    return _TRANSFORMER_TOKENIZER, _TRANSFORMER_MODEL, ""


def _normalise_external_transformer_result(result: Any) -> tuple[list[dict], str]:
    error = ""
    predictions: Any = result

    if isinstance(result, tuple):
        predictions = result[0] if len(result) >= 1 else []
        error = str(result[1] or "") if len(result) >= 2 else ""

    if not isinstance(predictions, list):
        return [], error or "Transformer returned an unsupported result format."

    normalised: list[dict] = []
    for item in predictions:
        if not isinstance(item, dict):
            continue
        code = canonical_code(item.get("code") or item.get("label"))
        if not code:
            continue
        confidence = safe_float(item.get("confidence", item.get("score", 0.0)))
        if confidence <= 1.0:
            confidence *= 100.0
        normalised.append(
            {
                "code": code,
                "language": item.get("language") or get_language_name(code),
                "confidence": round(max(0.0, min(confidence, 100.0)), 2),
            }
        )

    normalised.sort(key=lambda item: item["confidence"], reverse=True)
    return normalised, error


def get_transformer_predictions(text: str, limit: int = 5) -> tuple[list[dict], str]:
    text = str(text or "").strip()[:MAX_TRANSFORMER_INPUT_CHARACTERS]
    if not text:
        return [], "Empty text"

    if _external_transformer_predictions is not None:
        try:
            result = _external_transformer_predictions(text, limit=limit)
            predictions, error = _normalise_external_transformer_result(result)
            if predictions:
                return predictions[: max(int(limit), 1)], error
        except Exception:
            pass

    tokenizer, model, load_error = _load_local_transformer()
    if tokenizer is None or model is None:
        return [], load_error or "Transformer model could not be loaded."

    try:
        import torch

        encoded = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_TRANSFORMER_TOKENS,
        )

        with torch.inference_mode():
            logits = model(**encoded).logits[0]
            probabilities = torch.softmax(logits, dim=-1).detach().cpu().numpy()

        id2label = getattr(model.config, "id2label", {}) or {}
        top_indices = np.argsort(probabilities)[::-1][: max(int(limit), 1)]

        results: list[dict] = []
        for index in top_indices:
            raw_label = id2label.get(int(index), id2label.get(str(int(index)), str(index)))
            code = canonical_code(raw_label)
            results.append(
                {
                    "code": code,
                    "language": get_language_name(code),
                    "confidence": round(float(probabilities[int(index)]) * 100.0, 2),
                }
            )

        return results, ""
    except Exception as error:
        return [], str(error)


def format_predictions(predictions: list[dict], model_name: str) -> str:
    if not predictions:
        return f"{model_name} was unavailable or returned no usable prediction."

    lines = []
    for index, prediction in enumerate(predictions[:5], start=1):
        lines.append(
            f"{index}. {prediction['language']} ({prediction['code']}) — "
            f"{safe_float(prediction['confidence']):.2f}%"
        )
    return "\n\n".join(lines)


def _score_table(scores: list[dict]) -> str:
    if not scores:
        return "No compatible candidate scores were available."

    rows = [
        "| Candidate | Transformer | Custom ML | Lexical | Baseline | Script | OCR profile | Agreement | Combined |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for item in scores[:5]:
        rows.append(
            f"| {item['language']} | "
            f"{safe_float(item.get('transformer')):.3f} | "
            f"{safe_float(item.get('custom')):.3f} | "
            f"{safe_float(item.get('lexical')):.3f} | "
            f"{safe_float(item.get('baseline')):.3f} | "
            f"{safe_float(item.get('script')):.3f} | "
            f"{safe_float(item.get('profile')):.3f} | "
            f"{safe_float(item.get('agreement')):.3f} | "
            f"{safe_float(item.get('final_score')):.3f} |"
        )

    return "\n".join(rows)


def _top_code(predictions: list[dict] | None) -> str:
    if not predictions:
        return ""
    return canonical_code(predictions[0].get("code"))


def _top_confidence(predictions: list[dict] | None) -> float:
    if not predictions:
        return 0.0
    return safe_float(predictions[0].get("confidence"))


def _should_skip_transformer(
    *,
    text: str,
    script_analysis: dict[str, Any],
    custom_predictions: list[dict],
    lexical_predictions: list[dict],
    baseline_predictions: list[dict],
    roman_analysis: dict[str, Any],
    source_hint: dict[str, Any],
) -> tuple[bool, str]:
    if bool(source_hint.get("force_transformer")):
        return False, "Transformer explicitly requested."
    if bool(source_hint.get("skip_transformer")):
        return True, "Transformer skipped by the caller's fast-processing policy."

    script = str(script_analysis.get("primary") or "Unknown")
    ratio = safe_float(script_analysis.get("ratios", {}).get(script))
    script_chars = int(script_analysis.get("total_script_characters", 0) or 0)

    if script in DISTINCTIVE_FAST_SCRIPTS and ratio >= 0.72 and script_chars >= 4:
        return True, f"Visible {script} script is already decisive."

    if bool(roman_analysis.get("is_roman_urdu")) and int(roman_analysis.get("strong_roman_score", 0) or 0) >= 2:
        return True, "Strong Roman Urdu rules are already decisive."

    custom_code = _top_code(custom_predictions)
    lexical_code = _top_code(lexical_predictions)
    baseline_code = _top_code(baseline_predictions)
    custom_conf = _top_confidence(custom_predictions)
    lexical_conf = _top_confidence(lexical_predictions)
    letters = sum(character.isalpha() for character in text)

    if (
        custom_code
        and custom_code == lexical_code
        and custom_conf >= 68.0
        and lexical_conf >= 55.0
        and letters >= 10
    ):
        return True, "Custom ML and lexical evidence already agree strongly."

    fast_source = str(source_hint.get("source") or "").lower() in {"csv", "ocr", "document"}
    if bool(source_hint.get("fast")) or fast_source:
        if (
            custom_code
            and custom_code == baseline_code
            and custom_conf >= 58.0
            and letters >= 8
        ):
            return True, "Fast source mode accepted custom ML and baseline agreement."

    return False, "Transformer required because lightweight evidence is not decisive."


def _cache_key(text: str, source_hint: dict[str, Any]) -> str:
    relevant_hint = "|".join(
        str(source_hint.get(key, ""))
        for key in (
            "source", "profile", "ocr_script", "skip_transformer",
            "force_transformer", "fast",
        )
    )
    payload = f"{relevant_hint}\0{text}".encode("utf-8", errors="ignore")
    return hashlib.sha1(payload).hexdigest()


def _get_cached_result(key: str) -> dict[str, Any] | None:
    with _RESULT_CACHE_LOCK:
        cached = _RESULT_CACHE.get(key)
        if cached is None:
            return None
        _RESULT_CACHE.move_to_end(key)
        result = copy.deepcopy(cached)
        result["cache_hit"] = True
        result["processing_seconds"] = 0.0
        return result


def _store_cached_result(key: str, value: dict[str, Any]) -> None:
    with _RESULT_CACHE_LOCK:
        _RESULT_CACHE[key] = copy.deepcopy(value)
        _RESULT_CACHE.move_to_end(key)
        while len(_RESULT_CACHE) > max(16, RESULT_CACHE_SIZE):
            _RESULT_CACHE.popitem(last=False)


def detect_language_data(
    text: Any,
    source_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    started_at = time.perf_counter()
    source_hint = dict(source_hint or {})
    cleaned_text = preprocess_text(text)

    if not cleaned_text:
        return {
            "cleaned_text": "",
            "script_analysis": analyze_script(""),
            "roman_analysis": _empty_roman_analysis(),
            "transformer": [],
            "custom": [],
            "lexical": [],
            "baseline": [],
            "transformer_error": "",
            "transformer_used": False,
            "processing_seconds": 0.0,
            "cache_hit": False,
            "final": {
                "code": "unknown",
                "language": "Unable to determine reliably",
                "confidence": 0.0,
                "confidence_level": "Low",
                "decision_margin": 0.0,
                "type": "Uncertain",
                "model": "Evidence Fusion",
                "reason": "No text was provided.",
                "status": "Uncertain",
                "scores": [],
            },
        }

    cache_key = _cache_key(cleaned_text, source_hint)
    cached = _get_cached_result(cache_key)
    if cached is not None:
        return cached

    model_text = cleaned_text[:MAX_MODEL_CHARACTERS]
    script_analysis = analyze_script(model_text)
    roman_analysis = get_roman_urdu_analysis(model_text)

    # Lightweight evidence is calculated first. XLM-R is only invoked when it
    # can realistically change the decision.
    custom_predictions = get_custom_ml_predictions(model_text, limit=5)
    lexical_predictions = get_lexical_predictions(model_text, limit=5)
    baseline_predictions = get_baseline_predictions(model_text, limit=5)

    skip_transformer, route_reason = _should_skip_transformer(
        text=model_text,
        script_analysis=script_analysis,
        custom_predictions=custom_predictions,
        lexical_predictions=lexical_predictions,
        baseline_predictions=baseline_predictions,
        roman_analysis=roman_analysis,
        source_hint=source_hint,
    )

    if skip_transformer:
        transformer_predictions: list[dict] = []
        transformer_error = f"Adaptive fast path: {route_reason}"
    else:
        transformer_predictions, transformer_error = get_transformer_predictions(
            model_text,
            limit=5,
        )

    final_result = fuse_language_evidence(
        text=model_text,
        script_analysis=script_analysis,
        transformer_predictions=transformer_predictions,
        custom_predictions=custom_predictions,
        baseline_predictions=baseline_predictions,
        lexical_predictions=lexical_predictions,
        roman_analysis=roman_analysis,
        source_hint=source_hint,
    )

    result = {
        "cleaned_text": cleaned_text,
        "script_analysis": script_analysis,
        "roman_analysis": roman_analysis,
        "transformer": transformer_predictions,
        "custom": custom_predictions,
        "lexical": lexical_predictions,
        "baseline": baseline_predictions,
        "transformer_error": transformer_error,
        "transformer_used": bool(transformer_predictions),
        "processing_seconds": round(time.perf_counter() - started_at, 4),
        "cache_hit": False,
        "decision_route_reason": route_reason,
        "final": final_result,
    }
    _store_cached_result(cache_key, result)
    return result


def detect_language_preview(
    text: Any,
    source_hint: dict[str, Any] | None = None,
) -> str:
    analysis = detect_language_data(text, source_hint=source_hint)
    cleaned_text = analysis["cleaned_text"]
    final_result = analysis["final"]
    script_analysis = analysis["script_analysis"]
    roman_analysis = analysis["roman_analysis"]

    if not cleaned_text:
        return "## Detection Error\n\nPlease enter or extract some text first."

    script_counts = script_analysis.get("counts", {})
    script_count_text = ", ".join(
        f"{name}: {count}" for name, count in sorted(script_counts.items())
    ) or "None"

    transformer_text = format_predictions(analysis["transformer"], "Transformer")
    custom_text = format_predictions(analysis["custom"], "Custom ML model")
    lexical_text = format_predictions(analysis["lexical"], "Lexical evidence")
    baseline_text = format_predictions(analysis["baseline"], "Baseline model")
    candidate_table = _score_table(final_result.get("scores", []))

    strong_matches = ", ".join(roman_analysis.get("strong_roman_matches", [])) or "None"
    ambiguous_matches = ", ".join(roman_analysis.get("ambiguous_matches", [])) or "None"
    english_matches = ", ".join(roman_analysis.get("english_matches", [])) or "None"

    preview = cleaned_text[:1800].replace("```", "` ` `")
    if len(cleaned_text) > 1800:
        preview += "\n\n... [Preview shortened]"

    transformer_note = (
        f"\n\n**Transformer note:** {analysis['transformer_error']}"
        if analysis["transformer_error"] and not analysis["transformer"]
        else ""
    )

    return f"""
## LinguaLens Detection Result

### Final Best Result

**Detected Language:** {final_result['language']}  
**Language Code:** {final_result['code']}  
**Decision Confidence:** {safe_float(final_result['confidence']):.2f}%  
**Confidence Level:** {final_result['confidence_level']}  
**Decision Margin:** {safe_float(final_result['decision_margin']):.2f}%  
**Result Status:** {final_result['status']}  
**Text Type:** {final_result['type']}  
**Decision Method:** {final_result['model']}  
**Text Analysis Time:** {safe_float(analysis.get("processing_seconds")):.3f} seconds  
**Transformer Used:** {"Yes" if analysis.get("transformer_used") else "No — adaptive fast path"}  

**Decision Reason:**  
{final_result['reason']}

---

### Script Analysis

**Detected Script:** {script_analysis.get('primary', 'Unknown')}  
**Script Characters:** {script_analysis.get('total_script_characters', 0)}  
**Script Counts:** {script_count_text}  
**Mixed Script:** {'Yes' if script_analysis.get('is_mixed_script') else 'No'}

---

### Script-Constrained Candidate Scores

{candidate_table}

---

### Transformer Predictions

{transformer_text}{transformer_note}

---

### Custom ML Predictions

{custom_text}

---

### Language-Specific Lexical Evidence

{lexical_text}

---

### Baseline Predictions — Diagnostic Only

{baseline_text}

---

### Roman Urdu / Code-Mixed Analysis

**Roman Urdu Score:** {roman_analysis.get('roman_score', 0)}  
**Strong Roman Urdu Score:** {roman_analysis.get('strong_roman_score', 0)}  
**Ambiguous Score:** {roman_analysis.get('ambiguous_score', 0)}  
**English/Technical Score:** {roman_analysis.get('english_score', 0)}  
**Strong Matches:** {strong_matches}  
**Ambiguous Matches:** {ambiguous_matches}  
**English/Technical Matches:** {english_matches}

---

### Cleaned Text Preview

{preview}
""".strip()
