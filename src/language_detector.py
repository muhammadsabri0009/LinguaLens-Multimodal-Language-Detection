import os

import joblib
import numpy as np

from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException

from src.preprocessing import preprocess_text
from src.roman_urdu_detector import analyze_roman_urdu
from src.script_detector import detect_script
from src.transformer_detector import predict_transformer_language


DetectorFactory.seed = 0

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

CUSTOM_MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "custom_language_model.joblib",
)

TEXT_PREVIEW_CHARS = 1500

LANGUAGE_NAMES = {
    "af": "Afrikaans",
    "ar": "Arabic",
    "bg": "Bulgarian",
    "bn": "Bengali",
    "ca": "Catalan",
    "cs": "Czech",
    "cy": "Welsh",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "et": "Estonian",
    "fa": "Persian",
    "fi": "Finnish",
    "fr": "French",
    "gu": "Gujarati",
    "he": "Hebrew",
    "hi": "Hindi",
    "hr": "Croatian",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "kn": "Kannada",
    "ko": "Korean",
    "lt": "Lithuanian",
    "lv": "Latvian",
    "mk": "Macedonian",
    "ml": "Malayalam",
    "mr": "Marathi",
    "ne": "Nepali",
    "nl": "Dutch",
    "no": "Norwegian",
    "pa": "Punjabi",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sk": "Slovak",
    "sl": "Slovenian",
    "so": "Somali",
    "sq": "Albanian",
    "sv": "Swedish",
    "sw": "Swahili",
    "ta": "Tamil",
    "te": "Telugu",
    "th": "Thai",
    "tl": "Tagalog",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "ur": "Urdu",
    "vi": "Vietnamese",
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "zh-tw": "Chinese",
}

_custom_model = None


def get_language_name(code: str) -> str:
    normalized_code = str(code).strip().lower()

    return LANGUAGE_NAMES.get(
        normalized_code,
        normalized_code.upper(),
    )


def load_custom_model():
    global _custom_model

    if _custom_model is not None:
        return _custom_model

    if not os.path.exists(CUSTOM_MODEL_PATH):
        return None

    try:
        _custom_model = joblib.load(
            CUSTOM_MODEL_PATH
        )
    except Exception:
        return None

    return _custom_model


def get_baseline_predictions(
    text: str,
    limit: int = 3,
) -> list[dict]:
    try:
        predictions = detect_langs(text)
    except LangDetectException:
        return []

    results = []

    for prediction in predictions[:limit]:
        results.append(
            {
                "code": prediction.lang,
                "language": get_language_name(
                    prediction.lang
                ),
                "confidence": round(
                    float(prediction.prob) * 100,
                    2,
                ),
            }
        )

    return results


def get_custom_ml_predictions(
    text: str,
    limit: int = 3,
) -> list[dict]:
    model = load_custom_model()

    if model is None:
        return []

    try:
        probabilities = model.predict_proba(
            [text]
        )[0]

        classes = model.classes_

        top_indices = np.argsort(
            probabilities
        )[::-1][:limit]

        results = []

        for index in top_indices:
            code = str(
                classes[index]
            ).strip().lower()

            confidence = round(
                float(probabilities[index]) * 100,
                2,
            )

            results.append(
                {
                    "code": code,
                    "language": get_language_name(
                        code
                    ),
                    "confidence": confidence,
                }
            )

        return results

    except Exception:
        return []


def get_transformer_predictions(
    text: str,
    limit: int = 3,
) -> tuple[list[dict], str | None]:
    try:
        transformer_result = (
            predict_transformer_language(
                text=text,
                top_k=limit,
            )
        )

        results = []

        for prediction in transformer_result[
            "top_predictions"
        ]:
            code = str(
                prediction["language_code"]
            ).strip().lower()

            results.append(
                {
                    "code": code,
                    "language": prediction[
                        "language"
                    ],
                    "confidence": round(
                        float(
                            prediction[
                                "confidence_percentage"
                            ]
                        ),
                        2,
                    ),
                }
            )

        return results, None

    except Exception as error:
        return [], str(error)


def format_predictions(
    predictions: list[dict],
    model_name: str = "Model",
    error_message: str | None = None,
) -> str:
    if not predictions:
        if error_message:
            return (
                f"{model_name} was unavailable "
                "for this request.\n\n"
                f"**Details:** {error_message}"
            )

        return "No confident prediction found."

    lines = []

    top_confidence = predictions[0][
        "confidence"
    ]

    if top_confidence < 40:
        lines.append(
            f"⚠️ {model_name} confidence is low. "
            "The input may be short, code-mixed, "
            "noisy, or outside the model's trained "
            "language classes."
        )

        lines.append("")

    for index, prediction in enumerate(
        predictions,
        start=1,
    ):
        lines.append(
            f"{index}. "
            f"{prediction['language']} "
            f"({prediction['code']}) — "
            f"{prediction['confidence']:.2f}%"
        )

    return "\n".join(lines)


def get_matching_predictions(
    target_code: str,
    predictions: list[dict],
) -> list[dict]:
    return [
        prediction
        for prediction in predictions
        if prediction["code"] == target_code
    ]


def decide_final_language(
    script: str,
    roman_analysis: dict,
    baseline_predictions: list[dict],
    custom_predictions: list[dict],
    transformer_predictions: list[dict],
) -> dict:
    best_baseline = (
        baseline_predictions[0]
        if baseline_predictions
        else None
    )

    best_custom = (
        custom_predictions[0]
        if custom_predictions
        else None
    )

    best_transformer = (
        transformer_predictions[0]
        if transformer_predictions
        else None
    )

    if (
        best_transformer
        and best_transformer["code"] == "en"
        and best_transformer["confidence"] >= 85
        and roman_analysis[
            "strong_roman_score"
        ] < 2
    ):
        return {
            "language": "English",
            "confidence": best_transformer[
                "confidence"
            ],
            "type": "Single-language text",
            "model": "XLM-RoBERTa Transformer",
            "reason": (
                "The transformer strongly predicts "
                "English, and no strong Roman Urdu "
                "pattern was found."
            ),
        }

    if (
        not best_transformer
        and best_baseline
        and best_baseline["code"] == "en"
        and best_baseline["confidence"] >= 80
        and roman_analysis[
            "strong_roman_score"
        ] < 2
    ):
        return {
            "language": "English",
            "confidence": best_baseline[
                "confidence"
            ],
            "type": "Single-language text",
            "model": "Baseline + Hybrid Rule",
            "reason": (
                "The baseline model strongly predicts "
                "English, and no strong Roman Urdu "
                "pattern was found."
            ),
        }

    if (
        script == "Latin"
        and roman_analysis["is_code_mixed"]
    ):
        return {
            "language": "Roman Urdu + English",
            "confidence": 85.0,
            "type": "Code-mixed text",
            "model": (
                "Roman Urdu Rule Layer "
                "+ Hybrid Decision"
            ),
            "reason": (
                "Strong Roman Urdu words and English "
                "or technical words were found together."
            ),
        }

    if (
        script == "Latin"
        and roman_analysis["is_roman_urdu"]
    ):
        return {
            "language": "Roman Urdu",
            "confidence": 80.0,
            "type": "Roman Urdu text",
            "model": "Roman Urdu Rule Layer",
            "reason": (
                "Multiple strong Roman Urdu words "
                "were found in Latin script."
            ),
        }

    if best_transformer:
        matching_baseline = (
            get_matching_predictions(
                best_transformer["code"],
                baseline_predictions,
            )
        )

        matching_custom = (
            get_matching_predictions(
                best_transformer["code"],
                custom_predictions,
            )
        )

        supporting_predictions = (
            matching_baseline
            + matching_custom
        )

        if (
            best_transformer["confidence"] >= 45
            and supporting_predictions
        ):
            confidence_values = [
                best_transformer["confidence"],
                *[
                    prediction["confidence"]
                    for prediction
                    in supporting_predictions
                ],
            ]

            consensus_confidence = round(
                sum(confidence_values)
                / len(confidence_values),
                2,
            )

            supporting_models = []

            if matching_baseline:
                supporting_models.append(
                    "baseline"
                )

            if matching_custom:
                supporting_models.append(
                    "custom ML"
                )

            support_text = " and ".join(
                supporting_models
            )

            return {
                "language": best_transformer[
                    "language"
                ],
                "confidence": (
                    consensus_confidence
                ),
                "type": "Single-language text",
                "model": (
                    "Transformer "
                    "+ Hybrid Consensus"
                ),
                "reason": (
                    "The XLM-RoBERTa transformer "
                    "prediction is supported by the "
                    f"{support_text} model."
                ),
            }

    if (
        best_transformer
        and best_transformer[
            "confidence"
        ] >= 60
    ):
        return {
            "language": best_transformer[
                "language"
            ],
            "confidence": best_transformer[
                "confidence"
            ],
            "type": "Single-language text",
            "model": "XLM-RoBERTa Transformer",
            "reason": (
                "The transformer produced the "
                "strongest high-confidence "
                "language prediction."
            ),
        }

    if (
        best_custom
        and best_custom["confidence"] >= 55
    ):
        return {
            "language": best_custom[
                "language"
            ],
            "confidence": best_custom[
                "confidence"
            ],
            "type": "Single-language text",
            "model": "Custom ML Model",
            "reason": (
                "Prediction selected from the "
                "trained TF-IDF and Logistic "
                "Regression model."
            ),
        }

    if best_baseline:
        return {
            "language": best_baseline[
                "language"
            ],
            "confidence": best_baseline[
                "confidence"
            ],
            "type": "Single-language text",
            "model": (
                "Baseline Language Detector"
            ),
            "reason": (
                "The transformer and custom model "
                "were not confident enough, so the "
                "baseline prediction was selected."
            ),
        }

    if best_transformer:
        return {
            "language": best_transformer[
                "language"
            ],
            "confidence": best_transformer[
                "confidence"
            ],
            "type": (
                "Low-confidence prediction"
            ),
            "model": "XLM-RoBERTa Transformer",
            "reason": (
                "Only a low-confidence transformer "
                "prediction was available."
            ),
        }

    return {
        "language": "Unknown",
        "confidence": 0.0,
        "type": "Uncertain",
        "model": "None",
        "reason": (
            "The input was too short, unclear, "
            "or did not contain enough usable "
            "language information."
        ),
    }


def create_text_preview(
    text: str,
) -> str:
    preview = text[:TEXT_PREVIEW_CHARS]

    if len(text) > TEXT_PREVIEW_CHARS:
        preview += (
            "\n\n... [Preview shortened]"
        )

    return preview


def detect_language_preview(
    text: str,
) -> str:
    cleaned_text = preprocess_text(text)

    if not cleaned_text:
        return "Please enter some text first."

    if len(cleaned_text) < 3:
        return (
            "Input is too short for reliable "
            "detection."
        )

    script = detect_script(
        cleaned_text
    )

    roman_analysis = analyze_roman_urdu(
        cleaned_text
    )

    baseline_predictions = (
        get_baseline_predictions(
            cleaned_text
        )
    )

    custom_predictions = (
        get_custom_ml_predictions(
            cleaned_text
        )
    )

    (
        transformer_predictions,
        transformer_error,
    ) = get_transformer_predictions(
        cleaned_text
    )

    final_result = decide_final_language(
        script=script,
        roman_analysis=roman_analysis,
        baseline_predictions=(
            baseline_predictions
        ),
        custom_predictions=(
            custom_predictions
        ),
        transformer_predictions=(
            transformer_predictions
        ),
    )

    strong_matches = ", ".join(
        roman_analysis[
            "strong_roman_matches"
        ]
    ) or "None"

    ambiguous_matches = ", ".join(
        roman_analysis[
            "ambiguous_matches"
        ]
    ) or "None"

    roman_matches = ", ".join(
        roman_analysis[
            "roman_matches"
        ]
    ) or "None"

    english_matches = ", ".join(
        roman_analysis[
            "english_matches"
        ]
    ) or "None"

    transformer_predictions_text = (
        format_predictions(
            transformer_predictions,
            model_name=(
                "XLM-RoBERTa transformer"
            ),
            error_message=transformer_error,
        )
    )

    custom_predictions_text = (
        format_predictions(
            custom_predictions,
            model_name="Custom ML model",
        )
    )

    baseline_predictions_text = (
        format_predictions(
            baseline_predictions,
            model_name="Baseline model",
        )
    )

    cleaned_text_preview = (
        create_text_preview(
            cleaned_text
        )
    )

    final_language = str(
        final_result.get(
            "language",
            "",
        )
    ).casefold()

    roman_section = ""
    roman_stack_label = ""

    if "roman urdu" in final_language:
        roman_section = f"""

---

### Roman Urdu / Code-Mixed Analysis

**Roman Urdu Score:** {roman_analysis["roman_score"]}  
**Strong Roman Urdu Score:** {roman_analysis["strong_roman_score"]}  
**Ambiguous Roman Urdu Score:** {roman_analysis["ambiguous_score"]}  
**English Tech Word Score:** {roman_analysis["english_score"]}  

**Strong Roman Urdu Matches:** {strong_matches}  
**Ambiguous Matches:** {ambiguous_matches}  
**All Roman Urdu Matches:** {roman_matches}  
**English/Tech Matches:** {english_matches}
"""
        roman_stack_label = " + Roman Urdu Rules"

    return f"""
## LinguaLens Detection Result

### Final Best Result

**Detected Language:** {final_result["language"]}  
**Confidence:** {final_result["confidence"]:.2f}%  
**Text Type:** {final_result["type"]}  
**Selected Model:** {final_result["model"]}  

**Decision Reason:**  
{final_result["reason"]}

---

### Script Analysis

**Detected Script:** {script}

---

### Transformer Model Predictions

{transformer_predictions_text}

---

### Custom ML Model Predictions

{custom_predictions_text}

---

### Baseline Model Predictions

{baseline_predictions_text}
{roman_section}

---

### Cleaned Text Preview

{cleaned_text_preview}

---

### Active Detection Stack

XLM-RoBERTa Transformer + Custom TF-IDF Model + Baseline Detector + Script Analysis{roman_stack_label} + Hybrid Decision Layer
"""
