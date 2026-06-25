import re
import threading

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_NAME = "papluca/xlm-roberta-base-language-detection"
MAX_TOKEN_LENGTH = 256
MAX_INPUT_CHARACTERS = 4000
DEFAULT_TOP_K = 3

LANGUAGE_NAMES = {
    "ar": "Arabic",
    "bg": "Bulgarian",
    "de": "German",
    "el": "Modern Greek",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "hi": "Hindi",
    "it": "Italian",
    "ja": "Japanese",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "sw": "Swahili",
    "th": "Thai",
    "tr": "Turkish",
    "ur": "Urdu",
    "vi": "Vietnamese",
    "zh": "Chinese",
}

_tokenizer = None
_model = None
_device = None

_model_load_lock = threading.Lock()
_inference_lock = threading.Lock()


def normalize_transformer_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    normalized_text = re.sub(r"\s+", " ", text).strip()

    if len(normalized_text) <= MAX_INPUT_CHARACTERS:
        return normalized_text

    section_size = MAX_INPUT_CHARACTERS // 3

    beginning = normalized_text[:section_size]

    middle_start = max(
        0,
        (len(normalized_text) // 2) - (section_size // 2),
    )
    middle = normalized_text[
        middle_start:middle_start + section_size
    ]

    ending = normalized_text[-section_size:]

    return f"{beginning} {middle} {ending}"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def get_device_name() -> str:
    device = get_device()

    if device.type == "cuda":
        try:
            return torch.cuda.get_device_name(0)
        except Exception:
            return "CUDA GPU"

    return "CPU"


def load_transformer_model():
    global _tokenizer
    global _model
    global _device

    if _tokenizer is not None and _model is not None:
        return _tokenizer, _model, _device

    with _model_load_lock:
        if _tokenizer is not None and _model is not None:
            return _tokenizer, _model, _device

        try:
            _device = get_device()

            _tokenizer = AutoTokenizer.from_pretrained(
                MODEL_NAME,
            )

            _model = AutoModelForSequenceClassification.from_pretrained(
                MODEL_NAME,
            )

            _model.to(_device)
            _model.eval()

        except Exception as error:
            _tokenizer = None
            _model = None
            _device = None

            raise RuntimeError(
                "The transformer language model could not be loaded. "
                "Check your internet connection during the first model "
                f"download. Original error: {str(error)}"
            ) from error

    return _tokenizer, _model, _device


def get_language_name(language_code: str) -> str:
    normalized_code = str(language_code).strip().lower()

    return LANGUAGE_NAMES.get(
        normalized_code,
        normalized_code.upper(),
    )


def get_model_label(model, label_index: int) -> str:
    id_to_label = model.config.id2label

    label = id_to_label.get(label_index)

    if label is None:
        label = id_to_label.get(str(label_index))

    if label is None:
        return str(label_index)

    return str(label).strip().lower()


def predict_transformer_language(
    text: str,
    top_k: int = DEFAULT_TOP_K,
) -> dict:
    prepared_text = normalize_transformer_text(text)

    if not prepared_text:
        raise ValueError(
            "Please provide valid text for transformer detection."
        )

    tokenizer, model, device = load_transformer_model()

    try:
        requested_top_k = int(top_k)
    except (TypeError, ValueError):
        requested_top_k = DEFAULT_TOP_K

    requested_top_k = max(
        1,
        min(
            requested_top_k,
            int(model.config.num_labels),
        ),
    )

    encoded_input = tokenizer(
        prepared_text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_TOKEN_LENGTH,
        padding=False,
    )

    encoded_input = {
        name: tensor.to(device)
        for name, tensor in encoded_input.items()
    }

    with _inference_lock:
        with torch.inference_mode():
            model_output = model(**encoded_input)
            probabilities = torch.softmax(
                model_output.logits,
                dim=-1,
            )[0]

    confidence_values, label_indices = torch.topk(
        probabilities,
        k=requested_top_k,
    )

    top_predictions = []

    for confidence, label_index in zip(
        confidence_values,
        label_indices,
    ):
        language_code = get_model_label(
            model,
            int(label_index.item()),
        )

        top_predictions.append(
            {
                "language": get_language_name(language_code),
                "language_code": language_code,
                "confidence": float(confidence.item()),
                "confidence_percentage": round(
                    float(confidence.item()) * 100,
                    2,
                ),
            }
        )

    best_prediction = top_predictions[0]

    return {
        "model": "XLM-RoBERTa Language Detection",
        "model_name": MODEL_NAME,
        "device": device.type.upper(),
        "device_name": get_device_name(),
        "input_characters": len(prepared_text),
        "best_language": best_prediction["language"],
        "best_language_code": best_prediction["language_code"],
        "confidence": best_prediction["confidence"],
        "confidence_percentage": best_prediction[
            "confidence_percentage"
        ],
        "top_predictions": top_predictions,
    }


def format_transformer_result(
    result: dict,
) -> str:
    prediction_lines = []

    for position, prediction in enumerate(
        result["top_predictions"],
        start=1,
    ):
        prediction_lines.append(
            f"{position}. {prediction['language']} "
            f"({prediction['language_code']}) — "
            f"{prediction['confidence_percentage']:.2f}%"
        )

    predictions_text = "\n".join(prediction_lines)

    return f"""
Transformer Language Detection Result

Best Language: {result["best_language"]}
Language Code: {result["best_language_code"]}
Confidence: {result["confidence_percentage"]:.2f}%
Model: {result["model"]}
Device: {result["device_name"]}

Top Predictions:
{predictions_text}
""".strip()


def test_transformer_detector(
    text: str,
) -> str:
    try:
        result = predict_transformer_language(
            text=text,
            top_k=3,
        )

        return format_transformer_result(result)

    except Exception as error:
        return f"Transformer detection failed: {str(error)}"