from __future__ import annotations

import inspect
import os
import threading
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from faster_whisper.vad import VadOptions

from src.language_detector import (
    get_language_name,
    get_transformer_predictions,
)


try:
    from src.language_detector import get_custom_ml_predictions
except ImportError:

    def get_custom_ml_predictions(
        text: str,
        limit: int = 5,
    ) -> list[dict]:
        return []


try:
    from src.language_detector import get_baseline_predictions
except ImportError:

    def get_baseline_predictions(
        text: str,
        limit: int = 3,
    ) -> list[dict]:
        return []


WHISPER_MODEL_SIZE = (
    os.getenv(
        "LINGUALENS_WHISPER_MODEL",
        "small",
    ).strip()
    or "small"
)

WHISPER_COMPUTE_TYPE = (
    os.getenv(
        "LINGUALENS_WHISPER_COMPUTE",
        "int8_float32",
    ).strip()
    or "int8_float32"
)

WHISPER_DEVICE = "cpu"

SAMPLE_RATE = 16000
MAX_AUDIO_SIZE_MB = 50
MAX_HINT_CHARACTERS = 350
MAX_TRANSCRIPT_CHARS = 3000
MAX_TIMELINE_SEGMENTS = 18

AUDIO_MODE_CHOICES = [
    "Maximum Accuracy",
    "Balanced",
    "Fast",
]

SUPPORTED_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".flac",
    ".ogg",
    ".webm",
    ".mp4",
    ".aac",
    ".wma",
    ".mpeg",
    ".mpga",
}

CODE_ALIASES = {
    "cmn": "zh",
    "yue": "zh",
    "zh-cn": "zh",
    "zh-tw": "zh",
    "zh-hans": "zh",
    "zh-hant": "zh",
    "nb": "no",
    "nn": "no",
    "iw": "he",
    "fil": "tl",
    "pan": "pa",
    "pnb": "pa",
    "fas": "fa",
    "pes": "fa",
}

SPECIAL_NAMES = {
    "zh": "Chinese",
    "la": "Latin",
}

RARE_TIE_BREAK = {
    "la": -3.0,
    "eo": -1.5,
    "ia": -1.5,
    "sa": -1.5,
}

_model: WhisperModel | None = None
_model_lock = threading.Lock()
_inference_lock = threading.Lock()


def canonical(code: Any) -> str:
    value = (
        str(code or "")
        .strip()
        .lower()
        .replace("_", "-")
    )

    if ":" in value:
        value = value.split(":", 1)[0]

    return CODE_ALIASES.get(
        value,
        value,
    )


def language_name(code: Any) -> str:
    code = canonical(code)

    if code in SPECIAL_NAMES:
        return SPECIAL_NAMES[code]

    name = get_language_name(code)

    if name and name != "Unknown":
        return name

    return code.upper()


def number(
    value: Any,
    default: float = 0.0,
) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def clamp(
    value: float,
    low: float = 0.0,
    high: float = 100.0,
) -> float:
    return max(
        low,
        min(
            float(value),
            high,
        ),
    )


def create_vad_options() -> VadOptions:
    """
    Return a VadOptions object instead of a plain dictionary.

    This prevents:
    AttributeError: 'dict' object has no attribute 'threshold'
    """

    return VadOptions(
        threshold=0.42,
        min_speech_duration_ms=180,
        min_silence_duration_ms=350,
        speech_pad_ms=300,
    )


def normalize_path(
    audio_path: Any,
) -> str:
    if audio_path is None:
        return ""

    if isinstance(audio_path, dict):
        return str(
            audio_path.get(
                "path",
                "",
            )
        )

    return str(audio_path)


def validate_audio(
    audio_path: Any,
) -> tuple[bool, str]:
    path = normalize_path(
        audio_path
    )

    if not path:
        return (
            False,
            "Please upload or record an audio file first.",
        )

    if not os.path.exists(path):
        return (
            False,
            "The uploaded audio file could not be found.",
        )

    extension = Path(
        path
    ).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        return (
            False,
            (
                "Unsupported audio format. Use WAV, MP3, M4A, "
                "FLAC, OGG, WEBM, MP4, AAC, WMA, MPEG, or MPGA."
            ),
        )

    size_mb = (
        os.path.getsize(path)
        / (1024 * 1024)
    )

    if size_mb <= 0:
        return (
            False,
            "The uploaded audio file is empty.",
        )

    if size_mb > MAX_AUDIO_SIZE_MB:
        return (
            False,
            (
                f"Maximum allowed audio size is "
                f"{MAX_AUDIO_SIZE_MB} MB."
            ),
        )

    return True, ""


def load_model() -> WhisperModel:
    global _model

    if _model is not None:
        return _model

    with _model_lock:
        if _model is None:
            try:
                _model = WhisperModel(
                    WHISPER_MODEL_SIZE,
                    device=WHISPER_DEVICE,
                    compute_type=WHISPER_COMPUTE_TYPE,
                )

            except Exception as error:
                _model = None

                raise RuntimeError(
                    (
                        "The Whisper model could not be loaded. "
                        "Check that faster-whisper is installed and "
                        "the model was downloaded successfully. "
                        f"Original error: {error}"
                    )
                ) from error

    return _model


def settings(
    mode: str,
) -> dict:
    if mode == "Fast":
        return {
            "beam": 2,
            "lid_segments": 1,
            "windows": 0,
            "window_seconds": 8,
            "words": False,
        }

    if mode == "Balanced":
        return {
            "beam": 4,
            "lid_segments": 2,
            "windows": 2,
            "window_seconds": 7,
            "words": True,
        }

    return {
        "beam": 6,
        "lid_segments": 3,
        "windows": 3,
        "window_seconds": 7,
        "words": True,
    }


def accepted(
    function: Any,
    options: dict,
) -> dict:
    try:
        parameters = inspect.signature(
            function
        ).parameters

        return {
            key: value
            for key, value
            in options.items()
            if (
                key in parameters
                and value is not None
            )
        }

    except (TypeError, ValueError):
        return {
            key: value
            for key, value
            in options.items()
            if value is not None
        }


def prepare_audio(
    path: str,
) -> np.ndarray:
    try:
        audio = np.asarray(
            decode_audio(
                path,
                sampling_rate=SAMPLE_RATE,
            ),
            dtype=np.float32,
        ).reshape(-1)

    except Exception as error:
        raise ValueError(
            (
                "The audio file could not be decoded. "
                f"Original error: {error}"
            )
        ) from error

    if audio.size == 0:
        raise ValueError(
            "The recording contains no decodable audio."
        )

    peak = float(
        np.max(
            np.abs(audio)
        )
    )

    if peak > 1:
        audio = audio / peak

    # Trim only quiet audio at the beginning and end.
    # Silence inside the recording remains available to Whisper VAD.
    frame = int(
        SAMPLE_RATE * 0.05
    )

    if audio.size >= frame * 8:
        count = (
            audio.size
            // frame
        )

        frames = audio[
            : count * frame
        ].reshape(
            count,
            frame,
        )

        rms = np.sqrt(
            np.mean(
                frames * frames,
                axis=1,
            )
            + 1e-12
        )

        threshold = max(
            float(
                np.percentile(
                    rms,
                    20,
                )
            )
            * 2.2,
            0.003,
        )

        active = np.flatnonzero(
            rms >= threshold
        )

        if active.size:
            first = max(
                int(active[0]) - 4,
                0,
            )

            last = min(
                int(active[-1]) + 5,
                count,
            )

            trimmed = audio[
                first * frame:
                last * frame
            ]

            if (
                trimmed.size
                >= SAMPLE_RATE
            ):
                audio = trimmed

    duration = (
        audio.size
        / SAMPLE_RATE
    )

    if duration < 1.5:
        raise ValueError(
            (
                "The recording is too short. "
                "Speak a complete sentence for "
                "at least five seconds."
            )
        )

    return audio


def normalize_predictions(
    items: list[dict],
    limit: int = 8,
) -> list[dict]:
    merged: dict[
        str,
        float,
    ] = defaultdict(float)

    for item in items:
        code = canonical(
            item.get("code")
        )

        if code:
            merged[code] = max(
                merged[code],
                clamp(
                    number(
                        item.get(
                            "confidence"
                        )
                    )
                ),
            )

    output = [
        {
            "code": code,
            "language": language_name(code),
            "confidence": round(
                confidence,
                2,
            ),
        }
        for code, confidence
        in merged.items()
    ]

    return sorted(
        output,
        key=lambda item: (
            item["confidence"]
        ),
        reverse=True,
    )[:limit]


def raw_lid_predictions(
    items: Any,
    fallback_code: Any,
    fallback_probability: Any,
) -> list[dict]:
    predictions = []

    if items:
        for item in items:
            try:
                code, probability = item
            except (TypeError, ValueError):
                continue

            predictions.append(
                {
                    "code": code,
                    "confidence": (
                        number(probability)
                        * 100
                    ),
                }
            )

    if not predictions:
        predictions = [
            {
                "code": fallback_code,
                "confidence": (
                    number(
                        fallback_probability
                    )
                    * 100
                ),
            }
        ]

    return normalize_predictions(
        predictions
    )


def detect_raw_language(
    model: WhisperModel,
    audio: np.ndarray,
    lid_segments: int,
) -> list[dict]:
    """
    Detect spoken language directly from the audio.

    The direct detect_language route requires VadOptions,
    not a raw Python dictionary.
    """

    method = getattr(
        model,
        "detect_language",
        None,
    )

    if callable(method):
        options = accepted(
            method,
            {
                "audio": audio,
                "vad_filter": True,
                "vad_parameters": create_vad_options(),
                "language_detection_segments": lid_segments,
                "language_detection_threshold": 0.30,
            },
        )

        result = method(
            **options
        )

        if (
            not isinstance(result, tuple)
            or len(result) < 2
        ):
            raise RuntimeError(
                (
                    "The faster-whisper language detector "
                    "returned an unexpected result."
                )
            )

        code = result[0]
        probability = result[1]

        all_probabilities = (
            result[2]
            if len(result) >= 3
            else None
        )

        return raw_lid_predictions(
            all_probabilities,
            code,
            probability,
        )

    # Compatibility fallback for older faster-whisper versions.
    generator, information = model.transcribe(
        audio,
        **accepted(
            model.transcribe,
            {
                "task": "transcribe",
                "language": None,
                "beam_size": 1,
                "best_of": 1,
                "temperature": 0.0,
                "condition_on_previous_text": False,
                "vad_filter": True,
                "vad_parameters": create_vad_options(),
                "language_detection_segments": lid_segments,
                "language_detection_threshold": 0.30,
            },
        ),
    )

    # Consume the generator so transcription and language detection run.
    list(generator)

    return raw_lid_predictions(
        getattr(
            information,
            "all_language_probs",
            None,
        ),
        getattr(
            information,
            "language",
            "",
        ),
        getattr(
            information,
            "language_probability",
            0,
        ),
    )


def audio_windows(
    audio: np.ndarray,
    count: int,
    seconds: float,
) -> list[np.ndarray]:
    if (
        count <= 0
        or (
            audio.size
            / SAMPLE_RATE
            < 8
        )
    ):
        return []

    size = int(
        seconds
        * SAMPLE_RATE
    )

    if audio.size <= size:
        return []

    starts = np.linspace(
        0,
        audio.size - size,
        num=count,
        dtype=int,
    )

    unique_starts = sorted(
        set(starts)
    )

    return [
        audio[
            int(start):
            int(start) + size
        ]
        for start
        in unique_starts
    ]


def acoustic_evidence(
    model: WhisperModel,
    audio: np.ndarray,
    mode: str,
) -> dict:
    configuration = settings(
        mode
    )

    full_predictions = detect_raw_language(
        model,
        audio,
        configuration[
            "lid_segments"
        ],
    )

    window_predictions = []
    votes: Counter[str] = Counter()

    windows = audio_windows(
        audio,
        configuration["windows"],
        configuration[
            "window_seconds"
        ],
    )

    for window in windows:
        try:
            predictions = detect_raw_language(
                model,
                window,
                1,
            )

        except Exception:
            continue

        if predictions:
            window_predictions.append(
                predictions
            )

            votes[
                canonical(
                    predictions[0][
                        "code"
                    ]
                )
            ] += 1

    full_map = {
        canonical(
            item["code"]
        ): number(
            item["confidence"]
        )
        for item
        in full_predictions
    }

    probability_sum: defaultdict[
        str,
        float,
    ] = defaultdict(float)

    for predictions in window_predictions:
        for item in predictions:
            probability_sum[
                canonical(
                    item["code"]
                )
            ] += number(
                item["confidence"]
            )

    total_windows = len(
        window_predictions
    )

    codes = (
        set(full_map)
        | set(
            probability_sum
        )
    )

    combined = []

    for code in codes:
        full_score = full_map.get(
            code,
            0,
        )

        window_average = (
            probability_sum.get(
                code,
                0,
            )
            / total_windows
            if total_windows
            else 0
        )

        vote_share = (
            votes.get(
                code,
                0,
            )
            / total_windows
            * 100
            if total_windows
            else 0
        )

        score = (
            full_score
            if not total_windows
            else (
                full_score * 0.65
                + window_average * 0.25
                + vote_share * 0.10
            )
        )

        combined.append(
            {
                "code": code,
                "language": language_name(
                    code
                ),
                "confidence": round(
                    score,
                    2,
                ),
                "full_confidence": round(
                    full_score,
                    2,
                ),
                "window_share": round(
                    vote_share,
                    2,
                ),
            }
        )

    combined.sort(
        key=lambda item: (
            item["confidence"]
        ),
        reverse=True,
    )

    return {
        "predictions": combined[:8],
        "window_count": total_windows,
    }


def transcript_text(
    segments: list[Any],
) -> str:
    return " ".join(
        str(
            getattr(
                segment,
                "text",
                "",
            )
        ).strip()
        for segment
        in segments
        if str(
            getattr(
                segment,
                "text",
                "",
            )
        ).strip()
    ).strip()


def transcript_quality(
    segments: list[Any],
) -> dict:
    if not segments:
        return {
            "score": 0.0,
            "label": "Low",
            "log": -2.0,
            "no_speech": 1.0,
            "compression": 3.0,
        }

    duration_total = 0.0
    log_total = 0.0
    silence_total = 0.0
    compression_total = 0.0
    word_probabilities = []

    for segment in segments:
        start = number(
            getattr(
                segment,
                "start",
                0,
            )
        )

        end = number(
            getattr(
                segment,
                "end",
                start,
            ),
            start,
        )

        duration = max(
            end - start,
            0.1,
        )

        duration_total += duration

        log_total += (
            number(
                getattr(
                    segment,
                    "avg_logprob",
                    -1,
                ),
                -1,
            )
            * duration
        )

        silence_total += (
            number(
                getattr(
                    segment,
                    "no_speech_prob",
                    0.5,
                ),
                0.5,
            )
            * duration
        )

        compression_total += (
            number(
                getattr(
                    segment,
                    "compression_ratio",
                    1,
                ),
                1,
            )
            * duration
        )

        words = (
            getattr(
                segment,
                "words",
                None,
            )
            or []
        )

        for word in words:
            probability = getattr(
                word,
                "probability",
                None,
            )

            if probability is not None:
                word_probabilities.append(
                    number(probability)
                )

    divisor = max(
        duration_total,
        0.1,
    )

    average_log = (
        log_total
        / divisor
    )

    average_silence = (
        silence_total
        / divisor
    )

    average_compression = (
        compression_total
        / divisor
    )

    average_word = (
        sum(
            word_probabilities
        )
        / len(
            word_probabilities
        )
        if word_probabilities
        else None
    )

    log_score = clamp(
        (
            average_log
            + 1.5
        )
        / 1.5
        * 100
    )

    speech_score = clamp(
        (
            1
            - average_silence
        )
        * 100
    )

    compression_score = clamp(
        100
        - max(
            average_compression
            - 1.8,
            0,
        )
        * 45
    )

    word_score = (
        clamp(
            average_word
            * 100
        )
        if average_word
        is not None
        else log_score
    )

    score = round(
        log_score * 0.35
        + speech_score * 0.25
        + compression_score * 0.20
        + word_score * 0.20,
        2,
    )

    if score >= 78:
        label = "High"
    elif score >= 50:
        label = "Medium"
    else:
        label = "Low"

    return {
        "score": score,
        "label": label,
        "log": round(
            average_log,
            4,
        ),
        "no_speech": round(
            average_silence,
            4,
        ),
        "compression": round(
            average_compression,
            4,
        ),
    }


def transcribe(
    model: WhisperModel,
    audio: np.ndarray,
    mode: str,
    language: str | None,
    hints: str = "",
) -> dict:
    configuration = settings(
        mode
    )

    options = accepted(
        model.transcribe,
        {
            "task": "transcribe",
            "language": language,
            "beam_size": configuration[
                "beam"
            ],
            "best_of": configuration[
                "beam"
            ],
            "patience": (
                1.1
                if mode
                == "Maximum Accuracy"
                else 1.0
            ),
            "temperature": 0.0,
            "condition_on_previous_text": False,
            "word_timestamps": configuration[
                "words"
            ],
            "vad_filter": True,
            "vad_parameters": create_vad_options(),
            "compression_ratio_threshold": 2.4,
            "log_prob_threshold": -1.0,
            "no_speech_threshold": 0.6,
            "hotwords": (
                hints
                or None
            ),
        },
    )

    generator, information = model.transcribe(
        audio,
        **options,
    )

    segments = list(
        generator
    )

    return {
        "segments": segments,
        "transcript": transcript_text(
            segments
        ),
        "quality": transcript_quality(
            segments
        ),
        "duration": number(
            getattr(
                information,
                "duration",
                (
                    audio.size
                    / SAMPLE_RATE
                ),
            ),
            (
                audio.size
                / SAMPLE_RATE
            ),
        ),
        "speech_duration": number(
            getattr(
                information,
                "duration_after_vad",
                (
                    audio.size
                    / SAMPLE_RATE
                ),
            ),
            (
                audio.size
                / SAMPLE_RATE
            ),
        ),
    }


def text_evidence(
    text: str,
) -> dict:
    text = " ".join(
        str(
            text
            or ""
        ).split()
    ).strip()

    if not text:
        return {
            "transformer": [],
            "custom": [],
            "baseline": [],
        }

    try:
        transformer_result = (
            get_transformer_predictions(
                text,
                limit=5,
            )
        )

        if (
            isinstance(
                transformer_result,
                tuple,
            )
        ):
            transformer_predictions = (
                transformer_result[0]
            )
        else:
            transformer_predictions = (
                transformer_result
            )

    except Exception:
        transformer_predictions = []

    try:
        custom_predictions = (
            get_custom_ml_predictions(
                text,
                limit=5,
            )
        )

    except Exception:
        custom_predictions = []

    try:
        baseline_predictions = (
            get_baseline_predictions(
                text,
                limit=3,
            )
        )

    except Exception:
        baseline_predictions = []

    return {
        "transformer": normalize_predictions(
            transformer_predictions,
            5,
        ),
        "custom": normalize_predictions(
            custom_predictions,
            5,
        ),
        # Baseline remains diagnostic only.
        "baseline": normalize_predictions(
            baseline_predictions,
            3,
        ),
    }


def prediction_map(
    predictions: list[dict],
) -> dict[str, float]:
    return {
        canonical(
            item["code"]
        ): number(
            item["confidence"]
        )
        for item
        in predictions
    }


def top_code(
    predictions: list[dict],
) -> str:
    if not predictions:
        return ""

    return canonical(
        predictions[0][
            "code"
        ]
    )


def top_confidence(
    predictions: list[dict],
) -> float:
    if not predictions:
        return 0.0

    return number(
        predictions[0][
            "confidence"
        ]
    )


def acoustic_margin(
    predictions: list[dict],
) -> float:
    if not predictions:
        return 0.0

    first = top_confidence(
        predictions
    )

    second = (
        number(
            predictions[1][
                "confidence"
            ]
        )
        if len(predictions) > 1
        else 0
    )

    return max(
        first - second,
        0,
    )


def score_candidates(
    acoustic: list[dict],
    evidence: dict,
    quality: dict,
    transcript: str,
) -> tuple[list[dict], dict]:
    acoustic_map = prediction_map(
        acoustic
    )

    transformer_map = prediction_map(
        evidence[
            "transformer"
        ]
    )

    custom_map = prediction_map(
        evidence[
            "custom"
        ]
    )

    window_map = {
        canonical(
            item["code"]
        ): number(
            item.get(
                "window_share"
            )
        )
        for item
        in acoustic
    }

    acoustic_code = top_code(
        acoustic
    )

    transformer_code = top_code(
        evidence[
            "transformer"
        ]
    )

    custom_code = top_code(
        evidence[
            "custom"
        ]
    )

    margin = acoustic_margin(
        acoustic
    )

    acoustic_confidence = top_confidence(
        acoustic
    )

    quality_score = number(
        quality["score"]
    )

    usable_text = (
        quality_score >= 45
        and len(
            transcript.split()
        ) >= 3
        and bool(
            evidence[
                "transformer"
            ]
        )
    )

    text_consensus = (
        usable_text
        and transformer_code
        and transformer_code
        == custom_code
        and top_confidence(
            evidence[
                "transformer"
            ]
        )
        >= 55
    )

    strong_acoustic = (
        (
            acoustic_confidence
            >= 42
            and margin >= 18
        )
        or (
            acoustic_confidence
            >= 58
            and margin >= 10
        )
    )

    if not usable_text:
        weights = {
            "acoustic": 0.86,
            "transformer": 0.08,
            "custom": 0.02,
            "window": 0.04,
        }

    elif strong_acoustic:
        weights = {
            "acoustic": 0.70,
            "transformer": 0.20,
            "custom": 0.07,
            "window": 0.03,
        }

    elif (
        text_consensus
        and margin < 12
    ):
        weights = {
            "acoustic": 0.30,
            "transformer": 0.45,
            "custom": 0.20,
            "window": 0.05,
        }

    else:
        weights = {
            "acoustic": 0.48,
            "transformer": 0.34,
            "custom": 0.13,
            "window": 0.05,
        }

    quality_factor = clamp(
        0.45
        + quality_score
        / 180,
        0.45,
        1.0,
    )

    codes = (
        set(
            acoustic_map
        )
        | set(
            transformer_map
        )
        | set(
            custom_map
        )
    )

    scored = []

    for code in codes:
        acoustic_score = (
            acoustic_map.get(
                code,
                0,
            )
        )

        transformer_score = (
            transformer_map.get(
                code,
                0,
            )
        )

        custom_score = (
            custom_map.get(
                code,
                0,
            )
        )

        window_share = (
            window_map.get(
                code,
                0,
            )
        )

        score = (
            acoustic_score
            * weights[
                "acoustic"
            ]
            + transformer_score
            * weights[
                "transformer"
            ]
            * quality_factor
            + custom_score
            * weights[
                "custom"
            ]
            * quality_factor
            + window_share
            * weights[
                "window"
            ]
        )

        bonus = 0.0

        if (
            code
            == acoustic_code
            and strong_acoustic
        ):
            bonus += min(
                12,
                4
                + margin
                * 0.25,
            )

        if (
            code
            == transformer_code
            == custom_code
            and text_consensus
        ):
            bonus += (
                8
                * quality_factor
            )

        if (
            code
            == acoustic_code
            == transformer_code
        ):
            bonus += (
                5
                * quality_factor
            )

        if (
            code
            == acoustic_code
            == custom_code
        ):
            bonus += (
                2
                * quality_factor
            )

        if (
            text_consensus
            and code
            == acoustic_code
            and code
            != transformer_code
            and margin < 8
        ):
            bonus -= (
                5
                * quality_factor
            )

        final_score = (
            score
            + bonus
            + RARE_TIE_BREAK.get(
                code,
                0,
            )
        )

        scored.append(
            {
                "code": code,
                "language": language_name(
                    code
                ),
                "acoustic": round(
                    acoustic_score,
                    2,
                ),
                "transformer": round(
                    transformer_score,
                    2,
                ),
                "custom": round(
                    custom_score,
                    2,
                ),
                "window_share": round(
                    window_share,
                    2,
                ),
                "bonus": round(
                    bonus,
                    2,
                ),
                "final_score": round(
                    final_score,
                    2,
                ),
            }
        )

    scored.sort(
        key=lambda item: (
            item[
                "final_score"
            ]
        ),
        reverse=True,
    )

    metadata = {
        "margin": margin,
        "strong_acoustic": strong_acoustic,
        "text_consensus": text_consensus,
    }

    return (
        scored,
        metadata,
    )


def calibrated_final(
    winner: dict,
    runner_up: dict | None,
    acoustic: list[dict],
    evidence: dict,
    quality: dict,
    metadata: dict,
) -> dict:
    code = canonical(
        winner["code"]
    )

    score_margin = max(
        number(
            winner[
                "final_score"
            ]
        )
        - number(
            runner_up[
                "final_score"
            ]
            if runner_up
            else 0
        ),
        0,
    )

    acoustic_code = top_code(
        acoustic
    )

    transformer_code = top_code(
        evidence[
            "transformer"
        ]
    )

    custom_code = top_code(
        evidence[
            "custom"
        ]
    )

    acoustic_score = number(
        winner[
            "acoustic"
        ]
    )

    transformer_score = number(
        winner[
            "transformer"
        ]
    )

    custom_score = number(
        winner[
            "custom"
        ]
    )

    window_share = number(
        winner[
            "window_share"
        ]
    )

    if (
        code
        == transformer_code
        == custom_code
        and not (
            code
            == acoustic_code
            and metadata[
                "strong_acoustic"
            ]
        )
    ):
        confidence = (
            acoustic_score * 0.12
            + transformer_score * 0.42
            + custom_score * 0.18
            + number(
                quality["score"]
            )
            * 0.13
            + clamp(
                score_margin
                * 4
            )
            * 0.15
        )

    else:
        confidence = (
            acoustic_score * 0.34
            + window_share * 0.16
            + transformer_score * 0.17
            + custom_score * 0.08
            + clamp(
                metadata[
                    "margin"
                ]
                * 2.5
            )
            * 0.15
            + clamp(
                score_margin
                * 4
            )
            * 0.10
        )

    top_agreement = sum(
        (
            code
            == acoustic_code,
            code
            == transformer_code,
            code
            == custom_code,
        )
    )

    if top_agreement == 3:
        confidence += 8
    elif top_agreement == 2:
        confidence += 4

    major_conflict = (
        acoustic_code
        and transformer_code
        and acoustic_code
        != transformer_code
    )

    maximum_confidence = (
        82
        if major_conflict
        else 96
    )

    confidence = round(
        clamp(
            confidence,
            20,
            maximum_confidence,
        ),
        2,
    )

    result = dict(
        winner
    )

    result.update(
        {
            "decision_margin": round(
                score_margin,
                2,
            ),
            "decision_confidence": confidence,
            "confidence_level": (
                "High"
                if confidence >= 80
                else "Medium"
                if confidence >= 55
                else "Low"
            ),
        }
    )

    return result


def choose_final(
    scored: list[dict],
    acoustic: list[dict],
    evidence: dict,
    quality: dict,
    metadata: dict,
) -> dict:
    if not scored:
        raise ValueError(
            "No final language score could be calculated."
        )

    winner = scored[0]

    runner_up = (
        scored[1]
        if len(scored) > 1
        else None
    )

    return calibrated_final(
        winner,
        runner_up,
        acoustic,
        evidence,
        quality,
        metadata,
    )


def revalidate(
    initial: dict,
    acoustic: list[dict],
    automatic_evidence: dict,
    automatic_quality: dict,
    final_evidence: dict,
    final_quality: dict,
) -> tuple[str, str]:
    initial_code = canonical(
        initial["code"]
    )

    acoustic_code = top_code(
        acoustic
    )

    acoustic_confidence = top_confidence(
        acoustic
    )

    margin = acoustic_margin(
        acoustic
    )

    automatic_transformer_code = top_code(
        automatic_evidence[
            "transformer"
        ]
    )

    automatic_custom_code = top_code(
        automatic_evidence[
            "custom"
        ]
    )

    final_transformer_code = top_code(
        final_evidence[
            "transformer"
        ]
    )

    final_transformer_confidence = top_confidence(
        final_evidence[
            "transformer"
        ]
    )

    text_consensus = (
        automatic_transformer_code
        and automatic_transformer_code
        == automatic_custom_code
        and top_confidence(
            automatic_evidence[
                "transformer"
            ]
        )
        >= 55
        and top_confidence(
            automatic_evidence[
                "custom"
            ]
        )
        >= 25
        and number(
            automatic_quality[
                "score"
            ]
        )
        >= 48
    )

    if (
        acoustic_code
        and acoustic_code
        != initial_code
        and acoustic_confidence
        >= 42
        and margin >= 18
        and final_transformer_code
        == acoustic_code
        and final_transformer_confidence
        >= 65
    ):
        return (
            acoustic_code,
            (
                "Raw acoustic evidence had a clear lead "
                "and the final transcript Transformer "
                "supported the same language."
            ),
        )

    if (
        text_consensus
        and automatic_transformer_code
        != initial_code
        and (
            acoustic_confidence
            < 42
            or margin < 10
        )
    ):
        return (
            automatic_transformer_code,
            (
                "Acoustic evidence was weak or close, "
                "while Transformer and Custom ML agreed "
                "on the automatic transcript."
            ),
        )

    if (
        final_transformer_code
        == initial_code
    ):
        return (
            initial_code,
            (
                "The final-language transcript "
                "confirmed the initial decision."
            ),
        )

    if (
        number(
            final_quality[
                "score"
            ]
        )
        < 45
    ):
        return (
            initial_code,
            (
                "The final transcript quality was "
                "too low to change the decision."
            ),
        )

    return (
        initial_code,
        (
            "The final transcript did not provide enough "
            "independent evidence to override the initial decision."
        ),
    )


def candidate_for_code(
    code: str,
    scored: list[dict],
    acoustic: list[dict],
    evidence: dict,
) -> dict:
    found = next(
        (
            item
            for item in scored
            if canonical(
                item["code"]
            )
            == canonical(code)
        ),
        None,
    )

    if found:
        return found

    return {
        "code": code,
        "language": language_name(
            code
        ),
        "acoustic": prediction_map(
            acoustic
        ).get(
            code,
            0,
        ),
        "transformer": prediction_map(
            evidence[
                "transformer"
            ]
        ).get(
            code,
            0,
        ),
        "custom": prediction_map(
            evidence[
                "custom"
            ]
        ).get(
            code,
            0,
        ),
        "window_share": 0,
        "bonus": 0,
        "final_score": 0,
    }


def evidence_value(
    predictions: list[dict],
    code: str,
) -> float:
    return prediction_map(
        predictions
    ).get(
        canonical(code),
        0.0,
    )


def top_line(
    predictions: list[dict],
) -> str:
    if not predictions:
        return "Not available"

    item = predictions[0]

    return (
        f"{item['language']} "
        f"({item['code']}) — "
        f"{number(item['confidence']):.2f}%"
    )


def duration_text(
    seconds: float,
) -> str:
    total = max(
        int(
            round(
                number(seconds)
            )
        ),
        0,
    )

    hours, remainder = divmod(
        total,
        3600,
    )

    minutes, seconds = divmod(
        remainder,
        60,
    )

    if hours:
        return (
            f"{hours:02d}:"
            f"{minutes:02d}:"
            f"{seconds:02d}"
        )

    return (
        f"{minutes:02d}:"
        f"{seconds:02d}"
    )


def preview(
    text: str,
) -> str:
    result = text[
        :MAX_TRANSCRIPT_CHARS
    ]

    if (
        len(text)
        > MAX_TRANSCRIPT_CHARS
    ):
        result += (
            "\n\n"
            "... [Transcript preview shortened]"
        )

    return result.replace(
        "```",
        "` ` `",
    )


def timeline(
    segments: list[Any],
) -> str:
    lines = []

    for segment in segments[
        :MAX_TIMELINE_SEGMENTS
    ]:
        text = str(
            getattr(
                segment,
                "text",
                "",
            )
        ).strip()

        if text:
            start = number(
                getattr(
                    segment,
                    "start",
                    0,
                )
            )

            end = number(
                getattr(
                    segment,
                    "end",
                    0,
                )
            )

            lines.append(
                (
                    f"[{start:.2f}s → "
                    f"{end:.2f}s] "
                    f"{text}"
                )
            )

    return (
        "\n\n".join(lines)
        or (
            "No speech segments "
            "were available."
        )
    )


def transcribe_audio(
    audio_path: Any,
    accuracy_mode: str = "Maximum Accuracy",
    vocabulary_hints: str = "",
) -> dict:
    path = normalize_path(
        audio_path
    )

    valid, error = validate_audio(
        path
    )

    if not valid:
        raise ValueError(
            error
        )

    mode = (
        accuracy_mode
        if accuracy_mode
        in AUDIO_MODE_CHOICES
        else "Maximum Accuracy"
    )

    hints = " ".join(
        str(
            vocabulary_hints
            or ""
        ).split()
    )[:MAX_HINT_CHARACTERS]

    audio = prepare_audio(
        path
    )

    model = load_model()

    with _inference_lock:
        acoustic_result = acoustic_evidence(
            model,
            audio,
            mode,
        )

        acoustic = acoustic_result[
            "predictions"
        ]

        if not acoustic:
            raise ValueError(
                "No acoustic language probabilities were produced."
            )

        automatic = transcribe(
            model,
            audio,
            mode,
            None,
        )

        if not automatic[
            "transcript"
        ]:
            raise ValueError(
                (
                    "No readable speech was detected. "
                    "Speak clearly for at least five seconds."
                )
            )

        automatic_evidence = text_evidence(
            automatic[
                "transcript"
            ]
        )

        (
            scored,
            metadata,
        ) = score_candidates(
            acoustic,
            automatic_evidence,
            automatic[
                "quality"
            ],
            automatic[
                "transcript"
            ],
        )

        initial = choose_final(
            scored,
            acoustic,
            automatic_evidence,
            automatic[
                "quality"
            ],
            metadata,
        )

        selected = transcribe(
            model,
            audio,
            mode,
            initial["code"],
            hints,
        )

        source = (
            "Final-language transcription "
            "generated after the initial decision"
        )

        if not selected[
            "transcript"
        ]:
            selected = automatic

            source = (
                "Automatic multilingual "
                "transcription fallback"
            )

        final_evidence = text_evidence(
            selected[
                "transcript"
            ]
        )

        (
            corrected_code,
            reason,
        ) = revalidate(
            initial,
            acoustic,
            automatic_evidence,
            automatic[
                "quality"
            ],
            final_evidence,
            selected[
                "quality"
            ],
        )

        final = initial

        if (
            canonical(
                corrected_code
            )
            != canonical(
                initial["code"]
            )
        ):
            chosen = candidate_for_code(
                corrected_code,
                scored,
                acoustic,
                automatic_evidence,
            )

            runner_up = next(
                (
                    item
                    for item in scored
                    if canonical(
                        item["code"]
                    )
                    != canonical(
                        corrected_code
                    )
                ),
                None,
            )

            final = calibrated_final(
                chosen,
                runner_up,
                acoustic,
                automatic_evidence,
                automatic[
                    "quality"
                ],
                metadata,
            )

            corrected = transcribe(
                model,
                audio,
                mode,
                final["code"],
                hints,
            )

            if corrected[
                "transcript"
            ]:
                selected = corrected

                source = (
                    "Corrected final-language "
                    "transcription after revalidation"
                )

                final_evidence = text_evidence(
                    selected[
                        "transcript"
                    ]
                )

    return {
        "file_name": Path(
            path
        ).name,
        "mode": mode,
        "hints": hints,
        "acoustic_result": acoustic_result,
        "acoustic": acoustic,
        "automatic": automatic,
        "automatic_evidence": automatic_evidence,
        "initial": initial,
        "final": final,
        "reason": reason,
        "selected": selected,
        "source": source,
        "final_evidence": final_evidence,
    }


def detect_audio_language(
    audio_path: Any,
    accuracy_mode: str = "Maximum Accuracy",
    vocabulary_hints: str = "",
) -> str:
    valid, error = validate_audio(
        audio_path
    )

    if not valid:
        return (
            "## Audio Detection Error"
            f"\n\n{error}"
        )

    try:
        result = transcribe_audio(
            audio_path,
            accuracy_mode,
            vocabulary_hints,
        )

        final = result["final"]
        initial = result["initial"]
        selected = result["selected"]
        acoustic = result["acoustic"]

        automatic_evidence = result[
            "automatic_evidence"
        ]

        final_evidence = result[
            "final_evidence"
        ]

        quality = selected[
            "quality"
        ]

        correction = (
            (
                f"{initial['language']} "
                f"→ {final['language']}"
            )
            if canonical(
                initial["code"]
            )
            != canonical(
                final["code"]
            )
            else (
                "No language correction "
                "was required"
            )
        )

        return f"""
# Voice Language Detection Result

## Final Output

**Final Detected Language:** {final["language"]}  
**Language Code:** {final["code"]}  
**Decision Confidence:** {final["decision_confidence"]:.2f}%  
**Confidence Level:** {final["confidence_level"]}  
**Decision Margin:** {final["decision_margin"]:.2f}%  
**Decision Method:** Raw Whisper Acoustic Evidence + Automatic Transcript Transformer/Custom Consensus + Post-Transcription Revalidation

The system returns exactly one final language. The baseline model has zero weight in the voice decision.

---

## Final Decision Evidence

- **Acoustic support for final language:** {evidence_value(acoustic, final["code"]):.2f}%
- **Automatic-transcript Transformer support:** {evidence_value(automatic_evidence["transformer"], final["code"]):.2f}%
- **Automatic-transcript Custom ML support:** {evidence_value(automatic_evidence["custom"], final["code"]):.2f}%
- **Window vote share:** {final["window_share"]:.2f}%
- **Final combined score:** {final["final_score"]:.2f}
- **Initial-to-final correction:** {correction}

**Revalidation reason:**  
{result["reason"]}

---

## Raw Acoustic Evidence

**Top acoustic result:** {top_line(acoustic)}  
**Acoustic top-two margin:** {acoustic_margin(acoustic):.2f}%  
**Independent audio windows analyzed:** {result["acoustic_result"]["window_count"]}

---

## Automatic Multilingual Transcript Evidence

**Transformer result:** {top_line(automatic_evidence["transformer"])}  
**Custom ML result:** {top_line(automatic_evidence["custom"])}  
**Baseline result (diagnostic only):** {top_line(automatic_evidence["baseline"])}

---

## Generated Final Transcript

{preview(selected["transcript"])}

**Transcript source:** {result["source"]}

---

## Final Transcript Verification

**Transformer top result:** {top_line(final_evidence["transformer"])}  
**Custom ML top result:** {top_line(final_evidence["custom"])}  
**Baseline top result (diagnostic only):** {top_line(final_evidence["baseline"])}  
**Transformer support for final language:** {evidence_value(final_evidence["transformer"], final["code"]):.2f}%  
**Custom ML support for final language:** {evidence_value(final_evidence["custom"], final["code"]):.2f}%

The language-constrained transcript is a consistency check. It cannot create a new winner by itself.

---

## Transcript Quality

**Quality:** {quality["label"]} — {quality["score"]:.2f}%  
**Average log probability:** {quality["log"]:.4f}  
**Average no-speech probability:** {quality["no_speech"]:.4f}  
**Average compression ratio:** {quality["compression"]:.4f}

---

## Processing Information

**File:** {result["file_name"]}  
**Whisper model:** {WHISPER_MODEL_SIZE}  
**Whisper compute type:** {WHISPER_COMPUTE_TYPE}  
**Mode:** {result["mode"]}  
**Vocabulary hints:** {result["hints"] or "None"}  
**Audio duration:** {duration_text(selected["duration"])}  
**Detected speech duration:** {duration_text(selected["speech_duration"])}

---

## Speech Segment Timeline

{timeline(selected["segments"])}

---

## Active Voice Decision Stack

Raw Whisper language probabilities + full-audio analysis + independent audio-window voting + automatic multilingual transcription + XLM-RoBERTa Transformer + Custom TF-IDF model + zero-weight baseline diagnostics + one-pass post-transcription revalidation
"""

    except Exception as error:
        return f"""
## Audio Processing Error

The recording could not be analyzed.

**Error:** {error}

Use a recording of at least 5–10 seconds, speak naturally in a complete sentence, keep the microphone close, and avoid music or other speakers in the background.
"""