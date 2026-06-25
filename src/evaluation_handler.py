from __future__ import annotations

import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src import language_detector as detector


MAX_EVALUATION_ROWS = 1000
DEFAULT_PREVIEW_ROWS = 10
TEXT_PREVIEW_LENGTH = 160

MODEL_ORDER = [
    "Transformer",
    "Custom ML",
    "Baseline",
    "LinguaLens Hybrid",
]

CODE_ALIASES = {
    "zh-cn": "zh",
    "zh-tw": "zh",
    "zh-hans": "zh",
    "zh-hant": "zh",
    "cmn": "zh",
    "yue": "zh",
    "iw": "he",
    "fil": "tl",
    "nb": "no",
    "nn": "no",
    "fas": "fa",
    "pes": "fa",
    "pnb": "pa",
    "pan": "pa",
}

LANGUAGE_NAMES = dict(
    getattr(
        detector,
        "LANGUAGE_NAMES",
        {},
    )
)

LANGUAGE_NAMES.update(
    {
        "roman_urdu": "Roman Urdu",
        "roman_urdu_english": "Roman Urdu + English",
        "unknown": "Unknown",
    }
)

NAME_TO_CODE = {
    name.casefold(): code
    for code, name in LANGUAGE_NAMES.items()
}

NAME_TO_CODE.update(
    {
        "farsi": "fa",
        "mandarin": "zh",
        "chinese simplified": "zh",
        "chinese traditional": "zh",
        "roman-urdu": "roman_urdu",
        "roman urdu and english": "roman_urdu_english",
        "roman urdu + english": "roman_urdu_english",
        "code-mixed roman urdu": "roman_urdu_english",
    }
)


class EvaluationError(ValueError):
    """
    Raised when evaluation input is invalid.
    """


def normalize_file_path(
    file_value: Any,
) -> str:
    """
    Convert Gradio file input or normal path into a string path.
    """

    if file_value is None:
        return ""

    if isinstance(
        file_value,
        dict,
    ):
        return str(
            file_value.get("path")
            or file_value.get("name")
            or ""
        )

    if hasattr(
        file_value,
        "name",
    ):
        return str(
            file_value.name
        )

    return str(
        file_value
    )


def read_csv_safely(
    file_value: Any,
) -> pd.DataFrame:
    """
    Read an evaluation CSV using common encodings.
    """

    path = normalize_file_path(
        file_value
    )

    if not path:
        raise EvaluationError(
            "Please upload a labelled CSV file first."
        )

    if not os.path.exists(
        path
    ):
        raise EvaluationError(
            "The uploaded CSV file could not be found."
        )

    if Path(path).suffix.lower() != ".csv":
        raise EvaluationError(
            "Only CSV files are supported for evaluation."
        )

    last_error: Exception | None = None

    for encoding in (
        "utf-8-sig",
        "utf-8",
        "cp1252",
        "latin-1",
    ):
        try:
            dataframe = pd.read_csv(
                path,
                encoding=encoding,
                sep=None,
                engine="python",
            )

            dataframe.columns = [
                str(column).strip()
                for column in dataframe.columns
            ]

            if dataframe.empty:
                raise EvaluationError(
                    "The uploaded CSV contains no data rows."
                )

            if len(
                dataframe.columns
            ) < 2:
                raise EvaluationError(
                    "The CSV needs at least two columns: "
                    "text and expected language."
                )

            return dataframe

        except EvaluationError:
            raise

        except Exception as error:
            last_error = error

    raise EvaluationError(
        "The CSV could not be read. "
        "Save it as UTF-8 CSV and try again. "
        f"Last error: {last_error}"
    )


def choose_default_column(
    columns: list[str],
    preferred: list[str],
) -> str | None:
    """
    Choose a likely CSV column using common names.
    """

    if not columns:
        return None

    normalized = {
        column.casefold(): column
        for column in columns
    }

    for name in preferred:
        if name in normalized:
            return normalized[name]

    return columns[0]


def inspect_evaluation_csv(
    file_value: Any,
) -> tuple[
    str,
    list[str],
    str | None,
    str | None,
    pd.DataFrame,
]:
    """
    Inspect an uploaded evaluation CSV.

    Returns:
        status markdown,
        column names,
        suggested text column,
        suggested expected-language column,
        preview dataframe
    """

    dataframe = read_csv_safely(
        file_value
    )

    columns = list(
        dataframe.columns
    )

    text_column = choose_default_column(
        columns,
        [
            "text",
            "sentence",
            "content",
            "message",
            "input",
            "utterance",
        ],
    )

    expected_column = choose_default_column(
        columns,
        [
            "expected_language",
            "expected language",
            "language",
            "label",
            "target",
            "ground_truth",
            "ground truth",
            "expected",
        ],
    )

    if expected_column == text_column:
        expected_column = next(
            (
                column
                for column in columns
                if column != text_column
            ),
            None,
        )

    status = f"""
## Evaluation CSV Loaded

**Rows found:** {len(dataframe):,}  
**Columns found:** {len(columns)}  
**Suggested text column:** {text_column or "Not found"}  
**Suggested expected-language column:** {expected_column or "Not found"}

Select the correct columns before evaluation. Maximum: {MAX_EVALUATION_ROWS:,} rows per run.
"""

    return (
        status,
        columns,
        text_column,
        expected_column,
        dataframe.head(
            DEFAULT_PREVIEW_ROWS
        ),
    )


def canonical_code(
    value: Any,
) -> str:
    """
    Normalize language-code aliases.
    """

    code = (
        str(value or "")
        .strip()
        .casefold()
        .replace("_", "-")
    )

    if not code:
        return "unknown"

    if ":" in code:
        code = code.split(
            ":",
            1,
        )[0]

    code = CODE_ALIASES.get(
        code,
        code,
    )

    if code == "roman-urdu":
        return "roman_urdu"

    if code in {
        "roman-urdu-english",
        "roman-urdu+english",
    }:
        return "roman_urdu_english"

    return code


def normalize_language_label(
    value: Any,
) -> str:
    """
    Normalize language labels.

    Supported formats include:
    Italian
    it
    Italian (it)
    Roman Urdu
    """

    raw = str(
        value or ""
    ).strip()

    if (
        not raw
        or raw.casefold()
        in {
            "nan",
            "none",
            "null",
        }
    ):
        return "unknown"

    code_match = re.search(
        r"\(([a-zA-Z]{2,12}(?:-[a-zA-Z]{2,8})?)\)\s*$",
        raw,
    )

    if code_match:
        return canonical_code(
            code_match.group(1)
        )

    label = re.sub(
        r"\s+",
        " ",
        raw,
    ).strip().casefold()

    if label in NAME_TO_CODE:
        return NAME_TO_CODE[
            label
        ]

    possible_code = canonical_code(
        label
    )

    if possible_code in LANGUAGE_NAMES:
        return possible_code

    return (
        re.sub(
            r"[^a-z0-9]+",
            "_",
            label,
        ).strip("_")
        or "unknown"
    )


def readable_language(
    code: Any,
) -> str:
    """
    Convert a code into a readable language name.
    """

    normalized = normalize_language_label(
        code
    )

    if normalized in LANGUAGE_NAMES:
        return LANGUAGE_NAMES[
            normalized
        ]

    try:
        name = detector.get_language_name(
            normalized
        )

        if (
            name
            and name
            != normalized.upper()
        ):
            return name

    except Exception:
        pass

    return normalized.replace(
        "_",
        " ",
    ).title()


def call_prediction_function(
    function: Callable[..., Any],
    text: str,
) -> Any:
    """
    Support prediction functions with or without a limit parameter.
    """

    try:
        return function(
            text,
            limit=5,
        )

    except TypeError:
        return function(
            text
        )


def normalize_prediction_list(
    result: Any,
) -> list[dict]:
    """
    Normalize model prediction outputs.

    Some functions return:
        list[dict]

    Transformer may return:
        tuple[list[dict], error]
    """

    if isinstance(
        result,
        tuple,
    ):
        result = result[0]

    if not isinstance(
        result,
        list,
    ):
        return []

    predictions: list[dict] = []

    for item in result:
        if not isinstance(
            item,
            dict,
        ):
            continue

        code = normalize_language_label(
            item.get("code")
            or item.get("language")
        )

        try:
            confidence = float(
                item.get(
                    "confidence",
                    0.0,
                )
            )

        except (
            TypeError,
            ValueError,
        ):
            confidence = 0.0

        predictions.append(
            {
                "code": code,
                "language": readable_language(
                    code
                ),
                "confidence": max(
                    0.0,
                    min(
                        confidence,
                        100.0,
                    ),
                ),
            }
        )

    return sorted(
        predictions,
        key=lambda item: item[
            "confidence"
        ],
        reverse=True,
    )


def empty_prediction() -> dict:
    """
    Return an empty prediction record.
    """

    return {
        "code": "unknown",
        "language": "Unknown",
        "confidence": 0.0,
    }


def top_prediction(
    result: Any,
) -> dict:
    """
    Return the highest-confidence prediction.
    """

    predictions = normalize_prediction_list(
        result
    )

    if predictions:
        return predictions[0]

    return empty_prediction()


def extract_hybrid_prediction(
    markdown_result: str,
) -> dict:
    """
    Extract the final LinguaLens hybrid result
    from detect_language_preview markdown.
    """

    language_match = re.search(
        r"\*\*Detected Language:\*\*\s*(.+?)(?:\s{2,}|\n|$)",
        markdown_result or "",
        flags=re.IGNORECASE,
    )

    confidence_match = re.search(
        r"\*\*Confidence:\*\*\s*([0-9]+(?:\.[0-9]+)?)%?",
        markdown_result or "",
        flags=re.IGNORECASE,
    )

    language = (
        language_match.group(1).strip()
        if language_match
        else "Unknown"
    )

    code = normalize_language_label(
        language
    )

    confidence = (
        float(
            confidence_match.group(1)
        )
        if confidence_match
        else 0.0
    )

    return {
        "code": code,
        "language": readable_language(
            code
        ),
        "confidence": max(
            0.0,
            min(
                confidence,
                100.0,
            ),
        ),
    }


def safe_prediction(
    model_name: str,
    function: Callable[..., Any],
    text: str,
) -> tuple[dict, str]:
    """
    Run one model without crashing the complete evaluation.
    """

    try:
        result = call_prediction_function(
            function,
            text,
        )

        return (
            top_prediction(
                result
            ),
            "",
        )

    except Exception as error:
        return (
            empty_prediction(),
            f"{model_name}: {error}",
        )


def predict_all_models(
    text: str,
) -> tuple[
    dict[str, dict],
    list[str],
]:
    """
    Run all four evaluation models.
    """

    required_functions = {
        "Transformer": getattr(
            detector,
            "get_transformer_predictions",
            None,
        ),
        "Custom ML": getattr(
            detector,
            "get_custom_ml_predictions",
            None,
        ),
        "Baseline": getattr(
            detector,
            "get_baseline_predictions",
            None,
        ),
    }

    predictions: dict[
        str,
        dict,
    ] = {}

    errors: list[str] = []

    for (
        model_name,
        function,
    ) in required_functions.items():

        if not callable(
            function
        ):
            predictions[
                model_name
            ] = empty_prediction()

            errors.append(
                f"{model_name}: prediction function is unavailable"
            )

            continue

        prediction, error = safe_prediction(
            model_name,
            function,
            text,
        )

        predictions[
            model_name
        ] = prediction

        if error:
            errors.append(
                error
            )

    try:
        hybrid_markdown = (
            detector.detect_language_preview(
                text
            )
        )

        predictions[
            "LinguaLens Hybrid"
        ] = extract_hybrid_prediction(
            hybrid_markdown
        )

    except Exception as error:
        predictions[
            "LinguaLens Hybrid"
        ] = empty_prediction()

        errors.append(
            f"LinguaLens Hybrid: {error}"
        )

    return (
        predictions,
        errors,
    )


def calculate_metrics(
    expected: list[str],
    predicted: list[str],
) -> dict:
    """
    Calculate evaluation metrics.
    """

    (
        precision,
        recall,
        f1,
        _,
    ) = precision_recall_fscore_support(
        expected,
        predicted,
        average="macro",
        zero_division=0,
    )

    (
        _,
        _,
        weighted_f1,
        _,
    ) = precision_recall_fscore_support(
        expected,
        predicted,
        average="weighted",
        zero_division=0,
    )

    return {
        "accuracy": accuracy_score(
            expected,
            predicted,
        ),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "weighted_f1": weighted_f1,
    }


def build_model_comparison(
    details: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build the overall model comparison table.
    """

    expected = details[
        "expected_code"
    ].tolist()

    rows: list[dict] = []

    for model_name in MODEL_ORDER:
        predicted = details[
            f"{model_name}_code"
        ].tolist()

        metrics = calculate_metrics(
            expected,
            predicted,
        )

        correct = int(
            np.sum(
                np.asarray(
                    expected
                )
                == np.asarray(
                    predicted
                )
            )
        )

        rows.append(
            {
                "Model": model_name,
                "Samples": len(
                    expected
                ),
                "Correct": correct,
                "Accuracy (%)": round(
                    metrics[
                        "accuracy"
                    ]
                    * 100,
                    2,
                ),
                "Macro Precision (%)": round(
                    metrics[
                        "precision"
                    ]
                    * 100,
                    2,
                ),
                "Macro Recall (%)": round(
                    metrics[
                        "recall"
                    ]
                    * 100,
                    2,
                ),
                "Macro F1 (%)": round(
                    metrics[
                        "f1"
                    ]
                    * 100,
                    2,
                ),
                "Weighted F1 (%)": round(
                    metrics[
                        "weighted_f1"
                    ]
                    * 100,
                    2,
                ),
            }
        )

    comparison = pd.DataFrame(
        rows
    )

    return comparison.sort_values(
        [
            "Accuracy (%)",
            "Macro F1 (%)",
        ],
        ascending=False,
        ignore_index=True,
    )


def build_per_language_metrics(
    details: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate accuracy for every language and model.
    """

    rows: list[dict] = []

    expected_codes = sorted(
        details[
            "expected_code"
        ].unique()
    )

    for expected_code in expected_codes:
        subset = details[
            details[
                "expected_code"
            ]
            == expected_code
        ]

        support = len(
            subset
        )

        for model_name in MODEL_ORDER:
            correct = int(
                (
                    subset[
                        f"{model_name}_code"
                    ]
                    == expected_code
                ).sum()
            )

            rows.append(
                {
                    "Language": readable_language(
                        expected_code
                    ),
                    "Code": expected_code,
                    "Model": model_name,
                    "Support": support,
                    "Correct": correct,
                    "Accuracy / Recall (%)": round(
                        (
                            correct
                            / support
                            * 100
                        ),
                        2,
                    ),
                }
            )

    return pd.DataFrame(
        rows
    )


def build_hybrid_confusion_matrix(
    details: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a confusion matrix for the final hybrid model.
    """

    expected = details[
        "expected_code"
    ].tolist()

    predicted = details[
        "LinguaLens Hybrid_code"
    ].tolist()

    labels = sorted(
        set(expected)
        | set(predicted)
    )

    matrix = confusion_matrix(
        expected,
        predicted,
        labels=labels,
    )

    display_labels = [
        (
            f"{readable_language(code)} "
            f"({code})"
        )
        for code in labels
    ]

    dataframe = pd.DataFrame(
        matrix,
        index=display_labels,
        columns=display_labels,
    )

    return dataframe.rename_axis(
        "Expected / Predicted"
    )


def build_error_table(
    details: pd.DataFrame,
) -> pd.DataFrame:
    """
    Return only incorrect final hybrid predictions.
    """

    incorrect = details[
        ~details[
            "LinguaLens Hybrid_correct"
        ]
    ].copy()

    columns = [
        "Row",
        "Text Preview",
        "Expected",
        "Transformer",
        "Custom ML",
        "Baseline",
        "LinguaLens Hybrid",
        "Processing Errors",
    ]

    if incorrect.empty:
        return pd.DataFrame(
            columns=columns
        )

    def model_value(
        row: pd.Series,
        model_name: str,
    ) -> str:
        return (
            f"{row[f'{model_name}_language']} "
            f"({row[f'{model_name}_code']})"
        )

    rows: list[dict] = []

    for _, row in incorrect.iterrows():
        rows.append(
            {
                "Row": row[
                    "source_row"
                ],
                "Text Preview": str(
                    row[
                        "text"
                    ]
                )[
                    :TEXT_PREVIEW_LENGTH
                ],
                "Expected": (
                    f"{row['expected_language']} "
                    f"({row['expected_code']})"
                ),
                "Transformer": model_value(
                    row,
                    "Transformer",
                ),
                "Custom ML": model_value(
                    row,
                    "Custom ML",
                ),
                "Baseline": model_value(
                    row,
                    "Baseline",
                ),
                "LinguaLens Hybrid": model_value(
                    row,
                    "LinguaLens Hybrid",
                ),
                "Processing Errors": row[
                    "processing_errors"
                ],
            }
        )

    return pd.DataFrame(
        rows,
        columns=columns,
    )


def save_outputs(
    details: pd.DataFrame,
    comparison: pd.DataFrame,
    per_language: pd.DataFrame,
    confusion: pd.DataFrame,
) -> tuple[str, str]:
    """
    Save detailed CSV and complete Excel report.
    """

    output_directory = (
        Path(
            tempfile.gettempdir()
        )
        / "lingualens_evaluation"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    details_path = (
        output_directory
        / (
            "lingualens_evaluation_details_"
            f"{timestamp}.csv"
        )
    )

    report_path = (
        output_directory
        / (
            "lingualens_evaluation_report_"
            f"{timestamp}.xlsx"
        )
    )

    details.to_csv(
        details_path,
        index=False,
        encoding="utf-8-sig",
    )

    try:
        with pd.ExcelWriter(
            report_path,
            engine="openpyxl",
        ) as writer:

            comparison.to_excel(
                writer,
                sheet_name="Model Comparison",
                index=False,
            )

            per_language.to_excel(
                writer,
                sheet_name="Per Language",
                index=False,
            )

            confusion.to_excel(
                writer,
                sheet_name="Hybrid Confusion Matrix",
            )

            details.to_excel(
                writer,
                sheet_name="Detailed Predictions",
                index=False,
            )

        final_report_path = str(
            report_path
        )

    except Exception:
        fallback_path = (
            output_directory
            / (
                "lingualens_model_metrics_"
                f"{timestamp}.csv"
            )
        )

        comparison.to_csv(
            fallback_path,
            index=False,
            encoding="utf-8-sig",
        )

        final_report_path = str(
            fallback_path
        )

    return (
        str(
            details_path
        ),
        final_report_path,
    )


def build_summary(
    source_rows: int,
    evaluated_rows: int,
    skipped_rows: int,
    comparison: pd.DataFrame,
    error_count: int,
) -> str:
    """
    Generate dashboard summary markdown.
    """

    best = comparison.iloc[
        0
    ]

    model_lines = "\n".join(
        (
            f"- **{row['Model']}:** "
            f"Accuracy {row['Accuracy (%)']:.2f}% | "
            f"Macro F1 {row['Macro F1 (%)']:.2f}%"
        )
        for _, row in comparison.iterrows()
    )

    return f"""
# LinguaLens Model Evaluation Result

## Evaluation Summary

**Rows selected:** {source_rows:,}  
**Successfully evaluated:** {evaluated_rows:,}  
**Skipped invalid rows:** {skipped_rows:,}  
**Incorrect hybrid predictions:** {error_count:,}

## Best Performing Model

**Model:** {best["Model"]}  
**Accuracy:** {best["Accuracy (%)"]:.2f}%  
**Macro Precision:** {best["Macro Precision (%)"]:.2f}%  
**Macro Recall:** {best["Macro Recall (%)"]:.2f}%  
**Macro F1-score:** {best["Macro F1 (%)"]:.2f}%

## Model Comparison

{model_lines}

Macro metrics treat each language equally. Weighted F1 also considers the number of samples available for each language.
"""


def run_evaluation(
    file_value: Any,
    text_column: str,
    expected_column: str,
    maximum_rows: int = 250,
) -> tuple[
    str,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    str | None,
    str | None,
]:
    """
    Run complete model evaluation.

    Returns:
        summary markdown,
        model comparison dataframe,
        per-language dataframe,
        confusion matrix dataframe,
        incorrect predictions dataframe,
        detailed CSV path,
        complete report path
    """

    dataframe = read_csv_safely(
        file_value
    )

    if text_column not in dataframe.columns:
        raise EvaluationError(
            f"Text column '{text_column}' was not found."
        )

    if expected_column not in dataframe.columns:
        raise EvaluationError(
            f"Expected-language column "
            f"'{expected_column}' was not found."
        )

    if text_column == expected_column:
        raise EvaluationError(
            "Text and expected-language columns must be different."
        )

    try:
        maximum_rows = int(
            maximum_rows
        )

    except (
        TypeError,
        ValueError,
    ):
        maximum_rows = 250

    maximum_rows = max(
        1,
        min(
            maximum_rows,
            MAX_EVALUATION_ROWS,
        ),
    )

    selected = dataframe[
        [
            text_column,
            expected_column,
        ]
    ].head(
        maximum_rows
    )

    detailed_rows: list[
        dict
    ] = []

    skipped_rows = 0

    for (
        dataframe_index,
        row,
    ) in selected.iterrows():

        text = str(
            row[
                text_column
            ]
            if pd.notna(
                row[
                    text_column
                ]
            )
            else ""
        ).strip()

        expected_code = (
            normalize_language_label(
                row[
                    expected_column
                ]
            )
        )

        if (
            len(text) < 3
            or expected_code
            == "unknown"
        ):
            skipped_rows += 1
            continue

        (
            predictions,
            processing_errors,
        ) = predict_all_models(
            text
        )

        detail: dict[
            str,
            Any,
        ] = {
            "source_row": (
                int(
                    dataframe_index
                )
                + 2
            ),
            "text": text,
            "expected_code": expected_code,
            "expected_language": readable_language(
                expected_code
            ),
            "processing_errors": " | ".join(
                processing_errors
            ),
        }

        for model_name in MODEL_ORDER:
            prediction = predictions[
                model_name
            ]

            predicted_code = (
                normalize_language_label(
                    prediction[
                        "code"
                    ]
                )
            )

            detail[
                f"{model_name}_code"
            ] = predicted_code

            detail[
                f"{model_name}_language"
            ] = readable_language(
                predicted_code
            )

            detail[
                f"{model_name}_confidence"
            ] = round(
                float(
                    prediction.get(
                        "confidence",
                        0.0,
                    )
                ),
                2,
            )

            detail[
                f"{model_name}_correct"
            ] = (
                predicted_code
                == expected_code
            )

        detailed_rows.append(
            detail
        )

    if not detailed_rows:
        raise EvaluationError(
            "No valid rows were evaluated. "
            "Check the selected columns and labels."
        )

    details = pd.DataFrame(
        detailed_rows
    )

    comparison = build_model_comparison(
        details
    )

    per_language = build_per_language_metrics(
        details
    )

    confusion = build_hybrid_confusion_matrix(
        details
    )

    errors = build_error_table(
        details
    )

    (
        details_path,
        report_path,
    ) = save_outputs(
        details,
        comparison,
        per_language,
        confusion,
    )

    summary = build_summary(
        source_rows=len(
            selected
        ),
        evaluated_rows=len(
            details
        ),
        skipped_rows=skipped_rows,
        comparison=comparison,
        error_count=len(
            errors
        ),
    )

    return (
        summary,
        comparison,
        per_language,
        confusion,
        errors,
        details_path,
        report_path,
    )


def run_evaluation_safe(
    file_value: Any,
    text_column: str,
    expected_column: str,
    maximum_rows: int = 250,
) -> tuple[
    str,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    str | None,
    str | None,
]:
    """
    Gradio-friendly wrapper.

    Instead of crashing the interface,
    errors are returned as visible markdown.
    """

    try:
        return run_evaluation(
            file_value=file_value,
            text_column=text_column,
            expected_column=expected_column,
            maximum_rows=maximum_rows,
        )

    except Exception as error:
        empty = pd.DataFrame()

        return (
            (
                "## Evaluation Error"
                f"\n\n{error}"
            ),
            empty,
            empty,
            empty,
            empty,
            None,
            None,
        )
