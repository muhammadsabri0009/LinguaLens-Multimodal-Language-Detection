import os
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.language_detector import detect_language_data


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs"

MAX_CSV_SIZE_MB = 10
MAX_PROCESSING_ROWS = 50
INPUT_PREVIEW_ROWS = 10
CSV_USE_TRANSFORMER = os.getenv(
    "LINGUALENS_CSV_USE_TRANSFORMER", "0"
).strip().lower() in {"1", "true", "yes", "on"}

SUPPORTED_EXTENSIONS = {".csv"}

SUPPORTED_ENCODINGS = [
    "utf-8",
    "utf-8-sig",
    "cp1252",
    "latin-1",
]

SOURCE_ROW_COLUMN = "LinguaLens_Source_Row"
LANGUAGE_COLUMN = "LinguaLens_Detected_Language"
CONFIDENCE_COLUMN = "LinguaLens_Confidence"
TEXT_TYPE_COLUMN = "LinguaLens_Text_Type"
MODEL_COLUMN = "LinguaLens_Selected_Model"
SCRIPT_COLUMN = "LinguaLens_Detected_Script"
TRANSFORMER_LANGUAGE_COLUMN = "LinguaLens_Transformer_Language"
TRANSFORMER_CONFIDENCE_COLUMN = "LinguaLens_Transformer_Confidence"
REASON_COLUMN = "LinguaLens_Decision_Reason"

OUTPUT_COLUMNS = {
    SOURCE_ROW_COLUMN,
    LANGUAGE_COLUMN,
    CONFIDENCE_COLUMN,
    TEXT_TYPE_COLUMN,
    MODEL_COLUMN,
    SCRIPT_COLUMN,
    TRANSFORMER_LANGUAGE_COLUMN,
    TRANSFORMER_CONFIDENCE_COLUMN,
    REASON_COLUMN,
}


def normalize_csv_path(file_path) -> str:
    if file_path is None:
        return ""

    if isinstance(file_path, str):
        return file_path

    if isinstance(file_path, Path):
        return str(file_path)

    if isinstance(file_path, dict):
        return str(file_path.get("path", ""))

    return str(file_path)


def get_csv_extension(file_path: str) -> str:
    return os.path.splitext(file_path)[1].lower()


def validate_csv_file(file_path) -> tuple[bool, str]:
    normalized_path = normalize_csv_path(file_path)

    if not normalized_path:
        return False, "Please upload a CSV file first."

    if not os.path.exists(normalized_path):
        return False, "The uploaded CSV file could not be found."

    extension = get_csv_extension(normalized_path)

    if extension not in SUPPORTED_EXTENSIONS:
        return False, "Only CSV files are supported in this module."

    file_size_mb = os.path.getsize(normalized_path) / (1024 * 1024)

    if file_size_mb > MAX_CSV_SIZE_MB:
        return (
            False,
            f"CSV file is too large. Maximum allowed size is "
            f"{MAX_CSV_SIZE_MB} MB.",
        )

    return True, ""


def make_unique_column_names(columns) -> list[str]:
    unique_columns = []
    column_counts = {}

    for index, column in enumerate(columns):
        clean_name = str(column).strip()

        if not clean_name:
            clean_name = f"column_{index + 1}"

        if clean_name in OUTPUT_COLUMNS:
            clean_name = f"Source_{clean_name}"

        if clean_name not in column_counts:
            column_counts[clean_name] = 1
            unique_columns.append(clean_name)
            continue

        column_counts[clean_name] += 1

        unique_columns.append(
            f"{clean_name}_{column_counts[clean_name]}"
        )

    return unique_columns


def read_csv_file(file_path) -> tuple[pd.DataFrame, str]:
    normalized_path = normalize_csv_path(file_path)
    errors = []

    for encoding in SUPPORTED_ENCODINGS:
        try:
            dataframe = pd.read_csv(
                normalized_path,
                encoding=encoding,
                sep=None,
                engine="python",
                on_bad_lines="skip",
            )

            dataframe.columns = make_unique_column_names(
                dataframe.columns
            )

            return dataframe, encoding

        except UnicodeDecodeError as error:
            errors.append(
                f"{encoding}: {str(error)}"
            )

        except pd.errors.EmptyDataError:
            raise ValueError(
                "The uploaded CSV file is empty."
            )

        except pd.errors.ParserError as error:
            errors.append(
                f"{encoding}: {str(error)}"
            )

    error_details = "; ".join(errors[:3])

    raise ValueError(
        "The CSV file could not be read using the supported "
        f"encodings. Details: {error_details}"
    )


def inspect_csv_file(
    file_path,
) -> tuple[str, list[str], pd.DataFrame]:
    is_valid, error_message = validate_csv_file(file_path)

    if not is_valid:
        return (
            f"""
## CSV Upload Error

{error_message}
""",
            [],
            pd.DataFrame(),
        )

    try:
        dataframe, encoding = read_csv_file(file_path)
    except Exception as error:
        return (
            f"""
## CSV Reading Error

The system could not read this CSV file.

**Error:** {str(error)}
""",
            [],
            pd.DataFrame(),
        )

    if dataframe.empty:
        return (
            """
## CSV Upload Error

The CSV file does not contain any data rows.
""",
            [],
            pd.DataFrame(),
        )

    normalized_path = normalize_csv_path(file_path)
    file_name = os.path.basename(normalized_path)
    column_names = list(dataframe.columns)

    status = f"""
## CSV File Loaded Successfully

**File Name:** {file_name}  
**Rows Available:** {len(dataframe)}  
**Columns:** {len(column_names)}  
**Detected Encoding:** {encoding}  
**Maximum Rows per Batch:** {MAX_PROCESSING_ROWS}

Select the text column, starting row, and batch size.

After every successful batch, the starting row will automatically move to the next unprocessed row.
"""

    return (
        status,
        column_names,
        dataframe.head(INPUT_PREVIEW_ROWS).copy(),
    )


def get_csv_signature(file_path) -> str:
    normalized_path = normalize_csv_path(file_path)

    if not normalized_path or not os.path.exists(normalized_path):
        return ""

    file_stats = os.stat(normalized_path)

    return (
        f"{os.path.abspath(normalized_path)}|"
        f"{file_stats.st_size}|"
        f"{file_stats.st_mtime_ns}"
    )


def create_csv_session(
    file_path=None,
    text_column: str | None = None,
) -> dict:
    return {
        "source_signature": get_csv_signature(file_path),
        "text_column": text_column,
        "combined_rows": [],
        "batch_count": 0,
        "combined_file_path": None,
    }


def ensure_csv_session(
    session_state,
    file_path,
    text_column: str,
) -> dict:
    current_signature = get_csv_signature(file_path)

    if not isinstance(session_state, dict):
        return create_csv_session(
            file_path,
            text_column,
        )

    if (
        session_state.get("source_signature") != current_signature
        or session_state.get("text_column") != text_column
    ):
        return create_csv_session(
            file_path,
            text_column,
        )

    updated_state = dict(session_state)

    updated_state["combined_rows"] = list(
        session_state.get("combined_rows", [])
    )

    updated_state["batch_count"] = int(
        session_state.get("batch_count", 0)
    )

    return updated_state


def create_empty_detection_result(reason: str) -> dict:
    return {
        "language": "Unknown",
        "confidence": 0.0,
        "type": "Empty or invalid text",
        "model": "None",
        "reason": reason,
        "script": "Unknown",
        "transformer_language": "Unavailable",
        "transformer_confidence": 0.0,
    }


def detect_single_csv_text(text) -> dict:
    if pd.isna(text):
        return create_empty_detection_result(
            "The selected cell is empty."
        )

    original_text = str(text).strip()

    if not original_text:
        return create_empty_detection_result(
            "The selected cell does not contain usable text."
        )

    analysis = detect_language_data(
        original_text,
        source_hint={
            "source": "csv",
            "fast": True,
            "skip_transformer": not CSV_USE_TRANSFORMER,
        },
    )
    cleaned_text = analysis.get("cleaned_text", "")

    if len(cleaned_text) < 3:
        return create_empty_detection_result(
            "The text is too short for reliable language detection."
        )

    final_result = analysis.get("final", {})
    script_analysis = analysis.get("script_analysis", {})
    transformer_predictions = analysis.get("transformer", [])
    transformer_error = analysis.get("transformer_error", "")

    if transformer_predictions:
        transformer_language = transformer_predictions[0].get(
            "language", "Unavailable"
        )
        transformer_confidence = transformer_predictions[0].get(
            "confidence", 0.0
        )
    else:
        transformer_language = (
            "Skipped for fast CSV mode"
            if "fast" in str(transformer_error).lower()
            or "skipped" in str(transformer_error).lower()
            else ("Unavailable" if transformer_error else "No prediction")
        )
        transformer_confidence = 0.0

    return {
        "language": final_result.get(
            "language", "Unable to determine reliably"
        ),
        "confidence": round(
            float(final_result.get("confidence", 0.0)), 2
        ),
        "type": final_result.get("type", "Uncertain"),
        "model": final_result.get(
            "model", "Script-Constrained Evidence Fusion"
        ),
        "reason": final_result.get(
            "reason", "No reliable decision was available."
        ),
        "script": script_analysis.get("primary", "Unknown"),
        "transformer_language": transformer_language,
        "transformer_confidence": round(
            float(transformer_confidence), 2
        ),
    }

def sanitize_file_name(file_name: str) -> str:
    clean_name = re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        file_name,
    )

    return clean_name.strip("_") or "dataset"


def get_source_file_stem(file_path) -> str:
    normalized_path = normalize_csv_path(file_path)

    return sanitize_file_name(
        Path(normalized_path).stem
    )


def create_batch_output_path(
    file_path,
    batch_number: int,
    start_row: int,
    end_row: int,
) -> Path:
    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    source_name = get_source_file_stem(
        file_path
    )

    return OUTPUT_DIRECTORY / (
        f"lingualens_{source_name}_batch_{batch_number}_"
        f"rows_{start_row}_{end_row}_{timestamp}.csv"
    )


def create_combined_output_path(
    file_path,
) -> Path:
    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    source_name = get_source_file_stem(
        file_path
    )

    return OUTPUT_DIRECTORY / (
        f"lingualens_{source_name}_combined_{timestamp}.csv"
    )


def save_csv_result(
    dataframe: pd.DataFrame,
    output_path,
) -> None:
    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )


def dataframe_to_records(
    dataframe: pd.DataFrame,
) -> list[dict]:
    safe_dataframe = dataframe.astype(
        object
    ).where(
        pd.notna(dataframe),
        None,
    )

    return safe_dataframe.to_dict(
        orient="records"
    )


def build_combined_dataframe(
    session_state,
) -> pd.DataFrame:
    if not isinstance(session_state, dict):
        return pd.DataFrame()

    combined_rows = session_state.get(
        "combined_rows",
        [],
    )

    if not combined_rows:
        return pd.DataFrame()

    dataframe = pd.DataFrame(
        combined_rows
    )

    if SOURCE_ROW_COLUMN in dataframe.columns:
        dataframe = dataframe.sort_values(
            SOURCE_ROW_COLUMN
        ).reset_index(drop=True)

    return dataframe


def build_language_summary(
    dataframe: pd.DataFrame,
) -> str:
    if (
        dataframe.empty
        or LANGUAGE_COLUMN not in dataframe.columns
    ):
        return "- No language results available."

    language_counts = (
        dataframe[LANGUAGE_COLUMN]
        .value_counts(dropna=False)
        .to_dict()
    )

    return "\n".join(
        f"- **{language}:** {count}"
        for language, count
        in language_counts.items()
    )


def compress_row_ranges(
    row_numbers: list[int],
) -> str:
    if not row_numbers:
        return "None"

    unique_rows = sorted(
        set(int(row) for row in row_numbers)
    )

    ranges = []
    range_start = unique_rows[0]
    previous_row = unique_rows[0]

    for current_row in unique_rows[1:]:
        if current_row == previous_row + 1:
            previous_row = current_row
            continue

        if range_start == previous_row:
            ranges.append(str(range_start))
        else:
            ranges.append(
                f"{range_start}-{previous_row}"
            )

        range_start = current_row
        previous_row = current_row

    if range_start == previous_row:
        ranges.append(str(range_start))
    else:
        ranges.append(
            f"{range_start}-{previous_row}"
        )

    return ", ".join(ranges)


def create_combined_status(
    combined_dataframe: pd.DataFrame,
    total_rows: int,
    batch_count: int,
    combined_file_path: str | None,
) -> str:
    combined_rows = len(combined_dataframe)

    coverage = (
        round(
            combined_rows / total_rows * 100,
            2,
        )
        if total_rows
        else 0.0
    )

    missing_rows = max(
        total_rows - combined_rows,
        0,
    )

    processed_ranges = "None"

    if (
        not combined_dataframe.empty
        and SOURCE_ROW_COLUMN
        in combined_dataframe.columns
    ):
        processed_ranges = compress_row_ranges(
            combined_dataframe[
                SOURCE_ROW_COLUMN
            ].tolist()
        )

    download_status = (
        "Combined CSV is ready to download."
        if combined_file_path
        else "No combined CSV has been created yet."
    )

    language_summary = build_language_summary(
        combined_dataframe
    )

    return f"""
# Combined Current Results

**Batches Added:** {batch_count}  
**Unique Rows Combined:** {combined_rows}  
**Total Source Rows:** {total_rows}  
**Dataset Coverage:** {coverage:.2f}%  
**Rows Still Missing:** {missing_rows}  
**Processed Row Ranges:** {processed_ranges}

## Combined Language Summary

{language_summary}

{download_status}
"""


def get_existing_combined_outputs(
    session_state,
    total_rows: int,
) -> tuple[str, pd.DataFrame, str | None]:
    combined_dataframe = build_combined_dataframe(
        session_state
    )

    if isinstance(session_state, dict):
        batch_count = int(
            session_state.get(
                "batch_count",
                0,
            )
        )

        combined_file_path = session_state.get(
            "combined_file_path"
        )
    else:
        batch_count = 0
        combined_file_path = None

    status = create_combined_status(
        combined_dataframe,
        total_rows,
        batch_count,
        combined_file_path,
    )

    return (
        status,
        combined_dataframe,
        combined_file_path,
    )


def create_error_outputs(
    message: str,
    session_state,
    total_rows: int,
    start_row,
) -> tuple:
    (
        combined_status,
        combined_dataframe,
        combined_file_path,
    ) = get_existing_combined_outputs(
        session_state,
        total_rows,
    )

    try:
        current_start_row = int(
            start_row
        )
    except (TypeError, ValueError):
        current_start_row = 1

    return (
        f"""
## CSV Batch Processing Error

{message}
""",
        pd.DataFrame(),
        None,
        combined_status,
        combined_dataframe,
        combined_file_path,
        session_state,
        current_start_row,
    )


def process_csv_batch(
    file_path,
    text_column: str,
    start_row: int = 1,
    row_limit: int = 50,
    session_state=None,
) -> tuple:
    is_valid, error_message = validate_csv_file(
        file_path
    )

    if not is_valid:
        return create_error_outputs(
            error_message,
            session_state,
            0,
            start_row,
        )

    try:
        dataframe, encoding = read_csv_file(
            file_path
        )
    except Exception as error:
        return create_error_outputs(
            f"The CSV file could not be read. Error: {str(error)}",
            session_state,
            0,
            start_row,
        )

    total_rows = len(dataframe)

    if not text_column:
        return create_error_outputs(
            "Please select the column containing the text.",
            session_state,
            total_rows,
            start_row,
        )

    if text_column not in dataframe.columns:
        return create_error_outputs(
            f"The selected column '{text_column}' was not found.",
            session_state,
            total_rows,
            start_row,
        )

    try:
        requested_start_row = int(
            start_row
        )
    except (TypeError, ValueError):
        requested_start_row = 1

    try:
        requested_limit = int(
            row_limit
        )
    except (TypeError, ValueError):
        requested_limit = 50

    requested_limit = max(
        1,
        min(
            requested_limit,
            MAX_PROCESSING_ROWS,
        ),
    )

    if requested_start_row < 1:
        return create_error_outputs(
            "Start Row must be 1 or greater.",
            session_state,
            total_rows,
            start_row,
        )

    if requested_start_row > total_rows:
        return create_error_outputs(
            f"Start Row {requested_start_row} is beyond the "
            f"available {total_rows} rows.",
            session_state,
            total_rows,
            start_row,
        )

    start_index = requested_start_row - 1

    end_row = min(
        requested_start_row
        + requested_limit
        - 1,
        total_rows,
    )

    result_dataframe = dataframe.iloc[
        start_index:end_row
    ].copy()

    source_row_numbers = list(
        range(
            requested_start_row,
            end_row + 1,
        )
    )

    result_dataframe.insert(
        0,
        SOURCE_ROW_COLUMN,
        source_row_numbers,
    )

    detected_languages = []
    detection_confidences = []
    text_types = []
    selected_models = []
    detected_scripts = []
    decision_reasons = []
    transformer_languages = []
    transformer_confidences = []

    batch_detection_cache = {}

    for value in result_dataframe[
        text_column
    ].tolist():
        cache_key = "<EMPTY>" if pd.isna(value) else str(value).strip()
        if cache_key in batch_detection_cache:
            detection = dict(batch_detection_cache[cache_key])
        else:
            detection = detect_single_csv_text(value)
            batch_detection_cache[cache_key] = dict(detection)

        detected_languages.append(
            detection["language"]
        )

        detection_confidences.append(
            detection["confidence"]
        )

        text_types.append(
            detection["type"]
        )

        selected_models.append(
            detection["model"]
        )

        detected_scripts.append(
            detection["script"]
        )

        decision_reasons.append(
            detection["reason"]
        )

        transformer_languages.append(
            detection[
                "transformer_language"
            ]
        )

        transformer_confidences.append(
            detection[
                "transformer_confidence"
            ]
        )

    result_dataframe[
        LANGUAGE_COLUMN
    ] = detected_languages

    result_dataframe[
        CONFIDENCE_COLUMN
    ] = detection_confidences

    result_dataframe[
        TEXT_TYPE_COLUMN
    ] = text_types

    result_dataframe[
        MODEL_COLUMN
    ] = selected_models

    result_dataframe[
        SCRIPT_COLUMN
    ] = detected_scripts

    result_dataframe[
        TRANSFORMER_LANGUAGE_COLUMN
    ] = transformer_languages

    result_dataframe[
        TRANSFORMER_CONFIDENCE_COLUMN
    ] = transformer_confidences

    result_dataframe[
        REASON_COLUMN
    ] = decision_reasons

    session_state = ensure_csv_session(
        session_state,
        file_path,
        text_column,
    )

    next_batch_number = (
        int(
            session_state.get(
                "batch_count",
                0,
            )
        )
        + 1
    )

    batch_output_path = create_batch_output_path(
        file_path=file_path,
        batch_number=next_batch_number,
        start_row=requested_start_row,
        end_row=end_row,
    )

    save_csv_result(
        result_dataframe,
        batch_output_path,
    )

    existing_rows = {
        int(record[SOURCE_ROW_COLUMN]): record
        for record in session_state.get(
            "combined_rows",
            [],
        )
        if SOURCE_ROW_COLUMN in record
    }

    previous_row_numbers = set(
        existing_rows.keys()
    )

    current_batch_records = dataframe_to_records(
        result_dataframe
    )

    for record in current_batch_records:
        source_row = int(
            record[SOURCE_ROW_COLUMN]
        )

        existing_rows[source_row] = record

    current_batch_row_numbers = set(
        source_row_numbers
    )

    new_rows_added = len(
        current_batch_row_numbers
        - previous_row_numbers
    )

    existing_rows_updated = len(
        current_batch_row_numbers
        & previous_row_numbers
    )

    combined_records = [
        existing_rows[row_number]
        for row_number
        in sorted(existing_rows)
    ]

    session_state["combined_rows"] = combined_records
    session_state["batch_count"] = next_batch_number

    combined_dataframe = pd.DataFrame(
        combined_records
    )

    if SOURCE_ROW_COLUMN in combined_dataframe.columns:
        combined_dataframe = combined_dataframe.sort_values(
            SOURCE_ROW_COLUMN
        ).reset_index(drop=True)

    combined_output_path = session_state.get(
        "combined_file_path"
    )

    if not combined_output_path:
        combined_output_path = str(
            create_combined_output_path(
                file_path
            )
        )

        session_state[
            "combined_file_path"
        ] = combined_output_path

    save_csv_result(
        combined_dataframe,
        combined_output_path,
    )

    processed_rows = len(
        result_dataframe
    )

    next_start_row = end_row + 1

    if next_start_row <= total_rows:
        next_batch_message = (
            f"The next Start Row has automatically "
            f"been changed to **{next_start_row}**."
        )
    else:
        next_batch_message = (
            "This batch reached the final row of the dataset. "
            f"The Start Row now shows **{next_start_row}**, "
            "which is beyond the completed dataset."
        )

    batch_language_summary = build_language_summary(
        result_dataframe
    )

    batch_status = f"""
# Current Batch Completed

**Batch Number:** {next_batch_number}  
**Input Encoding:** {encoding}  
**Selected Text Column:** {text_column}  
**Requested Start Row:** {requested_start_row}  
**Actual End Row:** {end_row}  
**Rows Processed in This Batch:** {processed_rows}  
**Total Source Rows:** {total_rows}  
**New Rows Added to Combined Result:** {new_rows_added}  
**Existing Combined Rows Updated:** {existing_rows_updated}  
**Batch Speed Mode:** {"Adaptive transformer" if CSV_USE_TRANSFORMER else "Fast — transformer skipped per row"}

## Current Batch Language Summary

{batch_language_summary}

The separate CSV for rows **{requested_start_row}–{end_row}** is ready to download.

{next_batch_message}
"""

    combined_status = create_combined_status(
        combined_dataframe=combined_dataframe,
        total_rows=total_rows,
        batch_count=next_batch_number,
        combined_file_path=combined_output_path,
    )

    return (
        batch_status,
        result_dataframe,
        str(batch_output_path),
        combined_status,
        combined_dataframe,
        combined_output_path,
        session_state,
        next_start_row,
    )


def delete_file_safely(file_path) -> None:
    if not file_path:
        return

    try:
        if os.path.exists(file_path):
            os.remove(file_path)
    except OSError:
        pass


def reset_csv_combined_results(
    file_path,
    text_column: str,
    session_state=None,
) -> tuple:
    if isinstance(session_state, dict):
        delete_file_safely(
            session_state.get(
                "combined_file_path"
            )
        )

    new_state = create_csv_session(
        file_path,
        text_column,
    )

    return (
        """
## Combined Results Reset

The current combined session has been cleared.

Your uploaded CSV remains selected. Start Row has been reset to **1**.
""",
        pd.DataFrame(),
        None,
        new_state,
        1,
    )

