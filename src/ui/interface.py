"""Premium Gradio interface for LinguaLens.

The backend detectors remain unchanged.  This module adds a product-style
homepage, direct card navigation, progressive result disclosure, and compact
workspaces for each modality.
"""

from __future__ import annotations

from typing import Any

import gradio as gr

from src.audio_handler import AUDIO_MODE_CHOICES, detect_audio_language
from src.csv_handler import (
    create_csv_session,
    inspect_csv_file,
    process_csv_batch,
    reset_csv_combined_results,
)
from src.evaluation_handler import (
    MAX_EVALUATION_ROWS,
    inspect_evaluation_csv,
    run_evaluation_safe,
)
from src.file_handler import (
    DEFAULT_FILE_OCR_PROFILE,
    FILE_OCR_PROFILE_CHOICES,
    detect_file_language,
)
from src.language_detector import detect_language_preview
from src.ocr_handler import OCR_PROFILE_CHOICES, detect_image_language
from src.ui.content import (
    ABOUT_HTML,
    APP_TITLE,
    DEFAULT_OUTPUT,
    FOOTER_HTML,
    HOME_HTML,
    TOPBAR_HTML,
)
from src.ui.presentation import (
    DEFAULT_TECHNICAL_OUTPUT,
    empty_result_html,
    evaluation_summary_html,
    present_detection,
)


CSV_UPLOAD_DEFAULT = """
### Upload a CSV dataset
Choose a file to inspect its columns and preview the first rows.
"""

CSV_BATCH_DEFAULT = """
### No batch processed yet
Configure the row range and start processing when ready.
"""

CSV_COMBINED_DEFAULT = """
### Combined session is empty
Successful batches will be collected here without duplicate source rows.
"""

EVALUATION_UPLOAD_DEFAULT = """
### Upload a labelled evaluation dataset
The CSV needs one text column and one expected-language column.
"""

EVALUATION_RESULT_DEFAULT = """
### Evaluation methodology
Run an evaluation to view the complete model comparison notes.
"""


def _svg_icon(kind: str) -> str:
    icons = {
        "text": '<path d="M5 5h14M5 9h14M5 13h9M5 17h7"/>',
        "image": '<rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="9" cy="10" r="2"/><path d="m5 18 5-5 3 3 2-2 4 4"/>',
        "file": '<path d="M6 3h8l4 4v14H6z"/><path d="M14 3v5h5M9 13h6M9 17h6"/>',
        "csv": '<rect x="3" y="4" width="18" height="16" rx="3"/><path d="M3 10h18M9 4v16M15 4v16"/>',
        "voice": '<rect x="9" y="3" width="6" height="12" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3M8 21h8"/>',
        "evaluation": '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
        "input": '<path d="M12 3v12M7 8l5-5 5 5"/><path d="M5 14v6h14v-6"/>',
        "result": '<circle cx="12" cy="12" r="9"/><path d="m8 12 2.5 2.5L16 9"/>',
    }
    return f'<svg viewBox="0 0 24 24" aria-hidden="true">{icons.get(kind, icons["result"])}</svg>'


def workspace_header(eyebrow: str, title: str, description: str, chip: str) -> str:
    return f"""
<div class="ll-workspace-hero reveal-on-scroll">
    <div class="ll-workspace-hero-copy">
        <span class="ll-eyebrow">{eyebrow}</span>
        <h1>{title}</h1>
        <p>{description}</p>
    </div>
    <span class="ll-workspace-chip"><i></i>{chip}</span>
</div>
"""


def panel_header(kind: str, title: str, subtitle: str) -> str:
    return f"""
<div class="ll-panel-header">
    <div class="ll-panel-title">
        <span class="ll-panel-icon">{_svg_icon(kind)}</span>
        <div><strong>{title}</strong><span>{subtitle}</span></div>
    </div>
</div>
"""


def stepper(*steps: str) -> str:
    items = "".join(
        f'<div class="ll-step"><span>{index:02d}</span><strong>{label}</strong></div>'
        for index, label in enumerate(steps, start=1)
    )
    return f'<div class="ll-stepper">{items}</div>'


# ---------------------------------------------------------------------------
# Compact result wrappers
# ---------------------------------------------------------------------------


def run_text_detection(text: str) -> tuple[str, str]:
    return present_detection(detect_language_preview(text), "text")


def run_image_detection(image_path: Any, profile: str) -> tuple[str, str]:
    return present_detection(detect_image_language(image_path, profile), "image")


def run_file_detection(file_path: Any, profile: str) -> tuple[str, str]:
    return present_detection(detect_file_language(file_path, profile), "file")


def run_audio_detection(audio_path: Any, mode: str, hints: str) -> tuple[str, str]:
    return present_detection(detect_audio_language(audio_path, mode, hints), "audio")


def clear_text() -> tuple[str, str, str]:
    return "", empty_result_html(kind="text"), DEFAULT_TECHNICAL_OUTPUT


def clear_image() -> tuple[None, str, str, str]:
    return None, "Automatic", empty_result_html(kind="image"), DEFAULT_TECHNICAL_OUTPUT


def clear_file() -> tuple[None, str, str, str]:
    return (
        None,
        DEFAULT_FILE_OCR_PROFILE,
        empty_result_html(kind="file"),
        DEFAULT_TECHNICAL_OUTPUT,
    )


def clear_audio() -> tuple[None, str, str, str, str]:
    return (
        None,
        "Maximum Accuracy",
        "",
        empty_result_html(kind="audio"),
        DEFAULT_TECHNICAL_OUTPUT,
    )


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------


def choose_default_text_column(columns: list[str]) -> str | None:
    if not columns:
        return None
    preferred = {
        "text",
        "sentence",
        "message",
        "comment",
        "content",
        "review",
        "description",
        "utterance",
    }
    for column in columns:
        if str(column).strip().casefold() in preferred:
            return column
    return columns[0]


def load_csv_for_interface(file_path: Any):
    try:
        status, columns, preview = inspect_csv_file(file_path)
        selected_column = choose_default_text_column(columns)
        session_state = create_csv_session(file_path, selected_column)
        return (
            status,
            gr.Dropdown(choices=columns, value=selected_column),
            preview,
            1,
            CSV_BATCH_DEFAULT,
            None,
            None,
            CSV_COMBINED_DEFAULT,
            None,
            None,
            session_state,
        )
    except Exception as error:
        return (
            f"### CSV loading error\n\n{error}",
            gr.Dropdown(choices=[], value=None),
            None,
            1,
            CSV_BATCH_DEFAULT,
            None,
            None,
            CSV_COMBINED_DEFAULT,
            None,
            None,
            create_csv_session(),
        )


def clear_csv():
    return (
        None,
        gr.Dropdown(choices=[], value=None),
        None,
        1,
        CSV_UPLOAD_DEFAULT,
        CSV_BATCH_DEFAULT,
        None,
        None,
        CSV_COMBINED_DEFAULT,
        None,
        None,
        create_csv_session(),
    )


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


def load_evaluation_for_interface(file_path: Any):
    try:
        status, columns, text_column, expected_column, preview = inspect_evaluation_csv(file_path)
        return (
            status,
            gr.Dropdown(choices=columns, value=text_column),
            gr.Dropdown(choices=columns, value=expected_column),
            preview,
            empty_result_html(
                title="Dataset ready for evaluation",
                message="Confirm the two columns and run the complete four-model comparison.",
                kind="evaluation",
            ),
            EVALUATION_RESULT_DEFAULT,
            None,
            None,
            None,
            None,
            None,
            None,
        )
    except Exception as error:
        error_markdown = f"## Evaluation CSV Error\n\n{error}"
        return (
            error_markdown,
            gr.Dropdown(choices=[], value=None),
            gr.Dropdown(choices=[], value=None),
            None,
            present_detection(error_markdown, "evaluation")[0],
            error_markdown,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def run_evaluation_premium(
    file_value: Any,
    text_column: str,
    expected_column: str,
    maximum_rows: int,
):
    summary, comparison, per_language, confusion, errors, details_path, report_path = run_evaluation_safe(
        file_value,
        text_column,
        expected_column,
        maximum_rows,
    )
    return (
        evaluation_summary_html(summary),
        summary,
        comparison,
        per_language,
        confusion,
        errors,
        details_path,
        report_path,
    )


def clear_evaluation():
    return (
        None,
        gr.Dropdown(choices=[], value=None),
        gr.Dropdown(choices=[], value=None),
        250,
        EVALUATION_UPLOAD_DEFAULT,
        None,
        empty_result_html(
            title="Evaluation results will appear here",
            message="Upload a labelled dataset and run the four-model comparison.",
            kind="evaluation",
        ),
        EVALUATION_RESULT_DEFAULT,
        None,
        None,
        None,
        None,
        None,
        None,
    )


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------


def create_app() -> gr.Blocks:
    with gr.Blocks(title=APP_TITLE, fill_width=True) as demo:
        csv_session_state = gr.State(value=create_csv_session())

        gr.HTML(TOPBAR_HTML)

        with gr.Tabs(selected="home", elem_id="ll-app-tabs"):
            # ================================================================
            # HOME
            # ================================================================
            with gr.Tab("Home", id="home", elem_id="home-tab"):
                gr.HTML(HOME_HTML)

            # ================================================================
            # TEXT
            # ================================================================
            with gr.Tab("Text", id="text", elem_id="text-tab"):
                with gr.Column(elem_classes="ll-workspace-page"):
                    gr.HTML(
                        workspace_header(
                            "Text intelligence",
                            "Detect language from natural text.",
                            "Use the full hybrid NLP stack for multilingual, Roman Urdu, and code-mixed content while keeping detailed evidence one click away.",
                            "Transformer + Custom ML + Rules",
                        )
                    )

                    with gr.Row(equal_height=True, elem_classes="ll-workspace-grid"):
                        with gr.Column(scale=1, min_width=320, elem_classes="ll-panel"):
                            gr.HTML(panel_header("input", "Add text", "Paste a sentence, paragraph, or code-mixed sample."))
                            text_input = gr.Textbox(
                                label="Text to analyze",
                                placeholder="Type or paste multilingual text here…",
                                lines=11,
                                elem_classes="ll-input-large",
                            )
                            gr.HTML('<p class="ll-hint"><strong>Tip:</strong> Complete natural sentences produce stronger evidence than isolated words.</p>')
                            with gr.Row(elem_classes="ll-action-row"):
                                text_detect_button = gr.Button("Analyze language", variant="primary")
                                text_clear_button = gr.Button("Reset", variant="secondary")

                            with gr.Accordion("Try sample inputs", open=False, elem_classes="ll-technical-accordion"):
                                gr.Examples(
                                    examples=[
                                        ["This platform combines multiple AI models for language detection."],
                                        ["یہ اردو زبان کا ایک مکمل جملہ ہے۔"],
                                        ["Mujhe NLP aur machine learning bohat pasand hai."],
                                        ["Questo è un testo scritto completamente in italiano."],
                                    ],
                                    inputs=text_input,
                                )

                        with gr.Column(scale=1, min_width=340, elem_classes="ll-panel"):
                            gr.HTML(panel_header("result", "Final result", "The clear decision appears first; diagnostics stay optional."))
                            text_summary = gr.HTML(DEFAULT_OUTPUT, elem_classes="ll-result-shell")
                            with gr.Accordion("Advanced diagnostics", open=False, elem_classes="ll-technical-accordion"):
                                text_details = gr.Markdown(DEFAULT_TECHNICAL_OUTPUT, elem_classes="ll-technical-markdown")

                    text_detect_button.click(
                        run_text_detection,
                        inputs=text_input,
                        outputs=[text_summary, text_details],
                        concurrency_limit=1,
                        show_progress="full",
                        scroll_to_output=True,
                    )
                    text_clear_button.click(
                        clear_text,
                        inputs=None,
                        outputs=[text_input, text_summary, text_details],
                        queue=False,
                    )

            # ================================================================
            # IMAGE
            # ================================================================
            with gr.Tab("Image", id="image", elem_id="image-tab"):
                with gr.Column(elem_classes="ll-workspace-page"):
                    gr.HTML(
                        workspace_header(
                            "Vision + OCR",
                            "Read language from images.",
                            "Upload, paste, or capture an image. Automatic script routing selects the likely OCR family before language detection.",
                            "Automatic OCR routing",
                        )
                    )

                    with gr.Row(equal_height=True, elem_classes="ll-workspace-grid"):
                        with gr.Column(scale=1, min_width=320, elem_classes="ll-panel"):
                            gr.HTML(panel_header("image", "Add an image", "Printed text works best; clear high-resolution images improve OCR."))
                            image_input = gr.Image(
                                label="Image source",
                                type="filepath",
                                sources=["upload", "clipboard", "webcam"],
                                height=330,
                                elem_classes="ll-upload-zone",
                            )
                            with gr.Accordion("Advanced OCR override", open=False, elem_classes="ll-technical-accordion"):
                                image_ocr_profile = gr.Dropdown(
                                    choices=OCR_PROFILE_CHOICES,
                                    value="Automatic",
                                    label="OCR mode",
                                    info="Keep Automatic for normal use. Manual profiles are recovery options only.",
                                )
                            with gr.Row(elem_classes="ll-action-row"):
                                image_detect_button = gr.Button("Extract and detect", variant="primary")
                                image_clear_button = gr.Button("Reset", variant="secondary")

                        with gr.Column(scale=1, min_width=340, elem_classes="ll-panel"):
                            gr.HTML(panel_header("result", "Image result", "Language, OCR quality, script, and processing information."))
                            image_summary = gr.HTML(empty_result_html(kind="image"), elem_classes="ll-result-shell")
                            with gr.Accordion("Advanced diagnostics", open=False, elem_classes="ll-technical-accordion"):
                                image_details = gr.Markdown(DEFAULT_TECHNICAL_OUTPUT, elem_classes="ll-technical-markdown")

                    image_detect_button.click(
                        run_image_detection,
                        inputs=[image_input, image_ocr_profile],
                        outputs=[image_summary, image_details],
                        concurrency_limit=1,
                        show_progress="full",
                        scroll_to_output=True,
                    )
                    image_clear_button.click(
                        clear_image,
                        inputs=None,
                        outputs=[image_input, image_ocr_profile, image_summary, image_details],
                        queue=False,
                    )

            # ================================================================
            # DOCUMENT
            # ================================================================
            with gr.Tab("Documents", id="file", elem_id="file-tab"):
                with gr.Column(elem_classes="ll-workspace-page"):
                    gr.HTML(
                        workspace_header(
                            "Document intelligence",
                            "Analyze native and scanned documents.",
                            "LinguaLens extracts native TXT, DOCX, and PDF text first, then activates optimized OCR only for scanned PDF pages that need it.",
                            "TXT · DOCX · PDF · Scanned PDF",
                        )
                    )

                    with gr.Row(equal_height=True, elem_classes="ll-workspace-grid"):
                        with gr.Column(scale=1, min_width=320, elem_classes="ll-panel"):
                            gr.HTML(panel_header("file", "Upload a document", "Automatic mode requires no prior knowledge of the language."))
                            file_input = gr.File(
                                label="TXT, DOCX, or PDF",
                                file_types=[".txt", ".pdf", ".docx"],
                                type="filepath",
                                elem_classes="ll-upload-zone",
                            )
                            gr.HTML('<p class="ll-hint"><strong>Automatic flow:</strong> native extraction → script routing → OCR fallback → language decision.</p>')
                            with gr.Accordion("Advanced OCR override", open=False, elem_classes="ll-technical-accordion"):
                                file_ocr_profile = gr.Dropdown(
                                    choices=FILE_OCR_PROFILE_CHOICES,
                                    value=DEFAULT_FILE_OCR_PROFILE,
                                    label="Scanned-PDF OCR mode",
                                    info="Leave Automatic selected unless the script router needs manual recovery.",
                                )
                            with gr.Row(elem_classes="ll-action-row"):
                                file_detect_button = gr.Button("Analyze document", variant="primary")
                                file_clear_button = gr.Button("Reset", variant="secondary")

                        with gr.Column(scale=1, min_width=340, elem_classes="ll-panel"):
                            gr.HTML(panel_header("result", "Document result", "A compact answer with extraction and OCR metadata."))
                            file_summary = gr.HTML(empty_result_html(kind="file"), elem_classes="ll-result-shell")
                            with gr.Accordion("Advanced diagnostics", open=False, elem_classes="ll-technical-accordion"):
                                file_details = gr.Markdown(DEFAULT_TECHNICAL_OUTPUT, elem_classes="ll-technical-markdown")

                    file_detect_button.click(
                        run_file_detection,
                        inputs=[file_input, file_ocr_profile],
                        outputs=[file_summary, file_details],
                        concurrency_limit=1,
                        show_progress="full",
                        scroll_to_output=True,
                    )
                    file_clear_button.click(
                        clear_file,
                        inputs=None,
                        outputs=[file_input, file_ocr_profile, file_summary, file_details],
                        queue=False,
                    )

            # ================================================================
            # CSV
            # ================================================================
            with gr.Tab("CSV Batch", id="csv", elem_id="csv-tab"):
                with gr.Column(elem_classes="ll-workspace-page"):
                    gr.HTML(
                        workspace_header(
                            "Dataset workflow",
                            "Detect languages across CSV batches.",
                            "Inspect the dataset, choose a text column, process controlled row ranges, and download both batch and combined results.",
                            "Up to 50 rows per batch",
                        )
                    )
                    gr.HTML(stepper("Upload dataset", "Configure rows", "Process and export"))

                    with gr.Row(equal_height=True, elem_classes="ll-workspace-grid"):
                        with gr.Column(scale=1, min_width=320, elem_classes="ll-panel compact-panel"):
                            gr.HTML(panel_header("csv", "Dataset setup", "Upload a CSV and select the column containing natural text."))
                            csv_file_input = gr.File(
                                label="CSV dataset",
                                file_types=[".csv"],
                                type="filepath",
                                elem_classes="ll-upload-zone",
                            )
                            csv_text_column = gr.Dropdown(choices=[], value=None, label="Text column")
                            with gr.Row():
                                csv_start_row = gr.Number(value=1, minimum=1, step=1, precision=0, label="Start row")
                                csv_row_limit = gr.Slider(minimum=1, maximum=50, value=50, step=1, label="Rows in batch")
                            with gr.Row(elem_classes="ll-action-row"):
                                csv_process_button = gr.Button("Process batch", variant="primary")
                                csv_reset_button = gr.Button("Reset combined", variant="secondary")
                                csv_clear_button = gr.Button("Clear", variant="secondary")
                            csv_upload_status = gr.Markdown(CSV_UPLOAD_DEFAULT, elem_classes="ll-status-markdown")

                        with gr.Column(scale=1, min_width=340, elem_classes="ll-panel compact-panel"):
                            gr.HTML(panel_header("result", "Dataset preview", "Review the detected columns before processing."))
                            csv_input_preview = gr.Dataframe(label="First rows", interactive=False, type="pandas", elem_classes="ll-table-wrap")

                    with gr.Tabs(elem_classes="ll-data-tabs"):
                        with gr.Tab("Current batch"):
                            with gr.Column(elem_classes="ll-table-wrap"):
                                csv_batch_status = gr.Markdown(CSV_BATCH_DEFAULT, elem_classes="ll-status-markdown")
                                csv_batch_results = gr.Dataframe(label="Batch results", interactive=False, type="pandas")
                                csv_batch_download = gr.File(label="Download current batch", interactive=False)
                        with gr.Tab("Combined session"):
                            with gr.Column(elem_classes="ll-table-wrap"):
                                csv_combined_status = gr.Markdown(CSV_COMBINED_DEFAULT, elem_classes="ll-status-markdown")
                                csv_combined_results = gr.Dataframe(label="Combined results", interactive=False, type="pandas")
                                csv_combined_download = gr.File(label="Download combined results", interactive=False)

                    csv_file_input.upload(
                        load_csv_for_interface,
                        inputs=csv_file_input,
                        outputs=[
                            csv_upload_status,
                            csv_text_column,
                            csv_input_preview,
                            csv_start_row,
                            csv_batch_status,
                            csv_batch_results,
                            csv_batch_download,
                            csv_combined_status,
                            csv_combined_results,
                            csv_combined_download,
                            csv_session_state,
                        ],
                        show_progress="minimal",
                    )
                    csv_process_button.click(
                        process_csv_batch,
                        inputs=[csv_file_input, csv_text_column, csv_start_row, csv_row_limit, csv_session_state],
                        outputs=[
                            csv_batch_status,
                            csv_batch_results,
                            csv_batch_download,
                            csv_combined_status,
                            csv_combined_results,
                            csv_combined_download,
                            csv_session_state,
                            csv_start_row,
                        ],
                        concurrency_limit=1,
                        show_progress="full",
                        scroll_to_output=True,
                    )
                    csv_reset_button.click(
                        reset_csv_combined_results,
                        inputs=[csv_file_input, csv_text_column, csv_session_state],
                        outputs=[
                            csv_combined_status,
                            csv_combined_results,
                            csv_combined_download,
                            csv_session_state,
                            csv_start_row,
                        ],
                        queue=False,
                    )
                    csv_clear_button.click(
                        clear_csv,
                        inputs=None,
                        outputs=[
                            csv_file_input,
                            csv_text_column,
                            csv_input_preview,
                            csv_start_row,
                            csv_upload_status,
                            csv_batch_status,
                            csv_batch_results,
                            csv_batch_download,
                            csv_combined_status,
                            csv_combined_results,
                            csv_combined_download,
                            csv_session_state,
                        ],
                        queue=False,
                    )

            # ================================================================
            # VOICE
            # ================================================================
            with gr.Tab("Voice", id="voice", elem_id="voice-tab"):
                with gr.Column(elem_classes="ll-workspace-page"):
                    gr.HTML(
                        workspace_header(
                            "Acoustic intelligence",
                            "Detect language from spoken audio.",
                            "Raw Whisper acoustic evidence, multilingual transcription, Transformer and Custom ML consensus, and post-transcription revalidation produce one final language.",
                            "Acoustic LID + NLP consensus",
                        )
                    )

                    with gr.Row(equal_height=True, elem_classes="ll-workspace-grid"):
                        with gr.Column(scale=1, min_width=320, elem_classes="ll-panel"):
                            gr.HTML(panel_header("voice", "Add a recording", "Use a natural sentence with limited background noise."))
                            audio_input = gr.Audio(
                                label="Record or upload audio",
                                sources=["upload", "microphone"],
                                type="filepath",
                                elem_classes="ll-upload-zone",
                            )
                            audio_mode = gr.Dropdown(
                                choices=AUDIO_MODE_CHOICES,
                                value="Maximum Accuracy",
                                label="Analysis mode",
                            )
                            with gr.Accordion("Optional vocabulary hints", open=False, elem_classes="ll-technical-accordion"):
                                audio_hints = gr.Textbox(
                                    label="Special names or technical terms",
                                    placeholder="Example: LinguaLens, XLM-RoBERTa, TF-IDF",
                                    lines=3,
                                    info="Leave blank during fair language-detection tests.",
                                )
                            with gr.Row(elem_classes="ll-action-row"):
                                audio_detect_button = gr.Button("Analyze voice", variant="primary")
                                audio_clear_button = gr.Button("Reset", variant="secondary")

                        with gr.Column(scale=1, min_width=340, elem_classes="ll-panel"):
                            gr.HTML(panel_header("result", "Voice result", "Final language, confidence, method, and acoustic diagnostics."))
                            audio_summary = gr.HTML(empty_result_html(kind="audio"), elem_classes="ll-result-shell")
                            with gr.Accordion("Advanced diagnostics and transcript", open=False, elem_classes="ll-technical-accordion"):
                                audio_details = gr.Markdown(DEFAULT_TECHNICAL_OUTPUT, elem_classes="ll-technical-markdown")

                    audio_detect_button.click(
                        run_audio_detection,
                        inputs=[audio_input, audio_mode, audio_hints],
                        outputs=[audio_summary, audio_details],
                        concurrency_limit=1,
                        show_progress="full",
                        scroll_to_output=True,
                    )
                    audio_clear_button.click(
                        clear_audio,
                        inputs=None,
                        outputs=[audio_input, audio_mode, audio_hints, audio_summary, audio_details],
                        queue=False,
                    )

            # ================================================================
            # EVALUATION
            # ================================================================
            with gr.Tab("Evaluation", id="evaluation", elem_id="evaluation-tab"):
                with gr.Column(elem_classes="ll-workspace-page"):
                    gr.HTML(
                        workspace_header(
                            "Performance laboratory",
                            "Evaluate every model side by side.",
                            "Upload a labelled dataset to compare the Transformer, Custom ML, Baseline, and LinguaLens Hybrid with standard classification metrics.",
                            "Accuracy · Precision · Recall · F1",
                        )
                    )
                    gr.HTML(stepper("Upload labels", "Confirm columns", "Evaluate and export"))

                    with gr.Row(equal_height=True, elem_classes="ll-workspace-grid"):
                        with gr.Column(scale=1, min_width=320, elem_classes="ll-panel compact-panel"):
                            gr.HTML(panel_header("evaluation", "Evaluation setup", "Select the input text and expected-language columns."))
                            evaluation_file_input = gr.File(
                                label="Labelled evaluation CSV",
                                file_types=[".csv"],
                                type="filepath",
                                elem_classes="ll-upload-zone",
                            )
                            evaluation_text_column = gr.Dropdown(choices=[], value=None, label="Text column")
                            evaluation_expected_column = gr.Dropdown(choices=[], value=None, label="Expected-language column")
                            evaluation_max_rows = gr.Slider(
                                minimum=1,
                                maximum=MAX_EVALUATION_ROWS,
                                value=250,
                                step=1,
                                label="Maximum rows",
                            )
                            with gr.Row(elem_classes="ll-action-row"):
                                evaluation_run_button = gr.Button("Run complete evaluation", variant="primary")
                                evaluation_clear_button = gr.Button("Reset", variant="secondary")
                            evaluation_upload_status = gr.Markdown(EVALUATION_UPLOAD_DEFAULT, elem_classes="ll-status-markdown")

                        with gr.Column(scale=1, min_width=340, elem_classes="ll-panel compact-panel"):
                            gr.HTML(panel_header("result", "Dataset preview", "Verify the labels before running the full evaluation."))
                            evaluation_preview = gr.Dataframe(label="Evaluation preview", interactive=False, type="pandas", elem_classes="ll-table-wrap")

                    evaluation_summary_card = gr.HTML(
                        empty_result_html(
                            title="Evaluation results will appear here",
                            message="Upload a labelled dataset and run the four-model comparison.",
                            kind="evaluation",
                        ),
                        elem_classes="ll-result-shell",
                    )

                    with gr.Accordion("Evaluation methodology and notes", open=False, elem_classes="ll-technical-accordion"):
                        evaluation_summary_detail = gr.Markdown(EVALUATION_RESULT_DEFAULT, elem_classes="ll-technical-markdown")

                    with gr.Tabs(elem_classes="ll-data-tabs"):
                        with gr.Tab("Model comparison"):
                            with gr.Column(elem_classes="ll-table-wrap"):
                                evaluation_comparison = gr.Dataframe(label="Overall model comparison", interactive=False, type="pandas")
                        with gr.Tab("Per language"):
                            with gr.Column(elem_classes="ll-table-wrap"):
                                evaluation_per_language = gr.Dataframe(label="Per-language metrics", interactive=False, type="pandas")
                        with gr.Tab("Confusion matrix"):
                            with gr.Column(elem_classes="ll-table-wrap"):
                                evaluation_confusion = gr.Dataframe(label="Hybrid confusion matrix", interactive=False, type="pandas")
                        with gr.Tab("Errors and exports"):
                            with gr.Column(elem_classes="ll-table-wrap"):
                                evaluation_errors = gr.Dataframe(label="Incorrect Hybrid predictions", interactive=False, type="pandas")
                                with gr.Row():
                                    evaluation_details_download = gr.File(label="Detailed prediction CSV", interactive=False)
                                    evaluation_report_download = gr.File(label="Complete Excel report", interactive=False)

                    evaluation_file_input.upload(
                        load_evaluation_for_interface,
                        inputs=evaluation_file_input,
                        outputs=[
                            evaluation_upload_status,
                            evaluation_text_column,
                            evaluation_expected_column,
                            evaluation_preview,
                            evaluation_summary_card,
                            evaluation_summary_detail,
                            evaluation_comparison,
                            evaluation_per_language,
                            evaluation_confusion,
                            evaluation_errors,
                            evaluation_details_download,
                            evaluation_report_download,
                        ],
                        show_progress="minimal",
                    )
                    evaluation_run_button.click(
                        run_evaluation_premium,
                        inputs=[
                            evaluation_file_input,
                            evaluation_text_column,
                            evaluation_expected_column,
                            evaluation_max_rows,
                        ],
                        outputs=[
                            evaluation_summary_card,
                            evaluation_summary_detail,
                            evaluation_comparison,
                            evaluation_per_language,
                            evaluation_confusion,
                            evaluation_errors,
                            evaluation_details_download,
                            evaluation_report_download,
                        ],
                        concurrency_limit=1,
                        show_progress="full",
                        scroll_to_output=True,
                    )
                    evaluation_clear_button.click(
                        clear_evaluation,
                        inputs=None,
                        outputs=[
                            evaluation_file_input,
                            evaluation_text_column,
                            evaluation_expected_column,
                            evaluation_max_rows,
                            evaluation_upload_status,
                            evaluation_preview,
                            evaluation_summary_card,
                            evaluation_summary_detail,
                            evaluation_comparison,
                            evaluation_per_language,
                            evaluation_confusion,
                            evaluation_errors,
                            evaluation_details_download,
                            evaluation_report_download,
                        ],
                        queue=False,
                    )

            # ================================================================
            # ABOUT
            # ================================================================
            with gr.Tab("About", id="about", elem_id="about-tab"):
                gr.HTML(ABOUT_HTML)

        gr.HTML(FOOTER_HTML)

    return demo
