from __future__ import annotations

import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import fitz
from docx import Document

from src.language_detector import (
    detect_language_preview,
    get_baseline_predictions,
    get_custom_ml_predictions,
    get_language_name,
    get_transformer_predictions,
)
from src.ocr_handler import (
    OCR_PROFILE_CHOICES,
    OCR_PROFILES,
    extract_text_from_image,
    image_metadata,
    prepare_image,
)


MAX_FILE_SIZE_MB = 15
MAX_DETECTION_CHARS = 30000
PREVIEW_CHARS = 1500

SUPPORTED_EXTENSIONS = {
    ".txt",
    ".pdf",
    ".docx",
}

DEFAULT_FILE_OCR_PROFILE = (
    "Automatic"
)

FILE_OCR_PROFILE_CHOICES = (
    OCR_PROFILE_CHOICES
)

PDF_RENDER_DPI = 168
MAX_PDF_OCR_PAGES = 10

MIN_NATIVE_PAGE_CHARACTERS = 40
MIN_NATIVE_PAGE_WORDS = 4

MIN_OCR_CHARACTERS = 15
MIN_OCR_CONFIDENCE = 0.10

MIN_EMBEDDED_IMAGE_PIXELS = 8000
MIN_RELIABLE_OCR_QUALITY = 45.0


LATIN_KEYWORDS = {
    "English": {
        "the",
        "and",
        "is",
        "are",
        "in",
        "of",
        "to",
        "with",
        "for",
        "writing",
        "write",
        "essay",
        "topic",
        "structure",
        "introduction",
        "body",
        "conclusion",
        "tips",
        "main",
        "points",
        "examples",
        "language",
        "paragraph",
        "clear",
        "simple",
        "start",
        "end",
    },
    "Spanish": {
        "el",
        "la",
        "los",
        "las",
        "de",
        "que",
        "en",
        "una",
        "un",
        "para",
        "con",
        "por",
        "escribir",
        "ensayo",
        "introducción",
        "conclusión",
        "ejemplos",
        "puntos",
        "tema",
    },
    "French": {
        "le",
        "la",
        "les",
        "des",
        "de",
        "un",
        "une",
        "et",
        "dans",
        "pour",
        "avec",
        "écrire",
        "essai",
        "introduction",
        "conclusion",
        "exemples",
        "points",
        "sujet",
    },
    "Italian": {
        "il",
        "lo",
        "la",
        "gli",
        "le",
        "di",
        "che",
        "in",
        "una",
        "un",
        "per",
        "con",
        "scrivere",
        "saggio",
        "introduzione",
        "conclusione",
        "esempi",
        "punti",
        "argomento",
    },
    "German": {
        "der",
        "die",
        "das",
        "und",
        "ist",
        "sind",
        "in",
        "von",
        "zu",
        "mit",
        "für",
        "schreiben",
        "aufsatz",
        "einleitung",
        "schluss",
        "beispiele",
        "punkte",
        "thema",
    },
    "Portuguese": {
        "o",
        "a",
        "os",
        "as",
        "de",
        "que",
        "em",
        "uma",
        "um",
        "para",
        "com",
        "escrever",
        "ensaio",
        "introdução",
        "conclusão",
        "exemplos",
        "pontos",
        "tema",
    },
    "Dutch": {
        "de",
        "het",
        "een",
        "en",
        "is",
        "zijn",
        "in",
        "van",
        "voor",
        "met",
        "schrijven",
        "essay",
        "inleiding",
        "conclusie",
        "voorbeelden",
        "punten",
        "onderwerp",
    },
}


def normalize_file_path(
    file_value: Any,
) -> str:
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

    return str(file_value)


def get_file_extension(
    file_path: str,
) -> str:
    return os.path.splitext(
        file_path
    )[1].lower()


def validate_file_path(
    file_value: Any,
) -> tuple[
    bool,
    str,
    str,
]:
    file_path = normalize_file_path(
        file_value
    )

    if not file_path:
        return (
            False,
            "Please upload a file first.",
            "",
        )

    if not os.path.exists(
        file_path
    ):
        return (
            False,
            (
                "Uploaded file could "
                "not be found."
            ),
            "",
        )

    extension = get_file_extension(
        file_path
    )

    if (
        extension
        not in SUPPORTED_EXTENSIONS
    ):
        return (
            False,
            (
                "Supported file formats "
                "are TXT, PDF, and DOCX."
            ),
            "",
        )

    file_size_mb = (
        os.path.getsize(
            file_path
        )
        / (1024 * 1024)
    )

    if file_size_mb <= 0:
        return (
            False,
            "The uploaded file is empty.",
            "",
        )

    if (
        file_size_mb
        > MAX_FILE_SIZE_MB
    ):
        return (
            False,
            (
                "File is too large. "
                "Maximum allowed size is "
                f"{MAX_FILE_SIZE_MB} MB."
            ),
            "",
        )

    return (
        True,
        "",
        file_path,
    )


def normalize_ocr_profile(
    profile_name: Any,
) -> str:
    profile = str(
        profile_name
        or DEFAULT_FILE_OCR_PROFILE
    ).strip()

    if profile == "Automatic":
        return profile

    if profile not in OCR_PROFILES:
        return (
            DEFAULT_FILE_OCR_PROFILE
        )

    return profile


def clean_text(
    value: Any,
) -> str:
    text = str(
        value or ""
    ).replace(
        "\x00",
        " ",
    )

    text = text.replace(
        "\r\n",
        "\n",
    ).replace(
        "\r",
        "\n",
    )

    text = re.sub(
        r"[ \t]+",
        " ",
        text,
    )

    text = re.sub(
        r"\n[ \t]+",
        "\n",
        text,
    )

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text,
    )

    return text.strip()


def meaningful_character_count(
    text: str,
) -> int:
    return sum(
        character.isalpha()
        or character.isdigit()
        for character in text
    )


def word_count(
    text: str,
) -> int:
    return len(
        re.findall(
            r"\b[\w'-]+\b",
            text,
            flags=re.UNICODE,
        )
    )


def has_meaningful_native_text(
    text: str,
) -> bool:
    text = clean_text(
        text
    )

    if not text:
        return False

    meaningful = (
        meaningful_character_count(
            text
        )
    )

    visible = sum(
        not character.isspace()
        for character in text
    )

    meaningful_ratio = (
        meaningful / visible
        if visible
        else 0.0
    )

    return (
        meaningful
        >= MIN_NATIVE_PAGE_CHARACTERS
        and word_count(text)
        >= MIN_NATIVE_PAGE_WORDS
        and meaningful_ratio >= 0.35
    )


def has_usable_ocr_result(
    result: dict | None,
) -> bool:
    if not result:
        return False

    text = clean_text(
        result.get(
            "text",
            "",
        )
    )

    confidence = float(
        result.get(
            "confidence",
            0.0,
        )
        or 0.0
    )

    return (
        meaningful_character_count(
            text
        )
        >= MIN_OCR_CHARACTERS
        and confidence
        >= MIN_OCR_CONFIDENCE
    )


def read_txt_file(
    file_path: str,
) -> str:
    last_error: Exception | None = None

    for encoding in (
        "utf-8-sig",
        "utf-8",
        "cp1252",
        "latin-1",
    ):
        try:
            with open(
                file_path,
                "r",
                encoding=encoding,
            ) as file:

                return clean_text(
                    file.read()
                )

        except UnicodeDecodeError as error:
            last_error = error

    raise ValueError(
        (
            "Unable to decode the TXT "
            "file with supported encodings. "
            f"Last error: {last_error}"
        )
    )


def read_docx_file(
    file_path: str,
) -> str:
    document = Document(
        file_path
    )

    blocks: list[str] = []

    for paragraph in document.paragraphs:
        text = clean_text(
            paragraph.text
        )

        if text:
            blocks.append(
                text
            )

    for (
        table_index,
        table,
    ) in enumerate(
        document.tables,
        start=1,
    ):
        rows: list[str] = []

        for row in table.rows:
            cells = [
                clean_text(
                    cell.text
                )
                for cell
                in row.cells
            ]

            cells = [
                cell
                for cell
                in cells
                if cell
            ]

            if cells:
                rows.append(
                    " | ".join(
                        cells
                    )
                )

        if rows:
            blocks.append(
                (
                    f"[Table "
                    f"{table_index}]\n"
                    + "\n".join(
                        rows
                    )
                )
            )

    return "\n\n".join(
        blocks
    ).strip()


def largest_embedded_image(
    page: fitz.Page,
) -> tuple[int, int] | None:
    candidates: list[
        tuple[int, int]
    ] = []

    for image_info in page.get_images(
        full=True
    ):
        try:
            xref = int(
                image_info[0]
            )

            width = int(
                image_info[2]
            )

            height = int(
                image_info[3]
            )

        except (
            TypeError,
            ValueError,
            IndexError,
        ):
            continue

        pixels = (
            width * height
        )

        if (
            xref > 0
            and pixels
            >= MIN_EMBEDDED_IMAGE_PIXELS
        ):
            candidates.append(
                (
                    pixels,
                    xref,
                )
            )

    if not candidates:
        return None

    pixels, xref = max(
        candidates,
        key=lambda item: item[0],
    )

    return (
        xref,
        pixels,
    )


def image_page_coverage(
    page: fitz.Page,
    xref: int,
) -> float:
    try:
        rectangles = (
            page.get_image_rects(
                xref
            )
        )

    except Exception:
        return 0.0

    if not rectangles:
        return 0.0

    page_area = max(
        float(
            page.rect.width
            * page.rect.height
        ),
        1.0,
    )

    largest_area = max(
        float(
            rectangle.width
            * rectangle.height
        )
        for rectangle
        in rectangles
    )

    return (
        largest_area
        / page_area
    )


def extract_embedded_page_image(
    document: fitz.Document,
    page: fitz.Page,
    directory: str,
    page_number: int,
) -> tuple[str, str] | None:
    selected = largest_embedded_image(
        page
    )

    if selected is None:
        return None

    xref, pixels = selected

    coverage = (
        image_page_coverage(
            page,
            xref,
        )
    )

    if (
        coverage < 0.35
        and pixels < 250_000
    ):
        return None

    try:
        extracted = (
            document.extract_image(
                xref
            )
        )

        image_bytes = extracted.get(
            "image"
        )

        extension = str(
            extracted.get(
                "ext"
            )
            or "png"
        ).lower()

        if not image_bytes:
            return None

        output_path = (
            Path(directory)
            / (
                f"page_"
                f"{page_number:04d}"
                f"_embedded."
                f"{extension}"
            )
        )

        output_path.write_bytes(
            image_bytes
        )

        return (
            str(output_path),
            (
                "Embedded PDF Image "
                f"({coverage * 100:.1f}% "
                "page coverage)"
            ),
        )

    except Exception:
        return None


def render_pdf_page(
    page: fitz.Page,
    directory: str,
    page_number: int,
) -> tuple[str, str]:
    zoom = (
        PDF_RENDER_DPI
        / 72.0
    )

    matrix = fitz.Matrix(
        zoom,
        zoom,
    )

    pixmap = page.get_pixmap(
        matrix=matrix,
        alpha=False,
    )

    output_path = (
        Path(directory)
        / (
            f"page_"
            f"{page_number:04d}"
            "_rendered.png"
        )
    )

    pixmap.save(
        str(output_path)
    )

    return (
        str(output_path),
        (
            "Rendered PDF Page "
            f"({PDF_RENDER_DPI} DPI)"
        ),
    )


def choose_page_image(
    document: fitz.Document,
    page: fitz.Page,
    directory: str,
    page_number: int,
) -> tuple[str, str]:
    embedded = (
        extract_embedded_page_image(
            document,
            page,
            directory,
            page_number,
        )
    )

    if embedded:
        return embedded

    return render_pdf_page(
        page,
        directory,
        page_number,
    )


def run_pdf_page_ocr(
    document: fitz.Document,
    page: fitz.Page,
    directory: str,
    page_number: int,
    ocr_profile: str,
) -> dict:
    prepared_path = ""

    started = (
        time.perf_counter()
    )

    try:
        (
            source_path,
            image_source,
        ) = choose_page_image(
            document,
            page,
            directory,
            page_number,
        )

        source_metadata = (
            image_metadata(
                source_path
            )
        )

        prepared_path = prepare_image(
            source_path,
            performance_mode="fast",
        )

        result = (
            extract_text_from_image(
                prepared_path,
                ocr_profile,
                performance_mode="fast",
                source_image_path=(
                    source_path
                ),
            )
        )

        if not has_usable_ocr_result(
            result
        ):
            raise ValueError(
                (
                    "OCR did not produce "
                    "enough readable text."
                )
            )

        result = dict(
            result
        )

        result[
            "image_source"
        ] = image_source

        result[
            "source_width"
        ] = source_metadata[
            "width"
        ]

        result[
            "source_height"
        ] = source_metadata[
            "height"
        ]

        result[
            "source_megapixels"
        ] = source_metadata[
            "megapixels"
        ]

        result[
            "low_resolution"
        ] = source_metadata[
            "low_resolution"
        ]

        result[
            "page_elapsed_seconds"
        ] = round(
            time.perf_counter()
            - started,
            2,
        )

        return result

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


def read_pdf_file(
    file_path: str,
    ocr_profile: str = (
        DEFAULT_FILE_OCR_PROFILE
    ),
) -> dict:
    started = (
        time.perf_counter()
    )

    selected_profile = (
        normalize_ocr_profile(
            ocr_profile
        )
    )

    page_records: list[
        dict
    ] = []

    with fitz.open(
        file_path
    ) as document:

        if document.needs_pass:
            raise ValueError(
                (
                    "Password-protected "
                    "PDFs are not supported."
                )
            )

        if document.page_count <= 0:
            raise ValueError(
                (
                    "The PDF contains "
                    "no pages."
                )
            )

        for page_index in range(
            document.page_count
        ):
            page = document.load_page(
                page_index
            )

            native_text = clean_text(
                page.get_text(
                    "text",
                    sort=True,
                )
            )

            page_records.append(
                {
                    "page_number": (
                        page_index + 1
                    ),
                    "native_text": (
                        native_text
                    ),
                    "native_meaningful": (
                        has_meaningful_native_text(
                            native_text
                        )
                    ),
                    "final_text": (
                        native_text
                    ),
                    "source": (
                        "Native PDF Text"
                        if native_text
                        else "No Text"
                    ),
                    "ocr_profile": "",
                    "ocr_confidence": 0.0,
                    "ocr_quality": 0.0,
                    "ocr_quality_level": "",
                    "ocr_script": "",
                    "ocr_segments": 0,
                    "ocr_seconds": 0.0,
                    "routing_seconds": 0.0,
                    "routing_method": "",
                    "routing_reason": "",
                    "attempted_profiles": [],
                    "image_source": "",
                    "source_width": 0,
                    "source_height": 0,
                    "source_megapixels": 0.0,
                    "low_resolution": False,
                    "ocr_error": "",
                }
            )

        weak_records = [
            record
            for record
            in page_records
            if not record[
                "native_meaningful"
            ]
        ]

        selected_for_ocr = (
            weak_records[
                :MAX_PDF_OCR_PAGES
            ]
        )

        with tempfile.TemporaryDirectory(
            prefix="lingualens_pdf_ocr_"
        ) as directory:

            for record in selected_for_ocr:
                page_number = int(
                    record[
                        "page_number"
                    ]
                )

                try:
                    page = (
                        document.load_page(
                            page_number - 1
                        )
                    )

                    ocr_result = (
                        run_pdf_page_ocr(
                            document,
                            page,
                            directory,
                            page_number,
                            selected_profile,
                        )
                    )

                    ocr_text = clean_text(
                        ocr_result.get(
                            "text",
                            "",
                        )
                    )

                    if not ocr_text:
                        raise ValueError(
                            (
                                "OCR returned "
                                "empty text."
                            )
                        )

                    record[
                        "final_text"
                    ] = ocr_text

                    record[
                        "source"
                    ] = (
                        "Scanned PDF OCR"
                    )

                    record[
                        "ocr_profile"
                    ] = str(
                        ocr_result.get(
                            "profile",
                            "",
                        )
                    )

                    record[
                        "ocr_confidence"
                    ] = float(
                        ocr_result.get(
                            "confidence",
                            0.0,
                        )
                        or 0.0
                    )

                    record[
                        "ocr_quality"
                    ] = float(
                        ocr_result.get(
                            "quality_score",
                            0.0,
                        )
                        or 0.0
                    )

                    record[
                        "ocr_quality_level"
                    ] = str(
                        ocr_result.get(
                            "quality_level",
                            "",
                        )
                    )

                    record[
                        "ocr_script"
                    ] = str(
                        ocr_result.get(
                            "script",
                            "",
                        )
                    )

                    record[
                        "ocr_segments"
                    ] = int(
                        ocr_result.get(
                            "segments",
                            0,
                        )
                        or 0
                    )

                    record[
                        "ocr_seconds"
                    ] = float(
                        ocr_result.get(
                            (
                                "page_elapsed_"
                                "seconds"
                            ),
                            0.0,
                        )
                        or 0.0
                    )

                    record[
                        "routing_seconds"
                    ] = float(
                        ocr_result.get(
                            "routing_seconds",
                            0.0,
                        )
                        or 0.0
                    )

                    record[
                        "routing_method"
                    ] = str(
                        ocr_result.get(
                            "routing_method",
                            "",
                        )
                    )

                    record[
                        "routing_reason"
                    ] = str(
                        ocr_result.get(
                            "routing_reason",
                            "",
                        )
                    )

                    record[
                        "attempted_profiles"
                    ] = list(
                        ocr_result.get(
                            (
                                "attempted_"
                                "profiles"
                            ),
                            [],
                        )
                    )

                    record[
                        "image_source"
                    ] = str(
                        ocr_result.get(
                            "image_source",
                            "",
                        )
                    )

                    record[
                        "source_width"
                    ] = int(
                        ocr_result.get(
                            "source_width",
                            0,
                        )
                        or 0
                    )

                    record[
                        "source_height"
                    ] = int(
                        ocr_result.get(
                            "source_height",
                            0,
                        )
                        or 0
                    )

                    record[
                        "source_megapixels"
                    ] = float(
                        ocr_result.get(
                            (
                                "source_"
                                "megapixels"
                            ),
                            0.0,
                        )
                        or 0.0
                    )

                    record[
                        "low_resolution"
                    ] = bool(
                        ocr_result.get(
                            "low_resolution",
                            False,
                        )
                    )

                except Exception as error:
                    record[
                        "ocr_error"
                    ] = str(error)

                    if record[
                        "native_text"
                    ]:
                        record[
                            "final_text"
                        ] = record[
                            "native_text"
                        ]

                        record[
                            "source"
                        ] = (
                            "Weak Native "
                            "PDF Text"
                        )

                    else:
                        record[
                            "final_text"
                        ] = ""

                        record[
                            "source"
                        ] = "OCR Failed"

    detection_pages: list[
        str
    ] = []

    preview_pages: list[
        str
    ] = []

    for record in page_records:
        page_text = clean_text(
            record[
                "final_text"
            ]
        )

        if page_text:
            # Keep page labels out of language detection.
            detection_pages.append(
                page_text
            )

            preview_pages.append(
                (
                    f"[Page "
                    f"{record['page_number']} "
                    f"— {record['source']}]\n"
                    f"{page_text}"
                )
            )

    native_pages = sum(
        1
        for record
        in page_records
        if (
            record["source"]
            in {
                "Native PDF Text",
                "Weak Native PDF Text",
            }
            and record[
                "final_text"
            ]
        )
    )

    ocr_pages = sum(
        record["source"]
        == "Scanned PDF OCR"
        for record
        in page_records
    )

    failed_ocr_pages = sum(
        bool(
            record[
                "ocr_error"
            ]
        )
        for record
        in page_records
    )

    pages_without_text = sum(
        not clean_text(
            record[
                "final_text"
            ]
        )
        for record
        in page_records
    )

    skipped_ocr_pages = max(
        len(weak_records)
        - MAX_PDF_OCR_PAGES,
        0,
    )

    ocr_seconds = sum(
        float(
            record[
                "ocr_seconds"
            ]
        )
        for record
        in page_records
    )

    ocr_records = [
        record
        for record
        in page_records
        if record[
            "source"
        ]
        == "Scanned PDF OCR"
    ]

    average_quality = (
        sum(
            float(
                record[
                    "ocr_quality"
                ]
            )
            for record
            in ocr_records
        )
        / len(
            ocr_records
        )
        if ocr_records
        else 100.0
    )

    average_confidence = (
        sum(
            float(
                record[
                    "ocr_confidence"
                ]
            )
            for record
            in ocr_records
        )
        / len(
            ocr_records
        )
        if ocr_records
        else 1.0
    )

    used_profiles = sorted(
        {
            record[
                "ocr_profile"
            ]
            for record
            in ocr_records
            if record[
                "ocr_profile"
            ]
        }
    )

    detected_scripts = sorted(
        {
            record[
                "ocr_script"
            ]
            for record
            in ocr_records
            if record[
                "ocr_script"
            ]
        }
    )

    used_image_sources = sorted(
        {
            record[
                "image_source"
            ]
            for record
            in ocr_records
            if record[
                "image_source"
            ]
        }
    )

    attempted_profiles: list[
        str
    ] = []

    for record in ocr_records:
        for profile in record[
            "attempted_profiles"
        ]:
            if (
                profile
                not in attempted_profiles
            ):
                attempted_profiles.append(
                    profile
                )

    low_resolution_pages = sum(
        bool(
            record[
                "low_resolution"
            ]
        )
        for record
        in ocr_records
    )

    if (
        ocr_pages
        and native_pages
    ):
        extraction_method = (
            "Hybrid Native PDF Text "
            "+ OCR Fallback"
        )

    elif ocr_pages:
        extraction_method = (
            "Scanned PDF OCR Fallback"
        )

    else:
        extraction_method = (
            "Native PDF Text"
        )

    return {
        "text": "\n\n".join(
            detection_pages
        ).strip(),
        "preview_text": "\n\n".join(
            preview_pages
        ).strip(),
        "file_type": "PDF Document",
        "extraction_method": (
            extraction_method
        ),
        "total_pages": len(
            page_records
        ),
        "native_pages": (
            native_pages
        ),
        "ocr_pages": ocr_pages,
        "failed_ocr_pages": (
            failed_ocr_pages
        ),
        "pages_without_text": (
            pages_without_text
        ),
        "skipped_ocr_pages": (
            skipped_ocr_pages
        ),
        "ocr_profiles": (
            used_profiles
        ),
        "detected_scripts": (
            detected_scripts
        ),
        "attempted_profiles": (
            attempted_profiles
        ),
        "image_sources": (
            used_image_sources
        ),
        "ocr_seconds": round(
            ocr_seconds,
            2,
        ),
        "total_seconds": round(
            time.perf_counter()
            - started,
            2,
        ),
        "average_ocr_quality": round(
            average_quality,
            2,
        ),
        "average_ocr_confidence": round(
            average_confidence,
            4,
        ),
        "low_resolution_pages": (
            low_resolution_pages
        ),
        "page_records": (
            page_records
        ),
    }


def extract_text_from_file(
    file_path: str,
    ocr_profile: str = (
        DEFAULT_FILE_OCR_PROFILE
    ),
) -> dict:
    extension = get_file_extension(
        file_path
    )

    started = (
        time.perf_counter()
    )

    if extension == ".txt":
        text = read_txt_file(
            file_path
        )

        return {
            "text": text,
            "preview_text": text,
            "file_type": (
                "TXT Document"
            ),
            "extraction_method": (
                "Native TXT Text"
            ),
            "total_pages": 1,
            "native_pages": (
                1 if text else 0
            ),
            "ocr_pages": 0,
            "failed_ocr_pages": 0,
            "pages_without_text": (
                0 if text else 1
            ),
            "skipped_ocr_pages": 0,
            "ocr_profiles": [],
            "detected_scripts": [],
            "attempted_profiles": [],
            "image_sources": [],
            "ocr_seconds": 0.0,
            "total_seconds": round(
                time.perf_counter()
                - started,
                2,
            ),
            "average_ocr_quality": 100.0,
            "average_ocr_confidence": 1.0,
            "low_resolution_pages": 0,
            "page_records": [],
        }

    if extension == ".pdf":
        return read_pdf_file(
            file_path,
            ocr_profile,
        )

    if extension == ".docx":
        text = read_docx_file(
            file_path
        )

        return {
            "text": text,
            "preview_text": text,
            "file_type": (
                "DOCX Document"
            ),
            "extraction_method": (
                "Native DOCX Text"
            ),
            "total_pages": 1,
            "native_pages": (
                1 if text else 0
            ),
            "ocr_pages": 0,
            "failed_ocr_pages": 0,
            "pages_without_text": (
                0 if text else 1
            ),
            "skipped_ocr_pages": 0,
            "ocr_profiles": [],
            "detected_scripts": [],
            "attempted_profiles": [],
            "image_sources": [],
            "ocr_seconds": 0.0,
            "total_seconds": round(
                time.perf_counter()
                - started,
                2,
            ),
            "average_ocr_quality": 100.0,
            "average_ocr_confidence": 1.0,
            "low_resolution_pages": 0,
            "page_records": [],
        }

    raise ValueError(
        "Unsupported file format."
    )


def create_text_preview(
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


def create_extraction_details(
    result: dict,
) -> str:
    details = [
        (
            "**Extraction Method:** "
            f"{result['extraction_method']}"
        )
    ]

    if (
        result[
            "file_type"
        ]
        == "PDF Document"
    ):
        details.extend(
            [
                (
                    "**Total PDF Pages:** "
                    f"{result['total_pages']}"
                ),
                (
                    "**Pages Using Native Text:** "
                    f"{result['native_pages']}"
                ),
                (
                    "**Pages Processed with OCR:** "
                    f"{result['ocr_pages']}"
                ),
                (
                    "**Pages Still Without Text:** "
                    f"{result['pages_without_text']}"
                ),
                (
                    "**OCR Processing Time:** "
                    f"{result.get('ocr_seconds', 0.0):.2f} "
                    "seconds"
                ),
                (
                    "**Total Extraction Time:** "
                    f"{result.get('total_seconds', 0.0):.2f} "
                    "seconds"
                ),
            ]
        )

        if result.get(
            "ocr_profiles"
        ):
            details.append(
                (
                    "**Automatically Selected "
                    "OCR Profile(s):** "
                    + ", ".join(
                        result[
                            "ocr_profiles"
                        ]
                    )
                )
            )

        if result.get(
            "detected_scripts"
        ):
            details.append(
                (
                    "**Detected Script(s):** "
                    + ", ".join(
                        result[
                            "detected_scripts"
                        ]
                    )
                )
            )

        if result.get(
            "attempted_profiles"
        ):
            details.append(
                (
                    "**OCR Profiles Attempted:** "
                    + ", ".join(
                        result[
                            "attempted_profiles"
                        ]
                    )
                )
            )

        if result.get(
            "image_sources"
        ):
            details.append(
                (
                    "**Page Image Source:** "
                    + ", ".join(
                        result[
                            "image_sources"
                        ]
                    )
                )
            )

        if result.get(
            "ocr_pages"
        ):
            details.extend(
                [
                    (
                        "**Average OCR Quality:** "
                        f"{result.get('average_ocr_quality', 0.0):.2f}%"
                    ),
                    (
                        "**Average OCR Confidence:** "
                        f"{result.get('average_ocr_confidence', 0.0) * 100:.2f}%"
                    ),
                    (
                        "**Low-Resolution OCR Pages:** "
                        f"{result.get('low_resolution_pages', 0)}"
                    ),
                ]
            )

        if result.get(
            "failed_ocr_pages"
        ):
            details.append(
                (
                    "**OCR Page Errors:** "
                    f"{result['failed_ocr_pages']}"
                )
            )

        if result.get(
            "skipped_ocr_pages"
        ):
            details.append(
                (
                    "**OCR Pages Skipped "
                    "by Safety Limit:** "
                    f"{result['skipped_ocr_pages']}"
                )
            )

    return "  \n".join(
        details
    )


def normalize_model_predictions(
    result: Any,
) -> list[dict]:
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

    normalized = []

    for item in result:
        if not isinstance(
            item,
            dict,
        ):
            continue

        code = str(
            item.get(
                "code"
            )
            or ""
        ).strip().lower()

        if not code:
            continue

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

        normalized.append(
            {
                "code": code,
                "language": (
                    item.get(
                        "language"
                    )
                    or get_language_name(
                        code
                    )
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
        normalized,
        key=lambda item: item[
            "confidence"
        ],
        reverse=True,
    )


def top_prediction(
    predictions: list[dict],
) -> dict:
    if predictions:
        return predictions[0]

    return {
        "code": "unknown",
        "language": "Unknown",
        "confidence": 0.0,
    }


def prediction_lines(
    predictions: list[dict],
    limit: int = 3,
) -> str:
    if not predictions:
        return "Not available"

    return "  \n".join(
        (
            f"- {item['language']} "
            f"({item['code']}) — "
            f"{item['confidence']:.2f}%"
        )
        for item
        in predictions[:limit]
    )


def ocr_aware_language_detection(
    text: str,
    ocr_quality: float,
) -> str:
    try:
        transformer = (
            normalize_model_predictions(
                get_transformer_predictions(
                    text,
                    limit=5,
                )
            )
        )

    except Exception:
        transformer = []

    try:
        custom = (
            normalize_model_predictions(
                get_custom_ml_predictions(
                    text,
                    limit=5,
                )
            )
        )

    except Exception:
        custom = []

    try:
        baseline = (
            normalize_model_predictions(
                get_baseline_predictions(
                    text,
                    limit=3,
                )
            )
        )

    except Exception:
        baseline = []

    transformer_top = (
        top_prediction(
            transformer
        )
    )

    custom_top = (
        top_prediction(
            custom
        )
    )

    baseline_top = (
        top_prediction(
            baseline
        )
    )

    winner = None
    reason = ""
    confidence = 0.0

    if (
        transformer_top["code"]
        != "unknown"
        and transformer_top["code"]
        == custom_top["code"]
    ):
        winner = transformer_top

        confidence = (
            transformer_top[
                "confidence"
            ]
            * 0.58
            + custom_top[
                "confidence"
            ]
            * 0.27
            + min(
                ocr_quality,
                100.0,
            )
            * 0.15
        )

        reason = (
            "Transformer and Custom ML "
            "agree on the OCR text."
        )

    elif (
        custom_top["code"]
        != "unknown"
        and custom_top["code"]
        == baseline_top["code"]
        and custom_top[
            "confidence"
        ]
        >= 24
    ):
        winner = custom_top

        confidence = min(
            68.0,
            (
                custom_top[
                    "confidence"
                ]
                * 0.52
                + baseline_top[
                    "confidence"
                ]
                * 0.18
                + min(
                    ocr_quality,
                    100.0,
                )
                * 0.30
            ),
        )

        reason = (
            "Custom ML and Baseline agree, "
            "while the Transformer conflicts "
            "with the noisy OCR transcript."
        )

    elif (
        transformer_top["code"]
        != "unknown"
        and transformer_top["code"]
        == baseline_top["code"]
    ):
        winner = transformer_top

        confidence = min(
            78.0,
            (
                transformer_top[
                    "confidence"
                ]
                * 0.55
                + baseline_top[
                    "confidence"
                ]
                * 0.15
                + min(
                    ocr_quality,
                    100.0,
                )
                * 0.30
            ),
        )

        reason = (
            "Transformer and Baseline "
            "agree on the OCR text."
        )

    if winner is None:
        if ocr_quality < 62:
            return f"""
## OCR-Aware Language Decision

**Final Result:** Withheld  
**Reason:** OCR quality is not strong enough and the language models disagree.

### Transformer Predictions

{prediction_lines(transformer)}

### Custom ML Predictions

{prediction_lines(custom)}

### Baseline Predictions

{prediction_lines(baseline)}

LinguaLens avoids forcing one final language when damaged OCR text creates contradictory evidence.
"""

        return detect_language_preview(
            text
        )

    confidence = max(
        20.0,
        min(
            float(confidence),
            92.0,
        ),
    )

    if confidence >= 80:
        level = "High"

    elif confidence >= 55:
        level = "Medium"

    else:
        level = "Low"

    return f"""
# OCR-Aware Language Detection Result

## Final Best Result

**Detected Language:** {winner["language"]}  
**Language Code:** {winner["code"]}  
**Confidence:** {confidence:.2f}%  
**Confidence Level:** {level}  
**Decision Method:** OCR-quality-aware three-model consensus

**Decision Reason:**  
{reason}

## Transformer Predictions

{prediction_lines(transformer)}

## Custom ML Predictions

{prediction_lines(custom)}

## Baseline Predictions

{prediction_lines(baseline)}

**OCR Quality Used in Decision:** {ocr_quality:.2f}%
"""


def latin_keyword_fallback(
    text: str,
) -> dict | None:
    tokens = {
        token.casefold()
        for token
        in re.findall(
            r"[^\W\d_]+",
            text,
            flags=re.UNICODE,
        )
        if len(token) >= 2
    }

    if not tokens:
        return None

    scores = {
        language: len(
            tokens
            & keywords
        )
        for (
            language,
            keywords,
        ) in LATIN_KEYWORDS.items()
    }

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    best_language, best_score = (
        ranked[0]
    )

    second_score = (
        ranked[1][1]
        if len(ranked) > 1
        else 0
    )

    if (
        best_score >= 3
        and (
            best_score
            - second_score
        )
        >= 2
    ):
        matched = sorted(
            tokens
            & LATIN_KEYWORDS[
                best_language
            ]
        )

        confidence = min(
            55.0,
            (
                25.0
                + best_score * 5.0
            ),
        )

        return {
            "language": (
                best_language
            ),
            "confidence": (
                confidence
            ),
            "matches": matched,
        }

    return None


def low_quality_result(
    file_name: str,
    extraction_result: dict,
    preview_text: str,
    selected_mode: str,
) -> str:
    scripts = extraction_result.get(
        "detected_scripts",
        [],
    )

    script = (
        scripts[0]
        if len(scripts) == 1
        else (
            ", ".join(scripts)
            or "Unknown"
        )
    )

    lexical_guess = None

    if script == "Latin":
        lexical_guess = (
            latin_keyword_fallback(
                extraction_result.get(
                    "text",
                    "",
                )
            )
        )

    if lexical_guess:
        guess_section = f"""
## Cautious Language Estimate

**Likely Language:** {lexical_guess["language"]}  
**Estimate Confidence:** {lexical_guess["confidence"]:.2f}% — Low  
**Recognized Language Clues:** {", ".join(lexical_guess["matches"])}

This is a cautious keyword-based estimate only. The OCR transcription is too damaged for the full language-model stack to be trusted.
"""

    else:
        guess_section = """
## Language Detection Withheld

The OCR text is too unreliable for a trustworthy language prediction. LinguaLens intentionally avoids returning a confident but false language from corrupted OCR output.
"""

    resolution_warning = ""

    if extraction_result.get(
        "low_resolution_pages",
        0,
    ):
        resolution_warning = """
> **Low-resolution warning:** At least one scanned page contains very few source pixels. Enlarging it can improve visibility but cannot restore missing handwriting or letter detail.
"""

    return f"""
# File OCR Quality Warning

## Uploaded File

**File Name:** {file_name}  
**File Type:** {extraction_result["file_type"]}  
**OCR Mode:** {selected_mode}  
{create_extraction_details(extraction_result)}
{resolution_warning}

---

## Extracted Text Preview

{preview_text}

---

{guess_section}

Upload the original camera image or a clearer scan for a reliable final language result.
"""


def detect_file_language(
    file_value: Any,
    ocr_profile: str = (
        DEFAULT_FILE_OCR_PROFILE
    ),
) -> str:
    (
        valid,
        error_message,
        file_path,
    ) = validate_file_path(
        file_value
    )

    if not valid:
        return f"""
## File Detection Error

{error_message}
"""

    selected_profile = (
        normalize_ocr_profile(
            ocr_profile
        )
    )

    try:
        extraction_result = (
            extract_text_from_file(
                file_path,
                selected_profile,
            )
        )

    except Exception as error:
        return f"""
## File Reading Error

Could not read the uploaded file.

**Error:** {error}
"""

    extracted_text = clean_text(
        extraction_result.get(
            "text",
            "",
        )
    )

    display_text = clean_text(
        extraction_result.get(
            "preview_text",
            extracted_text,
        )
    )

    if not extracted_text:
        return f"""
## File Detection Error

No readable text was found in this file.

**OCR Mode:** {selected_profile}  
**Extraction Method:** {extraction_result.get("extraction_method", "Unknown")}  
**Pages Without Text:** {extraction_result.get("pages_without_text", 0)}

Try the original high-resolution image or a clearer scan.
"""

    preview_text = (
        create_text_preview(
            display_text
        )
    )

    file_name = (
        os.path.basename(
            file_path
        )
    )

    if (
        extraction_result.get(
            "ocr_pages",
            0,
        )
        > 0
        and float(
            extraction_result.get(
                (
                    "average_ocr_"
                    "quality"
                ),
                0.0,
            )
        )
        < MIN_RELIABLE_OCR_QUALITY
    ):
        return low_quality_result(
            file_name,
            extraction_result,
            preview_text,
            selected_profile,
        )

    detection_text = (
        extracted_text[
            :MAX_DETECTION_CHARS
        ]
    )

    if (
        extraction_result.get(
            "ocr_pages",
            0,
        )
        > 0
    ):
        detection_result = (
            ocr_aware_language_detection(
                detection_text,
                float(
                    extraction_result.get(
                        (
                            "average_ocr_"
                            "quality"
                        ),
                        0.0,
                    )
                ),
            )
        )

    else:
        detection_result = (
            detect_language_preview(
                detection_text
            )
        )

    extraction_details = (
        create_extraction_details(
            extraction_result
        )
    )

    safety_note = ""

    if extraction_result.get(
        "skipped_ocr_pages",
        0,
    ):
        safety_note = (
            "\n\n> OCR was limited "
            "to the first "
            f"{MAX_PDF_OCR_PAGES} "
            "pages requiring OCR "
            "to protect memory and "
            "processing time."
        )

    return f"""
# File Language Detection Result

## Uploaded File

**File Name:** {file_name}  
**File Type:** {extraction_result["file_type"]}  
**OCR Mode:** {selected_profile}  
{extraction_details}  
**Total Characters Extracted:** {len(extracted_text)}  
**Characters Used for Detection:** {len(detection_text)}
{safety_note}

---

## Extracted Text Preview

{preview_text}

---

{detection_result}
"""