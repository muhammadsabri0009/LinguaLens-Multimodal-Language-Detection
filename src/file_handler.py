from __future__ import annotations

import os
import re
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import fitz
from docx import Document

from src.language_detector import detect_language_preview
from src.ocr_handler import (
    OCR_PROFILE_CHOICES,
    extract_text_from_image,
    meaningful_character_count,
)
from src.script_detector import analyze_script


MAX_FILE_SIZE_MB = 20
MAX_DETECTION_CHARS = 30000
PREVIEW_CHARS = 2200
SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}

# Public constants imported by src.ui.interface.
DEFAULT_FILE_OCR_PROFILE = "Automatic"
FILE_OCR_PROFILE_CHOICES = list(OCR_PROFILE_CHOICES)

PDF_RENDER_DPI = int(os.getenv("LINGUALENS_PDF_RENDER_DPI", "120"))
MAX_PDF_OCR_PAGES = int(os.getenv("LINGUALENS_MAX_PDF_OCR_PAGES", "3"))
MAX_GOOD_PDF_OCR_PAGES = int(os.getenv("LINGUALENS_MAX_GOOD_PDF_OCR_PAGES", "2"))
MIN_NATIVE_PAGE_CHARACTERS = 24
MIN_OCR_PAGE_CHARACTERS = 4


def normalize_file_path(file_value: Any) -> str:
    if file_value is None:
        return ""
    if isinstance(file_value, Path):
        return str(file_value)
    if isinstance(file_value, dict):
        return str(file_value.get("path") or file_value.get("name") or "")
    if hasattr(file_value, "name"):
        return str(file_value.name)
    return str(file_value)


def get_file_extension(file_path: str) -> str:
    return os.path.splitext(file_path)[1].lower()


def validate_file_path(file_value: Any) -> tuple[bool, str, str]:
    file_path = normalize_file_path(file_value)

    if not file_path:
        return False, "Please upload a file first.", ""
    if not os.path.exists(file_path):
        return False, "Uploaded file could not be found.", ""

    extension = get_file_extension(file_path)
    if extension not in SUPPORTED_EXTENSIONS:
        return False, "Supported file formats are TXT, PDF, and DOCX.", ""

    file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
    if file_size_mb <= 0:
        return False, "The uploaded file is empty.", ""
    if file_size_mb > MAX_FILE_SIZE_MB:
        return (
            False,
            f"File is too large. Maximum allowed size is {MAX_FILE_SIZE_MB} MB.",
            "",
        )

    return True, "", file_path


def clean_text(value: Any) -> str:
    text = str(value or "").replace("\x00", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _text_quality(text: str) -> float:
    text = clean_text(text)
    if not text:
        return 0.0

    visible = sum(not character.isspace() for character in text)
    meaningful = meaningful_character_count(text)
    if visible == 0:
        return 0.0

    ratio = meaningful / visible
    repeated_punctuation = len(re.findall(r"([^\w\s])\1{3,}", text))
    return max(0.0, min(ratio - repeated_punctuation * 0.08, 1.0))


def has_meaningful_native_text(text: str) -> bool:
    text = clean_text(text)
    if meaningful_character_count(text) < MIN_NATIVE_PAGE_CHARACTERS:
        return False

    script = analyze_script(text)
    script_characters = int(script.get("total_script_characters", 0) or 0)
    return script_characters >= MIN_NATIVE_PAGE_CHARACTERS and _text_quality(text) >= 0.45


def read_txt_file(file_path: str) -> str:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            with open(file_path, "r", encoding=encoding) as file:
                return clean_text(file.read())
        except UnicodeDecodeError as error:
            last_error = error

    raise ValueError(
        "Unable to decode the TXT file with supported encodings. "
        f"Last error: {last_error}"
    )


def read_docx_file(file_path: str) -> str:
    document = Document(file_path)
    blocks: list[str] = []

    for paragraph in document.paragraphs:
        text = clean_text(paragraph.text)
        if text:
            blocks.append(text)

    for table in document.tables:
        for row in table.rows:
            cells = [clean_text(cell.text) for cell in row.cells]
            cells = [cell for cell in cells if cell]
            if cells:
                blocks.append(" | ".join(cells))

    return clean_text("\n".join(blocks))


def _render_pdf_page(page: fitz.Page) -> str:
    scale = PDF_RENDER_DPI / 72.0
    pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    handle = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    path = handle.name
    handle.close()
    pixmap.save(path)
    return path


def _pdf_ocr_page_indexes(document: fitz.Document, native_flags: list[bool]) -> set[int]:
    missing = [index for index, has_native in enumerate(native_flags) if not has_native]
    if len(missing) <= MAX_PDF_OCR_PAGES:
        return set(missing)

    # Sample the entire document rather than processing only its first pages.
    selected: set[int] = set()
    for position in range(MAX_PDF_OCR_PAGES):
        source_index = round(position * (len(missing) - 1) / max(MAX_PDF_OCR_PAGES - 1, 1))
        selected.add(missing[source_index])
    return selected


def extract_pdf_document(file_path: str, ocr_profile: str = "Automatic") -> dict[str, Any]:
    started_at = time.perf_counter()
    page_blocks: list[dict[str, Any]] = []
    native_texts: list[str] = []
    native_flags: list[bool] = []

    with fitz.open(file_path) as document:
        for page in document:
            native_text = clean_text(page.get_text("text"))
            usable = has_meaningful_native_text(native_text)
            native_flags.append(usable)
            native_texts.append(native_text if usable else "")

        ocr_indexes = _pdf_ocr_page_indexes(document, native_flags)
        ocr_profiles: list[str] = []
        ocr_confidences: list[float] = []
        skipped_pages: list[int] = []
        learned_ocr_profile = ""
        ocr_attempt_number = 0

        for page_index, page in enumerate(document):
            page_number = page_index + 1

            if native_flags[page_index]:
                page_blocks.append(
                    {
                        "page": page_number,
                        "text": native_texts[page_index],
                        "method": "Native PDF text",
                        "ocr_profile": "",
                        "ocr_confidence": None,
                        "script": analyze_script(native_texts[page_index]).get("primary", "Unknown"),
                    }
                )
                continue

            if page_index not in ocr_indexes:
                skipped_pages.append(page_number)
                continue

            # Language detection does not need OCR from every scanned page.
            # After two good representative pages with a learned profile, stop
            # spending CPU on additional pages.
            if (
                len(ocr_confidences) >= max(1, MAX_GOOD_PDF_OCR_PAGES)
                and learned_ocr_profile
            ):
                skipped_pages.append(page_number)
                continue

            image_path = ""
            try:
                image_path = _render_pdf_page(page)
                ocr_attempt_number += 1
                requested_profile = str(ocr_profile or "Automatic")
                page_profile = requested_profile
                if (
                    requested_profile == "Automatic"
                    and learned_ocr_profile
                    and ocr_attempt_number % 5 != 0
                ):
                    page_profile = learned_ocr_profile

                ocr_result = extract_text_from_image(image_path, page_profile)
                text = clean_text(ocr_result.get("text", ""))

                if meaningful_character_count(text) < MIN_OCR_PAGE_CHARACTERS:
                    skipped_pages.append(page_number)
                    continue

                profile = str(ocr_result.get("profile") or "Unknown")
                confidence = float(ocr_result.get("confidence", 0.0) or 0.0)
                ocr_profiles.append(profile)
                ocr_confidences.append(confidence)
                if (
                    str(ocr_profile or "Automatic") == "Automatic"
                    and confidence >= 0.18
                    and profile
                ):
                    learned_ocr_profile = profile

                page_blocks.append(
                    {
                        "page": page_number,
                        "text": text,
                        "method": str(
                            ocr_result.get("recognition_mode")
                            or "Rendered page + OCR"
                        ),
                        "ocr_profile": profile,
                        "ocr_confidence": confidence,
                        "script": str(ocr_result.get("script") or "Unknown"),
                        "quality_warning": str(ocr_result.get("quality_warning") or ""),
                    }
                )
            except Exception:
                skipped_pages.append(page_number)
            finally:
                if image_path and os.path.exists(image_path):
                    try:
                        os.remove(image_path)
                    except OSError:
                        pass

        ordered = sorted(page_blocks, key=lambda item: int(item["page"]))
        detection_text = clean_text("\n".join(item["text"] for item in ordered))
        preview_text = "\n\n".join(
            f"[Page {item['page']} — {item['method']}]\n{item['text']}"
            for item in ordered
        )

        profile_counts = Counter(ocr_profiles)
        dominant_profile = profile_counts.most_common(1)[0][0] if profile_counts else ""
        average_ocr_confidence = (
            sum(ocr_confidences) / len(ocr_confidences)
            if ocr_confidences
            else None
        )

        return {
            "text": detection_text,
            "preview_text": preview_text,
            "file_type": "PDF Document",
            "total_pages": len(document),
            "processed_pages": len(ordered),
            "native_pages": sum(native_flags),
            "ocr_pages": len(ocr_confidences),
            "skipped_pages": sorted(set(skipped_pages)),
            "dominant_ocr_profile": dominant_profile,
            "average_ocr_confidence": average_ocr_confidence,
            "page_blocks": ordered,
            "processing_seconds": round(time.perf_counter() - started_at, 2),
        }


def read_pdf_file(file_path: str) -> str:
    """Backward-compatible function returning only extracted PDF text."""
    return str(extract_pdf_document(file_path, "Automatic").get("text") or "")


def _extract_file_content(file_path: str, ocr_profile: str = "Automatic") -> dict[str, Any]:
    extension = get_file_extension(file_path)

    if extension == ".txt":
        text = read_txt_file(file_path)
        return {
            "text": text,
            "preview_text": text,
            "file_type": "TXT Document",
            "extraction_method": "Direct text decoding",
        }

    if extension == ".docx":
        text = read_docx_file(file_path)
        return {
            "text": text,
            "preview_text": text,
            "file_type": "DOCX Document",
            "extraction_method": "DOCX paragraphs and tables",
        }

    if extension == ".pdf":
        result = extract_pdf_document(file_path, ocr_profile)
        result["extraction_method"] = (
            "Native PDF extraction"
            if result.get("ocr_pages", 0) == 0
            else "Native extraction with rendered-page OCR fallback"
        )
        return result

    return {
        "text": "",
        "preview_text": "",
        "file_type": "Unsupported File",
        "extraction_method": "None",
    }


def extract_text_from_file(file_path: str) -> tuple[str, str]:
    """Preserve the original project API used by older modules and tests."""
    result = _extract_file_content(file_path, "Automatic")
    return str(result.get("text") or ""), str(result.get("file_type") or "Unknown")


def create_text_preview(text: str) -> str:
    text = str(text or "")
    preview = text[:PREVIEW_CHARS]
    if len(text) > PREVIEW_CHARS:
        preview += "\n\n... [Preview shortened]"
    return preview.replace("```", "` ` `")


def _page_audit_table(page_blocks: list[dict[str, Any]]) -> str:
    if not page_blocks:
        return "No pages produced usable text."

    rows = [
        "| Page | Extraction method | Script | OCR profile | OCR confidence |",
        "|---:|---|---|---|---:|",
    ]
    for item in page_blocks[:20]:
        confidence = item.get("ocr_confidence")
        confidence_text = (
            f"{float(confidence) * 100.0:.2f}%"
            if confidence is not None
            else "Native"
        )
        rows.append(
            f"| {item.get('page')} | {item.get('method', 'Unknown')} | "
            f"{item.get('script', 'Unknown')} | "
            f"{item.get('ocr_profile') or '—'} | {confidence_text} |"
        )

    if len(page_blocks) > 20:
        rows.append(f"| … | {len(page_blocks) - 20} additional pages | — | — | — |")

    return "\n".join(rows)


def detect_file_language(
    file_value: Any,
    ocr_profile: str = "Automatic",
) -> str:
    valid, error, file_path = validate_file_path(file_value)
    if not valid:
        return f"## File Detection Error\n\n{error}"

    try:
        started_at = time.perf_counter()
        result = _extract_file_content(file_path, ocr_profile or "Automatic")
        extraction_seconds = float(result.get("processing_seconds", time.perf_counter() - started_at) or 0.0)
        extracted_text = clean_text(result.get("text", ""))

        if meaningful_character_count(extracted_text) < MIN_OCR_PAGE_CHARACTERS:
            return """
## File Detection Uncertain

No reliable text could be extracted from this document. For scanned or handwritten PDFs, use a clearer scan or crop a representative page and test it in the Image workspace. The system will not force a language from unreadable OCR output.
"""

        detection_text = extracted_text[:MAX_DETECTION_CHARS]
        source_hint: dict[str, Any] = {"source": "document"}

        average_ocr_confidence = result.get("average_ocr_confidence")
        if average_ocr_confidence is not None:
            source_hint.update(
                {
                    "source": "ocr",
                    "profile": result.get("dominant_ocr_profile"),
                    "ocr_confidence": float(average_ocr_confidence),
                }
            )

        detection_result = detect_language_preview(
            detection_text,
            source_hint=source_hint,
        )

        preview_source = str(result.get("preview_text") or extracted_text)
        preview_text = create_text_preview(preview_source)
        file_name = os.path.basename(file_path)

        pdf_details = ""
        page_audit = ""
        if get_file_extension(file_path) == ".pdf":
            skipped = result.get("skipped_pages", [])
            skipped_text = ", ".join(str(page) for page in skipped[:20]) or "None"
            pdf_details = f"""
**Total PDF Pages:** {int(result.get('total_pages', 0) or 0)}  
**Pages Producing Text:** {int(result.get('processed_pages', 0) or 0)}  
**Native-Text Pages:** {int(result.get('native_pages', 0) or 0)}  
**OCR Fallback Pages:** {int(result.get('ocr_pages', 0) or 0)}  
**Skipped/Unreadable Pages:** {skipped_text}  
**Dominant OCR Profile:** {result.get('dominant_ocr_profile') or 'Not used'}  
**Average OCR Confidence:** {float(average_ocr_confidence) * 100.0:.2f}%  
""" if average_ocr_confidence is not None else f"""
**Total PDF Pages:** {int(result.get('total_pages', 0) or 0)}  
**Pages Producing Text:** {int(result.get('processed_pages', 0) or 0)}  
**Native-Text Pages:** {int(result.get('native_pages', 0) or 0)}  
**OCR Fallback Pages:** {int(result.get('ocr_pages', 0) or 0)}  
**Skipped/Unreadable Pages:** {skipped_text}  
"""
            page_audit = f"""
---

## PDF Extraction Audit

{_page_audit_table(list(result.get('page_blocks', [])))}
"""

        return f"""
# File Language Detection Result

## Uploaded File

**File Name:** {file_name}  
**File Type:** {result.get('file_type', 'Unknown')}  
**Extraction Method:** {result.get('extraction_method', 'Unknown')}  
**Total Extracted Characters:** {len(extracted_text)}  
**Extraction Time:** {extraction_seconds:.2f} seconds  
**Characters Used for Detection:** {len(detection_text)}  
{pdf_details}
---

## Extracted Text Preview

{preview_text}
{page_audit}
---

{detection_result}
"""
    except Exception as exc:
        return f"""
## File Processing Error

The uploaded document could not be processed reliably.

**Error:** {exc}
"""
