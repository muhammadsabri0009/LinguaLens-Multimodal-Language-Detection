"""Compact, context-aware result presentation for LinguaLens."""

from __future__ import annotations

import html
import re
from typing import Iterable


DEFAULT_TECHNICAL_OUTPUT = """
<div class="ll-empty-detail">
    <strong>Advanced diagnostics</strong>
    <span>Model evidence, OCR details, or transcript diagnostics will appear here only after analysis.</span>
</div>
"""


def _clean(value: str | None, fallback: str = "Not available") -> str:
    if value is None:
        return fallback
    cleaned = re.sub(r"\s+", " ", str(value)).strip(" -*_\n\t")
    return cleaned or fallback


def _field(markdown: str, labels: Iterable[str]) -> str | None:
    for label in labels:
        pattern = rf"\*\*{re.escape(label)}:\*\*\s*([^\n]+)"
        match = re.search(pattern, markdown, flags=re.IGNORECASE)
        if match:
            return _clean(match.group(1))
    return None


def _section_text(markdown: str, labels: Iterable[str]) -> str | None:
    for label in labels:
        inline = _field(markdown, [label])
        if inline:
            return inline
        pattern = rf"\*\*{re.escape(label)}:\*\*\s*\n+([^\n#-][^\n]*)"
        match = re.search(pattern, markdown, flags=re.IGNORECASE)
        if match:
            return _clean(match.group(1))
    return None


def _percentage(value: str | None) -> float:
    if not value:
        return 0.0
    match = re.search(r"-?\d+(?:\.\d+)?", value)
    if not match:
        return 0.0
    try:
        return max(0.0, min(float(match.group()), 100.0))
    except ValueError:
        return 0.0


def _is_error(markdown: str) -> bool:
    lowered = markdown.casefold()
    return any(
        marker in lowered
        for marker in (
            "## file detection error",
            "## file reading error",
            "## image detection error",
            "## image processing error",
            "## audio detection error",
            "## audio processing error",
            "## evaluation error",
            "please enter some text first",
            "input is too short",
            "could not be read",
        )
    )


def _is_withheld(markdown: str) -> bool:
    lowered = markdown.casefold()
    return any(
        marker in lowered
        for marker in (
            "language detection withheld",
            "final result:** withheld",
            "final result: withheld",
            "ocr quality warning",
            "too unreliable for a trustworthy",
        )
    )


def _first_error_line(markdown: str) -> str:
    for line in markdown.splitlines():
        cleaned = _clean(line, "")
        if not cleaned or cleaned.startswith("#"):
            continue
        if cleaned.casefold().startswith("error:"):
            cleaned = cleaned.split(":", 1)[1].strip()
        return cleaned
    return "The request could not be completed."


def _icon_svg(kind: str) -> str:
    icons = {
        "text": '<svg viewBox="0 0 24 24"><path d="M5 5h14M5 10h14M5 15h9M5 19h6"/></svg>',
        "image": '<svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="9" cy="10" r="2"/><path d="m5 18 5-5 3 3 2-2 4 4"/></svg>',
        "file": '<svg viewBox="0 0 24 24"><path d="M6 3h8l4 4v14H6z"/><path d="M14 3v5h5M9 13h6M9 17h6"/></svg>',
        "audio": '<svg viewBox="0 0 24 24"><rect x="9" y="3" width="6" height="12" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3M8 21h8"/></svg>',
        "evaluation": '<svg viewBox="0 0 24 24"><path d="M4 20V11M10 20V5M16 20v-8M22 20H2"/><path d="m4 8 5-3 6 4 5-6"/></svg>',
        "globe": '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a15 15 0 0 1 0 18M12 3a15 15 0 0 0 0 18"/></svg>',
        "warning": '<svg viewBox="0 0 24 24"><path d="M12 3 2.8 20h18.4z"/><path d="M12 9v5M12 18h.01"/></svg>',
        "error": '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="m9 9 6 6M15 9l-6 6"/></svg>',
    }
    return icons.get(kind, icons["globe"])


def empty_result_html(
    title: str = "Ready when you are",
    message: str = "Add an input and start detection. Your final result will appear here.",
    kind: str = "globe",
) -> str:
    return f"""
<div class="ll-result-empty">
    <div class="ll-result-empty-icon">{_icon_svg(kind)}</div>
    <div>
        <span class="ll-kicker">Result canvas</span>
        <h3>{html.escape(title)}</h3>
        <p>{html.escape(message)}</p>
    </div>
</div>
"""


def _section(markdown: str, heading: str) -> str | None:
    pattern = rf"(?:^|\n)#{{2,3}}\s+{re.escape(heading)}\s*\n(.*?)(?=\n#{2,3}\s+|\Z)"
    match = re.search(pattern, markdown, flags=re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else None


def _top_prediction(markdown: str, headings: Iterable[str]) -> str | None:
    for heading in headings:
        block = _section(markdown, heading)
        if not block:
            continue
        for line in block.splitlines():
            cleaned = line.strip().lstrip("-• ")
            match = re.search(
                r"([A-Za-z][A-Za-z /-]+)(?:\s*\(([a-z-]+)\))?\s*[—-]\s*(\d+(?:\.\d+)?)%",
                cleaned,
                flags=re.IGNORECASE,
            )
            if match:
                language = _clean(match.group(1))
                confidence = match.group(3)
                return f"{language} · {confidence}%"
    return None


def _model_evidence_html(markdown: str) -> str:
    evidence = [
        (
            "Transformer",
            _top_prediction(
                markdown,
                ("Transformer Model Predictions", "Transformer Predictions", "Automatic Multilingual Transcript Evidence"),
            ),
        ),
        (
            "Custom ML",
            _top_prediction(markdown, ("Custom ML Model Predictions", "Custom ML Predictions")),
        ),
        (
            "Baseline",
            _top_prediction(markdown, ("Baseline Model Predictions", "Baseline Predictions")),
        ),
    ]
    available = [(label, value) for label, value in evidence if value]
    if not available:
        return ""
    cards = "".join(
        f'<div><span>{html.escape(label)}</span><strong>{html.escape(value)}</strong></div>'
        for label, value in available
    )
    return f'<div class="ll-model-evidence">{cards}</div>'


def _remove_section(markdown: str, heading_patterns: Iterable[str]) -> str:
    result = str(markdown)
    for heading in heading_patterns:
        pattern = (
            rf"(?ms)^#{{2,3}}\s+(?:{heading})\s*\n"
            rf".*?(?=^#{{2,3}}\s+|^---\s*$|\Z)"
        )
        result = re.sub(pattern, "", result, flags=re.IGNORECASE)

    # Remove separators left behind by deleted sections.
    result = re.sub(r"(?m)^---\s*$\n(?=\s*(?:---\s*$|\Z))", "", result)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result


def _roman_urdu_is_relevant(markdown: str) -> bool:
    language = _field(markdown, ["Detected Language", "Final Detected Language", "Likely Language"])
    if language and "roman urdu" in language.casefold():
        return True
    strong = _field(markdown, ["Strong Roman Urdu Score"])
    try:
        return int(float(strong or "0")) >= 2
    except ValueError:
        return False


def prepare_technical_markdown(markdown: str) -> str:
    """Remove duplicated and irrelevant public-facing diagnostics.

    The backend remains fully detailed for evaluation. The UI removes the final
    result section because it is already shown in the result card, suppresses
    Roman Urdu diagnostics for unrelated languages, and removes static stack
    descriptions that do not help a normal user.
    """

    cleaned = str(markdown or "").strip()
    if not cleaned:
        return DEFAULT_TECHNICAL_OUTPUT

    cleaned = _remove_section(
        cleaned,
        (
            r"Final Best Result",
            r"Final Output",
            r"Active Detection Stack",
            r"Active Voice Decision Stack",
        ),
    )

    if not _roman_urdu_is_relevant(cleaned):
        cleaned = _remove_section(cleaned, (r"Roman Urdu / Code-Mixed Analysis",))

    cleaned = re.sub(r"^#\s+[^\n]+\n+", "", cleaned)
    cleaned = re.sub(r"^##\s+LinguaLens Detection Result\s*\n+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    if not cleaned:
        return DEFAULT_TECHNICAL_OUTPUT

    intro = (
        "> Advanced diagnostics are optional. Only evidence relevant to this input is shown.\n\n"
    )
    return intro + cleaned


def compact_result_html(markdown: str, modality: str) -> str:
    raw = str(markdown or "").strip()
    if not raw:
        return empty_result_html(kind=modality)

    if _is_error(raw):
        message = _first_error_line(raw)
        return f"""
<div class="ll-result-card ll-tone-error">
    <div class="ll-result-topline">
        <div class="ll-result-icon">{_icon_svg('error')}</div>
        <span class="ll-status-pill">Action needed</span>
    </div>
    <div class="ll-result-copy">
        <span class="ll-kicker">Analysis interrupted</span>
        <h2>Unable to complete detection</h2>
        <p class="ll-result-lead">{html.escape(message)}</p>
    </div>
    <div class="ll-result-callout">Open Advanced diagnostics below only when you need the complete error message.</div>
</div>
"""

    withheld = _is_withheld(raw)
    language = _field(raw, ["Final Detected Language", "Detected Language", "Likely Language", "Final Result"])
    if withheld and (not language or language.casefold() == "withheld"):
        language = "Prediction withheld"

    confidence_text = _field(raw, ["Decision Confidence", "Confidence", "Estimate Confidence"])
    confidence = _percentage(confidence_text)
    code = _field(raw, ["Language Code"])
    script = _field(raw, ["Detected OCR Script", "Detected Script", "Detected Script(s)"])
    model = _field(raw, ["Selected Model", "Decision Method"])
    text_type = _field(raw, ["Text Type", "Confidence Level"])
    processing_time = _field(raw, ["Total Processing Time", "Total Extraction Time", "OCR Processing Time"])
    source_name = _field(raw, ["File Name", "File"])
    extraction = _field(raw, ["Extraction Method"])
    ocr_quality = _field(raw, ["OCR Quality", "Average OCR Quality"])
    reason = _section_text(raw, ["Decision Reason", "Revalidation reason", "Reason"])

    status = "Review recommended" if withheld else "Detection complete"
    tone = "warning" if withheld else "success"
    icon_kind = "warning" if withheld else modality
    title = language or "Detection complete"

    metadata: list[tuple[str, str | None]] = [
        ("Language code", code),
        ("Script", script),
        ("Result type", text_type),
        ("Decision route", model),
        ("Source", source_name),
        ("Extraction", extraction),
        ("OCR quality", ocr_quality),
        ("Processing", processing_time),
    ]
    metadata_html = "".join(
        f'<div class="ll-result-meta-item"><span>{html.escape(label)}</span><strong title="{html.escape(_clean(value))}">{html.escape(_clean(value))}</strong></div>'
        for label, value in metadata
        if value and value != "Not available"
    )

    reason_html = ""
    if reason:
        reason_html = f'<div class="ll-result-reason"><span>Why this result</span><p>{html.escape(reason)}</p></div>'

    evidence_html = _model_evidence_html(raw)
    confidence_label = f"{confidence:.1f}%" if confidence_text else "N/A"
    subtitle = (
        "The source quality or model agreement was not strong enough for a reliable final language."
        if withheld
        else "The strongest decision produced by the active LinguaLens pipeline."
    )

    return f"""
<div class="ll-result-card ll-tone-{tone}">
    <div class="ll-result-topline">
        <div class="ll-result-icon">{_icon_svg(icon_kind)}</div>
        <span class="ll-status-pill">{html.escape(status)}</span>
    </div>
    <div class="ll-result-main">
        <div class="ll-result-copy">
            <span class="ll-kicker">Final language</span>
            <h2>{html.escape(_clean(title, 'Detection complete'))}</h2>
            <p class="ll-result-lead">{html.escape(subtitle)}</p>
        </div>
        <div class="ll-confidence" style="--ll-score:{confidence:.2f}">
            <div class="ll-confidence-inner"><strong>{html.escape(confidence_label)}</strong><span>confidence</span></div>
        </div>
    </div>
    <div class="ll-result-meta-grid">{metadata_html}</div>
    {evidence_html}
    {reason_html}
    <div class="ll-result-footnote">Open Advanced diagnostics only when you need model rankings, OCR details, or transcript evidence.</div>
</div>
"""


def present_detection(markdown: str, modality: str) -> tuple[str, str]:
    raw = str(markdown or "")
    return compact_result_html(raw, modality), prepare_technical_markdown(raw)


def evaluation_summary_html(summary_markdown: str) -> str:
    raw = str(summary_markdown or "")
    if _is_error(raw):
        return compact_result_html(raw, "evaluation")

    best_model = _field(raw, ["Model"]) or "Evaluation complete"
    accuracy = _field(raw, ["Accuracy"]) or "N/A"
    precision = _field(raw, ["Macro Precision"]) or "N/A"
    recall = _field(raw, ["Macro Recall"]) or "N/A"
    f1 = _field(raw, ["Macro F1-score", "Macro F1"]) or "N/A"
    evaluated = _field(raw, ["Successfully evaluated", "Rows selected"]) or "N/A"
    errors = _field(raw, ["Incorrect hybrid predictions"]) or "0"

    return f"""
<div class="ll-evaluation-hero">
    <div class="ll-evaluation-heading">
        <div class="ll-result-icon">{_icon_svg('evaluation')}</div>
        <div><span class="ll-kicker">Evaluation completed</span><h2>{html.escape(best_model)}</h2><p>Best-performing model across the selected labelled dataset.</p></div>
    </div>
    <div class="ll-kpi-grid">
        <div class="ll-kpi"><span>Accuracy</span><strong>{html.escape(accuracy)}</strong></div>
        <div class="ll-kpi"><span>Macro precision</span><strong>{html.escape(precision)}</strong></div>
        <div class="ll-kpi"><span>Macro recall</span><strong>{html.escape(recall)}</strong></div>
        <div class="ll-kpi"><span>Macro F1</span><strong>{html.escape(f1)}</strong></div>
        <div class="ll-kpi"><span>Rows evaluated</span><strong>{html.escape(evaluated)}</strong></div>
        <div class="ll-kpi"><span>Hybrid errors</span><strong>{html.escape(errors)}</strong></div>
    </div>
</div>
"""
