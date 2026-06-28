"""LinguaLens PrismOS — multimodal language intelligence application."""

from __future__ import annotations

import os
from pathlib import Path

# Force client-side rendering even when the Hugging Face Gradio runner
# creates the launch configuration on our behalf.
os.environ["GRADIO_SSR_MODE"] = "false"

import gradio as gr

from src.ui.interface import create_app
from src.ui.styles import CUSTOM_CSS
from src.ui.theme import APP_JS


PROJECT_ROOT = Path(__file__).resolve().parent
SERVER_NAME = "0.0.0.0"
SERVER_PORT = int(os.getenv("PORT", "7860"))

REQUIRED_PROJECT_PATHS = (
    "src",
    "src/ui",
    "src/ui/interface.py",
    "src/ui/presentation.py",
    "src/ui/styles.py",
    "src/ui/content.py",
    "src/ui/theme.py",
    "src/language_detector.py",
    "src/audio_handler.py",
    "src/file_handler.py",
    "src/ocr_handler.py",
    "src/evaluation_handler.py",
    "models/custom_language_model.joblib",
)


def validate_project_structure() -> None:
    missing = [path for path in REQUIRED_PROJECT_PATHS if not (PROJECT_ROOT / path).exists()]
    if missing:
        raise FileNotFoundError(
            "LinguaLens cannot start because these required paths are missing:\n"
            + "\n".join(f"- {path}" for path in missing)
        )


def create_theme() -> gr.Theme:
    return gr.themes.Base(
        primary_hue="violet",
        secondary_hue="orange",
        neutral_hue="slate",
        radius_size="lg",
        spacing_size="md",
        text_size="md",
        font=("Segoe UI Variable", "Aptos", "Inter", "Segoe UI", "sans-serif"),
        font_mono=("Cascadia Code", "Consolas", "monospace"),
    )


# A module-level Blocks object is easier for Gradio and Hugging Face to
# discover than an object created only inside main().
validate_project_structure()
demo = create_app()
demo.queue(default_concurrency_limit=1, max_size=24)


def main() -> None:
    print("\n" + "=" * 70)
    print("  LinguaLens PrismOS — Multimodal Language Intelligence")
    print("=" * 70)
    print(f"  Project root : {PROJECT_ROOT}")
    print(f"  Server       : http://{SERVER_NAME}:{SERVER_PORT}")
    print("  Rendering    : client-side mode (SSR disabled for PrismOS UI stability)")
    print("  First model loads may take longer because models are cached locally.")
    print("  Press Ctrl + C to stop the application.\n")
 
    favicon = PROJECT_ROOT / "assets" / "favicon.svg"

    demo.launch(
        server_name=SERVER_NAME,
        server_port=SERVER_PORT,
        share=False,
        inbrowser=False,
        show_error=True,
        theme=create_theme(),
        css=CUSTOM_CSS,
        js=APP_JS,
        favicon_path=favicon if favicon.exists() else None,
        footer_links=[],
        max_file_size="50mb",
        ssr_mode=False,
    )


if __name__ == "__main__":
    main()
