---
## Live Demo

Try LinguaLens online:

**[Open LinguaLens on Hugging Face Spaces](https://huggingface.co/spaces/sabri2907/LinguaLens-Multimodal-Language-Detection)**

title: LinguaLens PrismOS
emoji: 🧠
colorFrom: purple
colorTo: blue
sdk: gradio
sdk_version: 6.19.0
app_file: app.py
python_version: 3.10.1
fullWidth: true
header: mini
short_description: Multimodal AI for text, files, images and speech
startup_duration_timeout: 1h
models:
  - papluca/xlm-roberta-base-language-detection
tags:
  - language-detection
  - natural-language-processing
  - multimodal
  - gradio
  - ocr
  - speech
---

# LinguaLens

**LinguaLens** is a multimodal language-detection system that analyzes text, images, native and scanned documents, CSV datasets, and spoken audio through a unified explainable workflow.

## Main capabilities

- Text language detection using XLM-RoBERTa, a custom TF-IDF classifier, baseline diagnostics, script analysis, and hybrid decision logic
- Roman Urdu and Roman Urdu + English code-mixed detection
- Image OCR with automatic script-profile routing
- TXT, DOCX, native PDF, and scanned-PDF language detection
- CSV batch processing with downloadable results
- Voice language detection using Faster-Whisper acoustic evidence, transcription, and text-model revalidation
- Evaluation dashboard with accuracy, precision, recall, F1-score, per-language metrics, confusion matrix, error analysis, and downloadable reports
- PrismOS responsive interface with dark/light themes, homepage workspace launcher, compact results, optional diagnostics, and motion effects

## Required software

- Windows 10 or Windows 11
- Python **3.10.x**
- Internet connection during the first model download
- Recommended: 8 GB RAM or more

## Installation

Open PowerShell inside the project folder:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

The application opens at:

```text
http://127.0.0.1:7860
```

Windows users can also double-click `RUN_LINGUALENS.bat`.

## Important first-run note

The pretrained Transformer, Faster-Whisper, and EasyOCR models may download or initialize during their first use. Later runs are faster because those models are cached locally.

## Project structure

```text
LinguaLens/
├── app.py
├── requirements.txt
├── RUN_LINGUALENS.bat
├── assets/
├── models/
│   └── custom_language_model.joblib
└── src/
    ├── audio_handler.py
    ├── csv_handler.py
    ├── evaluation_handler.py
    ├── file_handler.py
    ├── language_detector.py
    ├── ocr_handler.py
    ├── roman_urdu_detector.py
    ├── script_detector.py
    ├── transformer_detector.py
    └── ui/
        ├── content.py
        ├── interface.py
        ├── presentation.py
        ├── styles.py
        └── theme.py
```

## User interface flow

1. Open the homepage.
2. Select Text, Image, Documents, CSV, Voice, Evaluation, or About.
3. Add an input and run analysis.
4. Read the compact final result.
5. Open **Advanced diagnostics** only when model evidence is required.

Roman Urdu diagnostics are displayed only when the final result is Roman Urdu or Roman Urdu + English; they no longer appear for unrelated languages such as French.

## Author

**Muhammad Sabri**  
BS Computer Science  
Roll Number: 23018020009


## Hugging Face Spaces deployment

This repository is configured for a Gradio Space. The Space installs `requirements.txt` automatically and starts `app.py`. The first use of text, OCR, or voice features may take longer while pretrained models are downloaded and cached.
