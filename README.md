---

title: "LinguaLens PrismOS"
emoji: "🧠"
colorFrom: "purple"
colorTo: "blue"
sdk: "gradio"
sdk_version: "6.19.0"
app_file: "app.py"
python_version: "3.10.1"
fullWidth: true
header: "mini"
short_description: "Multimodal AI for text, images, files and speech"
startup_duration_timeout: "1h"
models:

* "papluca/xlm-roberta-base-language-detection"
  tags:
* language-detection
* natural-language-processing
* machine-learning
* multimodal
* gradio
* transformers
* ocr
* speech
* whisper
* roman-urdu

---

# LinguaLens PrismOS

**LinguaLens** is an advanced multimodal language-detection system capable of analyzing text, images, documents, CSV datasets, and spoken audio through one unified and explainable workflow.

It combines Transformer-based detection, a custom-trained machine-learning classifier, OCR, speech recognition, script analysis, Roman Urdu detection, confidence evaluation, and hybrid decision logic to generate one final language prediction.

## Live Application

Try the deployed application on Hugging Face Spaces:

[Open LinguaLens PrismOS](https://huggingface.co/spaces/sabri2907/LinguaLens-Multimodal-Language-Detection)

## Source Code

View the complete source code on GitHub:

[Open the LinguaLens GitHub Repository](https://github.com/muhammadsabri0009/LinguaLens-Multimodal-Language-Detection)

## Project Overview

LinguaLens provides several language-intelligence workspaces inside one responsive Gradio application.

| Workspace            | Purpose                                                               |
| -------------------- | --------------------------------------------------------------------- |
| Text Detection       | Detects the language of directly entered text                         |
| Image Detection      | Extracts visible text through OCR and detects its language            |
| Document Detection   | Supports TXT, DOCX, native PDF, and scanned PDF files                 |
| CSV Batch Processing | Detects languages across multiple dataset rows                        |
| Voice Detection      | Analyzes spoken audio using acoustic and transcript evidence          |
| Evaluation Dashboard | Measures accuracy, precision, recall, F1-score, and prediction errors |
| About Workspace      | Explains the system architecture, models, and processing flow         |

## Main Capabilities

### Text Language Detection

* XLM-RoBERTa Transformer predictions
* Custom TF-IDF and Logistic Regression classifier
* Baseline language-detection diagnostics
* Unicode script analysis
* Confidence and decision-margin calculation
* Hybrid evidence-based final decision
* Dedicated Roman Urdu rule layer
* Roman Urdu and English code-mixed detection

### Image and OCR Detection

* EasyOCR-based text extraction
* Automatic script-family routing
* Support for Latin, Arabic, Urdu, Hindi, Chinese, Japanese, Korean, Russian, and Thai OCR profiles
* OCR quality scoring
* Low-resolution and low-quality warnings
* Safe handling of unreliable extracted text
* Language detection using OCR evidence

### Document Detection

Supported formats include:

* `.txt`
* `.docx`
* Native text-based `.pdf`
* Scanned or image-based `.pdf`

For PDF files, LinguaLens first attempts native text extraction. When native text is unavailable, it automatically switches to OCR processing.

### CSV Batch Processing

* Automatic text-column selection
* Row-by-row language detection
* Combined prediction output
* Downloadable processed CSV files
* Language-distribution summaries
* Confidence statistics
* Error handling for empty or invalid rows

### Voice Language Detection

* Faster-Whisper acoustic language evidence
* Automatic speech transcription
* Transcript revalidation using text models
* Transformer and custom-model consensus
* Confidence and decision-margin calculation
* Acoustic and textual evidence fusion
* Support for uploaded audio and microphone recordings

### Evaluation Dashboard

* Overall accuracy
* Precision
* Recall
* F1-score
* Per-language performance
* Model comparison
* Confusion matrix
* Incorrect-prediction analysis
* Downloadable detailed CSV report
* Downloadable Excel evaluation report

## Roman Urdu Handling

LinguaLens includes a dedicated Roman Urdu detection layer that evaluates:

* Common Roman Urdu vocabulary
* Roman Urdu phrase patterns
* Character combinations
* English technical-word interference
* Code-mixed Roman Urdu and English content
* Transformer and custom-model agreement

Roman Urdu diagnostics are displayed only when the final prediction is:

* **Roman Urdu**
* **Roman Urdu + English**

They remain hidden for unrelated languages such as French, Spanish, Italian, German, and English.

## PrismOS User Interface

The interface includes:

* Responsive premium homepage
* Workspace navigation Spanish, Italian, German, and English.

## PrismOS User Interface

The interface includes:

* Responsive premium homepage
* Workspace navigation cards
* Sticky application navigation
* Dark and light themes
* Animated visual effects
* Hover interactions
* Smooth workspace navigation
* Compact primary results
* Expandable advanced diagnostics
* Responsive layouts for desktop, laptop, tablet, and mobile
* Accessible focus and reduced-motion behavior

## Technology Stack

### Interface

* Gradio 6
* Custom CSS
* JavaScript interactions
* Responsive PrismOS design system

### Natural Language Processing

* Hugging Face Transformers
* XLM-RoBERTa
* Scikit-learn
* TF-IDF
* Logistic Regression
* Langdetect
* SentencePiece

### Speech Processing

* Faster-Whisper
* Whisper acoustic language identification
* Transcript-based language validation

### OCR and Document Processing

* EasyOCR
* PyMuPDF
* Pillow
* Python DOCX

### Data and Evaluation

* Pandas
* NumPy
* Scikit-learn metrics
* CSV report generation
* Excel report generation

## System Architecture

```text
User Input
    │
    ├── Text
    ├── Image
    ├── Document
    ├── CSV Dataset
    └── Voice Recording
            │
            ▼
Input-Specific Processing
    │
    ├── Text Preprocessing
    ├── OCR Extraction
    ├── PDF and DOCX Extraction
    ├── CSV Row Processing
    └── Whisper Transcription
            │
            ▼
Language Analysis Layer
    │
    ├── Transformer Model
    ├── Custom ML Classifier
    ├── Baseline Detector
    ├── Script Detector
    ├── Roman Urdu Detector
    └── Acoustic Evidence
            │
            ▼
Hybrid Decision Engine
    │
    ├── Confidence Calculation
    ├── Model Agreement
    ├── Decision Margin
    └── Safety Checks
            │
            ▼
Final Language Result
```

## Requirements

* Windows 10, Windows 11, Linux, or another compatible operating system
* Python **3.10.x**
* Internet connection during the initial pretrained-model downloads
* Recommended minimum: **8 GB RAM**
* Recommended for smoother processing: **16 GB RAM**

## Local Installation

Clone the repository:

```powershell
git clone https://github.com/muhammadsabri0009/LinguaLens-Multimodal-Language-Detection.git
```

Enter the project folder:

```powershell
cd LinguaLens-Multimodal-Language-Detection
```

Create a Python 3.10 virtual environment:

```powershell
py -3.10 -m venv .venv
```

Activate it on Windows:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Upgrade pip and install the required packages:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Start the application:

```powershell
python app.py
```

The local interface becomes available at:

```text
http://127.0.0.1:7860
```

Windows users may also launch the application by running:

```text
RUN_LINGUALENS.bat
```

## First-Run Information

During the first use, the following pretrained components may download or initialize:

* XLM-RoBERTa language-detection model
* Faster-Whisper speech model
* EasyOCR recognition models

Initial processing may take longer. Later runs are normally faster because the models are cached locally or in the active hosting environment.

## Project Structure

```text
LinguaLens-Multimodal-Language-Detection/
├── app.py
├── requirements.txt
├── README.md
├── RUN_LINGUALENS.bat
├── SUBMISSION_GUIDE.md
├── UI_CHANGELOG.md
├── assets/
│   ├── architecture.png
│   ├── banner.png
│   ├── demo_screenshot.png
│   └── favicon.svg
├── models/
│   ├── README.md
│   └── custom_language_model.joblib
└── src/
    ├── __init__.py
    ├── audio_handler.py
    ├── confidence.py
    ├── config.py
    ├── csv_handler.py
    ├── evaluation_handler.py
    ├── file_handler.py
    ├── hybrid_decision.py
    ├── language_detector.py
    ├── ocr_handler.py
    ├── preprocessing.py
    ├── roman_urdu_detector.py
    ├── script_detector.py
    ├── transformer_detector.py
    ├── utils.py
    └── ui/
        ├── __init__.py
        ├── content.py
        ├── interface.py
        ├── presentation.py
        ├── styles.py
        └── theme.py
```

## Application Workflow

1. Open the LinguaLens homepage.
2. Select Text, Image, Documents, CSV, Voice, Evaluation, or About.
3. Enter, upload, or record the required input.
4. Start language analysis.
5. Review the compact final result.
6. Open **Advanced diagnostics** when detailed model evidence is required.
7. Download generated CSV or evaluation reports where supported.

## Hugging Face Deployment

LinguaLens is deployed through Hugging Face Spaces using the Gradio SDK.

The Space automatically:

1. Reads the configuration from the YAML metadata at the top of this README.
2. Creates the configured Python environment.
3. Installs packages from `requirements.txt`.
4. Starts `app.py`.
5. Serves the application through a public URL.

The hosted application may take longer to start after inactivity because free hosting can pause unused Spaces and reload the application and models when the Space wakes again.

## Author

**Muhammad Sabri**
BS Computer Science
University of Management and Technology, Sialkot Campus
Roll Number: 23018020009

## Academic Purpose

LinguaLens was developed as an academic Natural Language Processing project demonstrating:

* Multimodal artificial intelligence
* Transformer-based language detection
* Custom machine-learning classification
* OCR processing
* Speech-language identification
* Hybrid decision systems
* Evaluation and error analysis
* Explainable model output
* Responsive AI interface design
