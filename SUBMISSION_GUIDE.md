# LinguaLens Submission Guide

## Folder to submit

Submit the complete `LinguaLens_PrismOS_Final` folder after testing it once.

## Do not include

- `.venv/`
- `venv/`
- `test_venv/`
- `__pycache__/`
- `.git/`
- temporary CSV or Excel output files
- Hugging Face, Whisper, or EasyOCR cache folders

## Must include

- `app.py`
- `requirements.txt`
- `README.md`
- `RUN_LINGUALENS.bat`
- complete `src/` folder
- complete `assets/` folder
- `models/custom_language_model.joblib`

## Teacher setup steps

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

The first run requires internet access to download pretrained models that are not distributed inside the ZIP.

## Recommended demonstration order

1. Homepage and workspace navigation
2. English/French text detection
3. Roman Urdu text detection
4. Image OCR
5. Native PDF or DOCX detection
6. Scanned-PDF OCR
7. CSV batch detection
8. Voice detection
9. Evaluation dashboard and exported report
10. Dark/light theme and responsive UI
