def preprocess_text(text: str) -> str:
    """
    Clean and normalize user input text.
    """
    if not text:
        return ""

    text = text.strip()
    text = " ".join(text.split())

    return text