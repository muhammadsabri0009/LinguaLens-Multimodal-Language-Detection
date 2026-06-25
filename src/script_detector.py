import unicodedata


def detect_script(text: str) -> str:
    """
    Detect the dominant writing script in the given text.
    """

    counts = {
        "Latin": 0,
        "Arabic": 0,
        "Devanagari": 0,
        "Cyrillic": 0,
        "Chinese/Japanese": 0,
        "Other": 0,
    }

    for char in text:
        if char.isspace() or char.isdigit():
            continue

        code = ord(char)

        if 0x0041 <= code <= 0x007A:
            counts["Latin"] += 1

        elif (
            0x0600 <= code <= 0x06FF
            or 0x0750 <= code <= 0x077F
            or 0x08A0 <= code <= 0x08FF
        ):
            counts["Arabic"] += 1

        elif 0x0900 <= code <= 0x097F:
            counts["Devanagari"] += 1

        elif 0x0400 <= code <= 0x04FF:
            counts["Cyrillic"] += 1

        elif (
            0x4E00 <= code <= 0x9FFF
            or 0x3040 <= code <= 0x30FF
            or 0xAC00 <= code <= 0xD7AF
        ):
            counts["Chinese/Japanese"] += 1

        else:
            try:
                name = unicodedata.name(char)
                if "LATIN" in name:
                    counts["Latin"] += 1
                else:
                    counts["Other"] += 1
            except ValueError:
                counts["Other"] += 1

    total = sum(counts.values())

    if total == 0:
        return "Unknown"

    return max(counts, key=counts.get)