from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any


LANGUAGE_NAMES = {
    "ar": "Arabic", "bg": "Bulgarian", "de": "German", "en": "English",
    "es": "Spanish", "fa": "Persian", "fr": "French", "hi": "Hindi",
    "id": "Indonesian", "it": "Italian", "mr": "Marathi", "ne": "Nepali",
    "nl": "Dutch", "pl": "Polish", "pt": "Portuguese", "ru": "Russian",
    "sv": "Swedish", "sw": "Swahili", "tr": "Turkish", "uk": "Ukrainian",
    "ur": "Urdu", "vi": "Vietnamese",
}

# Frequent grammatical words are more dependable than topic words. The lists
# stay intentionally small to avoid memorising test sentences.
WORD_MARKERS: dict[str, set[str]] = {
    "en": {"the", "and", "is", "are", "was", "were", "this", "that", "with", "for", "from", "have", "has", "not", "of", "to", "in"},
    "fr": {"le", "la", "les", "de", "des", "du", "et", "est", "une", "un", "dans", "pour", "que", "qui", "pas", "avec", "sur"},
    "es": {"el", "la", "los", "las", "de", "del", "y", "es", "una", "un", "en", "para", "que", "por", "con", "no"},
    "de": {"der", "die", "das", "den", "dem", "des", "und", "ist", "ein", "eine", "in", "zu", "mit", "für", "von", "nicht", "auf"},
    "it": {"il", "lo", "la", "gli", "le", "di", "del", "della", "e", "è", "un", "una", "in", "per", "che", "con", "non"},
    "pt": {"o", "a", "os", "as", "de", "do", "da", "dos", "das", "e", "é", "um", "uma", "em", "para", "que", "com", "não", "por"},
    "nl": {"de", "het", "een", "en", "is", "van", "in", "voor", "met", "dat", "niet", "op", "zijn", "wordt"},
    "pl": {"i", "w", "na", "z", "do", "jest", "nie", "że", "się", "dla", "oraz", "to", "który"},
    "tr": {"ve", "bir", "bu", "için", "ile", "değil", "olan", "olarak", "çok", "daha", "ama", "da", "mi"},
    "vi": {"và", "là", "một", "của", "trong", "cho", "không", "với", "được", "những", "các", "này"},
    "id": {"yang", "dan", "di", "ke", "dari", "untuk", "ini", "itu", "tidak", "dengan", "adalah", "pada"},
    "sv": {"och", "det", "att", "en", "ett", "är", "som", "för", "med", "inte", "på", "av"},
    "sw": {"na", "ya", "kwa", "ni", "katika", "wa", "hii", "kutoka", "sio", "kama", "ambayo"},
    "ar": {"هذا", "هذه", "الذي", "التي", "من", "في", "على", "إلى", "هو", "هي", "ليس", "لا", "مع", "أن"},
    "ur": {"ہے", "ہیں", "میں", "سے", "کو", "کا", "کی", "کے", "اور", "یہ", "وہ", "نہیں", "ایک", "ساتھ"},
    "fa": {"است", "این", "آن", "از", "به", "در", "را", "که", "برای", "با", "نیست", "یک", "می"},
    "ru": {"и", "в", "на", "не", "что", "это", "как", "для", "с", "по", "из", "к", "он", "она"},
    "uk": {"і", "в", "на", "не", "що", "це", "як", "для", "з", "по", "із", "до", "він", "вона"},
    "bg": {"и", "в", "на", "не", "че", "това", "как", "за", "с", "от", "до", "той", "тя"},
    "hi": {"है", "हैं", "में", "से", "को", "का", "की", "के", "और", "यह", "वह", "नहीं", "एक", "साथ"},
    "mr": {"आहे", "आहेत", "मध्ये", "आणि", "हे", "ही", "नाही", "एक", "च्या", "साठी", "तो", "ती"},
    "ne": {"छ", "छन्", "मा", "बाट", "को", "र", "यो", "त्यो", "होइन", "एक", "सँग", "लागि"},
}

DISTINCTIVE_CHARACTERS: dict[str, set[str]] = {
    "de": set("ßäöü"),
    "es": set("ñ¿¡"),
    "fr": set("àâçéèêëîïôùûüÿœæ"),
    "it": set("àèéìíîòóùú"),
    "pt": set("ãõçáâàéêíóôú"),
    "pl": set("ąćęłńóśźż"),
    "tr": set("çğıİöşü"),
    "vi": set("ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ"),
    "ur": set("ٹڈڑںھہےۓےگچپژکئؤ"),
    "fa": set("پچژگکی"),
    "uk": set("іїєґІЇЄҐ"),
}


def _tokenise(text: str) -> list[str]:
    return [
        token.casefold()
        for token in re.findall(r"[^\W\d_]+", str(text or ""), flags=re.UNICODE)
        if token
    ]


def _softmax(values: list[float]) -> list[float]:
    if not values:
        return []
    maximum = max(values)
    exponentials = [math.exp(min(value - maximum, 30.0)) for value in values]
    total = sum(exponentials) or 1.0
    return [value / total for value in exponentials]


def get_lexical_predictions(text: Any, limit: int = 5) -> list[dict[str, Any]]:
    raw_text = str(text or "")
    tokens = _tokenise(raw_text)
    frequencies = Counter(tokens)
    folded_text = raw_text.casefold()

    candidates: list[dict[str, Any]] = []

    for code, markers in WORD_MARKERS.items():
        matched_words = sorted(word for word in markers if frequencies.get(word, 0) > 0)
        unique_matches = len(matched_words)
        total_matches = sum(frequencies[word] for word in matched_words)

        distinctive = DISTINCTIVE_CHARACTERS.get(code, set())
        matched_characters = sorted({character for character in folded_text if character in distinctive})
        distinctive_count = sum(folded_text.count(character) for character in distinctive)

        # One common stopword is not enough. A distinctive character can lower
        # that requirement, but still needs surrounding text.
        if unique_matches < 2 and distinctive_count == 0:
            continue
        if len(tokens) < 3 and distinctive_count == 0:
            continue

        score = unique_matches * 1.65
        score += max(total_matches - unique_matches, 0) * 0.45
        score += min(distinctive_count, 8) * 1.35

        # Penalise a marker set that explains only a tiny fraction of long text.
        coverage = total_matches / max(len(tokens), 1)
        score *= 0.72 + min(coverage, 0.35) * 0.8

        if score < 2.0:
            continue

        candidates.append(
            {
                "code": code,
                "language": LANGUAGE_NAMES.get(code, code.upper()),
                "raw_score": score,
                "matched_words": matched_words[:12],
                "matched_characters": matched_characters[:12],
            }
        )

    candidates.sort(key=lambda item: item["raw_score"], reverse=True)
    selected = candidates[: max(int(limit), 1)]
    probabilities = _softmax([item["raw_score"] for item in selected])

    results: list[dict[str, Any]] = []
    for item, probability in zip(selected, probabilities):
        absolute_strength = 45.0 + 50.0 * (1.0 - math.exp(-item["raw_score"] / 8.0))
        diagnostic_confidence = min(
            95.0,
            absolute_strength * 0.70 + probability * 100.0 * 0.30,
        )
        results.append(
            {
                "code": item["code"],
                "language": item["language"],
                "confidence": round(diagnostic_confidence, 2),
                "evidence": {
                    "words": item["matched_words"],
                    "characters": item["matched_characters"],
                    "score": round(float(item["raw_score"]), 3),
                },
            }
        )

    return results
