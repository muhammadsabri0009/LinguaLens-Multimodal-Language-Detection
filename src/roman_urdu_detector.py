import re


# Strong Roman Urdu words that are less likely to be confused with English.
STRONG_ROMAN_URDU_WORDS = {
    "mujhe", "mujhy", "tum", "tumhara", "tumhari", "aap", "apka", "apki",
    "mera", "meri", "mere", "apna", "apni", "apne",
    "karna", "karni", "karne", "karo", "karta", "karti", "karte",
    "hai", "hain", "tha", "thi", "nahi", "nahin", "kya",
    "kaise", "kaisay", "kyun", "acha", "accha", "theek",
    "bohat", "bahut", "zaroori", "abhi", "kal", "aj", "aaj",
    "chahiye", "chahiyay", "hoga", "hogi", "hogaya", "hogai",
    "batao", "samjhao", "samajh", "kaam", "wala", "wali", "walay",
    "kahan", "kab", "kon", "kaun", "kis", "kyu", "qism", "matlab",
    "krna", "krni", "krne", "kro", "krta", "krti", "krte",
}


# These words are avoided because they commonly appear in English too.
# Example: "the", "is", "to", "or", "main"
AMBIGUOUS_ROMAN_URDU_WORDS = {
    "mein", "q"
}


ENGLISH_TECH_WORDS = {
    "project", "assignment", "complete", "submit", "file", "code",
    "model", "system", "language", "languages", "detection", "dataset",
    "input", "output", "text", "image", "voice", "audio", "document",
    "natural", "processing", "nlp", "confidence", "score", "csv",
    "multiple", "support", "phase", "phases", "user", "detect",
    "predicted", "advanced", "based", "provided", "display",
}


def tokenize_latin_text(text: str) -> list[str]:
    """
    Tokenize Latin-script text into lowercase words.
    """
    return re.findall(r"[a-zA-Z]+", text.lower())


def get_strong_roman_urdu_matches(text: str) -> list[str]:
    tokens = tokenize_latin_text(text)
    return [word for word in tokens if word in STRONG_ROMAN_URDU_WORDS]


def get_ambiguous_roman_urdu_matches(text: str) -> list[str]:
    tokens = tokenize_latin_text(text)
    return [word for word in tokens if word in AMBIGUOUS_ROMAN_URDU_WORDS]


def get_english_tech_matches(text: str) -> list[str]:
    tokens = tokenize_latin_text(text)
    return [word for word in tokens if word in ENGLISH_TECH_WORDS]


def analyze_roman_urdu(text: str) -> dict:
    """
    Analyze whether Latin-script text looks like Roman Urdu or code-mixed text.
    This version avoids English false positives like 'the', 'is', and 'to'.
    """

    strong_matches = get_strong_roman_urdu_matches(text)
    ambiguous_matches = get_ambiguous_roman_urdu_matches(text)
    english_matches = get_english_tech_matches(text)

    # Unique strong words prevent one repeated word from over-increasing the score.
    unique_strong_matches = set(strong_matches)

    strong_score = len(unique_strong_matches)
    ambiguous_score = len(set(ambiguous_matches))
    english_score = len(english_matches)

    roman_score = strong_score + ambiguous_score

    # Roman Urdu should only trigger if there are real strong Roman Urdu words.
    is_roman_urdu = strong_score >= 2
    is_code_mixed = strong_score >= 2 and english_score >= 1

    return {
        "roman_score": roman_score,
        "strong_roman_score": strong_score,
        "ambiguous_score": ambiguous_score,
        "english_score": english_score,
        "roman_matches": strong_matches + ambiguous_matches,
        "strong_roman_matches": strong_matches,
        "ambiguous_matches": ambiguous_matches,
        "english_matches": english_matches,
        "is_roman_urdu": is_roman_urdu,
        "is_code_mixed": is_code_mixed,
    }