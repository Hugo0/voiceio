"""The languages Whisper transcribes: one table for setup's menu, its typed
answer and the non-interactive answers.

A static copy of faster-whisper's codes (`faster_whisper.tokenizer.
_LANGUAGE_CODES`, a private name) with Whisper's English names, so setup
doesn't import faster-whisper and its runtime just to validate two letters.
tests/test_setup.py checks it against the installed faster-whisper.
"""
from __future__ import annotations

import re

WHISPER_LANGUAGES: dict[str, str] = {
    "af": "Afrikaans", "am": "Amharic", "ar": "Arabic", "as": "Assamese",
    "az": "Azerbaijani", "ba": "Bashkir", "be": "Belarusian", "bg": "Bulgarian",
    "bn": "Bengali", "bo": "Tibetan", "br": "Breton", "bs": "Bosnian",
    "ca": "Catalan", "cs": "Czech", "cy": "Welsh", "da": "Danish",
    "de": "German", "el": "Greek", "en": "English", "es": "Spanish",
    "et": "Estonian", "eu": "Basque", "fa": "Persian", "fi": "Finnish",
    "fo": "Faroese", "fr": "French", "gl": "Galician", "gu": "Gujarati",
    "ha": "Hausa", "haw": "Hawaiian", "he": "Hebrew", "hi": "Hindi",
    "hr": "Croatian", "ht": "Haitian Creole", "hu": "Hungarian", "hy": "Armenian",
    "id": "Indonesian", "is": "Icelandic", "it": "Italian", "ja": "Japanese",
    "jw": "Javanese", "ka": "Georgian", "kk": "Kazakh", "km": "Khmer",
    "kn": "Kannada", "ko": "Korean", "la": "Latin", "lb": "Luxembourgish",
    "ln": "Lingala", "lo": "Lao", "lt": "Lithuanian", "lv": "Latvian",
    "mg": "Malagasy", "mi": "Maori", "mk": "Macedonian", "ml": "Malayalam",
    "mn": "Mongolian", "mr": "Marathi", "ms": "Malay", "mt": "Maltese",
    "my": "Burmese", "ne": "Nepali", "nl": "Dutch", "nn": "Norwegian Nynorsk",
    "no": "Norwegian", "oc": "Occitan", "pa": "Punjabi", "pl": "Polish",
    "ps": "Pashto", "pt": "Portuguese", "ro": "Romanian", "ru": "Russian",
    "sa": "Sanskrit", "sd": "Sindhi", "si": "Sinhala", "sk": "Slovak",
    "sl": "Slovenian", "sn": "Shona", "so": "Somali", "sq": "Albanian",
    "sr": "Serbian", "su": "Sundanese", "sv": "Swedish", "sw": "Swahili",
    "ta": "Tamil", "te": "Telugu", "tg": "Tajik", "th": "Thai",
    "tk": "Turkmen", "tl": "Tagalog", "tr": "Turkish", "tt": "Tatar",
    "uk": "Ukrainian", "ur": "Urdu", "uz": "Uzbek", "vi": "Vietnamese",
    "yi": "Yiddish", "yo": "Yoruba", "yue": "Cantonese", "zh": "Chinese",
}

# Other English names people type for the same codes.
_ALIASES = {
    "myanmar": "my", "castilian": "es", "farsi": "fa",
    "flemish": "nl", "haitian": "ht", "mandarin": "zh",
    "moldavian": "ro", "moldovan": "ro", "nynorsk": "nn", "bokmal": "no",
    "panjabi": "pa", "pushto": "ps", "sinhalese": "si", "valencian": "ca",
    "letzeburgesch": "lb", "auto-detect": "auto", "autodetect": "auto",
}

AUTO = "auto"


def language_name(code: str) -> str:
    return "Auto-detect" if code == AUTO else WHISPER_LANGUAGES.get(code, code)


def normalize_language(answer: str) -> str | None:
    """A Whisper language code (or "auto") for a typed code or English name,
    any case; None when Whisper doesn't know it. "pt-BR" is "pt", as it is to
    the decoders."""
    key = " ".join(answer.strip().lower().replace("_", " ").split())
    if key in WHISPER_LANGUAGES or key == AUTO:
        return key
    if key in _ALIASES:
        return _ALIASES[key]
    for code, name in WHISPER_LANGUAGES.items():
        if name.lower() == key:
            return code
    region = re.fullmatch(r"([a-z]{2,3})[-_][a-z]{2,4}", answer.strip().lower())
    return region[1] if region and region[1] in WHISPER_LANGUAGES else None
