"""Text normalization, Sanskrit transliteration, and E5 prefix helpers."""

import re
import unicodedata
from typing import Literal

from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

TextRole = Literal["query", "passage"]


def normalize_unicode(text: str) -> str:
    """Apply Unicode NFC normalization and collapse redundant whitespace.

    NFC normalization is essential for Devanagari and IAST so combining vowel
    signs (matras), nukta, and diacritics use canonical composed code points.
    """
    if not isinstance(text, str):
        return ""
    normalized = unicodedata.normalize("NFC", text)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def clean_sanskrit_verse(text: str) -> str:
    """Clean Devanagari verse text while preserving script integrity."""
    text = normalize_unicode(text)
    # Remove trailing verse numbers such as ।।1.1।। or || 2-47 || if present
    text = re.sub(r"[।|]{1,2}\s*[\d०-९.\-]+\s*[।|]{0,2}\s*$", "", text)
    # Normalize ASCII pipe separators to standard Devanagari danda spacing
    text = re.sub(r"\|\|", "॥", text)
    text = re.sub(r"\|", "।", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def devanagari_to_iast(text: str) -> str:
    """Transliterate Devanagari Sanskrit text into lowercase IAST."""
    cleaned = clean_sanskrit_verse(text)
    if not cleaned:
        return ""
    iast = transliterate(cleaned, sanscript.DEVANAGARI, sanscript.IAST)
    iast = iast.replace("।", " ").replace("॥", " ")
    iast = re.sub(r"\s+", " ", iast).strip().lower()
    return iast


def iast_to_ascii(iast_text: str) -> str:
    """Convert IAST text into diacritic-free ASCII Romanization.

    Simulates real-world user queries written without Sanskrit diacritics
    (e.g. 'dharmakṣetre' -> 'dharmakshetre' / 'dharmaksetre').
    """
    if not isinstance(iast_text, str) or not iast_text:
        return ""
    # Replace common phonetic Sanskrit consonants so ASCII queries feel natural
    text = iast_text.lower()
    text = text.replace("ś", "sh").replace("ṣ", "sh").replace("ṛ", "ri").replace("ṝ", "ri")
    # Strip remaining combining diacritical marks via NFD decomposition
    decomposed = unicodedata.normalize("NFD", text)
    ascii_text = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    ascii_text = re.sub(r"[^a-z0-9\s\-']", " ", ascii_text)
    ascii_text = re.sub(r"\s+", " ", ascii_text).strip()
    return ascii_text


def format_for_model(text: str, role: TextRole, model_name: str) -> str:
    """Apply E5 asymmetric prefixes when the target model belongs to the E5 family.

    E5 models require 'query: ' for search queries and 'passage: ' for indexed
    documents; other models such as BGE or GTE should receive raw normalized text.
    """
    clean = normalize_unicode(text)
    lower_name = model_name.lower()
    if "e5" in lower_name:
        prefix = "query: " if role == "query" else "passage: "
        if not clean.startswith(("query: ", "passage: ")):
            return f"{prefix}{clean}"
    return clean
