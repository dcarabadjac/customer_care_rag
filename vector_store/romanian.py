"""Romanian BM25 normalization shared by documents and queries."""

import re
import unicodedata

from simplemma import lemmatize
from unidecode import unidecode

STOP_WORDS = frozenset("""
    si sau ori iar dar ci in la cu de pe din prin spre intre dupa pentru
    un o unui unei unor al a ai ale cel cea cei cele este sunt era erau
    am are avem aveti au eu tu el ea noi voi ei ele imi iti isi mi ti ne va se
    care ce cine cum unde cand
""".split())
TOKEN = re.compile(r"\d+(?:[.,]\d+)+|[^\W_]+", re.UNICODE)


def normalize_ro_for_bm25(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text.lower()).translate(str.maketrans("şţ", "șț"))
    result = []
    for token in TOKEN.findall(text):
        if unidecode(token) in STOP_WORDS:
            continue
        if token.isalpha() and all('a' <= c <= 'z' or c in 'ăâîșț' for c in token):
            token = lemmatize(token, lang="ro")
        result.append(unidecode(token) if token.isascii() or any(c in 'ăâîșț' for c in token) else token)
    return result


def normalized_ro_text(text: str) -> str:
    return " ".join(normalize_ro_for_bm25(text))
