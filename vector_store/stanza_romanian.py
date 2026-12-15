"""Romanian lemma tokens for BM25, without stemming."""

from functools import lru_cache
import os
from pathlib import Path
from threading import Lock
import unicodedata

from unidecode import unidecode
from .romanian import STOP_WORDS, TOKEN

_lock = Lock()


@lru_cache(maxsize=1)
def _pipeline():
    import stanza

    model_dir = os.getenv('STANZA_RESOURCES_DIR', str(Path('parsed/stanza_models').resolve()))
    return stanza.Pipeline('ro', dir=model_dir, processors='tokenize,pos,lemma',
                           download_method=None, use_gpu=False, verbose=False)


@lru_cache(maxsize=512)
def stanza_lemma_text(text):
    text = unicodedata.normalize('NFC', text.lower()).translate(str.maketrans('şţ', 'șț'))
    with _lock:
        doc = _pipeline()(text)
    tokens = []
    for sentence in doc.sentences:
        for word in sentence.words:
            original = word.text.lower()
            if unidecode(original) in STOP_WORDS or word.upos == 'PUNCT':
                continue
            lemma = (word.lemma or original).lower()
            for token in TOKEN.findall(lemma):
                tokens.append(unidecode(token) if token.isascii() or any(c in 'ăâîșț' for c in token) else token)
    return ' '.join(tokens)
