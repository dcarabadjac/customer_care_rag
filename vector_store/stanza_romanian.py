"""Romanian lemma tokens for BM25, without stemming."""

from functools import lru_cache
import os
import re
from pathlib import Path
from threading import Lock
import unicodedata

from unidecode import unidecode
from .romanian import STOP_WORDS, TOKEN

_lock = Lock()
WIFI = re.compile(r'(?<!\w)wi[-\u2010-\u2015\u2212]fi(?!\w)', re.IGNORECASE)
CURRENCY_CODES = frozenset('''AED AFN ALL AMD ANG AOA ARS AUD AWG AZN BAM BBD BDT BGN BHD BIF
BMD BND BOB BOV BRL BSD BTN BWP BYN BZD CAD CDF CHE CHF CHW CLF CLP CNY COP COU CRC CUP CVE
CZK DJF DKK DOP DZD EGP ERN ETB EUR FJD FKP GBP GEL GHS GIP GMD GNF GTQ GYD HKD HNL HTG HUF
IDR ILS INR IQD IRR ISK JMD JOD JPY KES KGS KHR KMF KPW KRW KWD KYD KZT LAK LBP LKR LRD LSL
LYD MAD MDL MGA MKD MMK MNT MOP MRU MUR MVR MWK MXN MXV MYR MZN NAD NGN NIO NOK NPR NZD OMR
PAB PEN PGK PHP PKR PLN PYG QAR RON RSD RUB RWF SAR SBD SCR SDG SEK SGD SHP SLE SOS SRD SSP
STN SVC SYP SZL THB TJS TMT TND TOP TRY TTD TWD TZS UAH UGX USD USN UYI UYU UYW UZS VED VES
VND VUV WST XAF XCD XCG XDR XOF XPF YER ZAR ZMW ZWG'''.split())
_LOWERCASE_CURRENCIES = frozenset('mdl eur usd ron rub uah gbp chf jpy cny'.split())
_PROTECTED = re.compile(r'(?<!\w)(?:wi[-\u2010-\u2015\u2212]fi|[A-Za-z]{3})(?!\w)', re.IGNORECASE)


def stanza_cache_version():
    return 'wifi-currency-v2:' + (os.getenv('STANZA_CACHE_VERSION') or 'ro-v1')


@lru_cache(maxsize=1)
def _pipeline():
    import stanza

    model_dir = os.getenv('STANZA_RESOURCES_DIR', str(Path('parsed/stanza_models').resolve()))
    return stanza.Pipeline('ro', dir=model_dir, processors='tokenize,pos,lemma',
                           download_method=None, use_gpu=False, verbose=False)


@lru_cache(maxsize=512)
def stanza_lemma_text(text):
    text = unicodedata.normalize('NFC', text).translate(str.maketrans('şţŞŢ', 'șțȘȚ'))
    markers = {}
    def protect(match):
        value = match.group()
        if WIFI.fullmatch(value):
            replacement = 'wi-fi'
        elif value in CURRENCY_CODES or (value.islower() and value in _LOWERCASE_CURRENCIES):
            replacement = value.lower()
        else:
            return value
        marker = '9876543210123456789' + str(len(markers))
        while marker in text or marker in markers:
            marker += '9'
        markers[marker] = replacement
        return f' {marker} '
    text = _PROTECTED.sub(protect, text).lower()
    with _lock:
        doc = _pipeline()(text)
    tokens = []
    for sentence in doc.sentences:
        for word in sentence.words:
            original = word.text.lower()
            if original in markers:
                tokens.append(markers[original])
                continue
            if unidecode(original) in STOP_WORDS or word.upos == 'PUNCT':
                continue
            lemma = (word.lemma or original).lower()
            for token in TOKEN.findall(lemma):
                tokens.append(unidecode(token) if token.isascii() or any(c in 'ăâîșț' for c in token) else token)
    return ' '.join(tokens)
