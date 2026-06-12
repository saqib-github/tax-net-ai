"""
urdu_text.py
Shared Urdu ⇄ Latin language resource for the Tax Net pipeline.

Two consumers:
  • generate_data.py  — renders a subset of names/addresses in Urdu script
                        (simulating old paper-based government records).
  • entity_resolution.py — transliterates Urdu back to Latin BEFORE fuzzy
                        matching, so mixed-script records still link.

This is a gazetteer (a public language dictionary), not ground truth:
the resolver never sees which person a record belongs to.
"""

import re

# ── Name gazetteer: Latin → Urdu script ──────────────────────────────────────

FIRST_NAMES_URDU = {
    "Ahmed": "احمد",   "Ali": "علی",       "Imran": "عمران",   "Tariq": "طارق",
    "Usman": "عثمان",  "Bilal": "بلال",    "Hassan": "حسن",    "Zubair": "زبیر",
    "Kamran": "کامران", "Adeel": "عدیل",   "Fahad": "فہد",     "Asad": "اسد",
    "Junaid": "جنید",  "Omer": "عمر",      "Hamid": "حامد",    "Shahid": "شاہد",
    "Fatima": "فاطمہ", "Zainab": "زینب",   "Ayesha": "عائشہ",  "Sana": "ثنا",
    "Hina": "حنا",     "Rabia": "رابعہ",   "Nadia": "نادیہ",   "Amna": "آمنہ",
    "Sumera": "سمیرا", "Saima": "صائمہ",   "Shazia": "شازیہ",  "Bushra": "بشریٰ",
    "Maryam": "مریم",  "Iqra": "اقرا",     "Waseem": "وسیم",   "Naveed": "نوید",
    "Salman": "سلمان", "Faisal": "فیصل",   "Rizwan": "رضوان",  "Noman": "نعمان",
    "Arslan": "ارسلان", "Shoaib": "شعیب",
}

LAST_NAMES_URDU = {
    "Khan": "خان",      "Malik": "ملک",     "Sheikh": "شیخ",    "Butt": "بٹ",
    "Chaudhry": "چوہدری", "Qureshi": "قریشی", "Mirza": "مرزا",   "Baig": "بیگ",
    "Siddiqui": "صدیقی", "Ansari": "انصاری", "Rizvi": "رضوی",   "Shah": "شاہ",
    "Abbasi": "عباسی",  "Awan": "اعوان",    "Gillani": "گیلانی", "Hashmi": "ہاشمی",
    "Lodhi": "لودھی",   "Niazi": "نیازی",   "Bhatti": "بھٹی",   "Raza": "رضا",
    "Alvi": "علوی",     "Zafar": "ظفر",     "Gondal": "گوندل",  "Tarar": "تارڑ",
    "Kasuri": "قصوری",  "Leghari": "لغاری", "Baloch": "بلوچ",   "Afridi": "آفریدی",
}

# Structural words that appear in addresses on paper records
ADDRESS_WORDS_URDU = {
    "House": "مکان",
    "Street": "گلی",
    "Number": "نمبر",
    "Town": "ٹاؤن",
}

# Honorific prefixes clerks often add — pure noise for matching purposes.
# The resolver strips these after transliteration (the classic fix for
# ultra-common tokens like "Muhammad" in Pakistani name matching).
HONORIFICS_URDU = {
    "Haji": "حاجی",
    "Syed": "سید",
    "Mian": "میاں",
}
HONORIFIC_STOPWORDS = {
    "haji", "syed", "mian", "muhammad", "mohammad", "mohd",
}

# ── Reverse lookup: Urdu token → lowercase Latin ─────────────────────────────

URDU_TO_LATIN: dict = {}
for _latin, _urdu in {**FIRST_NAMES_URDU, **LAST_NAMES_URDU,
                      **ADDRESS_WORDS_URDU, **HONORIFICS_URDU}.items():
    URDU_TO_LATIN[_urdu] = _latin.lower()

# Character-level fallback (rough romanization) for tokens outside the
# gazetteer — guarantees the resolver never emits an empty string.
_CHAR_FALLBACK = {
    "ا": "a", "آ": "a", "ب": "b", "پ": "p", "ت": "t", "ٹ": "t", "ث": "s",
    "ج": "j", "چ": "ch", "ح": "h", "خ": "kh", "د": "d", "ڈ": "d", "ذ": "z",
    "ر": "r", "ڑ": "r", "ز": "z", "ژ": "zh", "س": "s", "ش": "sh", "ص": "s",
    "ض": "z", "ط": "t", "ظ": "z", "ع": "a", "غ": "gh", "ف": "f", "ق": "q",
    "ک": "k", "گ": "g", "ل": "l", "م": "m", "ن": "n", "ں": "n", "و": "o",
    "ہ": "h", "ھ": "h", "ء": "", "ی": "i", "ے": "e", "ئ": "i", "ٰ": "a",
    "ؤ": "o", "ۂ": "h",
}

_URDU_RANGE = re.compile(r"[؀-ۿݐ-ݿ]")
# Urdu punctuation → ASCII space (، = comma, ۔ = full stop, ؟ = question)
_URDU_PUNCT = str.maketrans({"،": " ", "۔": " ", "؟": " "})


def contains_urdu(text: str) -> bool:
    """True when the string holds at least one Arabic-script character."""
    return bool(_URDU_RANGE.search(str(text)))


def _romanize_token(token: str) -> str:
    """Gazetteer lookup first; per-character fallback otherwise."""
    if token in URDU_TO_LATIN:
        return URDU_TO_LATIN[token]
    return "".join(_CHAR_FALLBACK.get(ch, ch) for ch in token)


def transliterate(text: str) -> str:
    """
    Convert mixed Urdu/English text to plain Latin.
    Latin tokens pass through untouched; Urdu tokens are romanized.

      "احمد خان"            → "ahmed khan"
      "Ahmed خان"           → "Ahmed khan"
      "مکان 42، گلی 7, DHA" → "house 42 street 7, DHA"
    """
    if not isinstance(text, str) or not text:
        return "" if text is None else str(text)
    text = text.translate(_URDU_PUNCT)
    out = []
    for token in text.split():
        out.append(_romanize_token(token) if contains_urdu(token) else token)
    return " ".join(out)
