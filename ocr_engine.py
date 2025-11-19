import easyocr
from langdetect import detect
import os
from deep_translator import GoogleTranslator

LANG_MAP = {
    "en": ["en"],
    "es": ["es", "en"],
    "fr": ["fr", "en"],
    "de": ["de", "en"],
    "it": ["it", "en"],
    "pt": ["pt", "es", "en"],
    "ar": ["ar"],
    "hi": ["hi"],
    "ta": ["ta"],
    "te": ["te"],
    "bn": ["bn"],
    "ur": ["ur"],
    "zh-cn": ["ch_sim"],
    "zh-tw": ["ch_tra"],
}

DEFAULT_LANGS = ["en"]
OCR_READERS = {}

def needs_ocr(text):
    return not text or len(text.strip()) < 80

def detect_language(text):
    try:
        return detect(text)
    except Exception:
        return "en"

def get_reader(langs):
    key = tuple(langs)
    if key not in OCR_READERS:
        OCR_READERS[key] = easyocr.Reader(langs, gpu=False)
    return OCR_READERS[key]

def ocr_page(page, sample_text):
    temp_path = "temp_page.png"
    pix = page.get_pixmap(dpi=300)
    pix.save(temp_path)

    lang = detect_language(sample_text)
    langs = LANG_MAP.get(lang, DEFAULT_LANGS)
    reader = get_reader(langs)

    results = reader.readtext(temp_path, detail=0)
    os.remove(temp_path)
    return "\n".join(results).strip()
