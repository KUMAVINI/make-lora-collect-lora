"""Language for the UI and its training subprocess."""

import json
import os
from pathlib import Path

LANGS = {"ko": "한국어", "en": "English", "zh": "简体中文", "ja": "日本語"}
MESSAGES = json.loads(Path(__file__).with_name("translations.json").read_text("utf8"))
language = "ko"


def select(code):
    global language
    language = code if code in LANGS else "ko"


def tr(key, *args):
    return MESSAGES[key][list(LANGS).index(language)].format(*args)


select(os.getenv("MLCL_LANG"))
