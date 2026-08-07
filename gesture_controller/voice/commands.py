# -*- coding: utf-8 -*-
"""
gesture_controller/voice/commands.py

Voice command dictionary + multi-layer matching (English + Persian).

FIX SUMMARY (see listener.py for the matching half of this fix):
------------------------------------------------------------------
Root cause of "English commands never match": Google STT, when asked
with language=fa-IR, does not fail on English speech — it *transliterates*
it into Persian script (e.g. "next slide" -> "نکس اسلاید", "exit" -> "اگز").
listener.py used to always prefer whichever result contained Persian
characters, so it kept feeding these transliterated strings into the
matcher while the actual correct English text ("next slide") was silently
discarded.

Two changes fix this together:
  1. listener.py no longer blindly trusts the language tag — it tries
     every STT candidate (en-US result AND fa-IR result) against the
     matcher and keeps whichever one actually resolves to a command.
  2. Here in commands.py, we ALSO add a small phonetic-transliteration
     synonym table so that even if only the Persian-script transliteration
     survives (e.g. mic only caught one render), common commands still
     resolve correctly. This is a safety net, not the primary fix.
"""
#authors : fateme, amir shamani
from __future__ import annotations

import re
import difflib
from typing import Optional

# -------------------------------------------------
# CONFIG
# -------------------------------------------------

VOICE_MATCH_THRESHOLD = 0.72

# -------------------------------------------------
# COMMANDS (clean + expanded)
# -------------------------------------------------

VOICE_COMMANDS = {
    "hand_mode": [
        "hand mode", "switch hand", "use hand", "gesture mode", "manual mode", "hand control",
        # Persian
        "حالت دستی", "حالت دست", "دستی", "کنترل دستی",
    ],
    "voice_mode": [
        "voice mode", "switch voice", "speech mode", "voice control",
        # Persian
        "حالت صوتی", "حالت صدا", "صوتی", "کنترل صوتی",
    ],

    "next_slide": [
        "next slide", "next", "nex slide", "nex", "page next", "forward", "go next",
        # Persian
        "بعدی", "اسلاید بعدی", "اسلاید بعد", "صفحه بعد", "صفحه بعدی", "برو بعدی",
    ],
    "prev_slide": [
        "previous slide", "prev slide", "pre slide", "previous", "back", "page back", "go back",
        # Persian
        "قبلی", "اسلاید قبلی", "اسلاید قبل", "صفحه قبل", "صفحه قبلی", "برگرد",
    ],

    "volume_up": [
        "volume up", "louder", "turn up", "increase volume", "sound up",
        # Persian
        "صدا بیشتر", "صدا را زیاد کن", "صدا زیاد", "بلندتر", "صدا بالا",
    ],
    "volume_down": [
        "volume down", "quieter", "turn down", "decrease volume", "sound down",
        # Persian
        "صدا کمتر", "صدا را کم کن", "صدا کم", "آرام تر", "صدا پایین",
    ],

    "screenshot": [
        "screenshot", "take photo", "take a photo", "capture", "screen shot", "snapshot",
        # Persian
        "عکس بگیر", "اسکرین شات", "عکس صفحه", "تصویر بگیر",
    ],

    "play_pause": [
        "play", "pause", "play pause", "pause play", "start stop", "resume", "stop play",
        # Persian
        "پخش", "توقف", "پخش و توقف", "متوقف کن", "ادامه بده",
    ],

    "mute": [
        "mute", "unmute", "silence", "no sound",
        # Persian
        "سکوت", "بی صدا", "صدا را قطع کن", "بی صدا کن", "صدا قطع",
    ],

    # NOTE: "mouse_mode" below also lists bare "up"/"down" via scroll_*.
    # Kept as in the original — not touched by this fix.
    "scroll_up": [
        "scroll up", "page up", "go up", "move up", "up",
        # Persian
        "اسکرول بالا", "برو بالا", "صفحه را بالا ببر",
    ],
    "scroll_down": [
        "scroll down", "page down", "go down", "move down", "down",
        # Persian
        "اسکرول پایین", "برو پایین", "صفحه را پایین ببر",
    ],

    "mouse_mode": [
        "mouse mode", "cursor mode", "pointer mode",
        # Persian
        "حالت ماوس", "ماوس", "نشانگر",
    ],
    # FIX: removed the duplicate "hand mode" entry that was also listed
    # under mouse_mode in the original dict — it caused "hand mode" to
    # randomly resolve to either hand_mode or mouse_mode depending on
    # dict iteration order. "hand mode" now belongs ONLY to hand_mode.

    "exit": [
        "exit", "quit", "close", "stop", "shutdown", "bye",
        # Persian
        "خروج", "بستن", "تمام", "پایان", "ببند",
    ],
}

# -------------------------------------------------
# SYNONYMS — plain text fixes (typos / shortenings)
# -------------------------------------------------

SYNONYMS = {
    "nex": "next",
    "nexs": "next",
    "pre": "prev",
    "prevs": "prev",
    "hand mod": "hand mode",
    "voice mod": "voice mode",
    "page up": "scroll up",
    "page down": "scroll down",
    "take photo": "screenshot",
    "take a photo": "screenshot",
}

# -------------------------------------------------
# PERSIAN-SCRIPT TRANSLITERATION SYNONYMS
# -------------------------------------------------
# Google's fa-IR recognizer transliterates English speech into Persian
# script rather than rejecting it. These map the most common renderings
# back to their English command phrase BEFORE normal matching runs.
# Add more entries here as you observe new transliterations in the logs
# (look for "[Voice] heard: '<persian text>'  lang=fa" followed by
# "matched=None" for an English command you actually said).
PERSIAN_TRANSLITERATIONS = {
    "نکس اسلاید":   "next slide",
    "نکست اسلاید":  "next slide",
    "نکس":          "next",
    "نکست":         "next",
    "پریویس اسلاید": "previous slide",
    "پریویس اسلا":   "previous slide",
    "پرویس اسلاید":  "previous slide",
    "پریویس":        "previous",
    "پیج آپ":        "page up",
    "پیج دان":       "page down",
    "پیج داون":      "page down",
    "پیج دا":        "page down",
    "هند مود":       "hand mode",
    "هند مد":        "hand mode",
    "وویس مود":      "voice mode",
    "وویس مد":       "voice mode",
    "اسکرین شات":    "screenshot",
    "اسکرین‌شات":    "screenshot",
    "اگز":           "exit",
    "اگزیت":         "exit",
    "کوییت":         "quit",
    "ولوم آپ":       "volume up",
    "ولوم دان":      "volume down",
    "ولوم داون":     "volume down",
    "ماوس مود":      "mouse mode",
    "ماوس مد":       "mouse mode",
    "میوت":          "mute",
    "پلی":           "play",
    "پاز":           "pause",
}


# -------------------------------------------------
# NORMALIZE
# -------------------------------------------------

def normalize(text: str) -> str:
    text = text.lower().strip()
    # FIX: unify Arabic-script variants that Google STT sometimes returns
    # instead of standard Persian characters (otherwise "بعدي" != "بعدی"
    # and a perfectly valid Persian command silently fails to match).
    text = (
        text
        .replace("ي", "ی")   # Arabic yeh -> Persian yeh
        .replace("ك", "ک")   # Arabic kaf -> Persian kaf
        .replace("ة", "ه")   # Arabic teh marbuta -> heh
        .replace("ۀ", "ه")
        .replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
        .replace("ؤ", "و")
        .replace("ئ", "ی")
        .replace("\u200c", " ")   # zero-width non-joiner -> space
    )
    text = re.sub(r"[^\w\s\u0600-\u06ff]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def apply_transliteration(text: str) -> str:
    """
    Replace a known Persian-script transliteration of an English command
    with its English equivalent. Checked BEFORE normalize() lowercases /
    strips, since Persian text has no case but we still want exact lookups
    against the dict keys (which include Persian characters as-is).
    """
    stripped = text.strip()
    if stripped in PERSIAN_TRANSLITERATIONS:
        return PERSIAN_TRANSLITERATIONS[stripped]
    # Also try substring replacement for cases with extra filler words
    for fa_phrase, en_phrase in PERSIAN_TRANSLITERATIONS.items():
        if fa_phrase in stripped:
            stripped = stripped.replace(fa_phrase, en_phrase)
    return stripped


def apply_synonyms(text: str) -> str:
    for k, v in SYNONYMS.items():
        if k in text:
            text = text.replace(k, v)
    return text


# -------------------------------------------------
# CORE MATCHER (robust version)
# -------------------------------------------------

def match_voice_command(text: str, lang: str = "en") -> Optional[str]:
    """
    Language-agnostic matcher:
    - does NOT rely heavily on lang
    - works for broken English + Persian transliteration of English speech
    """

    # FIX: run transliteration mapping BEFORE normalize(), since the
    # Persian-script lookup table uses the raw (un-lowercased) text as keys.
    text = apply_transliteration(text)

    text = normalize(text)
    text = apply_synonyms(text)

    if not text:
        return None

    best_action = None
    best_score = 0.0

    words = set(text.split())

    for action, phrases in VOICE_COMMANDS.items():

        for phrase in phrases:
            phrase = normalize(phrase)

            phrase_words = set(phrase.split())

            # ---------------------------
            # 1. EXACT MATCH
            # ---------------------------
            if phrase == text:
                return action

            # ---------------------------
            # 2. TOKEN MATCH (MOST IMPORTANT)
            # ---------------------------
            # FIX: when the dictionary phrase is a single word (e.g. "ببند",
            # "stop", "back"), a 100% token-overlap can trigger just because
            # that one word appears anywhere in a longer, unrelated sentence
            # ("صدا رو ببند" -> wrongly matched "exit" because "ببند" is in
            # the exit list). Single-word phrases are only allowed to match
            # via overlap if the heard text is ALSO essentially that single
            # word (at most one extra token), not an arbitrary sentence.
            overlap = len(words & phrase_words) / max(len(phrase_words), 1)

            single_word_phrase = len(phrase_words) == 1
            heard_len_ok = len(words) <= 2  # heard text is short too

            if overlap >= 0.75 and (not single_word_phrase or heard_len_ok):
                return action

            # ---------------------------
            # 3. SUBSTRING MATCH
            # ---------------------------
            # FIX: same issue as above — "phrase in text" lets a short
            # single-word phrase match inside an arbitrarily long, unrelated
            # sentence. Restrict substring matching for single-word phrases
            # to short heard text too.
            if phrase in text and (not single_word_phrase or heard_len_ok):
                return action
            if text in phrase:
                return action

            # ---------------------------
            # 4. FUZZY MATCH (SAFE)
            # ---------------------------
            score = difflib.SequenceMatcher(None, phrase, text).ratio()

            if score > best_score and score >= VOICE_MATCH_THRESHOLD:
                best_score = score
                best_action = action

    return best_action