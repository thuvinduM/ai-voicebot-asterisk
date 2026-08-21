"""
Local acknowledgement engine.

Purpose: identify a coarse topic from the user's STT transcript using plain
keyword/regex matching (NO LLM call, NO API call) so main.py can immediately
play a pre-generated "hold on, I'll tell you about X" audio clip while the
real LLM/TTS reply is still being produced. This exists purely to hide
latency — it has zero effect on the actual AI response.

Everything here is pure/local. It does not touch the network.
"""

import re

# ── Topics ────────────────────────────────────────────────────────────────
# Order matters: more specific/compound topics are checked before the
# generic ones they overlap with (e.g. HOME_LOAN before LOAN, CREDIT_CARD
# before CARD) so "home loan" doesn't get caught by the generic LOAN pattern.
TOPICS = (
    "HOME_LOAN",
    "PERSONAL_LOAN",
    "CREDIT_CARD",
    "ACCOUNT",
    "BALANCE",
    "TRANSACTION",
    "CARD",
    "LOAN",
)
DEFAULT_TOPIC = "DEFAULT"

# Sinhala Unicode, English, Singlish and mixed phrasing per topic. Kept as
# simple regex alternations — no NLP libraries, no dependencies.
_PATTERNS: dict[str, re.Pattern] = {
    "HOME_LOAN": re.compile(
        r"home\s*loans?|හෝම්\s*ලෝන්ස?්?|නිවාස\s*ණයක?්?",
        re.IGNORECASE,
    ),
    "PERSONAL_LOAN": re.compile(
        r"personal\s*loans?|පර්සනල්\s*ලෝන්ස?්?|පුද්ගලික\s*ණයක?්?",
        re.IGNORECASE,
    ),
    "CREDIT_CARD": re.compile(
        r"credit\s*cards?|ක්‍රෙඩිට්\s*කාඩ්(?:පත)?",
        re.IGNORECASE,
    ),
    "ACCOUNT": re.compile(
        r"\baccounts?\b|ගිණුම",
        re.IGNORECASE,
    ),
    "BALANCE": re.compile(
        r"\bbalance\b|ශේෂය|බැලන්ස්",
        re.IGNORECASE,
    ),
    "TRANSACTION": re.compile(
        r"transactions?|ගනුදෙනු",
        re.IGNORECASE,
    ),
    "CARD": re.compile(
        r"\bcards?\b|කාඩ්(?:පත)?",
        re.IGNORECASE,
    ),
    "LOAN": re.compile(
        r"\bloans?\b|ණයක?්?",
        re.IGNORECASE,
    ),
}

# Acknowledgement text per (topic, lang) — used both as the filename stem
# for pre-generated audio (see static_audio/acknowledgements/<lang>/) and as
# the one-time startup fallback synthesis text if no static file is found.
ACK_TEXT: dict[str, dict[str, str]] = {
    "HOME_LOAN": {
        "si": "හරි, මම හෝම් ලෝන්ස් ගැන විස්තරයක් කියන්නම්.",
        "en": "Sure, let me tell you about home loans.",
    },
    "PERSONAL_LOAN": {
        "si": "හරි, මම පර්සනල් ලෝන් ගැන විස්තරයක් කියන්නම්.",
        "en": "Sure, let me tell you about personal loans.",
    },
    "CREDIT_CARD": {
        "si": "හරි, මම ක්‍රෙඩිට් කාඩ් ගැන විස්තරයක් කියන්නම්.",
        "en": "Sure, let me tell you about credit cards.",
    },
    "ACCOUNT": {
        "si": "හරි, මම ගිණුම් ගැන විස්තරයක් කියන්නම්.",
        "en": "Sure, let me tell you about your account.",
    },
    "BALANCE": {
        "si": "හරි, මම ශේෂය ගැන බලන්නම්.",
        "en": "Sure, let me check your balance.",
    },
    "TRANSACTION": {
        "si": "හරි, මම ගනුදෙනුව ගැන බලන්නම්.",
        "en": "Sure, let me check that transaction.",
    },
    "CARD": {
        "si": "හරි, මම කාඩ්පත ගැන විස්තරයක් කියන්නම්.",
        "en": "Sure, let me tell you about your card.",
    },
    "LOAN": {
        "si": "හරි, මම ණය ගැන විස්තරයක් කියන්නම්.",
        "en": "Sure, let me tell you about loans.",
    },
    "DEFAULT": {
        "si": "හරි, මම ඒ ගැන බලන්නම්.",
        "en": "Sure, let me look into that.",
    },
}

# Very short acknowledgements/fillers from the user themselves — playing an
# acknowledgement back at "ok" / "yes" would feel wrong, so these are
# excluded from acknowledgement playback (short-input rule).
_SHORT_INPUTS = {
    "හරි", "ඔව්", "හා", "නෑ", "නැහැ",
    "yes", "no", "okay", "ok", "yeah", "sure", "hmm", "mm",
}


def match_topic(transcript: str) -> str:
    """Pure local keyword/regex matching — no LLM, no network call.
    Returns one of TOPICS or DEFAULT_TOPIC."""
    if not transcript:
        return DEFAULT_TOPIC
    for topic in TOPICS:
        if _PATTERNS[topic].search(transcript):
            return topic
    return DEFAULT_TOPIC


def is_short_input(transcript: str) -> bool:
    """True for very short acknowledgement-like utterances ('ok', 'yes',
    'හරි', ...) that shouldn't themselves trigger a spoken acknowledgement."""
    if not transcript:
        return True
    cleaned = transcript.strip().strip(".!?،۔").lower()
    if cleaned in _SHORT_INPUTS:
        return True
    # A single short word/token (covers Sinhala single-word replies too).
    return len(cleaned.split()) <= 1 and len(cleaned) <= 4
