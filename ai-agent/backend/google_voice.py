"""
Google Cloud voice layer: Speech-to-Text (Chirp 2, V2 API, both languages)
+ Text-to-Speech (English only — see below).

This module is intentionally the ONLY place that talks to Google Cloud.
main.py imports google_transcribe() (STT, both languages) and
google_tts_bytes() (TTS, English only) from here. Sinhala TTS goes through
gemini_voice.py instead, because Google Cloud TTS has no Sinhala voice.
main.py's tts_bytes() is what routes between the two — see there. The
OpenAI LLM is untouched and lives entirely in main.py.

English TTS specifically is pinned to WaveNet via GOOGLE_TTS_VOICE_EN in
.env (not left to auto-select) — see the comment on that var. Auto-select
would otherwise pick a pricier tier and erase the point of routing English
away from Gemini in the first place.

Config is env-driven (see .env.example). Nothing here hardcodes a region,
model, or voice name that isn't overridable.
"""

import asyncio
import logging
import os
import time

from google.api_core import exceptions as gexc
from google.cloud import texttospeech
from google.cloud.speech_v2 import SpeechClient
from google.cloud.speech_v2.types import cloud_speech

logger = logging.getLogger("voicebot.google_voice")

# ── Config (all overridable via .env — see .env.example) ────────────────────
GOOGLE_CLOUD_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "")
GOOGLE_CLOUD_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "asia-southeast1")
GOOGLE_STT_MODEL = os.getenv("GOOGLE_STT_MODEL", "chirp_2")

# Comma-separated. Passing both lets Chirp 2 auto-identify which language
# the caller is speaking on a given turn, same as the old Whisper behaviour.
GOOGLE_STT_LANGUAGES = [
    lang.strip()
    for lang in os.getenv("GOOGLE_STT_LANGUAGES", "si-LK,en-US").split(",")
    if lang.strip()
]

GOOGLE_TTS_LANGUAGE = os.getenv("GOOGLE_TTS_LANGUAGE", "si-LK")
GOOGLE_TTS_LANGUAGE_EN = os.getenv("GOOGLE_TTS_LANGUAGE_EN", "en-US")

# Leave blank to auto-select the best available voice for that language at
# startup (highest quality tier Google currently offers for it). Set to pin
# a specific voice, e.g. GOOGLE_TTS_VOICE=si-LK-Standard-B
GOOGLE_TTS_VOICE = os.getenv("GOOGLE_TTS_VOICE", "").strip()
GOOGLE_TTS_VOICE_EN = os.getenv("GOOGLE_TTS_VOICE_EN", "").strip()

# Preference order when auto-selecting. Chirp3-HD does not currently cover
# Sinhala, but this list is checked live against what Google actually
# returns for the language, not assumed.
_VOICE_TIER_PRIORITY = ("Chirp3-HD", "Neural2", "Wavenet", "Standard")


class VoiceServiceError(Exception):
    """Raised on any Google STT/TTS failure. Caller shows a safe fallback."""


# ── Client init ──────────────────────────────────────────────────────────────
# Credentials come from GOOGLE_APPLICATION_CREDENTIALS (service account JSON
# path) via Application Default Credentials — never hardcoded, never sent to
# the frontend. If this fails, we don't crash the whole app; STT/TTS calls
# will raise VoiceServiceError and the endpoint returns a safe fallback.

_speech_client: SpeechClient | None = None
_tts_client: texttospeech.TextToSpeechClient | None = None
_init_error: str | None = None

try:
    _speech_client_options = None
    if GOOGLE_CLOUD_LOCATION != "global":
        from google.api_core.client_options import ClientOptions
        _speech_client_options = ClientOptions(
            api_endpoint=f"{GOOGLE_CLOUD_LOCATION}-speech.googleapis.com"
        )
    _speech_client = SpeechClient(client_options=_speech_client_options)
    _tts_client = texttospeech.TextToSpeechClient()
except Exception as e:  # noqa: BLE001 - startup guard, never crash import
    _init_error = str(e)
    logger.error("[VOICE][INIT] Google Cloud client init failed: %s", e)

_RECOGNIZER_PATH = (
    f"projects/{GOOGLE_CLOUD_PROJECT}/locations/{GOOGLE_CLOUD_LOCATION}/recognizers/_"
)

# Cache of auto-selected voice names, keyed by language code, so we only
# call list_voices() once per language instead of on every request.
_voice_cache: dict[str, str] = {}


def _require_clients():
    if _speech_client is None or _tts_client is None:
        raise VoiceServiceError(f"google_clients_unavailable: {_init_error}")
    if not GOOGLE_CLOUD_PROJECT:
        raise VoiceServiceError("GOOGLE_CLOUD_PROJECT is not set")


# ── STT ──────────────────────────────────────────────────────────────────────

def _recognize_sync(audio_bytes: bytes) -> cloud_speech.RecognizeResponse:
    config = cloud_speech.RecognitionConfig(
        auto_decoding_config=cloud_speech.AutoDetectDecodingConfig(),
        language_codes=GOOGLE_STT_LANGUAGES,
        model=GOOGLE_STT_MODEL,
        features=cloud_speech.RecognitionFeatures(
            enable_automatic_punctuation=True,
        ),
    )
    request = cloud_speech.RecognizeRequest(
        recognizer=_RECOGNIZER_PATH,
        config=config,
        content=audio_bytes,
    )
    return _speech_client.recognize(request=request, timeout=30)


async def google_transcribe(file_path: str) -> str:
    """Transcribe an audio file (any of the AutoDetectDecodingConfig-
    supported containers, including the browser's webm/opus) using Google
    Chirp 2. Returns '' on empty/unintelligible audio, raises
    VoiceServiceError on a genuine API failure."""
    _require_clients()

    with open(file_path, "rb") as f:
        audio_bytes = f.read()

    if not audio_bytes:
        return ""

    t0 = time.perf_counter()
    try:
        response = await asyncio.to_thread(_recognize_sync, audio_bytes)
    except gexc.GoogleAPICallError as e:
        logger.error("[VOICE][STT] provider=google error=%s message=%s", type(e).__name__, e)
        raise VoiceServiceError("stt_failed") from e
    except Exception as e:  # noqa: BLE001
        logger.error("[VOICE][STT] provider=google error=unexpected:%s", e)
        raise VoiceServiceError("stt_failed") from e

    latency_ms = (time.perf_counter() - t0) * 1000
    transcript = " ".join(
        result.alternatives[0].transcript
        for result in response.results
        if result.alternatives
    ).strip()

    logger.info(
        "[VOICE][STT] provider=google languages=%s model=%s latency=%dms chars=%d",
        ",".join(GOOGLE_STT_LANGUAGES), GOOGLE_STT_MODEL, latency_ms, len(transcript),
    )
    return transcript


# ── TTS ──────────────────────────────────────────────────────────────────────

def _list_voice_names_sync(language_code: str) -> list[str]:
    resp = _tts_client.list_voices(language_code=language_code)
    return [v.name for v in resp.voices]


def _autoselect_voice(language_code: str) -> str:
    if language_code in _voice_cache:
        return _voice_cache[language_code]

    names = _list_voice_names_sync(language_code)
    if not names:
        raise VoiceServiceError(f"no_tts_voices_for_language:{language_code}")

    chosen = None
    for tier in _VOICE_TIER_PRIORITY:
        for name in names:
            if tier in name:
                chosen = name
                break
        if chosen:
            break
    if not chosen:
        chosen = sorted(names)[0]  # fall back to whatever exists

    _voice_cache[language_code] = chosen
    logger.info(
        "[VOICE][TTS] provider=google auto-selected voice=%s for language=%s "
        "(available: %s)",
        chosen, language_code, ", ".join(sorted(names)),
    )
    return chosen


def _resolve_voice(lang: str) -> tuple[str, str]:
    """Returns (language_code, voice_name) for our internal 'si'/'en' tags."""
    if lang == "si":
        language_code = GOOGLE_TTS_LANGUAGE
        voice_name = GOOGLE_TTS_VOICE or _autoselect_voice(language_code)
    else:
        language_code = GOOGLE_TTS_LANGUAGE_EN
        voice_name = GOOGLE_TTS_VOICE_EN or _autoselect_voice(language_code)
    return language_code, voice_name


def _synthesize_sync(text: str, language_code: str, voice_name: str) -> bytes:
    synth_input = texttospeech.SynthesisInput(text=text)
    voice = texttospeech.VoiceSelectionParams(
        language_code=language_code, name=voice_name,
    )
    # MP3 output kept on purpose: the existing frontend queues audio as
    # "audio/mpeg" blobs (see frontend/app.js enqueueAudioB64) — this way
    # zero frontend changes are needed.
    audio_config = texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.MP3,
    )
    response = _tts_client.synthesize_speech(
        input=synth_input, voice=voice, audio_config=audio_config, timeout=30,
    )
    return response.audio_content


async def google_tts_bytes(text: str, lang: str = "si") -> bytes:
    """Synthesize `text` (lang is our internal 'si' or 'en' tag) to MP3 bytes
    using Google Cloud TTS. Raises VoiceServiceError on failure."""
    _require_clients()

    try:
        language_code, voice_name = await asyncio.to_thread(_resolve_voice, lang)
    except gexc.GoogleAPICallError as e:
        logger.error("[VOICE][TTS] provider=google voice-lookup error=%s", type(e).__name__)
        raise VoiceServiceError("tts_voice_lookup_failed") from e

    t0 = time.perf_counter()
    try:
        audio = await asyncio.to_thread(_synthesize_sync, text, language_code, voice_name)
    except gexc.GoogleAPICallError as e:
        logger.error("[VOICE][TTS] provider=google error=%s", type(e).__name__)
        raise VoiceServiceError("tts_failed") from e
    except Exception as e:  # noqa: BLE001
        logger.error("[VOICE][TTS] provider=google error=unexpected:%s", e)
        raise VoiceServiceError("tts_failed") from e

    latency_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        "[VOICE][TTS] provider=google language=%s voice=%s latency=%dms chars=%d",
        language_code, voice_name, latency_ms, len(text),
    )
    return audio