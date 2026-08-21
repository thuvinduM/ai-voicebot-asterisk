"""
Gemini native TTS layer — used for Sinhala only.

google_voice.py's STT (Chirp 2) is UNCHANGED and still handles si-LK
speech recognition fine. This file provides TTS for Sinhala specifically,
because Google Cloud Text-to-Speech (texttospeech.googleapis.com) has no
Sinhala voice at all. Gemini's TTS (a separate product, generativelanguage
API / google-genai SDK) officially supports Sinhala ("si").

English TTS uses google_voice.py's Google Cloud TTS instead (WaveNet,
~4x cheaper per character than Gemini) — see main.py's tts_bytes(), which
routes by language: en -> google_voice.google_tts_bytes (MP3),
si -> this file's google_tts_bytes (WAV). google_transcribe (STT, both
languages) still comes from google_voice.py.

Model + reliability strategy (as of Aug 2026):
- Primary model is gemini-3.1-flash-tts-preview — better multilingual
  accuracy and native pronunciation than 2.5, see the explicit
  pronunciation instruction baked into the prompt below.
- BUT: as a free-tier preview model it has been observed with wildly
  variable latency in production (6s-45s for <100 chars of text — see
  logs from Aug 18), almost certainly server-side queuing/deprioritization
  rather than anything in this code. That's unacceptable dead-air on a
  live phone call.
- So: each attempt against the primary model is wrapped in a hard timeout
  (GEMINI_TTS_TIMEOUT_S). If it times out or errors, we fall back to
  gemini-2.5-flash-preview-tts (GEMINI_TTS_FALLBACK_MODEL), which has
  historically been faster/steadier, for that single request only. Every
  other request still tries 3.1 first — we don't "stick" to the fallback,
  since the slowness has been observed to be intermittent, not constant.
- Generation itself uses the streaming API (generate_content_stream)
  rather than a single blocking call. This doesn't necessarily lower
  total wall-clock time, but it means we start receiving audio chunks
  as soon as the model produces them instead of waiting for one giant
  response object, which in practice shaves meaningful time off slow
  calls and gives us a natural point to detect a stalled stream early.

Auth: needs GEMINI_API_KEY in .env (from https://aistudio.google.com/apikey).
This is separate from GOOGLE_APPLICATION_CREDENTIALS / GOOGLE_CLOUD_PROJECT,
which are still used for Chirp 2 STT.

Gemini TTS returns raw PCM (16-bit, mono, 24kHz) — not MP3. We wrap it in a
WAV header here so the browser can actually decode it. The frontend's blob
type must be "audio/wav" to match (see frontend/app.js enqueueAudioB64).
"""

import asyncio
import io
import logging
import os
import struct
import time

from google import genai
from google.genai import types as genai_types

logger = logging.getLogger("voicebot.gemini_voice")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

# Primary model: better accuracy/native pronunciation, but preview-tier
# latency has been unpredictable in production (see module docstring).
GEMINI_TTS_MODEL = os.getenv("GEMINI_TTS_MODEL", "gemini-3.1-flash-tts-preview")

# Fallback model: used only for a single request when the primary model
# times out or errors. Kept as the older, more latency-stable preview.
GEMINI_TTS_FALLBACK_MODEL = os.getenv(
    "GEMINI_TTS_FALLBACK_MODEL", "gemini-2.5-flash-preview-tts"
)

# Hard per-attempt timeout. This is a live phone call — anything beyond a
# few seconds is already a bad user experience, so this is intentionally
# tight rather than "generous." Tune via .env if your traffic pattern
# differs. Each model (primary, then fallback) gets its own timeout window.
GEMINI_TTS_TIMEOUT_S = float(os.getenv("GEMINI_TTS_TIMEOUT_S", "8.0"))

# Transient-error retry *within the same model* (429 quota blips, 503
# "high demand") before falling back to the other model. Kept small on
# purpose — see google_tts_bytes() below. Set to 0 to skip straight to
# fallback on any failure.
GEMINI_TTS_MAX_RETRIES = int(os.getenv("GEMINI_TTS_MAX_RETRIES", "0"))
GEMINI_TTS_RETRY_DELAY_S = float(os.getenv("GEMINI_TTS_RETRY_DELAY_S", "1.0"))

# Pick any voice from the 30 prebuilt Gemini voices. Override per-language
# via .env if you want a different voice for Sinhala vs English.
GEMINI_TTS_VOICE_SI = os.getenv("GEMINI_TTS_VOICE_SI", "Kore")
GEMINI_TTS_VOICE_EN = os.getenv("GEMINI_TTS_VOICE_EN", "Kore")

# Human-readable language name used in the prompt (below) so the model
# gets an explicit, unambiguous pronunciation target instead of guessing
# from the raw text alone. Extend this map if more languages are added.
_LANG_NAMES = {
    "si": "Sinhala (Sri Lankan Sinhala, native pronunciation)",
    "en": "English",
}

# Explicit delivery/style instruction folded into every prompt. Gemini TTS
# follows tone instructions in the prompt text more than the voice preset
# alone — picking a "calmer" voice name (e.g. Kore) without this still came
# out sounding upbeat/animated on Sinhala banking replies, so the fix is
# spelling out the delivery directly. Override via .env if a different
# tone fits your use case better (e.g. more energetic for a retail bot).
GEMINI_TTS_STYLE = os.getenv(
    "GEMINI_TTS_STYLE",
    "Speak in a calm, even, professional tone, like an experienced bank "
    "agent handling a routine call — not cheerful, not excited, not "
    "playful. Speak the whole thing as one continuous, natural utterance, "
    "the way a person talks — words flowing together within each "
    "sentence, no unnatural pause or gap between individual words, no "
    "robotic word-by-word cadence. Minimal pitch variation, no "
    "exaggerated emphasis on any word.",
).strip()

# PCM format Gemini TTS returns (fixed, per Google's docs)
_PCM_CHANNELS = 1
_PCM_RATE = 24000
_PCM_SAMPLE_WIDTH = 2  # bytes (16-bit)


class VoiceServiceError(Exception):
    """Raised on any Gemini TTS failure. Caller shows a safe fallback."""


_client: genai.Client | None = None
_init_error: str | None = None

try:
    if GEMINI_API_KEY:
        _client = genai.Client(api_key=GEMINI_API_KEY)
    else:
        _init_error = "GEMINI_API_KEY is not set"
except Exception as e:  # noqa: BLE001 - startup guard, never crash import
    _init_error = str(e)
    logger.error("[VOICE][INIT] Gemini client init failed: %s", e)


def _require_client():
    if _client is None:
        raise VoiceServiceError(f"gemini_client_unavailable: {_init_error}")


def _pcm_to_wav_bytes(pcm: bytes) -> bytes:
    """Wrap raw PCM in a minimal WAV header so browsers can decode it."""
    buf = io.BytesIO()
    byte_rate = _PCM_RATE * _PCM_CHANNELS * _PCM_SAMPLE_WIDTH
    block_align = _PCM_CHANNELS * _PCM_SAMPLE_WIDTH
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + len(pcm)))
    buf.write(b"WAVE")
    buf.write(b"fmt ")
    buf.write(struct.pack("<IHHIIHH", 16, 1, _PCM_CHANNELS, _PCM_RATE,
                           byte_rate, block_align, _PCM_SAMPLE_WIDTH * 8))
    buf.write(b"data")
    buf.write(struct.pack("<I", len(pcm)))
    buf.write(pcm)
    return buf.getvalue()


def _build_prompt(text: str, lang: str) -> str:
    # Gemini TTS has a classifier that decides whether input text is "a
    # transcript to read aloud" vs "an instruction to respond to." Short or
    # ambiguous text (e.g. bare filler phrases, or an apology sentence that
    # reads like a request) can get misclassified, causing the model to
    # either reply in text (400 INVALID_ARGUMENT) or return no audio at all.
    # An explicit preamble + delimiter fixes this per Google's own guidance.
    #
    # We also name the target language explicitly (rather than letting the
    # model infer it purely from script) because accuracy and native-accent
    # pronunciation improve noticeably when the language is stated up
    # front — this matters most for Sinhala, where loanwords / mixed
    # script can otherwise get an anglicized read.
    lang_name = _LANG_NAMES.get(lang, lang)
    return (
        f"TTS the following transcript exactly as written. The transcript "
        f"is in {lang_name} — pronounce it the way a native {lang_name} "
        f"speaker would, with natural, accurate pronunciation. "
        f"{GEMINI_TTS_STYLE} "
        f"Do not respond to it, answer it, or add any words of "
        f"your own — only speak the exact text between the "
        f"markers.\n<transcript>\n" + text + "\n</transcript>"
    )


def _synthesize_stream_sync(model: str, prompt: str, voice_name: str) -> bytes:
    """Blocking call — runs in a worker thread via asyncio.to_thread.

    Uses generate_content_stream instead of a single generate_content call
    so we start receiving PCM chunks as soon as the model produces them,
    rather than waiting for one large response object to fully assemble
    server-side. Chunks are concatenated in order into the final PCM blob.
    """
    config = genai_types.GenerateContentConfig(
        response_modalities=["AUDIO"],
        speech_config=genai_types.SpeechConfig(
            voice_config=genai_types.VoiceConfig(
                prebuilt_voice_config=genai_types.PrebuiltVoiceConfig(
                    voice_name=voice_name,
                )
            )
        ),
    )

    pcm_chunks: list[bytes] = []
    last_finish_reason = None
    saw_text_instead_of_audio: str | None = None

    for chunk in _client.models.generate_content_stream(
        model=model, contents=prompt, config=config,
    ):
        candidates = getattr(chunk, "candidates", None) or []
        if not candidates:
            continue
        candidate = candidates[0]
        last_finish_reason = getattr(candidate, "finish_reason", last_finish_reason)
        content = getattr(candidate, "content", None)
        if content is None or not content.parts:
            continue
        for part in content.parts:
            inline_data = getattr(part, "inline_data", None)
            if inline_data is not None and inline_data.data:
                pcm_chunks.append(inline_data.data)
            else:
                text = getattr(part, "text", None)
                if text:
                    saw_text_instead_of_audio = text

    if not pcm_chunks:
        if saw_text_instead_of_audio is not None:
            # Model returned text instead of audio (classifier misfire) —
            # surface what it said so this is debuggable instead of an
            # opaque crash.
            raise VoiceServiceError(
                f"gemini_returned_text_not_audio:{saw_text_instead_of_audio!r}"
            )
        raise VoiceServiceError(f"gemini_empty_response:finish_reason={last_finish_reason}")

    return b"".join(pcm_chunks)


async def _synthesize_with_timeout(model: str, prompt: str, voice_name: str,
                                    timeout_s: float) -> bytes:
    return await asyncio.wait_for(
        asyncio.to_thread(_synthesize_stream_sync, model, prompt, voice_name),
        timeout=timeout_s,
    )


async def _try_model(model: str, prompt: str, voice_name: str,
                      max_retries: int) -> bytes:
    """Attempt synthesis against a single model, with retries on transient
    errors. Raises the last error if every attempt (including retries)
    fails or times out — caller decides what to do next (fallback model)."""
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 2):  # +2 = initial try + retries
        try:
            return await _synthesize_with_timeout(
                model, prompt, voice_name, GEMINI_TTS_TIMEOUT_S
            )
        except asyncio.TimeoutError as e:
            last_err = e
            logger.warning(
                "[VOICE][TTS] provider=gemini model=%s attempt=%d/%d TIMED OUT after %.1fs",
                model, attempt, max_retries + 1, GEMINI_TTS_TIMEOUT_S,
            )
        except Exception as e:  # noqa: BLE001
            last_err = e
            logger.warning(
                "[VOICE][TTS] provider=gemini model=%s attempt=%d/%d failed: %s",
                model, attempt, max_retries + 1, e,
            )
        if attempt <= max_retries:
            await asyncio.sleep(GEMINI_TTS_RETRY_DELAY_S)

    assert last_err is not None
    raise last_err


async def google_tts_bytes(text: str, lang: str = "si") -> bytes:
    """Synthesize `text` (lang is our internal 'si' or 'en' tag) to WAV bytes
    using Gemini TTS. Named google_tts_bytes to be a drop-in replacement for
    google_voice.google_tts_bytes — same signature, same caller contract.
    Raises VoiceServiceError on failure.

    Strategy: try GEMINI_TTS_MODEL (3.1, better accuracy) first, bounded by
    GEMINI_TTS_TIMEOUT_S per attempt. If that model times out or errors on
    every attempt, fall back to GEMINI_TTS_FALLBACK_MODEL (2.5, historically
    steadier latency) for this one request only — we don't permanently
    switch models, since the 3.1 slowness has been intermittent rather than
    constant, and 3.1 gives better pronunciation when it's not queued."""
    _require_client()

    voice_name = GEMINI_TTS_VOICE_SI if lang == "si" else GEMINI_TTS_VOICE_EN
    prompt = _build_prompt(text, lang)

    t0 = time.perf_counter()
    model_used = GEMINI_TTS_MODEL
    pcm: bytes | None = None
    primary_err: Exception | None = None

    try:
        pcm = await _try_model(GEMINI_TTS_MODEL, prompt, voice_name, GEMINI_TTS_MAX_RETRIES)
    except Exception as e:  # noqa: BLE001
        primary_err = e
        logger.warning(
            "[VOICE][TTS] provider=gemini model=%s exhausted, falling back to model=%s: %s",
            GEMINI_TTS_MODEL, GEMINI_TTS_FALLBACK_MODEL, e,
        )
        try:
            model_used = GEMINI_TTS_FALLBACK_MODEL
            pcm = await _try_model(
                GEMINI_TTS_FALLBACK_MODEL, prompt, voice_name, GEMINI_TTS_MAX_RETRIES
            )
        except Exception as fallback_err:  # noqa: BLE001
            logger.error(
                "[VOICE][TTS] provider=gemini BOTH models failed. primary=%s fallback=%s",
                primary_err, fallback_err,
            )
            raise VoiceServiceError("tts_failed") from fallback_err

    if not pcm:
        logger.error("[VOICE][TTS] provider=gemini error=empty_audio_returned")
        raise VoiceServiceError("tts_failed")

    wav_bytes = _pcm_to_wav_bytes(pcm)

    latency_ms = (time.perf_counter() - t0) * 1000
    fallback_used = model_used != GEMINI_TTS_MODEL
    logger.info(
        "[VOICE][TTS] provider=gemini model=%s voice=%s lang=%s latency=%dms chars=%d fallback=%s",
        model_used, voice_name, lang, latency_ms, len(text), fallback_used,
    )
    return wav_bytes