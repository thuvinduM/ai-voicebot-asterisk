import asyncio
import base64
import json
import logging
import os
import random
import re
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

from google_voice import (
    google_transcribe,
    google_tts_bytes as google_cloud_tts_bytes,
    VoiceServiceError as GoogleVoiceServiceError,
)
from gemini_voice import google_tts_bytes as gemini_tts_bytes, VoiceServiceError as GeminiVoiceServiceError
from acknowledgements import match_topic, is_short_input, TOPICS, DEFAULT_TOPIC
from rag import init_rag, retrieve_context, format_context_block, RAG_ENABLED

# Either STT (Google Chirp 2) or TTS (Google Cloud / Gemini) can fail independently — catch both.
VoiceServiceError = (GoogleVoiceServiceError, GeminiVoiceServiceError)

# ── TTS routing ───────────────────────────────────────────────────────────────
# Gemini TTS is the only option that supports Sinhala, but it costs roughly
# 4x more per character than Google Cloud TTS WaveNet. Google Cloud TTS has
# no Sinhala voice at all, so the split is: English -> Google Cloud (cheap),
# Sinhala -> Gemini (only option). Each provider returns a different audio
# container (Google Cloud = MP3, Gemini = WAV), so we pass the format back
# to the frontend alongside the bytes rather than assuming one everywhere.
TTS_FORMAT = {"en": "mp3", "si": "wav"}


async def tts_bytes(text: str, lang: str) -> tuple[bytes, str]:
    """Route TTS to the cheaper provider for the given language.
    Returns (audio_bytes, format) where format is 'mp3' or 'wav'."""
    if lang == "en":
        return await google_cloud_tts_bytes(text, lang), "mp3"
    return await gemini_tts_bytes(text, lang), "wav"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("voicebot")

client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# LLM stays OpenAI (unchanged). STT/TTS now go through google_voice.py —
# see that file for the Google Cloud config. The OpenAI voice constants
# and helpers below are kept, but commented out / unused, purely so the
# old pipeline can be restored easily if ever needed — see PHASE 10 of
# the migration notes in google_voice.py.
LLM_MODEL = "gpt-4o-mini"
# STT_MODEL = "gpt-4o-transcribe"   # legacy OpenAI STT — replaced by Google Chirp 2
# TTS_MODEL = "gpt-4o-mini-tts"     # legacy OpenAI TTS — replaced by Google Cloud TTS
# TTS_VOICE = "shimmer"

BASE_DIR     = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GREETING_TEXT = (
    "ආයුබෝවන්! මම හැටන් නැශනල් බැංකුවේ කෘතිම බුද්ධි සහායකයා. "
    "ඔබට කෙසේද සහාය වන්නේ?"
)
FALLBACK_TEXT = (
    "සමාවෙන්න, මට ඔබ පැවසූ දේ තේරුනේ නැහැ. කරුණාකර නැවත කියන්න."
)

# NOTE: made a bit more conversational / less like a policy document being read
# aloud. Contractions and short acknowledgements read as more "human" over TTS.
# Sentence count is capped hard here (not just "suggested") because every
# extra sentence is another concurrent TTS call — on a slow/loaded provider
# that's the difference between the caller waiting ~10s and ~40s per turn.
SYSTEM_PROMPT_TEMPLATE = """
You are Hatton National Bank's voice assistant, speaking on a phone call — not writing text.
Reply ONLY in {lang_name}.
Sound like a warm, competent human bank agent: natural, contractions where the
language allows it. Maximum 2 short sentences per turn — this is spoken out
loud, not read, and every sentence costs real time for the caller to wait
through. If there's more to say, give the short version and ask if they want
more detail, rather than saying it all now.
You may briefly acknowledge what the caller said before answering
(e.g. "Sure," / "I see," / "හරි,") but do not pad every reply with filler.
Refer back to earlier parts of THIS conversation when relevant instead of
treating every message as if it's the first one.
Never ask for PIN, OTP, or CVV.
"""

# Whisper prompt that primes the model for Sinhala + banking vocabulary.
STT_PROMPT = (
    "හැටන් නැශනල් බැංකුව. ගිණුම, ණය, පොළිය, මාරු කිරීම. "
    "Hatton National Bank. Account, loan, transfer, interest, balance."
)

SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")

# ── Conversation memory ──────────────────────────────────────────────────────
# This is a simple in-process, single-session history. It resets whenever
# /api/start is called (i.e. a fresh conversation). If you ever serve more
# than one caller at once, key this dict by a session/call id instead of
# using one global list.
MAX_HISTORY_MESSAGES = 16  # ~8 user/assistant turn pairs, keeps token usage sane
conversation_history: list[dict] = []

# ── Optional: pre-baked filler audio to hide LLM/TTS startup latency ────────
# Played immediately after the user's speech is transcribed, while the real
# reply is still being generated. Keeps the line from going silent, which is
# one of the biggest "this is obviously a bot" tells. Set ENABLE_FILLER=False
# to disable.
ENABLE_FILLER = os.getenv("ENABLE_FILLER", "True").strip().lower() not in ("false", "0", "no")
FILLERS = {
    "si": ["හ්ම්...", "බලමු...", "එහෙමද, මොහොතක්..."],
    "en": ["Mm, let me check...", "Sure, one moment...", "Okay, let's see..."],
}
# Values are (audio_bytes, format) now that filler audio can come from either
# TTS provider depending on language — see tts_bytes() above.
FILLER_CACHE: dict[tuple[str, str], tuple[bytes, str]] = {}

# ── Topic-aware acknowledgement layer (extends the filler system above) ─────
# Instead of a random generic filler, we run the transcript through a local
# (no-LLM) keyword matcher — see acknowledgements.py — and play a topic
# specific "okay, let me tell you about home loans..." clip instead. This is
# purely a latency-hiding layer: it never changes the real LLM reply.
#
# Audio source priority (checked once at startup, see preload_acknowledgements):
#   1. Pre-generated static file at static_audio/acknowledgements/<lang>/<topic>.wav|.mp3
#   2. If missing, synthesize once at startup (same pattern as TROUBLE_CACHE
#      below) and cache in memory. Either way this costs ZERO extra API
#      calls per user turn — the cost, if any, is paid once at boot.
ACK_STATIC_DIR = BASE_DIR / "static_audio" / "acknowledgements"
ACK_CACHE: dict[tuple[str, str], tuple[bytes, str]] = {}
_ACK_EXTENSIONS = ("wav", "mp3")

# ── Last-resort audio for when TTS itself is down/rate-limited ──────────────
# If every TTS call for a turn fails (Gemini quota, 503 "high demand", etc.)
# the caller currently hears nothing at all — dead air, with no indication
# anything went wrong. This is pre-synthesized at startup (same pattern as
# FILLER_CACHE) and played instead whenever a turn ends with zero audio
# actually sent, so there's always SOME audible signal that something broke.
TROUBLE_TEXT = {
    "si": "සමාවෙන්න, තාක්ෂණික දෝෂයක් නිසා මට කතා කරන්න බැහැ. කරුණාකර මොහොතකින් නැවත උත්සාහ කරන්න.",
    "en": "Sorry, I'm having a technical issue right now. Please try again in a moment.",
}
TROUBLE_CACHE: dict[str, tuple[bytes, str]] = {}


def detect_language(text: str) -> str:
    for ch in text:
        if 0x0D80 <= ord(ch) <= 0x0DFF:
            return "si"
    return "en"


# ── LEGACY OpenAI STT/TTS (unused — kept for reference / easy rollback) ─────
# async def transcribe(file_path: str) -> str:
#     with open(file_path, "rb") as f:
#         result = await client.audio.transcriptions.create(
#             model=STT_MODEL,
#             file=f,
#             prompt=STT_PROMPT,
#         )
#     return result.text.strip()
#
#
# async def tts_bytes(text: str) -> bytes:
#     response = await client.audio.speech.create(
#         model=TTS_MODEL, voice=TTS_VOICE, input=text, response_format="mp3"
#     )
#     return response.content
# ─────────────────────────────────────────────────────────────────────────────


def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.on_event("startup")
async def startup_rag():
    """Builds/loads the knowledge-base embedding index (see rag.py). Never
    crashes startup on failure — RAG is an enhancement on top of the LLM's
    own persona/knowledge, not a hard dependency of the call pipeline."""
    try:
        await init_rag()
    except Exception as e:
        logger.error("[RAG][INIT] unexpected failure, continuing without RAG: %s", e)


@app.on_event("startup")
async def preload_fillers():
    if not ENABLE_FILLER:
        return
    for lang, phrases in FILLERS.items():
        for phrase in phrases:
            try:
                FILLER_CACHE[(lang, phrase)] = await tts_bytes(phrase, lang)
            except VoiceServiceError as e:
                # Don't crash startup over filler audio — the bot still
                # works without fillers, just with slightly more dead air.
                logger.error("[VOICE][INIT] filler preload failed for %r: %s", phrase, e)


@app.on_event("startup")
async def preload_acknowledgements():
    """Load the topic-matched acknowledgement clips from pre-generated
    static files ONLY. Deliberately does NOT fall back to synthesizing
    missing clips via TTS at startup — Gemini's free tier caps at a small
    number of requests/day, and 9 topics x TTS-per-boot was enough on its
    own to exhaust that quota before the app finished starting, breaking
    the actual greeting/reply TTS calls. If a static file is missing for a
    topic, that topic simply has no acknowledgement clip this run and the
    pipeline falls back to the normal STT -> LLM -> TTS turn — see
    generate() in api_voice, which already handles ACK_CACHE misses safely.
    Use generate_ack_audio.py (run manually, once, outside normal startup)
    to pre-generate the static files from ACK_TEXT."""
    if not ENABLE_FILLER:
        return
    missing = []
    for lang in ("si", "en"):
        for topic in (*TOPICS, DEFAULT_TOPIC):
            static_path = None
            for ext in _ACK_EXTENSIONS:
                candidate = ACK_STATIC_DIR / lang / f"{topic.lower()}.{ext}"
                if candidate.exists():
                    static_path = (candidate, ext)
                    break

            if static_path:
                path, ext = static_path
                ACK_CACHE[(lang, topic)] = (path.read_bytes(), ext)
            else:
                missing.append(f"{lang}/{topic.lower()}")

    if missing:
        logger.warning(
            "[VOICE][INIT] %d acknowledgement clip(s) missing static files "
            "(no TTS fallback at startup — run generate_ack_audio.py once "
            "to create them): %s",
            len(missing), ", ".join(missing),
        )


# Static asset dir for the trouble phrase — see the TROUBLE_CACHE comment
# above. Drop pre-recorded files here (generate once while the API is
# healthy, e.g. by calling tts_bytes() from a one-off script and writing
# the bytes out) named trouble_si.wav / trouble_en.mp3 to make the "sorry,
# technical issue" message immune to the same outage it's meant to cover for.
STATIC_AUDIO_DIR = BASE_DIR / "static_audio"
_STATIC_TROUBLE_EXT = {"si": "wav", "en": "mp3"}


@app.on_event("startup")
async def preload_trouble_audio():
    for lang, text in TROUBLE_TEXT.items():
        static_path = STATIC_AUDIO_DIR / f"trouble_{lang}.{_STATIC_TROUBLE_EXT[lang]}"
        if static_path.exists():
            TROUBLE_CACHE[lang] = (static_path.read_bytes(), _STATIC_TROUBLE_EXT[lang])
            logger.info("[VOICE][INIT] trouble audio for %s loaded from %s", lang, static_path)
            continue
        try:
            TROUBLE_CACHE[lang] = await tts_bytes(text, lang)
        except VoiceServiceError as e:
            # This is the fallback for when TTS is down — if TTS is ALSO
            # down right now at boot, we simply won't have one this run.
            # Every call site below already checks TROUBLE_CACHE.get()
            # before using it, so this degrades to silence, not a crash.
            logger.error(
                "[VOICE][INIT] trouble audio preload failed for lang=%s (no static "
                "file at %s either — turn will go silent on total TTS outage): %s",
                lang, static_path, e,
            )


@app.post("/api/start")
async def api_start():
    conversation_history.clear()
    try:
        audio, fmt = await tts_bytes(GREETING_TEXT, "si")
    except VoiceServiceError as e:
        logger.error("[VOICE][TTS] greeting synthesis failed: %s", e)
        return JSONResponse({"error": "voice_service_unavailable"}, status_code=503)
    return {
        "reply_text": GREETING_TEXT,
        "lang": "si",
        "audio_format": fmt,
        "audio_base64": base64.b64encode(audio).decode(),
    }


@app.post("/api/voice")
async def api_voice(file: UploadFile = File(...)):
    suffix = Path(file.filename or "audio.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        transcript = await google_transcribe(tmp_path)
    except VoiceServiceError as e:
        logger.error("[VOICE][STT] transcription failed: %s", e)
        transcript = ""
    finally:
        os.unlink(tmp_path)

    if not transcript:
        async def _fallback():
            yield sse({"type": "meta", "transcript": "", "lang": "si"})
            try:
                audio, fmt = await tts_bytes(FALLBACK_TEXT, "si")
                yield sse({"type": "audio", "text": FALLBACK_TEXT, "format": fmt,
                           "b64": base64.b64encode(audio).decode()})
            except VoiceServiceError as e:
                logger.error("[VOICE][TTS] fallback synthesis failed: %s", e)
                trouble = TROUBLE_CACHE.get("si")
                if trouble:
                    trouble_audio, trouble_fmt = trouble
                    yield sse({"type": "audio", "text": TROUBLE_TEXT["si"], "format": trouble_fmt,
                               "b64": base64.b64encode(trouble_audio).decode(),
                               "trouble": True})
            yield sse({"type": "done", "full_reply": ""})
        return StreamingResponse(
            _fallback(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    lang      = detect_language(transcript)
    lang_name = "Sinhala" if lang == "si" else "English"

    async def generate():
        yield sse({"type": "meta", "transcript": transcript, "lang": lang})

        # Kick off KB retrieval now, in parallel with the acknowledgement
        # audio below and the sentence-buffering LLM loop that follows —
        # it's awaited just before building `messages`, not here, so it
        # never adds latency on top of the filler/ack audio dispatch.
        rag_task = asyncio.create_task(retrieve_context(transcript)) if RAG_ENABLED else None

        # Fire a local, topic-matched acknowledgement immediately (already-
        # synthesized/pre-generated bytes, zero runtime TTS/LLM/API cost) so
        # the caller hears something relevant right away instead of dead air
        # while the LLM/TTS for the real reply are still working in parallel
        # (the LLM call below does NOT wait for this). Falls back to the
        # generic random filler, then to nothing at all, without ever
        # breaking the normal STT -> LLM -> TTS pipeline.
        if ENABLE_FILLER and not is_short_input(transcript):
            try:
                topic = match_topic(transcript)
                cached = ACK_CACHE.get((lang, topic)) or ACK_CACHE.get((lang, DEFAULT_TOPIC))
            except Exception as e:  # local matching must never break the turn
                logger.error("[VOICE][ACK] topic matching failed: %s", e)
                cached = None

            if cached:
                ack_audio, ack_fmt = cached
                yield sse({"type": "audio", "text": "", "format": ack_fmt,
                           "b64": base64.b64encode(ack_audio).decode(),
                           "filler": True})
            else:
                # No acknowledgement clip available (e.g. preload failed) —
                # fall back to the original generic random filler.
                phrase = random.choice(FILLERS.get(lang, FILLERS["en"]))
                filler_cached = FILLER_CACHE.get((lang, phrase))
                if filler_cached:
                    filler_audio, filler_fmt = filler_cached
                    yield sse({"type": "audio", "text": "", "format": filler_fmt,
                               "b64": base64.b64encode(filler_audio).decode(),
                               "filler": True})

        sentence_buf = ""
        full_reply   = ""
        # Sentence-level concurrent TTS (spawn each sentence's synthesis the
        # instant its text is ready, play in order) is a latency trick for
        # English, where each sentence is an independent Google Cloud
        # WaveNet call and sounds consistent stitched together. It's
        # deliberately NOT used for Sinhala: each sentence is a SEPARATE
        # Gemini generation with its own silence padding and its own
        # independently-decided pacing/pitch, and the frontend plays them
        # as separate <audio> elements — so every sentence boundary is an
        # audible seam (mismatched cadence, a beat of dead air). Since the
        # system prompt already caps replies at 2 short sentences, the
        # latency cost of waiting for the full reply before synthesizing
        # Sinhala as ONE continuous clip is small, and it lets Gemini
        # produce its own natural cross-sentence prosody instead of us
        # gluing separately-generated clips together.
        pending_tts: list[tuple[str, "asyncio.Task"]] = []

        def _spawn_tts(sentence: str) -> None:
            pending_tts.append((sentence, asyncio.create_task(tts_bytes(sentence, lang))))

        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(lang_name=lang_name)

        # Pull in whatever KB context retrieval found (started earlier,
        # above) and fold it into the system prompt. A RAG failure here
        # (embedding API down, no matches, etc.) just means an empty list —
        # the turn proceeds exactly as it did before RAG existed.
        if rag_task is not None:
            try:
                rag_chunks = await rag_task
            except Exception as e:
                logger.error("[RAG][QUERY] retrieval failed, continuing without KB context: %s", e)
                rag_chunks = []
            if rag_chunks:
                logger.info(
                    "[RAG][QUERY] using %d chunk(s) (sources: %s)",
                    len(rag_chunks), ", ".join(sorted({c["source"] for c in rag_chunks})),
                )
                system_prompt = f"{system_prompt}\n\n{format_context_block(rag_chunks)}"

        messages = (
            [{"role": "system", "content": system_prompt}]
            + conversation_history[-MAX_HISTORY_MESSAGES:]
            + [{"role": "user", "content": transcript}]
        )

        stream = await client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            temperature=0.4,
            max_tokens=120,
            stream=True,
        )

        try:
            async for chunk in stream:
                token        = chunk.choices[0].delta.content or ""
                sentence_buf += token
                full_reply   += token

                # Only split into per-sentence TTS calls for English (see
                # the comment above pending_tts). For Sinhala we just keep
                # accumulating full_reply and synthesize it as one clip
                # after the stream ends, below.
                if lang == "en":
                    parts = SENTENCE_END.split(sentence_buf)
                    if len(parts) > 1:
                        for sentence in parts[:-1]:
                            sentence = sentence.strip()
                            if sentence:
                                _spawn_tts(sentence)
                        sentence_buf = parts[-1]

            if lang == "en":
                if sentence_buf.strip():
                    _spawn_tts(sentence_buf.strip())
            else:
                # Sinhala: one TTS call for the whole reply, so Gemini
                # produces continuous natural prosody across both sentences
                # instead of us concatenating two separately-generated clips.
                if full_reply.strip():
                    _spawn_tts(full_reply.strip())

            audio_sent = False  # did ANY real-reply TTS call for this turn actually succeed?
            for sentence, task in pending_tts:
                try:
                    audio, fmt = await task
                    audio_sent = True
                    yield sse({"type": "audio", "text": sentence, "format": fmt,
                               "b64": base64.b64encode(audio).decode()})
                except VoiceServiceError as e:
                    logger.error("[VOICE][TTS] sentence synthesis failed: %s", e)
                    # Skip this sentence's audio but keep the turn going —
                    # better than aborting mid-reply.
        finally:
            # If the client disconnected (barge-in aborts the fetch) partway
            # through, don't let already-spawned TTS calls keep running in
            # the background for no one — that's pure wasted API cost.
            for _, task in pending_tts:
                if not task.done():
                    task.cancel()

        # Every TTS call for this turn failed (provider outage/quota) even
        # though the LLM produced a real reply — this is exactly the "agent
        # speaking... but nothing heard" symptom. Play the cached trouble
        # phrase instead of ending the turn in total silence, so the caller
        # at least knows something's wrong rather than assuming dead air.
        if not audio_sent and full_reply.strip():
            trouble = TROUBLE_CACHE.get(lang)
            if trouble:
                trouble_audio, trouble_fmt = trouble
                yield sse({"type": "audio", "text": TROUBLE_TEXT.get(lang, ""), "format": trouble_fmt,
                           "b64": base64.b64encode(trouble_audio).decode(),
                           "trouble": True})

        # Persist this turn into conversation memory so the bot can refer
        # back to earlier parts of the call instead of treating every
        # message as a fresh, context-free request.
        conversation_history.append({"role": "user", "content": transcript})
        conversation_history.append({"role": "assistant", "content": full_reply.strip()})
        del conversation_history[:-MAX_HISTORY_MESSAGES]

        yield sse({"type": "done", "full_reply": full_reply.strip()})

    return StreamingResponse(
        generate(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)