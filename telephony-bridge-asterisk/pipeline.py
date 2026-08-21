"""
Shared voice pipeline for the Cisco telephony bridge.

This deliberately does NOT reimplement STT / RAG / LLM / TTS. It imports the
already-working code from your Nexbot backend/ (google_voice.py, rag.py,
main.py) so the phone bot and the web-demo bot always answer with the exact
same brain, and any future improvements made to backend/ (better prompt,
RAG tuning, new TTS voice, etc.) apply to phone calls automatically.

BACKEND_DIR must be set in .env (see .env.example) to the absolute path of
your Nexbot backend/ folder — this project doesn't assume any particular
folder layout relative to it.

IMPORTANT DIFFERENCE FROM main.py: this module keeps ONE independent
conversation history PER CALL (keyed by the Asterisk call uuid). main.py's
`conversation_history` is a single global list, which is correct for a
single-browser-tab demo but WRONG the moment two calls are active at once —
they would corrupt each other's conversation. Never import
`conversation_history` from main.py here.
"""
import asyncio
import io
import logging
import os
import sys
import wave
from pathlib import Path

from dotenv import load_dotenv

# Load THIS service's .env first (for BACKEND_DIR), then backend/'s own .env
load_dotenv(Path(__file__).resolve().parent / ".env")

BACKEND_DIR = os.getenv("BACKEND_DIR")
if not BACKEND_DIR:
    raise RuntimeError(
        "BACKEND_DIR is not set. Copy .env.example to .env and set BACKEND_DIR "
        "to the absolute path of your Nexbot backend/ folder."
    )
BACKEND_DIR = Path(BACKEND_DIR).resolve()
if not BACKEND_DIR.is_dir():
    raise RuntimeError(f"BACKEND_DIR does not exist: {BACKEND_DIR}")
sys.path.insert(0, str(BACKEND_DIR))

# Belt-and-suspenders: main.py/rag.py/google_voice.py already call
# load_dotenv() themselves, but that only finds backend/.env if the process
# CWD happens to be backend/. Loading it explicitly here means this still
# works even if you launch audiosocket_server.py from somewhere else.
load_dotenv(BACKEND_DIR / ".env")

from google_voice import (  # noqa: E402
    google_transcribe,
    VoiceServiceError as GoogleVoiceServiceError,
)
from gemini_voice import VoiceServiceError as GeminiVoiceServiceError  # noqa: E402
from rag import init_rag, retrieve_context, format_context_block, RAG_ENABLED  # noqa: E402
import main as webapp  # noqa: E402  -- reuse tts_bytes(), SYSTEM_PROMPT_TEMPLATE,
# detect_language(), the OpenAI client, and LLM_MODEL. Importing main.py just
# builds its FastAPI app object in memory (cheap, no network calls) — it
# does NOT start a server, because of the `if __name__ == "__main__":` guard.

logger = logging.getLogger("telephony.pipeline")

VoiceServiceError = (GoogleVoiceServiceError, GeminiVoiceServiceError)

MAX_HISTORY_MESSAGES = 16
_call_histories: dict[str, list[dict]] = {}


def start_call(call_uuid: str) -> None:
    _call_histories[call_uuid] = []


def end_call(call_uuid: str) -> None:
    _call_histories.pop(call_uuid, None)


def _pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


async def transcribe_pcm(pcm_bytes: bytes, sample_rate: int) -> str:
    """Wrap raw 16-bit PCM (as delivered by Asterisk's AudioSocket) in a WAV
    header and run it through the same Google Chirp 2 STT the web demo
    uses (google_transcribe() reads a file path and auto-detects the
    container, WAV included)."""
    wav_bytes = _pcm16_to_wav_bytes(pcm_bytes, sample_rate=sample_rate)
    tmp_path = f"/tmp/telephony_utterance_{os.getpid()}_{id(pcm_bytes)}.wav"
    with open(tmp_path, "wb") as f:
        f.write(wav_bytes)
    try:
        return await google_transcribe(tmp_path)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


async def generate_reply(call_uuid: str, transcript: str) -> tuple[str, str]:
    """Runs RAG + LLM for one turn of one call. Returns (reply_text, lang)."""
    lang = webapp.detect_language(transcript)
    lang_name = "Sinhala" if lang == "si" else "English"
    history = _call_histories.setdefault(call_uuid, [])

    system_prompt = webapp.SYSTEM_PROMPT_TEMPLATE.format(lang_name=lang_name)
    if RAG_ENABLED:
        try:
            chunks = await retrieve_context(transcript)
        except Exception as e:
            logger.error("[PIPELINE][RAG] retrieval failed, continuing without KB context: %s", e)
            chunks = []
        if chunks:
            system_prompt = f"{system_prompt}\n\n{format_context_block(chunks)}"

    messages = (
        [{"role": "system", "content": system_prompt}]
        + history[-MAX_HISTORY_MESSAGES:]
        + [{"role": "user", "content": transcript}]
    )

    response = await webapp.client.chat.completions.create(
        model=webapp.LLM_MODEL,
        messages=messages,
        temperature=0.4,
        max_tokens=120,
    )
    reply_text = (response.choices[0].message.content or "").strip()

    history.append({"role": "user", "content": transcript})
    history.append({"role": "assistant", "content": reply_text})
    del history[:-MAX_HISTORY_MESSAGES]

    return reply_text, lang


async def synthesize_reply_wav(text: str, lang: str, out_path: str, target_rate: int) -> None:
    """Synthesizes `text` via the existing tts_bytes() router (Google Cloud
    for English / Gemini for Sinhala, exactly as main.py does), then
    transcodes to mono 16-bit PCM WAV at `target_rate` Hz using ffmpeg.

    Requires ffmpeg on PATH (deploy.sh / apt installs it alongside Asterisk).
    """
    audio_bytes, fmt = await webapp.tts_bytes(text, lang)
    src_path = out_path + f".src.{fmt}"
    with open(src_path, "wb") as f:
        f.write(audio_bytes)

    try:
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-y", "-i", src_path,
            "-ar", str(target_rate), "-ac", "1", "-sample_fmt", "s16",
            out_path,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg exited {proc.returncode} transcoding {src_path} -> {out_path}")
    finally:
        try:
            os.unlink(src_path)
        except OSError:
            pass
