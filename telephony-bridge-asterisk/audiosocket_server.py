"""
Cisco CUCM -> Asterisk -> Python voice bot, via Asterisk's built-in
AudioSocket dialplan app. One TCP connection = one call.

Protocol (https://docs.asterisk.org/Configuration/Channel-Drivers/AudioSocket/):
  [1-byte type][2-byte big-endian length][payload]
  0x00 hangup   0x01 uuid (16 raw bytes)   0x03 DTMF (1 byte)
  0x10 audio (slin: 16-bit PCM, 8kHz, mono, little-endian)   0xff error

Run (see README.md step 4):
    cd <BACKEND_DIR from .env>
    python3 /path/to/telephony-bridge-asterisk/audiosocket_server.py
"""
import asyncio
import array
import logging
import os
import time
import uuid as uuidlib
import wave
from pathlib import Path

from dotenv import load_dotenv

import pipeline  # noqa: E402  -- this also loads .env / validates BACKEND_DIR

load_dotenv(Path(__file__).resolve().parent / ".env")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("telephony.audiosocket")

HOST = os.getenv("AUDIOSOCKET_HOST", "0.0.0.0")
PORT = int(os.getenv("AUDIOSOCKET_PORT", "8090"))
SAMPLE_RATE = 8000     # fixed by Asterisk's AudioSocket dialplan app
SAMPLE_WIDTH = 2
FRAME_BYTES = 320       # 20ms @ 8kHz/16-bit — Asterisk's native frame size

KIND_HANGUP, KIND_UUID, KIND_DTMF, KIND_AUDIO, KIND_ERROR = 0x00, 0x01, 0x03, 0x10, 0xff

VAD_ENERGY_THRESHOLD = int(os.getenv("VAD_ENERGY_THRESHOLD", "300"))
VAD_SILENCE_MS = int(os.getenv("VAD_SILENCE_MS", "700"))
VAD_MIN_SPEECH_MS = int(os.getenv("VAD_MIN_SPEECH_MS", "300"))
VAD_MAX_UTTERANCE_MS = int(os.getenv("VAD_MAX_UTTERANCE_MS", "15000"))


def _rms16(frame: bytes) -> float:
    usable = len(frame) - (len(frame) % 2)
    if usable <= 0:
        return 0.0
    samples = array.array("h")
    samples.frombytes(frame[:usable])
    return (sum(s * s for s in samples) / len(samples)) ** 0.5 if samples else 0.0


class Turn:
    def __init__(self):
        self.frames, self.speaking = [], False
        self.silence_ms = self.speech_ms = 0.0

    @staticmethod
    def _ms(frame):
        return (len(frame) / SAMPLE_WIDTH / SAMPLE_RATE) * 1000

    def feed(self, frame):
        rms, ms = _rms16(frame), self._ms(frame)
        if rms >= VAD_ENERGY_THRESHOLD:
            self.speaking = True
            self.silence_ms = 0.0
            self.speech_ms += ms
            self.frames.append(frame)
            if self.speech_ms >= VAD_MAX_UTTERANCE_MS:
                return self._finish()
            return None
        if self.speaking:
            self.silence_ms += ms
            self.frames.append(frame)
            if self.silence_ms >= VAD_SILENCE_MS:
                if self.speech_ms >= VAD_MIN_SPEECH_MS:
                    return self._finish()
                self._reset()
        return None

    def _finish(self):
        audio = b"".join(self.frames)
        self._reset()
        return audio

    def _reset(self):
        self.frames, self.speaking = [], False
        self.silence_ms = self.speech_ms = 0.0


async def read_message(reader: asyncio.StreamReader):
    header = await reader.readexactly(3)
    length = int.from_bytes(header[1:3], "big")
    payload = await reader.readexactly(length) if length else b""
    return header[0], payload


async def write_audio(writer: asyncio.StreamWriter, pcm: bytes):
    for i in range(0, len(pcm), FRAME_BYTES):
        chunk = pcm[i:i + FRAME_BYTES]
        writer.write(bytes([KIND_AUDIO]) + len(chunk).to_bytes(2, "big") + chunk)
        await writer.drain()
        await asyncio.sleep(0.02)  # real-time pacing, 20ms/frame


def _wav_to_pcm(path: str) -> bytes:
    with wave.open(path, "rb") as wf:
        return wf.readframes(wf.getnframes())


async def handle_turn(call_id, utterance_pcm, writer):
    t0 = time.perf_counter()
    try:
        transcript = await pipeline.transcribe_pcm(utterance_pcm, sample_rate=SAMPLE_RATE)
    except pipeline.VoiceServiceError as e:
        logger.error("[CALL %s] STT failed: %s", call_id, e)
        return
    if not transcript:
        logger.info("[CALL %s] empty/unintelligible transcript, ignoring", call_id)
        return
    logger.info("[CALL %s] caller said: %r", call_id, transcript)

    try:
        reply_text, lang = await pipeline.generate_reply(call_id, transcript)
    except Exception:
        logger.exception("[CALL %s] LLM turn failed", call_id)
        return
    if not reply_text:
        return

    tmp_wav = f"/tmp/telephony_reply_{call_id}_{int(time.time()*1000)}.wav"
    try:
        await pipeline.synthesize_reply_wav(reply_text, lang, tmp_wav, target_rate=SAMPLE_RATE)
        pcm = _wav_to_pcm(tmp_wav)
    except Exception:
        logger.exception("[CALL %s] TTS/transcode failed", call_id)
        return
    finally:
        try:
            os.unlink(tmp_wav)
        except OSError:
            pass

    logger.info(
        "[CALL %s] turn took %.0fms - replying: %r",
        call_id, (time.perf_counter() - t0) * 1000, reply_text,
    )
    await write_audio(writer, pcm)


async def handle_connection(reader, writer):
    call_id, turn, turn_lock = None, Turn(), asyncio.Lock()
    try:
        while True:
            try:
                kind, payload = await read_message(reader)
            except asyncio.IncompleteReadError:
                break

            if kind == KIND_UUID:
                call_id = str(uuidlib.UUID(bytes=payload))
                pipeline.start_call(call_id)
                logger.info("[CALL %s] connected", call_id)
            elif kind == KIND_AUDIO and call_id:
                utterance = turn.feed(payload)
                if utterance:
                    asyncio.create_task(_run_locked(turn_lock, call_id, utterance, writer))
            elif kind == KIND_DTMF:
                logger.info("[CALL %s] DTMF: %s", call_id, payload.decode(errors="ignore"))
            elif kind in (KIND_HANGUP, KIND_ERROR):
                break
    finally:
        if call_id:
            pipeline.end_call(call_id)
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass
        logger.info("[CALL %s] disconnected", call_id)


async def _run_locked(lock, call_id, utterance, writer):
    async with lock:
        await handle_turn(call_id, utterance, writer)


async def main():
    logger.info("Warming up RAG index...")
    await pipeline.init_rag()
    server = await asyncio.start_server(handle_connection, HOST, PORT)
    logger.info("AudioSocket server listening on %s:%s", HOST, PORT)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
