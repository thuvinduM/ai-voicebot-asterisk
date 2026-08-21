"""
Run this ONCE, manually, outside normal app startup, to pre-generate the
acknowledgement audio clips as static files:

    (venv) > python generate_ack_audio.py

This is the "generate once, reuse forever" step — main.py's
preload_acknowledgements() ONLY reads these static files at startup and
never calls TTS itself, specifically so restarting the server (or
redeploying) never costs Gemini/Google TTS quota.

Writes to static_audio/acknowledgements/<lang>/<topic>.wav|.mp3

Safe to re-run: skips any topic/lang that already has a file, so it won't
burn quota re-generating clips you already have. Delete a file and re-run
to regenerate just that one.

If Gemini's free-tier daily quota (10 requests/day as of writing) is too
low to generate all 9 Sinhala clips in one run, just re-run this script on
a later day (or after the quota resets) — it'll pick up where it left off.
"""

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv
load_dotenv()

from main import tts_bytes, VoiceServiceError, ACK_STATIC_DIR
from acknowledgements import ACK_TEXT, TOPICS, DEFAULT_TOPIC


async def main():
    ACK_STATIC_DIR.mkdir(parents=True, exist_ok=True)
    for lang in ("si", "en"):
        (ACK_STATIC_DIR / lang).mkdir(parents=True, exist_ok=True)

    generated, skipped, failed = 0, 0, 0

    for lang in ("si", "en"):
        for topic in (*TOPICS, DEFAULT_TOPIC):
            existing = [
                ACK_STATIC_DIR / lang / f"{topic.lower()}.{ext}"
                for ext in ("wav", "mp3")
            ]
            if any(p.exists() for p in existing):
                print(f"skip  {lang}/{topic.lower()} (already exists)")
                skipped += 1
                continue

            text = ACK_TEXT[topic][lang]
            print(f"gen   {lang}/{topic.lower()}: {text!r}")
            try:
                audio, fmt = await tts_bytes(text, lang)
            except VoiceServiceError as e:
                print(f"FAIL  {lang}/{topic.lower()}: {e}")
                failed += 1
                # Gemini free tier is easy to rate-limit into; back off a
                # bit before the next attempt instead of hammering it.
                time.sleep(2)
                continue

            out_path = ACK_STATIC_DIR / lang / f"{topic.lower()}.{fmt}"
            out_path.write_bytes(audio)
            print(f"OK    wrote {out_path}")
            generated += 1
            time.sleep(1)  # small gap between calls, gentle on rate limits

    print(f"\nDone. generated={generated} skipped={skipped} failed={failed}")
    if failed:
        print("Re-run this script later to pick up any that failed (e.g. quota).")


if __name__ == "__main__":
    asyncio.run(main())
