# Bank Voice Agent — production-hardened build

## What changed from the prototype

- **Transport:** HTTP-per-turn + SSE → persistent WebSocket, continuous duplex
  PCM streaming. No more record-stop-upload cycle.
- **Barge-in:** client-side amplitude guessing → server-side VAD is the single
  source of truth, with turn-tagged audio frames so stale audio never plays.
- **Sessions:** one global in-memory state (broke with >1 caller) → isolated
  `VoiceSession` per WebSocket connection.
- **Security:** open CORS, no auth → token-gated WebSocket + origin allowlist.
- **Config:** hardcoded values → `.env`-driven, so nothing secret lives in code.
- **Logging:** print-free/no logs → structured logging with session ids.

## Windows local setup

1. **Install Python 3.11+** if you don't have it (python.org installer, check
   "Add Python to PATH" during install).

2. **Open PowerShell** in the project folder and create a virtual environment:
   ```powershell
   cd backend
   python -m venv venv
   venv\Scripts\activate
   ```
   You should see `(venv)` at the start of your prompt.

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Create your `.env`:**
   ```powershell
   copy .env.example .env
   ```
   Open `.env` in a text editor and fill in:
   - `OPENAI_API_KEY` — your real key.
   - `AUTH_TOKEN` — generate one with:
     ```powershell
     python -c "import secrets; print(secrets.token_urlsafe(32))"
     ```
     Paste the output in as `AUTH_TOKEN=...`.

5. **Run it:**
   ```powershell
   python main.py
   ```
   You should see Uvicorn start on `http://127.0.0.1:8000`.

   If Windows Firewall pops up asking whether to allow Python through — for
   local-only testing (127.0.0.1) you can click "Cancel"/"Deny" for public
   networks and just allow it on Private networks, since you're not exposing
   this to your LAN or the internet.

6. **Open the page:** go to `http://127.0.0.1:8000` in Chrome or Edge.
   Paste the same `AUTH_TOKEN` value into the "Access token" field on the
   page, click **Start agent**, allow microphone access when prompted, and talk.

   Microphone access works on `http://127.0.0.1` and `http://localhost`
   without HTTPS — browsers treat both as "secure enough" for local dev. It
   will **not** work over plain `http://` on any other hostname or IP; that
   needs HTTPS (see below).

## Testing barge-in

Once the agent starts talking, just speak — you should hear it cut off
mid-sentence and see "⏸ interrupted — listening…" in the log. If it's not
triggering, or triggering on background noise, tune these in `.env` and
restart the server:

- `VAD_ENERGY_THRESHOLD` — raise if noise triggers it, lower if it misses
  real speech. Start by testing in your actual room, not a silent one.
- `VAD_SILENCE_MS` — how long a pause has to be before the bot decides
  you've finished talking. Raise if it cuts you off mid-sentence.
- `VAD_MIN_SPEECH_MS` — filters out very short blips (coughs, clicks).

## What's genuinely production-ready now vs. what's still missing

**Solid for a single-instance deployment:**
- Auth, origin checks, per-session isolation, structured logging, capacity
  limiting — all real, all working.

**Still needed before this touches real customers or scales beyond one
machine:**

- **TLS.** Right now this is plain `ws://`/`http://`. Put it behind a reverse
  proxy (nginx, Caddy, or a cloud load balancer) terminating HTTPS/WSS —
  browsers require a secure context for mic access on any real hostname, and
  you shouldn't be sending banking conversations over plaintext regardless.
- **Per-tenant API keys.** All sessions share one `OPENAI_API_KEY` right now.
  If this ever serves more than one bank/client, encrypt and store keys
  per-tenant instead — same gap the Nexbot gateway package flagged for itself.
- **Horizontal scaling.** Session state lives in each process's memory. Run
  more than one instance behind a load balancer and you need either sticky
  sessions (same client always hits the same instance) or externalized state
  (Redis) — right now a second instance knows nothing about the first's
  active calls.
- **Rate limiting per client**, beyond the global `MAX_CONCURRENT_SESSIONS`
  — nothing currently stops one caller from opening many connections.
- **Observability beyond logs** — no metrics (latency per STT/LLM/TTS hop,
  error rates), no alerting. You'll want this before a real incident, not
  during one.
- **VAD tuning against real recordings**, not just your test room — background
  noise, phone-line audio quality, and different mics all shift the right
  threshold.

None of these are exotic — they're the standard checklist for taking any
WebSocket service from "works on my machine" to "handles real traffic
safely." This build gets you the architecture; those items are the
deployment layer on top of it.

## Knowledge-base retrieval (RAG)

The bot now grounds its replies in `backend/knowledge_base/*.md` instead of
relying purely on the LLM's own knowledge for product facts (rates, fees,
loan terms, etc). Each turn's transcript is embedded (OpenAI
`text-embedding-3-small`) and matched against the KB; the best-matching
chunks are folded into the system prompt for that turn only.

- Add/edit KB content: `backend/knowledge_base/` — see the README there.
- Config: `RAG_ENABLED`, `RAG_TOP_K`, `RAG_MIN_SCORE` in `.env`.
- No vector DB service required — embeddings are cached locally in
  `backend/kb_cache/` and only rebuilt when the KB files change.
- Implementation: `backend/rag.py`, wired into `backend/main.py`'s
  `/api/voice` turn handler.

The sample KB files ship with placeholder bank content — replace the
specific numbers/rates/policies with HNB's real current terms before this
goes anywhere near a real customer.

## Voice pipeline: Google Cloud STT + TTS, OpenAI LLM

STT and TTS now run on Google Cloud instead of OpenAI. The LLM (conversation
logic, memory, prompt) is unchanged — still OpenAI. All Google-specific code
lives in `backend/google_voice.py`; `main.py` just imports two functions from
it (`google_transcribe`, `google_tts_bytes`) and otherwise doesn't know
Google is involved.

**STT:** Google Cloud Speech-to-Text V2, `chirp_2` model, GA in
`asia-southeast1` / `us-central1` / `europe-west4`. Language hints
`si-LK,en-US` let it auto-identify which language the caller is speaking,
same as the old Whisper behaviour. No audio conversion needed — the
browser's `audio/webm;codecs=opus` blobs go straight to Google via
`AutoDetectDecodingConfig`, which natively supports `WEBM_OPUS`.

**TTS:** Google Cloud Text-to-Speech. If `GOOGLE_TTS_VOICE` /
`GOOGLE_TTS_VOICE_EN` are left blank, the app auto-selects the best
available voice for each language at startup (checked live via
`list_voices()`, never hardcoded) and logs the choice. As of this writing,
Sinhala (`si-LK`) tops out at the WaveNet/Standard tier — Google's newer
Chirp3-HD voices don't cover Sinhala yet. Re-run without pinning a voice
periodically to pick up better voices as Google adds them.

### Setup

1. In Google Cloud Console: enable the **Cloud Speech-to-Text API** and
   **Cloud Text-to-Speech API** on your project.
2. Create a service account with the **Cloud Speech Client** and
   **Cloud Text-to-Speech Client** roles, download its JSON key.
3. `copy .env.example .env` (if you haven't already) and fill in:
   - `GOOGLE_APPLICATION_CREDENTIALS` — path to the JSON key file.
     **Never commit this file** — it's covered by `.gitignore`, but
     double-check before pushing.
   - `GOOGLE_CLOUD_PROJECT` — your GCP project ID.
   - Leave `GOOGLE_CLOUD_LOCATION`, `GOOGLE_STT_MODEL`, `GOOGLE_STT_LANGUAGES`
     at their defaults unless you have a reason to change them.
4. `pip install -r requirements.txt` again to pick up the two new Google
   Cloud SDK packages.
5. Start the server as usual. On boot, check the logs for a line like:
   ```
   [VOICE][TTS] provider=google auto-selected voice=si-LK-Standard-B for language=si-LK (available: ...)
   ```
   If you instead see `[VOICE][INIT] Google Cloud client init failed`, the
   credentials path or project ID is wrong — fix `.env` and restart.

### ⚠️ If you're reading this after cloning from git

This project's `.env.example` previously contained a real, working OpenAI
API key instead of a placeholder — an easy mistake in a repo with no
`.gitignore` (also fixed now). If that key was ever pushed to a remote,
**rotate it** in the OpenAI dashboard regardless of what this README says,
since it may already be exposed in git history.