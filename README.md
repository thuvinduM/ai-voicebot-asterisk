# AI Voicebot — Cisco CUCM + Asterisk + AudioSocket + RAG

A multilingual AI voicebot that connects a Cisco CUCM telephony environment to an AI conversational backend through Asterisk and AudioSocket.

The project combines:

- Cisco CUCM / SIP telephony
- Asterisk
- Asterisk AudioSocket
- Google Cloud Speech-to-Text
- OpenAI LLM
- RAG-based knowledge retrieval
- Google Cloud Text-to-Speech
- Gemini TTS
- Browser-based voice interaction
- Sinhala and English voice conversations
- Per-session / per-call conversation state
- Voice activity detection
- Telephone audio transcoding

The web voice agent and the telephone voicebot share the same AI backend, so STT, RAG, LLM, prompts, knowledge-base content, and TTS logic do not need to be implemented twice.

---

## Architecture

```text
                    ┌──────────────────────┐
                    │    Cisco IP Phone    │
                    └──────────┬───────────┘
                               │ SIP
                               ▼
                    ┌──────────────────────┐
                    │      Cisco CUCM      │
                    └──────────┬───────────┘
                               │ SIP
                               ▼
                    ┌──────────────────────┐
                    │       Asterisk       │
                    │       PJSIP          │
                    │      Dialplan        │
                    └──────────┬───────────┘
                               │ AudioSocket
                               │ PCM / 8 kHz
                               ▼
                    ┌──────────────────────┐
                    │ AudioSocket Server   │
                    │      Python          │
                    └──────────┬───────────┘
                               │
                               ▼
             ┌────────────────────────────────────┐
             │          Shared AI Pipeline         │
             │                                    │
             │  Google Cloud Speech-to-Text       │
             │                 ↓                  │
             │       Language Detection           │
             │                 ↓                  │
             │          RAG Retrieval             │
             │                 ↓                  │
             │            OpenAI LLM              │
             │                 ↓                  │
             │         Sinhala / English TTS      │
             │                 ↓                  │
             │       FFmpeg Audio Conversion      │
             └────────────────┬───────────────────┘
                              │
                              ▼
                         AudioSocket
                              │
                              ▼
                          Asterisk
                              │
                              ▼
                         Cisco CUCM
                              │
                              ▼
                         Caller Phone
```

The same AI backend can also be accessed through the browser:

```text
Browser Microphone
       │
       ▼
Web Voice Frontend
       │ WebSocket
       ▼
AI Backend
       │
       ├── STT
       ├── RAG
       ├── LLM
       └── TTS
       │
       ▼
Browser Audio
```

---

## Repository Structure

```text
ai-voicebot-asterisk/
│
├── ai-agent/
│   │
│   ├── backend/
│   │   ├── main.py
│   │   ├── rag.py
│   │   ├── google_voice.py
│   │   ├── gemini_voice.py
│   │   ├── acknowledgements.py
│   │   ├── generate_ack_audio.py
│   │   ├── requirements.txt
│   │   ├── .env.example
│   │   │
│   │   ├── knowledge_base/
│   │   │   ├── accounts.md
│   │   │   ├── cards.md
│   │   │   ├── digital_banking.md
│   │   │   ├── loans.md
│   │   │   └── README.md
│   │   │
│   │   ├── static_audio/
│   │   └── Voice_clarity/
│   │
│   ├── frontend/
│   │   ├── index.html
│   │   └── app.js
│   │
│   ├── services/
│   │   └── voice-gateway/
│   │
│   └── README.md
│
├── telephony-bridge-asterisk/
│   ├── asterisk-config/
│   │   ├── pjsip.conf.append
│   │   └── extensions.conf.append
│   │
│   ├── audiosocket_server.py
│   ├── pipeline.py
│   ├── deploy.sh
│   ├── requirements.txt
│   ├── .env.example
│   └── README.md
│
├── README.md
└── .gitignore
```

The component-level READMEs contain detailed setup instructions for the AI agent and Asterisk bridge. This README documents the complete system and how the components fit together.

---

# 1. AI Voice Agent

The `ai-agent` directory contains the main conversational AI system.

It provides:

- Browser-based voice interaction
- Continuous WebSocket audio streaming
- Speech-to-text
- Language detection
- RAG retrieval
- LLM response generation
- Sinhala TTS
- English TTS
- Voice activity detection
- Barge-in support in the browser
- Per-WebSocket session isolation
- Authentication
- Origin validation
- Structured logging

The backend is implemented with Python and FastAPI.

---

# 2. Speech-to-Text

The project uses Google Cloud Speech-to-Text for speech recognition.

The configured speech model is Google Cloud Speech-to-Text V2 with the `chirp_2` model.

The application supports language hints for:

```text
si-LK
en-US
```

This allows the system to process both Sinhala and English speech.

For browser clients, supported WebM/Opus audio can be sent directly to the Google speech service.

For telephone calls, Asterisk provides PCM audio through AudioSocket. The telephony pipeline packages the PCM data appropriately before sending it to the same STT implementation.

---

# 3. RAG Knowledge Retrieval

The project includes a local Retrieval-Augmented Generation pipeline.

Knowledge documents are stored in:

```text
ai-agent/backend/knowledge_base/
```

Example knowledge areas include:

```text
accounts
cards
digital banking
loans
```

The retrieval flow is:

```text
User Speech
    ↓
Speech-to-Text
    ↓
User Transcript
    ↓
Embedding Generation
    ↓
Similarity Search
    ↓
Relevant Knowledge Chunks
    ↓
LLM Prompt
    ↓
Response
```

Embeddings use:

```text
text-embedding-3-small
```

The embeddings are cached locally in:

```text
ai-agent/backend/kb_cache/
```

The system does not require a separate vector database service for the current implementation.

Relevant configuration options include:

```text
RAG_ENABLED
RAG_TOP_K
RAG_MIN_SCORE
```

Knowledge-base files can be added or updated without changing the core AI pipeline.

> The included knowledge-base content should be treated as project/sample data. Replace any placeholder product information, rates, fees, limits, and policies with verified production information before customer use.

---

# 4. Large Language Model

OpenAI is used as the conversational reasoning layer.

Each turn can contain:

```text
System Instructions
+
Conversation History
+
Retrieved Knowledge
+
Current User Transcript
```

The LLM generates the final conversational response that is passed to the appropriate TTS provider.

The voicebot is designed for short, natural responses suitable for telephone conversations.

---

# 5. Text-to-Speech

The project supports different TTS paths for different languages.

## Sinhala

Sinhala speech can be generated using Gemini TTS.

The Gemini implementation supports:

- Primary TTS model
- Fallback TTS model
- Configurable voice
- Timeout
- Retry handling

## English

English speech can be generated using Google Cloud Text-to-Speech.

Voice selection can be configured through environment variables.

The resulting audio is converted to the format required by the telephony pipeline before playback.

---

# 6. Browser Voice Agent

The browser frontend is located in:

```text
ai-agent/frontend/
```

The browser voice agent uses a persistent WebSocket connection rather than a record → upload → response cycle.

The browser supports:

- Microphone capture
- Continuous PCM/audio streaming
- Voice activity detection
- Audio playback
- Barge-in
- Conversation logging
- Session isolation
- Authentication

For local development, the backend can be accessed from:

```text
http://127.0.0.1:8000
```

or:

```text
http://localhost:8000
```

Browser microphone access on a real hostname/IP should use HTTPS/WSS.

---

# 7. Barge-In

The browser voice agent supports interruption while the AI is speaking.

The behavior is approximately:

```text
AI is speaking
      ↓
User starts speaking
      ↓
VAD detects speech
      ↓
Current AI audio is interrupted
      ↓
Previous response is discarded
      ↓
New user turn is processed
```

Turn/session tagging is used so stale audio from a previous response is not accidentally played after an interruption.

The current Asterisk bridge is intentionally turn-based and does not provide browser-style telephone barge-in.

---

# 8. Session Isolation

Each browser WebSocket connection gets its own voice session.

Telephone calls are also isolated by call UUID.

Conceptually:

```text
Browser:

WebSocket Session
       ↓
VoiceSession
       ↓
Conversation History


Telephone:

Call UUID
       ↓
Conversation History
```

This prevents one caller's conversation from being mixed with another caller's context.

---

# 9. Asterisk Telephony Bridge

The telephony integration is located in:

```text
telephony-bridge-asterisk/
```

The bridge connects:

```text
Cisco CUCM
     ↓
Asterisk
     ↓
AudioSocket
     ↓
Python AI Pipeline
```

The important design decision is that the bridge does not implement a second STT/RAG/LLM/TTS stack.

Instead, `pipeline.py` imports the already existing AI backend modules.

This allows both interfaces to share:

```text
STT
RAG
LLM
Conversation logic
Knowledge base
TTS
```

---

# 10. Cisco CUCM Integration

The expected telephone call flow is:

```text
Cisco IP Phone
      ↓
Cisco CUCM
      ↓
SIP Trunk
      ↓
Asterisk
      ↓
Dialplan
      ↓
AudioSocket
      ↓
AI Voicebot
```

Asterisk is configured as the SIP destination for the CUCM trunk.

The example dialplan routes a configured extension to the AI voicebot.

The actual extension, SIP address, routing rules, and network configuration should be changed for the target environment.

---

# 11. Asterisk AudioSocket

Asterisk's built-in `AudioSocket()` application is used to stream call audio to the Python server.

The Python server listens on the configured AudioSocket address and port.

The telephony audio path uses:

```text
16-bit PCM
8 kHz
Mono
Little-endian
```

The AudioSocket server handles the call lifecycle and audio frames.

The bridge also handles relevant AudioSocket control messages such as:

```text
UUID
Audio
DTMF
Hangup
Error
```

---

# 12. Telephony Voice Activity Detection

Telephone audio is processed using a lightweight RMS-based voice activity detector.

The basic flow is:

```text
Incoming PCM Frames
       ↓
Energy/RMS Calculation
       ↓
Speech Detection
       ↓
Silence Detection
       ↓
End of Utterance
       ↓
STT
```

Important configuration values include:

```text
VAD_ENERGY_THRESHOLD
VAD_SILENCE_MS
VAD_MIN_SPEECH_MS
VAD_MAX_UTTERANCE_MS
```

These values may need tuning for different:

- SIP trunks
- Phones
- Microphones
- Codecs
- Network paths
- Background noise levels

Browser microphone VAD thresholds should not automatically be reused for telephone audio.

---

# 13. Telephony Audio Conversion

TTS providers may return different audio formats and sample rates.

Asterisk's AudioSocket path expects telephone-friendly PCM.

FFmpeg is therefore used by the telephony pipeline to convert generated TTS audio.

The target format is:

```text
Mono
16-bit PCM
8 kHz
```

Audio is then sent back through AudioSocket to Asterisk for playback.

---

# 14. End-to-End Call Flow

A complete telephone conversation follows this sequence:

```text
1. Caller dials the configured AI extension.

2. CUCM routes the call to Asterisk.

3. Asterisk answers the call.

4. Asterisk opens an AudioSocket connection.

5. Python receives the call UUID.

6. Caller speaks.

7. Asterisk streams PCM audio.

8. Telephony VAD detects the end of the caller's turn.

9. PCM audio is prepared for STT.

10. Google Cloud Speech-to-Text generates the transcript.

11. The application determines the language.

12. RAG retrieves relevant knowledge.

13. OpenAI generates the response.

14. Sinhala or English TTS generates audio.

15. FFmpeg converts the audio to telephone PCM.

16. PCM is sent back through AudioSocket.

17. Asterisk plays the response to the caller.

18. The next turn begins.
```

---

# 15. Requirements

## Software

Recommended environment:

```text
Python 3.11+
Ubuntu Linux
Asterisk
FFmpeg
```

The browser client requires a modern browser with microphone and WebSocket support.

## External Services

The system can require:

- OpenAI API
- Google Cloud Speech-to-Text
- Google Cloud Text-to-Speech
- Google Gemini API

The exact services used depend on the selected TTS configuration.

---

# 16. AI Agent Installation

Move into the backend:

```bash
cd ai-agent/backend
```

Create a virtual environment:

```bash
python3 -m venv venv
```

Activate it:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create the environment file:

```bash
cp .env.example .env
```

Configure the required API keys, authentication token, Google Cloud settings, RAG settings, and TTS settings.

Start the backend:

```bash
python main.py
```

The application uses Uvicorn/FastAPI.

For Windows:

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

---

# 17. Google Cloud Configuration

Enable the required Google Cloud APIs:

```text
Cloud Speech-to-Text
Cloud Text-to-Speech
```

Create a service account with the required permissions and download its credential JSON.

Configure:

```text
GOOGLE_APPLICATION_CREDENTIALS
GOOGLE_CLOUD_PROJECT
```

Example:

```text
GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json
GOOGLE_CLOUD_PROJECT=your-project-id
```

Never commit the service-account credential to GitHub.

---

# 18. Asterisk Bridge Installation

Move into the bridge directory:

```bash
cd telephony-bridge-asterisk
```

Create the environment file:

```bash
cp .env.example .env
```

Set:

```text
BACKEND_DIR=/absolute/path/to/ai-agent/backend
```

The backend directory must contain the AI modules used by `pipeline.py`, including the relevant STT, TTS, RAG, and application files.

Install Python dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

FFmpeg must also be installed on the operating system.

On Ubuntu:

```bash
sudo apt update
sudo apt install ffmpeg
```

Asterisk can be installed/configured using:

```bash
chmod +x deploy.sh
./deploy.sh
```

Review the generated/updated PJSIP and dialplan configuration before using it in a production environment.

---

# 19. Starting the AudioSocket Server

From the bridge environment:

```bash
source venv/bin/activate
python3 audiosocket_server.py
```

The server must be able to import the shared AI backend.

The working directory and `BACKEND_DIR` configuration should therefore be correct.

When a call arrives, the server should log a new call connection and then process the caller's speech turn by turn.

---

# 20. CUCM Configuration

The exact CUCM configuration depends on the organization's telephony environment.

The general configuration is:

```text
CUCM
  ↓
SIP Trunk
  ↓
Asterisk
  ↓
Route Pattern
  ↓
AI Extension
```

The CUCM SIP trunk must point to the reachable Asterisk address and SIP port.

The route pattern should send the desired AI extension to the Asterisk SIP trunk.

Also verify that the configured device pool/region allows a compatible G.711 codec between CUCM and Asterisk.

---

# 21. Environment Variables

The project uses `.env` files instead of hardcoding deployment configuration.

Common AI settings include:

```text
OPENAI_API_KEY

AUTH_TOKEN

RAG_ENABLED
RAG_TOP_K
RAG_MIN_SCORE

GOOGLE_APPLICATION_CREDENTIALS
GOOGLE_CLOUD_PROJECT
GOOGLE_CLOUD_LOCATION
GOOGLE_STT_MODEL
GOOGLE_STT_LANGUAGES

GOOGLE_TTS_VOICE
GOOGLE_TTS_VOICE_EN

GEMINI_API_KEY
GEMINI_TTS_MODEL
GEMINI_TTS_FALLBACK_MODEL
GEMINI_TTS_TIMEOUT_S
GEMINI_TTS_MAX_RETRIES
```

Telephony settings include:

```text
BACKEND_DIR
AUDIOSOCKET_HOST
AUDIOSOCKET_PORT

VAD_ENERGY_THRESHOLD
VAD_SILENCE_MS
VAD_MIN_SPEECH_MS
VAD_MAX_UTTERANCE_MS
```

Refer to the component `.env.example` files for the complete configuration supported by the current implementation.

---

# 22. Security

This project can process voice conversations and potentially sensitive business information.

Never commit:

```text
.env
.env.*
service-account.json
*.key
*.pem
__pycache__/
*.pyc
venv/
.venv/
```

Only `.env.example` files containing placeholders should be committed.

Before pushing the repository to GitHub, check:

```bash
git status
```

and:

```bash
git ls-files | grep -E '(^|/)(\.env|service-account\.json)$'
```

If a secret has already been committed to Git history, deleting the file is not enough. Revoke/rotate the credential and clean the history if necessary.

For production deployment, also consider:

- HTTPS/WSS
- SIP/TLS where appropriate
- Network-level access control
- Firewall rules
- Rate limiting
- Secret management
- Least-privilege cloud IAM
- Audit logging
- Sensitive-data redaction
- Monitoring and alerting

---

# 23. Troubleshooting

## Asterisk receives no call

Check the PJSIP endpoint:

```bash
sudo asterisk -rx "pjsip show endpoint cucm-trunk"
```

Then open the Asterisk CLI:

```bash
sudo asterisk -rvvv
```

Verify:

- CUCM route pattern
- SIP trunk destination
- SIP port
- Network routing
- Firewall rules
- Codec compatibility

---

## AudioSocket server receives no audio

Check that the Python server is listening:

```bash
ss -lntp | grep 8090
```

Verify that the Asterisk dialplan uses the correct AudioSocket host and port.

Also check the Asterisk console for AudioSocket errors.

---

## STT does not detect speech

The telephony VAD threshold is a common cause.

Tune:

```text
VAD_ENERGY_THRESHOLD
VAD_SILENCE_MS
VAD_MIN_SPEECH_MS
```

Test using real telephone audio rather than only a browser microphone.

---

## Choppy or corrupted audio

Check:

- Sample rate
- PCM sample width
- Mono/stereo conversion
- Endianness
- FFmpeg output
- Asterisk codec configuration
- Network latency and jitter

The AudioSocket playback path should receive:

```text
8 kHz
16-bit
Mono PCM
```

---

## RAG returns poor results

Check:

```text
RAG_ENABLED
RAG_TOP_K
RAG_MIN_SCORE
```

Then verify the knowledge-base Markdown files contain clear, relevant, authoritative information.

If the knowledge base has changed substantially, rebuild or invalidate the local embedding cache as required by the current RAG implementation.

---

# 24. Current Limitations

The current implementation is suitable for development and controlled/single-instance deployment, but additional work is recommended before large-scale production deployment.

Current limitations include:

- Telephone-side barge-in is not implemented.
- Telephone conversations are turn-based.
- DTMF frames are handled/logged but are not connected to business actions.
- Session state is kept in process memory.
- Horizontal scaling requires external/shared session state.
- There is no distributed rate limiter.
- Production metrics and tracing are not yet included.
- VAD thresholds require tuning for different telephone environments.
- SIP/TLS configuration depends on the target network.
- Production secrets management should be added.

---

# 25. Scalability

For higher call volume, the architecture can be extended with:

```text
                 Load Balancer
                      │
          ┌───────────┼───────────┐
          ▼           ▼           ▼
       AI Node 1   AI Node 2   AI Node 3
          │           │           │
          └───────────┼───────────┘
                      ▼
                    Redis
                      │
               Shared Sessions
```

Potential improvements include:

- Redis session storage
- Multiple AudioSocket workers
- Containerization
- Horizontal scaling
- Centralized logging
- Prometheus metrics
- OpenTelemetry tracing
- Health checks
- Automatic service recovery
- Secrets manager integration

---

# 26. Testing

The project should be tested at multiple levels.

## AI Backend

Test:

- Sinhala STT
- English STT
- Language detection
- RAG retrieval
- LLM responses
- Sinhala TTS
- English TTS

## Browser Voice Agent

Test:

- Microphone permissions
- WebSocket connection
- Voice detection
- Silence detection
- Response playback
- Barge-in
- Multiple sessions

## Telephony

Test:

- CUCM → Asterisk SIP signaling
- Asterisk dialplan
- AudioSocket connection
- PCM reception
- VAD
- STT
- RAG
- LLM
- TTS
- FFmpeg conversion
- AudioSocket playback

## End-to-End

The final test should verify:

```text
Cisco Phone
    ↓
CUCM
    ↓
Asterisk
    ↓
AudioSocket
    ↓
AI Backend
    ↓
AudioSocket
    ↓
Asterisk
    ↓
CUCM
    ↓
Cisco Phone
```

---

# 27. Performance

Voicebot responsiveness depends on the complete processing chain:

```text
Caller stops speaking
        ↓
VAD
        ↓
STT
        ↓
RAG
        ↓
LLM
        ↓
TTS
        ↓
FFmpeg
        ↓
AudioSocket
        ↓
Caller hears response
```

Latency can be reduced by:

- Using appropriate cloud regions
- Keeping prompts concise
- Limiting unnecessary retrieved context
- Limiting LLM response length
- Avoiding unnecessary audio conversions
- Streaming audio where possible
- Keeping the telephony and AI servers close to required network services

Network latency between CUCM and Asterisk can significantly affect perceived response time.

---

# 28. Development Principles

## One Shared AI Pipeline

The browser and telephone interfaces should use the same core AI logic.

```text
Browser ───────┐
               ├── STT → RAG → LLM → TTS
Asterisk ──────┘
```

This avoids duplicated business logic.

## Per-Call State

Every active call must have isolated conversation state.

```text
Call UUID → Conversation History
```

## Configuration Through Environment Variables

Deployment-specific values and credentials belong in `.env`.

Source code should not contain:

- API keys
- Passwords
- Cloud credentials
- Environment-specific secrets
- Private network credentials

## Modular Components

The system separates:

```text
Frontend
   ↓
AI Backend
   ↓
STT / RAG / LLM / TTS
   ↓
Telephony Bridge
   ↓
Asterisk / CUCM
```

This allows each layer to be tested and maintained independently.

---

# 29. Repository Safety Before GitHub Push

Before creating the public repository, inspect the project for credentials and generated files.

Run:

```bash
git status
```

Then check for potentially sensitive files:

```bash
find . -name ".env" -o -name "service-account.json"
```

Also check for Python cache files:

```bash
find . -type d -name "__pycache__"
```

Remove them from the repository before committing.

A recommended `.gitignore` is:

```gitignore
# Environment files
.env
.env.*
!.env.example

# Google Cloud credentials
service-account.json
*.key
*.pem

# Python
__pycache__/
*.py[cod]
*.pyo

# Virtual environments
venv/
.venv/

# Logs
*.log

# Local caches
kb_cache/

# OS/editor files
.DS_Store
.vscode/
.idea/
```

---

# 30. Project Status

```text
[x] Browser voice agent
[x] Persistent WebSocket voice transport
[x] Sinhala speech recognition
[x] English speech recognition
[x] RAG knowledge retrieval
[x] Local embedding cache
[x] OpenAI conversational LLM
[x] Sinhala TTS
[x] English TTS
[x] Browser-side VAD
[x] Browser barge-in
[x] Per-session browser state
[x] Authentication
[x] Origin validation
[x] Structured logging
[x] Cisco CUCM integration
[x] Asterisk SIP integration
[x] Asterisk AudioSocket integration
[x] Telephony-side VAD
[x] Per-call conversation state
[x] Telephone audio transcoding
[x] Shared AI pipeline between web and telephony

[ ] Telephone-side barge-in
[ ] DTMF business actions
[ ] Distributed session storage
[ ] Horizontal scaling
[ ] Production metrics/tracing
[ ] Production secrets management
```

---

# 31. Documentation

Detailed component documentation is available in:

```text
ai-agent/README.md
telephony-bridge-asterisk/README.md
ai-agent/backend/knowledge_base/README.md
```

Use those files for component-specific configuration and operational details.

---

# License

Add the appropriate project license before publishing the repository.

For example:

```text
MIT License
```

If this project belongs to an organization or commercial product, use the license and ownership terms required by that organization.

---

# Disclaimer

This project is intended for development, research, testing, and controlled deployment.

If used for banking or other sensitive customer-facing applications, the knowledge base, AI responses, security controls, authentication, privacy controls, logging, compliance requirements, and operational procedures must be reviewed and validated before production use.

Do not use sample or placeholder knowledge-base information as authoritative financial or customer-facing information.
