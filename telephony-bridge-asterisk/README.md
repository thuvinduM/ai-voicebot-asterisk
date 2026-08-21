# Nexbot Cisco Bridge (Asterisk + AudioSocket)

Connects your CUCM extension to the Nexbot voice bot so an incoming call
gets answered by the AI instead of ringing a phone. No FreeSWITCH, no
Asterisk source build — `AudioSocket` ships in the standard Asterisk apt
package.

Built for this deployment:
- Ubuntu server `aibots`, reachable at Tailscale IP `100.87.129.103`
- CUCM at `172.25.162.15` (reachable over a Tailscale subnet route,
  ~160-290ms RTT measured — see "Latency note" at the bottom)
- Live-agent handoff (chatbot → Finesse) is unrelated to this and keeps
  working exactly as it does now; this only handles the phone-call leg.

## Layout

```
telephony-bridge-asterisk/
├── asterisk-config/
│   ├── pjsip.conf.append          # append to /etc/asterisk/pjsip.conf
│   └── extensions.conf.append     # append to /etc/asterisk/extensions.conf
├── audiosocket_server.py          # the bridge — STT/RAG/LLM/TTS per turn
├── pipeline.py                    # imports your existing backend/ code as-is
├── requirements.txt
├── .env.example
└── deploy.sh                      # does steps 1-4 below in one go
```

## 1. Copy this to the server

From your local machine (wherever this zip is):
```bash
scp -r telephony-bridge-asterisk thuvindu@100.87.129.103:~/
```

## 2. SSH in and point BACKEND_DIR at your real Nexbot backend

```bash
ssh thuvindu@100.87.129.103
cd ~/telephony-bridge-asterisk
cp .env.example .env
nano .env      # set BACKEND_DIR to the absolute path of your Nexbot backend/
               # folder (the one with google_voice.py, gemini_voice.py, rag.py,
               # main.py, service-account.json, knowledge_base/, .env)
```

## 3. Install Asterisk + the trunk/dialplan

```bash
chmod +x deploy.sh
./deploy.sh
```
This installs Asterisk, appends the pjsip/dialplan config (idempotent —
safe to re-run), and reloads.

**Then in CUCM Admin:**
- Device → Trunk → Add New → SIP Trunk → Destination Address `100.87.129.103`,
  Port `5060` → Save → Reset.
- Call Routing → Route Pattern → `8500` (or your chosen number) → Route
  List = the trunk above → Save.
- Confirm the trunk's device pool region allows G.711 to Asterisk's region.

## 4. Run the bridge

```bash
cd ~/telephony-bridge-asterisk
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cd "$(grep BACKEND_DIR .env | cut -d= -f2)"   # run with CWD = backend/, same as the web app
python3 ~/telephony-bridge-asterisk/audiosocket_server.py
```

## 5. Test

Dial `8500` from any internal CUCM phone/extension. Watch the terminal:
`[CALL <uuid>] connected` → speak → `caller said: '...'` → reply plays.

```bash
# separately, while a test call is active, sanity-check the trunk:
sudo asterisk -rx "pjsip show endpoint cucm-trunk"
```

## Troubleshooting

- **No transcript / bot never responds:** raise/lower `VAD_ENERGY_THRESHOLD`
  in `.env` — telephony line levels differ a lot from browser mic. Temporarily
  log `rms` inside `_rms16()` in `audiosocket_server.py` on one call to see
  real values.
- **Call never reaches Asterisk at all:** check
  `sudo asterisk -rx "pjsip show endpoint cucm-trunk"` shows no active
  channel and Asterisk's log (`sudo asterisk -rvvv`) shows nothing when you
  call — that means CUCM can't reach `100.87.129.103:5060`. Since CUCM sits
  behind a Tailscale *subnet route* rather than being a tailnet node itself,
  confirm the return path works (ask whoever manages that subnet router).
- **Choppy/garbled audio:** check `tailscale ping 172.25.162.15` for
  `via DERP` (relayed) vs a direct IP — relayed adds latency/jitter.

## Latency note

Measured RTT to CUCM was 160-290ms over the Tailscale route. That's fine for
this bot's turn-based design (bot fully finishes speaking before listening
again — see "Known limitations" below), but it does mean the pause after the
caller stops talking will feel a bit longer than on a LAN. If it feels too
sluggish once live, the fix is on the network side (closer subnet router /
direct Tailscale peering to CUCM's box), not the bot code.

## Known limitations (v1)

- No barge-in — the bot finishes its reply before it starts listening again.
- One turn at a time per call (fine for sequential conversation).
- No DTMF-driven actions wired up yet (frames are logged, not acted on).
- No TLS on the CUCM↔Asterisk trunk yet — fine over the Tailscale tunnel for
  now since that's already encrypted at the network layer; revisit if this
  ever runs over an untrusted network.
