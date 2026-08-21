const API_BASE = "http://127.0.0.1:8000";

const startBtn     = document.getElementById("startBtn");
const stopBtn      = document.getElementById("stopBtn");
const statusText   = document.getElementById("statusText");
const logBox       = document.getElementById("log");
const micIndicator = document.getElementById("micIndicator");

let mediaRecorder         = null;
let audioChunks           = [];
let isConversationRunning = false;
let awaitingAgentReply    = false;

// Audio queue
let audioQueue            = [];
let isPlayingAudio         = false;
let currentAudio           = null;   // track the playing Audio element so we can stop it
let currentPlaybackResolve = null;   // lets clearAudioQueue() unblock drainQueue() on interrupt

// In-flight request to /api/voice, so we can cancel it on barge-in
let conversationTurnController = null;

// VAD state (used to detect when the USER has stopped talking, ending their turn)
let audioContext = null;
let analyser     = null;
let silenceTimer = null;
let hasSpoken    = false;
let vadRunning   = false;

// Barge-in monitor state (used to detect when the user starts talking
// WHILE the bot is actually speaking, so we can interrupt it)
let bargeInMonitorRunning = false;
let bargeInSince          = null;

// Adaptive noise floor: instead of one fixed magic number, we track the
// room's ambient noise level continuously (an exponential moving average
// that only adapts during quiet periods) and require the mic level to jump
// clearly ABOVE that floor before we count it as real speech. This is what
// was missing before — a fixed threshold that's fine in a quiet room will
// false-trigger constantly in a room with a fan, AC, traffic, etc.
let noiseFloor = 0.004;               // seed value, recalibrated on mic init
const NOISE_FLOOR_ALPHA = 0.02;       // how fast the floor adapts (slow)

function updateNoiseFloor(rms) {
  // Only let the floor drift toward the CURRENT level when that level is
  // itself close to the existing floor. A loud spike (real speech) is far
  // above 3x the floor, so it's ignored here and can't drag the floor up.
  if (rms < noiseFloor * 3 + 0.01) {
    noiseFloor = noiseFloor * (1 - NOISE_FLOOR_ALPHA) + rms * NOISE_FLOOR_ALPHA;
  }
}

// ── VAD tuning ────────────────────────────────────────────────────────────────
// If the agent cuts you off mid-sentence → raise SILENCE_DELAY_MS (e.g. 2500)
// If it never stops recording            → lower SILENCE_THRESHOLD (e.g. 0.008)
const SILENCE_THRESHOLD = 0.012;
const SILENCE_DELAY_MS  = 1000;   // was 2000 — shortened to cut perceived latency
const MIN_RECORD_MS     = 600;
const MAX_RECORD_MS     = 12000;

// ── Barge-in tuning ───────────────────────────────────────────────────────────
// Trigger requires BOTH: rms above an absolute floor (so dead silence never
// triggers) AND rms above (noiseFloor * BARGE_IN_MULTIPLIER) — a relative
// jump over whatever this specific room's ambient noise is right now. Also
// requires that level to be sustained for BARGE_IN_SUSTAIN_MS, so a single
// cough, door slam, or click doesn't interrupt the bot.
const BARGE_IN_MULTIPLIER  = 4.0;   // must be 4x the ambient noise floor
const BARGE_IN_ABS_MIN     = 0.018; // absolute safety floor regardless of room
const BARGE_IN_SUSTAIN_MS  = 300;   // was 180ms — noise spikes rarely hold this long
// ─────────────────────────────────────────────────────────────────────────────

function appendLog(role, text) {
  const div = document.createElement("div");
  div.innerHTML = `<strong>${role}:</strong> ${text}`;
  logBox.appendChild(div);
  logBox.scrollTop = logBox.scrollHeight;
}

function setIdle(message) {
  statusText.innerText       = message;
  micIndicator.style.display = "none";
  startBtn.disabled          = false;
  startBtn.innerText         = "▶ Start agent";
  stopBtn.style.display      = "none";
}

// ── Audio queue ───────────────────────────────────────────────────────────────

// format is "wav" (Gemini TTS, used for Sinhala) or "mp3" (Google Cloud
// TTS, used for English) — the two providers return different containers,
// so the blob's MIME type has to match whichever one actually sent this
// chunk or the browser can't decode it. Defaults to wav for back-compat
// with any caller that doesn't pass a format.
function enqueueAudioB64(b64, format = "wav") {
  const bytes    = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
  const mimeType = format === "mp3" ? "audio/mpeg" : "audio/wav";
  const blob     = new Blob([bytes], { type: mimeType });
  audioQueue.push(URL.createObjectURL(blob));
  if (!isPlayingAudio) drainQueue();
}

async function drainQueue() {
  if (!audioQueue.length) {
    isPlayingAudio = false;
    currentAudio   = null;
    if (isConversationRunning && !awaitingAgentReply) listenOnce();
    return;
  }
  isPlayingAudio = true;
  const url = audioQueue.shift();
  const audio = new Audio(url);
  currentAudio = audio;
  await new Promise(resolve => {
    currentPlaybackResolve = resolve;
    audio.onended = () => { URL.revokeObjectURL(url); resolve(); };
    audio.onerror = () => { URL.revokeObjectURL(url); resolve(); };
    audio.play().catch(resolve);
  });
  currentPlaybackResolve = null;
  currentAudio = null;
  drainQueue();
}

function clearAudioQueue() {
  // Stop whatever is playing right now
  if (currentAudio) {
    currentAudio.pause();
    currentAudio = null;
  }
  // Revoke any queued blob URLs
  audioQueue.forEach(url => URL.revokeObjectURL(url));
  audioQueue     = [];
  isPlayingAudio = false;

  // Unblock drainQueue()'s pending await so it doesn't hang forever
  // waiting for an "onended" event that pause() never fires.
  if (currentPlaybackResolve) {
    const resolve = currentPlaybackResolve;
    currentPlaybackResolve = null;
    resolve();
  }
}

// ── VAD (end of user's turn) ──────────────────────────────────────────────────

function startVAD() {
  if (!analyser || vadRunning) return;
  vadRunning = true;
  hasSpoken  = false;
  const buf       = new Float32Array(analyser.fftSize);
  const startTime = Date.now();

  function tick() {
    if (!vadRunning || !mediaRecorder || mediaRecorder.state !== "recording") {
      vadRunning = false;
      return;
    }
    if (Date.now() - startTime > MAX_RECORD_MS) { stopRecording(); return; }

    analyser.getFloatTimeDomainData(buf);
    const rms = Math.sqrt(buf.reduce((s, v) => s + v * v, 0) / buf.length);

    if (rms > SILENCE_THRESHOLD) {
      hasSpoken = true;
      if (silenceTimer) { clearTimeout(silenceTimer); silenceTimer = null; }
    } else if (hasSpoken && !silenceTimer) {
      silenceTimer = setTimeout(stopRecording, SILENCE_DELAY_MS);
    }

    requestAnimationFrame(tick);
  }

  setTimeout(() => requestAnimationFrame(tick), MIN_RECORD_MS);
}

function stopRecording() {
  vadRunning = false;
  if (silenceTimer) { clearTimeout(silenceTimer); silenceTimer = null; }
  if (mediaRecorder && mediaRecorder.state === "recording") mediaRecorder.stop();
}

// ── Barge-in monitor (interrupt the bot mid-sentence) ─────────────────────────
// Runs continuously for the whole conversation. Only actively watches for an
// interruption while the bot's TTS audio is actually playing — NOT during
// the silent "Thinking…" gap, since there's nothing to interrupt there and
// it only gives background noise a longer window to false-trigger. Whenever
// it's not actively bot-busy, it uses the mic level to keep the ambient
// noise floor up to date instead.

function startBargeInMonitor() {
  if (!analyser || bargeInMonitorRunning) return;
  bargeInMonitorRunning = true;
  bargeInSince          = null;
  const buf = new Float32Array(analyser.fftSize);

  function tick() {
    if (!bargeInMonitorRunning) return;

    const recording  = mediaRecorder && mediaRecorder.state === "recording";
    const botTalking = isPlayingAudio && !recording;

    analyser.getFloatTimeDomainData(buf);
    const rms = Math.sqrt(buf.reduce((s, v) => s + v * v, 0) / buf.length);

    if (botTalking) {
      const dynamicThreshold = Math.max(BARGE_IN_ABS_MIN, noiseFloor * BARGE_IN_MULTIPLIER);
      if (rms > dynamicThreshold) {
        if (!bargeInSince) bargeInSince = Date.now();
        if (Date.now() - bargeInSince > BARGE_IN_SUSTAIN_MS) {
          bargeInSince = null;
          handleBargeIn();
        }
      } else {
        bargeInSince = null;
      }
    } else {
      bargeInSince = null;
      // Bot isn't talking right now (idle, thinking, or user recording their
      // own turn) — safe moment to keep learning what "quiet" sounds like.
      if (!recording) updateNoiseFloor(rms);
    }

    requestAnimationFrame(tick);
  }

  requestAnimationFrame(tick);
}

function stopBargeInMonitor() {
  bargeInMonitorRunning = false;
  bargeInSince          = null;
}

function handleBargeIn() {
  appendLog("System", "⏸ interrupted — listening…");

  // 1. Stop whatever the bot is currently saying, right now.
  clearAudioQueue();

  // 2. Cancel the in-flight /api/voice request, if the bot was still
  //    thinking/streaming a reply when the user started talking.
  if (conversationTurnController) {
    conversationTurnController.abort();
    conversationTurnController = null;
  }
  awaitingAgentReply = false;

  // 3. Immediately start capturing the user's new utterance. We lose the
  //    first ~150-200ms of it (the sustain window above), which is the
  //    normal trade-off for barge-in detection without a dedicated VAD model.
  if (isConversationRunning) listenOnce();
}

// Samples ambient room noise for ~1s right after the mic connects, so
// noiseFloor starts at a realistic value instead of the seed guess. Ask the
// user to stay quiet for a second, or just call this before they start
// talking (e.g. while "Starting…" is showing).
async function calibrateNoiseFloor() {
  if (!analyser) return;
  const buf = new Float32Array(analyser.fftSize);
  const samples = [];
  const start = Date.now();

  while (Date.now() - start < 800) {
    analyser.getFloatTimeDomainData(buf);
    const rms = Math.sqrt(buf.reduce((s, v) => s + v * v, 0) / buf.length);
    samples.push(rms);
    await new Promise(r => setTimeout(r, 50));
  }

  if (samples.length) {
    samples.sort((a, b) => a - b);
    // Median of the quiet sample is a more robust seed than the mean —
    // a stray sound during calibration won't skew it much.
    noiseFloor = samples[Math.floor(samples.length / 2)] || noiseFloor;
  }
}

// ── Mic init ──────────────────────────────────────────────────────────────────

async function initMic() {
  if (mediaRecorder) return true;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl:  true,
      },
    });

    audioContext = new AudioContext();
    analyser     = audioContext.createAnalyser();
    analyser.fftSize = 512;
    audioContext.createMediaStreamSource(stream).connect(analyser);

    const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
      ? "audio/webm;codecs=opus"
      : "audio/webm";

    mediaRecorder = new MediaRecorder(stream, { mimeType });
    mediaRecorder.ondataavailable = e => { if (e.data.size > 0) audioChunks.push(e.data); };
    mediaRecorder.onstop          = () => { micIndicator.style.display = "none"; handleTurn(); };

    await calibrateNoiseFloor();
    return true;
  } catch (err) {
    console.error(err);
    statusText.innerText = "Microphone permission denied or unavailable.";
    return false;
  }
}

// ── Turn handler (SSE consumer) ───────────────────────────────────────────────

async function handleTurn() {
  if (!audioChunks.length) { listenOnce(); return; }

  const blob = new Blob(audioChunks, { type: "audio/webm" });
  audioChunks        = [];
  awaitingAgentReply = true;
  statusText.innerText = "Thinking…";

  const formData = new FormData();
  formData.append("file", blob, "audio.webm");

  const controller = new AbortController();
  conversationTurnController = controller;

  let response;
  try {
    response = await fetch(`${API_BASE}/api/voice`, {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });
  } catch (err) {
    if (err.name === "AbortError") return; // interrupted before the response even started
    console.error(err);
    statusText.innerText = "Network error.";
    awaitingAgentReply = false;
    return;
  }

  if (!response.ok) {
    statusText.innerText = `Server error ${response.status}.`;
    awaitingAgentReply = false;
    return;
  }

  const reader  = response.body.getReader();
  const decoder = new TextDecoder();
  let sseBuffer = "";
  let fullReply = "";

  statusText.innerText = "Agent speaking…";

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!isConversationRunning || controller.signal.aborted) { reader.cancel(); break; }

      sseBuffer += decoder.decode(value, { stream: true });
      const parts = sseBuffer.split("\n\n");
      sseBuffer   = parts.pop();

      for (const part of parts) {
        const line = part.trim();
        if (!line.startsWith("data: ")) continue;
        let evt;
        try { evt = JSON.parse(line.slice(6)); } catch { continue; }

        if (evt.type === "meta") {
          if (evt.transcript) appendLog("You", evt.transcript);

        } else if (evt.type === "audio") {
          if (evt.text && !evt.trouble) fullReply += evt.text + " ";
          if (evt.trouble) appendLog("System", `⚠ ${evt.text}`);
          enqueueAudioB64(evt.b64, evt.format);

        } else if (evt.type === "done") {
          if (fullReply) appendLog("Agent", fullReply.trim());
          awaitingAgentReply = false;
          if (!isPlayingAudio && isConversationRunning) listenOnce();
        }
      }
    }
  } catch (err) {
    if (err.name !== "AbortError") console.error(err);
  } finally {
    if (conversationTurnController === controller) conversationTurnController = null;
  }
}

// ── Conversation control ──────────────────────────────────────────────────────

function listenOnce() {
  if (
    !mediaRecorder ||
    !isConversationRunning ||
    isPlayingAudio ||
    awaitingAgentReply ||
    mediaRecorder.state === "recording"
  ) return;

  statusText.innerText       = "Listening… please speak.";
  micIndicator.style.display = "inline-flex";
  audioChunks                = [];
  mediaRecorder.start();
  startVAD();
}

async function startConversation() {
  const ok = await initMic();
  if (!ok) return;

  isConversationRunning = true;
  startBtn.disabled     = true;
  startBtn.innerText    = "Agent running…";
  stopBtn.style.display = "inline-flex";
  statusText.innerText  = "Starting…";

  startBargeInMonitor();

  try {
    const resp = await fetch(`${API_BASE}/api/start`, { method: "POST" });
    if (!resp.ok) { statusText.innerText = "Error starting agent."; return; }
    const { reply_text, audio_base64, audio_format } = await resp.json();
    appendLog("Agent", reply_text);
    statusText.innerText = "Agent speaking…";
    enqueueAudioB64(audio_base64, audio_format);
  } catch (err) {
    console.error(err);
    statusText.innerText = "Network error when starting agent.";
  }
}

function stopConversation() {
  isConversationRunning = false;
  awaitingAgentReply    = false;

  stopBargeInMonitor();
  if (conversationTurnController) {
    conversationTurnController.abort();
    conversationTurnController = null;
  }
  stopRecording();
  clearAudioQueue();

  setIdle("Conversation ended. Click Start agent to begin again.");
}

// ── Button listeners ──────────────────────────────────────────────────────────

startBtn.addEventListener("click", () => {
  if (!isConversationRunning) startConversation();
});

stopBtn.addEventListener("click", stopConversation);