# VoicePrint ID - Voice-Based Authentication (Demo)

A lightweight Streamlit app that enrolls a voiceprint and verifies a speaker using a pretrained local model (Resemblyzer/GE2E encoder). No audio is sent to external services; embeddings and checks run locally.

## Features
- Record audio in-browser (no extra desktop apps)
- Enroll a user’s voiceprint and save it locally under `.data/voiceprints/`
- Verify by comparing new audio to the enrolled voiceprint using cosine similarity
- Optional liveness challenge: simple random numeric phrase (manual confirmation)

## Quickstart

1) Create a virtual environment (optional but recommended), then install deps:

```powershell
# From repo root
python -m venv .venv ; .\.venv\Scripts\Activate.ps1 ; pip install -r requirements.txt
```

2) Run the app:

```powershell
streamlit run streamlit_app.py
```

3) In your browser:
- Select a username
- Enroll: record 3–5 seconds of speech in a quiet environment
- Verify: record again; you’ll see similarity and a pass/fail gate

Notes:
- The first run will download a small pretrained encoder (Resemblyzer) locally.
 - The first time you compute an embedding, it may take 10–30 seconds due to JIT warmup; subsequent runs are much faster.
- Everything runs on-device; no external audio APIs are used.

## Project Structure
- `streamlit_app.py` - Streamlit UI and flow (enroll/verify)
- `app/voiceprint.py` - Embedding utilities (lazy model load)
- `app/audio_utils.py` - Audio byte decoding, mono conversion, resampling
- `app/similarity.py` - Cosine similarity and decision helper
- `.data/` - Local storage for enrolled voiceprints (git-ignored)

## Security & Privacy
- Audio stays local in your browser/session and on your machine
- No credentials or secrets are stored
- `.data/` is git-ignored by default

## Troubleshooting
- Microphone permissions: Allow the browser to use your mic.
- First-time model download is slow: it’s a one-time step.
- Windows build issues for `torch`: ensure Python 3.10–3.11, 64-bit. CPU-only Torch will be installed by default.

## License
Demo code for demo/POC use. No warranty.
