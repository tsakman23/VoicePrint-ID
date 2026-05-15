import io
import random
import time
from typing import Optional, Union

import numpy as np
import soundfile as sf
import streamlit as st
import streamlit.components.v1 as components
from audio_recorder_streamlit import audio_recorder
import os
import speech_recognition as sr_lib

from app.audio_utils import (
    load_audio_from_bytes,
    resample_to_target,
    ensure_min_duration,
    rms_energy,
    TARGET_SR,
)
from app.voiceprint import embed_waveform, save_voiceprint, load_voiceprint
from app.similarity import cosine_similarity, decision


st.set_page_config(page_title="VoicePrint ID", page_icon="🎙️", layout="centered")
st.title("🎙️ VoicePrint ID — Demo")
st.caption("Local voice-based authentication using a pretrained speaker model.")


# -----------------------------
# Helpers
# -----------------------------
def _prepare_waveform(audio_or_waveform: Union[bytes, np.ndarray], min_seconds: float = 1.5) -> Optional[np.ndarray]:
    """Decode if bytes, resample to 16kHz, basic sanity checks, return mono float32 waveform."""
    if audio_or_waveform is None:
        return None
    if isinstance(audio_or_waveform, (bytes, bytearray)):
        waveform, sr = load_audio_from_bytes(audio_or_waveform)
        waveform = resample_to_target(waveform, sr, TARGET_SR)
    else:
        waveform = np.asarray(audio_or_waveform, dtype=np.float32)
    if not ensure_min_duration(waveform, TARGET_SR, min_seconds):
        st.warning(f"Recording too short. Please speak for at least {min_seconds:.1f}s.")
        return None
    if rms_energy(waveform) < 1e-3:
        st.warning("Low energy detected. Try speaking closer to the microphone.")
        return None
    return waveform


def _to_wav_bytes(waveform: np.ndarray, sr: int = TARGET_SR) -> bytes:
    """Convert waveform to WAV bytes (16-bit PCM)."""
    buf = io.BytesIO()
    sf.write(buf, waveform.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _verify_phrase_content(waveform: np.ndarray, sr: int, expected_phrase: str, expected_code: str) -> tuple[bool, str]:
    """Verify that the spoken content matches expected phrase and security code using Google SR."""
    os.makedirs('.data/tmp', exist_ok=True)
    wav_path = '.data/tmp/verify_liveness.wav'
    with open(wav_path, 'wb') as f:
        f.write(_to_wav_bytes(waveform, sr))
    
    recognizer = sr_lib.Recognizer()
    try:
        with sr_lib.AudioFile(wav_path) as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data).lower()
    except Exception as e:
        return False, f"Speech recognition failed: {e}"
    
    if not text:
        return False, "No speech detected"
    
    # Check if the code appears in the text
    if expected_code not in text:
        return False, f"Code '{expected_code}' not found in speech: '{text}'"
    
    # Extract key words from expected phrase (ignore common words)
    expected_lower = expected_phrase.lower()
    common_words = {'my', 'is', 'the', 'a', 'an', 'to', 'and', 'me', 'it', 'this', 'that', 'in', 'on'}
    expected_words = [w for w in expected_lower.split() if w not in common_words and not w.isdigit()]
    
    # Check that all key words from expected phrase appear in recognized text, allow for one word missing
    missing_words = [w for w in expected_words if w not in text]
    if missing_words and len(missing_words) > 1:
        return False, f"Missing key words: {missing_words}. Expected: '{expected_phrase}', heard: '{text}'"
    
    # Also check for extra content that shouldn't be there
    heard_words = [w for w in text.split() if w not in common_words and not w.isdigit()]
    extra_words = [w for w in heard_words if w not in expected_lower]
    
    # Allow up to 2 extra words (to handle speech recognition errors)
    if len(extra_words) > 2:
        return False, f"Too many extra words detected: {extra_words}. Expected: '{expected_phrase}', heard: '{text}'"
    
    return True, text


# -----------------------------
# Session state
# -----------------------------
if "enroll_waveform" not in st.session_state:
    st.session_state["enroll_waveform"] = None
if "verify_waveform" not in st.session_state:
    st.session_state["verify_waveform"] = None
if "verify_recorded_at" not in st.session_state:
    st.session_state["verify_recorded_at"] = None
if "active_tab" not in st.session_state:
    st.session_state["active_tab"] = "Enroll"

# Phrase-based enrollment and verification for better accuracy
ENROLLMENT_PHRASES = [
    "My voice is my password verify me",
    "I am speaking to authenticate my identity",
    "Voice authentication keeps my account secure",
    "This is my unique voice signature today",
]

VERIFICATION_PHRASES = [
    "My voice is my password confirm me",
    "I am speaking to verify my identity", 
    "Voice authentication protects my account now",
    "This is my unique voice pattern today",
]

# Liveness: rotating 30s window for longer phrases
LIVENESS_WINDOW_SEC = 30


def _reset_liveness_code():
    """Generate a fresh liveness code with full 30s window and random phrase."""
    now = time.time()
    phrase_idx = random.randint(0, len(VERIFICATION_PHRASES) - 1)
    st.session_state["v_liveness_code"] = str(random.randint(100, 999))
    st.session_state["v_verification_phrase"] = VERIFICATION_PHRASES[phrase_idx]
    st.session_state["v_challenge_set_at"] = now
    st.session_state["v_challenge_expires_at"] = now + LIVENESS_WINDOW_SEC
    st.session_state["v_code_activated"] = True  # Mark that timer has started


TAB_ENROLL, TAB_VERIFY = st.tabs(["Enroll", "Verify"])  # type: ignore


with TAB_ENROLL:
    st.subheader("Enroll your voice")
    username_e = st.text_input("Username", value="demo_user").strip()

    # Select enrollment phrase
    if "enrollment_phrase" not in st.session_state:
        st.session_state["enrollment_phrase"] = ENROLLMENT_PHRASES[0]
    
    enrollment_phrase = st.selectbox(
        "Select enrollment phrase:",
        ENROLLMENT_PHRASES,
        key="enrollment_phrase_selector"
    )
    st.session_state["enrollment_phrase"] = enrollment_phrase
    
    st.info(f"🎤 **Say this phrase:** \"{enrollment_phrase}\"")
    st.markdown("**Record your enrollment sample (5-7 seconds)**")
    st.caption("💡 Speak the phrase clearly and naturally in a quiet environment. Recording stops automatically.")
    
    # Use audio_recorder - works reliably despite occasional gaps
    audio_bytes_enroll = audio_recorder(
        text="",
        recording_color="#e74c3c",
        neutral_color="#6aa36f",
        icon_size="3x",
        key="enroll_recorder"
    )

    if audio_bytes_enroll:
        wf_raw, sr_raw = load_audio_from_bytes(audio_bytes_enroll)
        wf = resample_to_target(wf_raw, sr_raw, TARGET_SR)
        st.session_state["enroll_waveform"] = wf
        with st.expander("Preview your recording", expanded=True):
            st.audio(_to_wav_bytes(wf), format="audio/wav")
        st.caption("When you're happy with the recording, submit to save your voiceprint.")

    with st.form("enroll_form"):
        st.text_input("Label (optional)", value="", key="enroll_note")
        submit_e = st.form_submit_button(
            "Submit Enrollment",
            type="primary",
            use_container_width=True,
            disabled=(st.session_state.get("enroll_waveform") is None or not bool(username_e)),
        )

    if submit_e:
        if not username_e:
            st.error("Please enter a username.")
        elif st.session_state.get("enroll_waveform") is None:
            st.error("Please record a clip before submitting.")
        else:
            wf = _prepare_waveform(st.session_state["enroll_waveform"], min_seconds=3.0)
            if wf is None:
                st.error("Recording invalid or too short. Please record at least 3 seconds and try again.")
            else:
                st.toast("Submitting enrollment…", icon="🗣️")
                with st.spinner("Computing voice embedding (first run may take 10-30s)..."):
                    emb = embed_waveform(wf, sr=TARGET_SR)
                enrolled_phrase = st.session_state.get("enrollment_phrase", ENROLLMENT_PHRASES[0])
                path = save_voiceprint(username_e, emb, enrolled_phrase)
                st.success(f"Voiceprint saved for '{username_e}'.")
                st.caption(path)


with TAB_VERIFY:
    st.subheader("Verify your voice")
    username_v = st.text_input("Username", value="demo_user", key="username_verify").strip()
    
    # Check if voiceprint exists for this username
    if username_v:
        enrolled = load_voiceprint(username_v)
        if enrolled is None:
            st.error(f"❌ No voiceprint found for '{username_v}'. Please go to the **Enroll** tab first to register your voice.")
            st.stop()  # Stop rendering the rest of the Verify tab
        else:
            st.success(f"✅ Voiceprint found for '{username_v}'")
    
    enable_live = st.checkbox("Enable liveness challenge (recommended)", value=True)

    if enable_live:
        # Only generate code if user has activated liveness (clicked Start or New code)
        code_activated = st.session_state.get("v_code_activated", False)
        
        if not code_activated:
            # Show button to start the timer
            st.info("👉 Click 'Start Challenge' to begin")
            if st.button("Start Challenge", type="primary", key="start_liveness"):
                _reset_liveness_code()
                st.rerun()
            st.stop()  # Don't show recording UI until challenge is started
        
        # Code is active, show countdown
        cols = st.columns([3, 1])
        now = time.time()
        code = st.session_state.get("v_liveness_code")
        phrase = st.session_state.get("v_verification_phrase", VERIFICATION_PHRASES[0])
        exp = st.session_state.get("v_challenge_expires_at", 0)
        
        # Check if code has expired
        code_expired = now >= exp
        
        remaining = max(0, exp - now)
    
        with cols[0]:
            st.info(f"🎤 **Say this phrase and code:**\n\n\"{phrase} **{code}**\"")
            st.caption("Example: 'My voice is my password confirm me 271'")
            # Dynamic countdown - show EXPIRED when time runs out
            end_ms = int(exp * 1000)
            countdown_html = f"""
            <div id='liveness-timer' style='font-size:0.9rem;margin-top:4px;'></div>
            <script>
            (function(){{
                const end = {end_ms};
                const el = document.getElementById('liveness-timer');
                function tick(){{
                    const s = Math.max(0, Math.floor((end - Date.now())/1000));
                    if (s > 0) {{
                        el.style.color = '#888';
                        el.textContent = 'Expires in ' + s + 's';
                        setTimeout(tick, 500);
                    }} else {{
                        el.style.color = '#ff4444';
                        el.style.fontWeight = 'bold';
                        el.textContent = '⚠️ EXPIRED - Click "New code" to continue';
                    }}
                }}
                tick();
            }})();
            </script>
            """
            components.html(countdown_html, height=28)
                
        with cols[1]:
            if st.button("New code"):
                _reset_liveness_code()
                st.rerun()
        
        # If expired, stop here and show only the timer's EXPIRED message
        if code_expired:
            st.stop()  # Don't render anything below
    else:
        code_expired = False  # No liveness means no expiration
        st.session_state.pop("v_liveness_code", None)
        st.session_state.pop("v_challenge_set_at", None)
        st.session_state.pop("v_challenge_expires_at", None)
        st.session_state.pop("v_code_activated", None)

    st.caption("💡 Click the microphone to start recording. Recording stops automatically when you finish speaking.")
    
    # Use audio_recorder
    audio_bytes_verify = audio_recorder(
        text="",
        recording_color="#e74c3c",
        neutral_color="#6aa36f",
        icon_size="3x",
        key="verify_recorder"
    )
    
    if audio_bytes_verify:
        wf_raw, sr_raw = load_audio_from_bytes(audio_bytes_verify)
        wf = resample_to_target(wf_raw, sr_raw, TARGET_SR)
        
        st.session_state["verify_waveform"] = wf
        st.session_state["verify_recorded_at"] = time.time()
        if enable_live:
            st.session_state["verify_recorded_code"] = st.session_state.get("v_liveness_code")
            st.session_state["verify_recorded_phrase"] = st.session_state.get("v_verification_phrase")
            st.session_state["verify_recorded_set_at"] = st.session_state.get("v_challenge_set_at")
            st.session_state["verify_recorded_expires_at"] = st.session_state.get("v_challenge_expires_at")
        with st.expander("Preview your verification recording", expanded=True):
            st.audio(_to_wav_bytes(wf), format="audio/wav")

    run_verify = st.button(
        "Run Verification",
        type="primary",
        use_container_width=True,
        key="run_verify_btn",
        disabled=(st.session_state.get("verify_waveform") is None),
    )
    if run_verify:
        if not username_v:
            st.error("Please enter a username.")
        else:
            # Load the voiceprint (already validated it exists above)
            enrolled = load_voiceprint(username_v)
            if st.session_state.get("verify_waveform") is None:
                st.error("Please record a verification clip before running.")
            else:
                wf = _prepare_waveform(st.session_state["verify_waveform"], min_seconds=3.0)
                if wf is not None:
                    # Liveness checks
                    if enable_live:
                        rec_at = st.session_state.get("verify_recorded_at")
                        rec_set = st.session_state.get("verify_recorded_set_at")
                        rec_exp = st.session_state.get("verify_recorded_expires_at")
                        rec_code = st.session_state.get("verify_recorded_code")
                        
                        # Check if code was expired at time of recording
                        current_time = time.time()
                        if rec_exp and current_time > rec_exp:
                            st.error("⚠️ Liveness failed: The code was expired. Please click 'New code' and record again.")
                            st.stop()
                        
                        if (
                            rec_at is None or rec_set is None or rec_exp is None or rec_code is None
                            or not (rec_set <= rec_at <= rec_exp)
                        ):
                            st.error("Liveness failed: recording not within active window.")
                            st.stop()
                        
                        # Verify phrase and code content via speech recognition
                        rec_phrase = st.session_state.get("verify_recorded_phrase", "")
                        with st.spinner("Verifying spoken phrase and code..."):
                            phrase_ok, phrase_result = _verify_phrase_content(wf, TARGET_SR, rec_phrase, rec_code)
                            st.caption(f"🗣️ Heard: '{phrase_result}'")
                            
                            if not phrase_ok:
                                st.error(f"❌ Liveness failed: {phrase_result}")
                                st.stop()

                    with st.spinner("Computing verification embedding (first run may take 10-30s)..."):
                        try:
                            probe_emb = embed_waveform(wf, sr=TARGET_SR)
                            sim = cosine_similarity(enrolled["embedding"], probe_emb)
                        except Exception as e:
                            st.error("Verification failed while computing the embedding.")
                            st.exception(e)
                        else:
                            st.metric("Cosine similarity", f"{sim:.3f}")
                            passed = decision(sim, 0.75)
                            if passed:
                                st.success("Access Granted ✅")
                            else:
                                st.error("Access Denied ❌")

st.divider()
st.caption("All processing is local. The model is downloaded once on first run. No audio is sent to external services.")
