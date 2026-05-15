from __future__ import annotations

import io
from typing import Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16000


def load_audio_from_bytes(audio_bytes: bytes) -> Tuple[np.ndarray, int]:
    """Load audio bytes into (float32 mono waveform [-1,1], sample_rate).

    Supports formats like WAV/OGG returned by the browser component.
    """
    data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if data.ndim == 2: # Convert to mono by averaging channels
        data = np.mean(data, axis=1)
    return data, sr


def resample_to_target(waveform: np.ndarray, sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    """Resample to target sample rate using polyphase filtering (scipy)."""
    if sr == target_sr:
        return waveform.astype(np.float32)
    from math import gcd

    g = gcd(sr, target_sr)
    up = target_sr // g
    down = sr // g
    return resample_poly(waveform.astype(np.float32), up, down).astype(np.float32)


def ensure_min_duration(waveform: np.ndarray, sr: int, min_sec: float = 1.0) -> bool:
    """Check if waveform meets minimum duration requirement.
    Used to filter out very short audio clips."""
    return len(waveform) >= int(min_sec * sr) 


def rms_energy(waveform: np.ndarray) -> float:
    """Compute RMS energy of the waveform.
    Used for simple voice activity detection (VAD)."""
    if waveform.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(waveform), dtype=np.float32)))
