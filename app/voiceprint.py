from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

import numpy as np
import torch

from .audio_utils import TARGET_SR


@lru_cache(maxsize=1)
def _get_encoder():
    """Lazily load a pretrained speaker encoder (Resemblyzer) on CPU."""
    from resemblyzer import VoiceEncoder

    return VoiceEncoder(device="cpu")


def embed_waveform(waveform: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Compute a speaker embedding for a mono float32 waveform at TARGET_SR."""
    if waveform.ndim != 1:
        raise ValueError("Expected mono 1D waveform")

    encoder = _get_encoder()
    with torch.no_grad():
        emb = encoder.embed_utterance(waveform) # Compute embedding
    return np.asarray(emb, dtype=np.float32) # Convert to float32 numpy array


def save_voiceprint(username: str, emb: np.ndarray, phrase: str = "", root: str = ".data/voiceprints") -> str:
    """Save voiceprint embedding and enrollment phrase."""
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, f"{username}.npz")
    np.savez(path, embedding=emb.astype(np.float32), phrase=phrase)
    return path


def load_voiceprint(username: str, root: str = ".data/voiceprints") -> Optional[dict]:
    """Load voiceprint embedding and phrase. Returns dict with 'embedding' and 'phrase' keys."""
    # Try new format first (.npz with phrase)
    path_npz = os.path.join(root, f"{username}.npz")
    if os.path.exists(path_npz):
        data = np.load(path_npz, allow_pickle=True)
        return {
            "embedding": data["embedding"].astype(np.float32),
            "phrase": str(data["phrase"]) if "phrase" in data else ""
        }
    
    # Fall back to old format (.npy without phrase)
    path_npy = os.path.join(root, f"{username}.npy")
    if os.path.exists(path_npy):
        return {
            "embedding": np.load(path_npy).astype(np.float32),
            "phrase": ""
        }
    
    return None
