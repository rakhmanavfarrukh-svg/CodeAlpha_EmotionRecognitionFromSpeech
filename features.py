"""Audio loading and MFCC features for EMO-DB."""
import subprocess
from pathlib import Path

import librosa
import numpy as np

SR, SECONDS, N_MFCC, HOP = 16000, 4, 40, 256
FRAMES = 1 + SR * SECONDS // HOP
EMOTIONS = {"W": "anger", "L": "boredom", "E": "disgust", "A": "fear",
            "F": "happiness", "T": "sadness", "N": "neutral"}
LABELS = list(EMOTIONS.values())
REPO = "https://github.com/HaoTse/emotion-recognition"


def dataset_files():
    """EMO-DB file names look like 03a01Fa.wav: speaker 03, text a01, emotion F."""
    root = Path("data/emodb")
    if not root.exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO, str(root)], check=True)
    files = sorted((root / "wav").glob("*.wav"))
    return files, np.array([LABELS.index(EMOTIONS[f.stem[5]]) for f in files]), \
        np.array([f.stem[:2] for f in files])


def load_audio(path):
    audio, _ = librosa.load(path, sr=SR)
    audio, _ = librosa.effects.trim(audio, top_db=30)
    return audio / (np.abs(audio).max() + 1e-9)


def mfcc(audio):
    """(FRAMES, 3*N_MFCC): MFCC + delta + delta-delta, normalised per clip, zero padded."""
    m = librosa.feature.mfcc(y=audio[:SR * SECONDS], sr=SR, n_mfcc=N_MFCC, n_fft=512, hop_length=HOP, n_mels=64)
    f = np.vstack([m, librosa.feature.delta(m), librosa.feature.delta(m, order=2)]).T
    f = (f - f.mean(0)) / (f.std(0) + 1e-6)
    out = np.zeros((FRAMES, f.shape[1]), "float32")
    out[:len(f)] = f[:FRAMES]
    return out


def statistics(audio):
    """One fixed-length vector per clip, for the classical baseline."""
    m = librosa.feature.mfcc(y=audio, sr=SR, n_mfcc=N_MFCC, n_fft=512, hop_length=HOP, n_mels=64)
    d = librosa.feature.delta(m)
    f0 = librosa.yin(audio, fmin=65, fmax=500, sr=SR, hop_length=HOP)
    rms = librosa.feature.rms(y=audio, hop_length=HOP)[0]
    zcr = librosa.feature.zero_crossing_rate(audio, hop_length=HOP)[0]
    parts = [m.mean(1), m.std(1), d.std(1)]
    for v in (f0, rms, zcr):
        parts.append([v.mean(), v.std(), *np.percentile(v, [10, 50, 90])])
    parts.append([len(audio) / SR])
    return np.concatenate(parts)


def augment(audio, rng):
    """Random pitch, speed and noise, so the network sees more than 535 clips."""
    audio = librosa.effects.pitch_shift(audio, sr=SR, n_steps=rng.uniform(-1.5, 1.5))
    audio = librosa.effects.time_stretch(audio, rate=rng.uniform(0.88, 1.12))
    return audio + rng.normal(0, rng.uniform(0.0005, 0.006), len(audio)).astype("float32")
