\
import numpy as np
import librosa
from scipy.stats import zscore

def load_mono(path: str, sr: int = 22050):
    y, sr = librosa.load(path, sr=sr, mono=True)
    return y, sr

def classical_vector(path: str) -> np.ndarray:
    """Return a fixed-length L2-normalized vector using robust classical MIR features."""
    y, sr = load_mono(path)

    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))**2
    mel = librosa.feature.melspectrogram(S=S, sr=sr, n_mels=128)
    chroma = librosa.feature.chroma_stft(S=S, sr=sr)           # (12, T)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=13)
    spec_cent = librosa.feature.spectral_centroid(S=S, sr=sr)
    spec_bw   = librosa.feature.spectral_bandwidth(S=S, sr=sr)
    roll      = librosa.feature.spectral_rolloff(S=S, sr=sr)
    contrast  = librosa.feature.spectral_contrast(S=S, sr=sr)
    tempo     = librosa.beat.tempo(y=y, sr=sr).astype(np.float32)  # (1,)

    feats = [tempo]
    for F in [chroma, mfcc, spec_cent, spec_bw, roll, contrast]:
        feats.append(F.mean(axis=1))
        feats.append(F.var(axis=1))

    v = np.concatenate(feats).astype("float32")
    v = zscore(v, nan_policy='omit')
    v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    n = np.linalg.norm(v) + 1e-8
    return (v / n).astype("float32")
