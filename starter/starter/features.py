"""Audio utilities for the EOT assignment.

These are UTILITIES, not features. Turning them into informative features
(slopes, ratios, statistics over time) is your job.

Causality reminder: for a pause at `pause_start`, you may only touch
audio[0 : pause_start]. Note that `pause_end` is FUTURE information for a
hold pause — using it (e.g., pause duration) in features is a violation.
"""
import librosa
import warnings
import numpy as np
import soundfile as sf

FRAME_MS = 25
HOP_MS = 10


def load_wav(path):
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, sr


def speech_before(x, sr, pause_start, window_s=1.5):
    """The last `window_s` seconds of audio strictly before the pause."""
    end = int(pause_start * sr)
    start = max(0, end - int(window_s * sr))
    return x[start:end]


def frames(x, sr, frame_ms=FRAME_MS, hop_ms=HOP_MS):
    fl = int(sr * frame_ms / 1000)
    hp = int(sr * hop_ms / 1000)
    if len(x) < fl:
        return np.empty((0, fl), dtype=np.float32)
    n = 1 + (len(x) - fl) // hp
    idx = np.arange(fl)[None, :] + hp * np.arange(n)[:, None]
    return x[idx]


def frame_energy_db(x, sr):
    """Short-time energy per frame, in dB."""
    fr = frames(x, sr)
    rms = np.sqrt(np.mean(fr ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-12)


def autocorr_f0(frame, sr, fmin=60.0, fmax=400.0, voicing_thresh=0.30):
    """Fundamental frequency of one frame via autocorrelation.

    Returns 0.0 for unvoiced/silent frames.
    """
    frame = frame - np.mean(frame)
    if np.max(np.abs(frame)) < 1e-4:
        return 0.0
    ac = np.correlate(frame, frame, mode="full")[len(frame) - 1:]
    if ac[0] <= 0:
        return 0.0
    ac = ac / ac[0]
    lo = int(sr / fmax)
    hi = min(int(sr / fmin), len(ac) - 1)
    if hi <= lo:
        return 0.0
    lag = lo + int(np.argmax(ac[lo:hi]))
    if ac[lag] < voicing_thresh:
        return 0.0
    return float(sr / lag)


def f0_contour(x, sr, frame_ms=40, hop_ms=HOP_MS):
    """Per-frame F0 (Hz), 0.0 where unvoiced. Longer frames help pitch."""
    fr = frames(x, sr, frame_ms=frame_ms, hop_ms=hop_ms)
    return np.array([autocorr_f0(f, sr) for f in fr], dtype=np.float32)

def get_slope(y):
    if len(y) < 2: return 0.0
    x = np.arange(len(y), dtype=np.float32)
    x = x - np.mean(x)
    y = y - np.mean(y)
    denom = np.sum(x**2)
    if denom == 0: return 0.0
    return float(np.sum(x * y) / denom)

def extract_rich_features(x, sr, pause_start):
    seg = speech_before(x, sr, pause_start, window_s=1.5)
    feats = [len(seg) / sr]
    
    # Energy features
    e = frame_energy_db(seg, sr) if len(seg) >= int(sr * 0.025) else np.array([], dtype=np.float32)
    if len(e) > 0:
        feats.extend([float(np.mean(e)), float(np.std(e)), float(np.max(e)), float(np.min(e))])
        feats.extend([get_slope(e[-5:]) if len(e) >= 5 else 0.0, get_slope(e[-10:]) if len(e) >= 10 else 0.0])
    else:
        feats.extend([0.0] * 6)
        
    # Pitch (F0) features
    f0 = f0_contour(seg, sr) if len(seg) >= int(sr * 0.040) else np.array([], dtype=np.float32)
    voiced = f0[f0 > 0]
    if len(voiced) > 0:
        feats.extend([float(np.mean(voiced)), float(np.std(voiced)), float(np.max(voiced)), float(np.min(voiced))])
        # Bug fix: Ensure voiced array is long enough for slicing without throwing NaN
        feats.extend([get_slope(voiced[-3:]) if len(voiced) >= 3 else 0.0, 
                      get_slope(voiced[-5:]) if len(voiced) >= 5 else 0.0])
        feats.append(float(np.mean(voiced[-3:])) / float(np.mean(voiced)) if len(voiced) >= 3 and np.mean(voiced) > 0 else 1.0)
    else:
        feats.extend([0.0] * 7)

    # Spectral & MFCC features (Librosa)
    if len(seg) >= int(sr * 0.1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mfccs = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=13)
            centroid = librosa.feature.spectral_centroid(y=seg, sr=sr)[0]
            zcr = librosa.feature.zero_crossing_rate(y=seg)[0]
            
        for i in range(13):
            feats.extend([float(np.mean(mfccs[i])), float(np.std(mfccs[i])), get_slope(mfccs[i][-5:])])
            
        feats.extend([float(np.mean(centroid)), get_slope(centroid[-5:]),
                      float(np.mean(zcr)), get_slope(zcr[-5:])])
    else:
        feats.extend([0.0] * (13 * 3 + 4))
        
    return np.array(feats, dtype=np.float32)

