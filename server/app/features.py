from __future__ import annotations

import io
import wave
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000
FFT_SAMPLES = 1024
PRE_TRIGGER_FRAMES = 8
POST_TRIGGER_FRAMES = 32
TOTAL_EVENT_FRAMES = PRE_TRIGGER_FRAMES + POST_TRIGGER_FRAMES  # 40
EVENT_WAV_SAMPLES = TOTAL_EVENT_FRAMES * FFT_SAMPLES  # 40960 (2.56s)
NUM_SPEC_BANDS = 16
FEATURE_DIM = 88

BAND_RANGES: list[tuple[int, int]] = [
    (16, 20),    # Band 0:  250 - 313 Hz
    (21, 25),    # Band 1:  328 - 391 Hz
    (26, 30),    # Band 2:  406 - 469 Hz
    (31, 35),    # Band 3:  484 - 547 Hz (Dong 513 Hz)
    (36, 39),    # Band 4:  563 - 609 Hz
    (40, 44),    # Band 5:  625 - 688 Hz (Ding 652 Hz)
    (45, 52),    # Band 6:  703 - 813 Hz
    (53, 62),    # Band 7:  828 - 969 Hz
    (63, 74),    # Band 8:  984 - 1156 Hz
    (75, 89),    # Band 9:  1172 - 1391 Hz
    (90, 108),   # Band 10: 1406 - 1688 Hz
    (109, 131),  # Band 11: 1703 - 2047 Hz
    (132, 159),  # Band 12: 2063 - 2484 Hz
    (160, 192),  # Band 13: 2500 - 3000 Hz
    (193, 218),  # Band 14: 3016 - 3406 Hz
    (219, 245),  # Band 15: 3422 - 3828 Hz
]

BAND_LABELS: list[str] = [
    "250-313Hz",
    "328-391Hz",
    "406-469Hz",
    "484-547Hz (Dong)",
    "563-609Hz",
    "625-688Hz (Ding)",
    "703-813Hz",
    "828-969Hz",
    "984-1156Hz",
    "1172-1391Hz",
    "1406-1688Hz",
    "1703-2047Hz",
    "2063-2484Hz",
    "2500-3000Hz",
    "3016-3406Hz",
    "3422-3828Hz",
]

LOW_BIN_START = 3
LOW_BIN_END = 15
HIGH_BIN_START = 246
HIGH_BIN_END = 450

_HAMMING_WIN = 0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(FFT_SAMPLES, dtype=np.float64) / (FFT_SAMPLES - 1))


@dataclass
class FrameSpec:
    max_amp: float
    band_mag: np.ndarray  # shape (16,)
    low_mag: float
    high_mag: float


def compute_frame_spec(samples_int16: np.ndarray) -> FrameSpec:
    """Compute exact FrameSpec matching C++ computeFrameSpec(..., forceFft=True)."""
    x = samples_int16.astype(np.float64)
    centered = x - np.mean(x)
    max_amp = float(np.max(np.abs(centered)))

    windowed = centered * _HAMMING_WIN
    mag = np.abs(np.fft.rfft(windowed))

    band_mag = np.zeros(NUM_SPEC_BANDS, dtype=np.float32)
    for b, (lo, hi) in enumerate(BAND_RANGES):
        band_mag[b] = float(np.max(mag[lo : hi + 1]))

    low_mag = float(np.max(mag[LOW_BIN_START : LOW_BIN_END + 1]))
    high_mag = float(np.max(mag[HIGH_BIN_START : HIGH_BIN_END + 1]))
    return FrameSpec(max_amp=max_amp, band_mag=band_mag, low_mag=low_mag, high_mag=high_mag)


def extract_event_features_partial(frames: list[FrameSpec], num_frames: int) -> list[float]:
    """Extract 88-dimensional feature vector from up to 32 post-onset FrameSpec frames."""
    if num_frames <= 0:
        return [0.0] * FEATURE_DIM
    n = min(num_frames, POST_TRIGGER_FRAMES, len(frames))
    sub = frames[:n]

    band_mat = np.stack([f.band_mag for f in sub], axis=0).astype(np.float64)  # (n, 16)
    max_amps = np.array([f.max_amp for f in sub], dtype=np.float64)
    low_mags = np.array([f.low_mag for f in sub], dtype=np.float64)
    high_mags = np.array([f.high_mag for f in sub], dtype=np.float64)

    features = np.zeros(FEATURE_DIM, dtype=np.float64)

    # 1. 4 time blocks x 16 bands = 64 features
    block_avg = np.zeros((4, NUM_SPEC_BANDS), dtype=np.float64)
    for blk in range(4):
        start = blk * 8
        if n <= start:
            continue
        end = min(n, start + 8)
        block_avg[blk] = np.mean(band_mat[start:end], axis=0)
    block_max = float(np.max(block_avg))
    features[0:64] = (block_avg / (block_max + 1.0)).reshape(64)

    # 2. 16 per-band modulation / trill scores (features[64..79])
    s_total = float(np.sum(np.max(band_mat, axis=1)) + 1.0)
    for b in range(NUM_SPEC_BANDS):
        sb = float(np.sum(band_mat[:, b]))
        delta = float(np.sum(np.abs(np.diff(band_mat[:, b])))) if n > 1 else 0.0
        features[64 + b] = delta / (sb + 0.05 * s_total + 1000.0)

    # 3. 8 global & structural features (features[80..87])
    max_amp_all = float(np.max(max_amps))
    features[80] = float(np.log10(max_amp_all + 1.0) / 5.0)

    purity_vals = []
    for t in range(n):
        if max_amps[t] >= 4000.0:
            max_b = float(np.max(band_mat[t]))
            sum_b = float(np.sum(band_mat[t]))
            purity_vals.append(max_b / (sum_b + low_mags[t] + high_mags[t] + 1.0))
    features[81] = float(np.mean(purity_vals)) if purity_vals else 0.0

    features[82] = min(5.0, float(np.sum(low_mags)) / s_total)
    features[83] = min(5.0, float(np.sum(high_mags)) / s_total)
    features[84] = float(np.sum(max_amps >= 6000.0)) / float(n)

    e5 = band_mat[:, 5]
    e3 = band_mat[:, 3]
    n_ding1 = min(n, 16)
    features[85] = float(np.sum((e5[0:n_ding1] > 10000.0) & (e5[0:n_ding1] > 1.3 * e3[0:n_ding1]))) / float(n_ding1)

    n_dong1 = min(n, 23)
    if n_dong1 > 3:
        features[86] = float(np.sum((e3[3:n_dong1] > 10000.0) & (e3[3:n_dong1] > 1.3 * e5[3:n_dong1]))) / float(n_dong1 - 3)
    else:
        features[86] = 0.0

    n_early = min(n, 16)
    dong_early = int(np.sum((e3[2:n_early] > 10000.0) & (e3[2:n_early] > 1.3 * e5[2:n_early]))) if n_early > 2 else 0
    if dong_early >= 2 and n > 10:
        n_ding2 = min(n, 28)
        features[87] = float(np.sum((e5[10:n_ding2] > 10000.0) & (e5[10:n_ding2] > 1.2 * e3[10:n_ding2]))) / float(n_ding2 - 10)
    else:
        features[87] = 0.0

    return [round(float(v), 5) for v in features]


def extract_event_features(frames: list[FrameSpec]) -> list[float]:
    """Extract 88-dimensional feature vector from 32 post-onset FrameSpec frames."""
    if len(frames) != POST_TRIGGER_FRAMES:
        raise ValueError(f"Expected {POST_TRIGGER_FRAMES} frames, got {len(frames)}")
    return extract_event_features_partial(frames, POST_TRIGGER_FRAMES)


def decode_wav_to_16k_mono(wav_bytes: bytes) -> np.ndarray:
    """Decode WAV bytes (16-bit PCM, mono/stereo, arbitrary sample rate) to 16kHz int16 mono."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sampwidth != 2:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth * 8} bit (only 16-bit PCM supported)")

    pcm = np.frombuffer(raw, dtype=np.int16)
    if nchannels > 1:
        pcm = pcm.reshape(-1, nchannels).mean(axis=1)
    else:
        pcm = pcm.astype(np.float64)

    if framerate != SAMPLE_RATE and len(pcm) > 1:
        target_len = int(round(len(pcm) * SAMPLE_RATE / framerate))
        x_old = np.linspace(0.0, 1.0, len(pcm), endpoint=False)
        x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
        pcm = np.interp(x_new, x_old, pcm)

    return np.clip(np.round(pcm), -32768, 32767).astype(np.int16)


def encode_16k_mono_wav(samples_int16: np.ndarray) -> bytes:
    """Encode 16kHz mono int16 samples as WAV bytes."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(samples_int16.astype(np.int16).tobytes())
    return buf.getvalue()


def _is_tonal_onset_frame(spec: FrameSpec, amp_gate: float = 6000.0) -> bool:
    if spec.max_amp < amp_gate:
        return False
    total_spec = float(np.sum(spec.band_mag))
    best_band = float(np.max(spec.band_mag))
    return best_band > 15000.0 and (best_band / (total_spec + 1.0)) >= 0.16 and best_band > 1.35 * spec.low_mag


def extract_features_from_wav_bytes(wav_bytes: bytes) -> tuple[list[float], bytes]:
    """
    Extract 88 features and canonical 2.56s (40,960-sample) 16kHz mono WAV bytes.
    If the input WAV is already 40,960 samples at 16kHz mono, extracts directly from frames 8..39.
    Otherwise locates the primary tonal onset and slices [onset - 8192, onset + 32768).
    """
    pcm = decode_wav_to_16k_mono(wav_bytes)

    if len(pcm) == EVENT_WAV_SAMPLES:
        frames = [
            compute_frame_spec(pcm[(PRE_TRIGGER_FRAMES + t) * FFT_SAMPLES : (PRE_TRIGGER_FRAMES + t + 1) * FFT_SAMPLES])
            for t in range(POST_TRIGGER_FRAMES)
        ]
        return extract_event_features(frames), encode_16k_mono_wav(pcm)

    # Scan longer or shorter WAV to locate tonal onset
    num_frames = len(pcm) // FFT_SAMPLES
    if num_frames == 0:
        padded = np.zeros(EVENT_WAV_SAMPLES, dtype=np.int16)
        padded[: min(len(pcm), EVENT_WAV_SAMPLES)] = pcm[: min(len(pcm), EVENT_WAV_SAMPLES)]
        frames = [
            compute_frame_spec(padded[(PRE_TRIGGER_FRAMES + t) * FFT_SAMPLES : (PRE_TRIGGER_FRAMES + t + 1) * FFT_SAMPLES])
            for t in range(POST_TRIGGER_FRAMES)
        ]
        return extract_event_features(frames), encode_16k_mono_wav(padded)

    specs = [compute_frame_spec(pcm[i * FFT_SAMPLES : (i + 1) * FFT_SAMPLES]) for i in range(num_frames)]
    onset_frame = None
    for i in range(num_frames - 1):
        if _is_tonal_onset_frame(specs[i], 6000.0) and _is_tonal_onset_frame(specs[i + 1], 6000.0):
            onset_frame = i
            break
    if onset_frame is None:
        peak_idx = int(np.argmax([s.max_amp for s in specs]))
        onset_frame = max(0, peak_idx - 1)

    onset_sample = onset_frame * FFT_SAMPLES
    start_sample = onset_sample - PRE_TRIGGER_FRAMES * FFT_SAMPLES
    end_sample = onset_sample + POST_TRIGGER_FRAMES * FFT_SAMPLES

    window = np.zeros(EVENT_WAV_SAMPLES, dtype=np.int16)
    src_start = max(0, start_sample)
    src_end = min(len(pcm), end_sample)
    dst_start = src_start - start_sample
    dst_end = dst_start + (src_end - src_start)
    if src_end > src_start:
        window[dst_start:dst_end] = pcm[src_start:src_end]

    frames = [
        compute_frame_spec(window[(PRE_TRIGGER_FRAMES + t) * FFT_SAMPLES : (PRE_TRIGGER_FRAMES + t + 1) * FFT_SAMPLES])
        for t in range(POST_TRIGGER_FRAMES)
    ]
    return extract_event_features(frames), encode_16k_mono_wav(window)


def extract_post_frames_from_wav_bytes(wav_bytes: bytes) -> list[FrameSpec]:
    """Extract the 32 post-onset FrameSpec objects from a canonical or arbitrary WAV."""
    pcm = decode_wav_to_16k_mono(wav_bytes)
    if len(pcm) != EVENT_WAV_SAMPLES:
        _, canonical_wav = extract_features_from_wav_bytes(wav_bytes)
        pcm = decode_wav_to_16k_mono(canonical_wav)
    return [
        compute_frame_spec(pcm[(PRE_TRIGGER_FRAMES + t) * FFT_SAMPLES : (PRE_TRIGGER_FRAMES + t + 1) * FFT_SAMPLES])
        for t in range(POST_TRIGGER_FRAMES)
    ]


def compute_spectrogram_preview(features: list[float]) -> dict:
    """Return 4x16 block spectrogram matrix and 16 modulation bars for UI visualization."""
    if len(features) < FEATURE_DIM:
        return {"blocks": [], "modulation": [], "band_labels": BAND_LABELS}
    blocks = [
        [round(float(features[blk * NUM_SPEC_BANDS + b]), 4) for b in range(NUM_SPEC_BANDS)]
        for blk in range(4)
    ]
    modulation = [round(float(features[64 + b]), 4) for b in range(NUM_SPEC_BANDS)]
    return {
        "blocks": blocks,
        "modulation": modulation,
        "band_labels": BAND_LABELS,
    }
