"""
STFT utility functions for the SonicSight data pipeline.
Handles 16kHz audio, cIRM target computation, and log-frequency resampling.
"""

import numpy as np
import torch


AUDIO_RATE   = 16000
AUDIO_LEN    = 96000   # exactly 6 seconds at 16kHz
STFT_FRAME   = 1022
STFT_HOP     = 256
N_FREQ_BINS  = STFT_FRAME // 2 + 1   # 512
LOG_FREQ_BINS = 256
TIME_BINS     = 1 + (AUDIO_LEN - STFT_FRAME) // STFT_HOP  # ~375

COMPRESSION_C = 0.1


def wav_to_stft(wav: np.ndarray, rate: int = AUDIO_RATE) -> dict:
    """
    Compute STFT of a waveform and return all representations needed
    for model input and cIRM target computation.

    Args:
        wav:  (audio_len,) float32 numpy array, normalized to [-1, 1]
        rate: sample rate (must be AUDIO_RATE=16000)

    Returns dict with:
        'log_mag':    (1, LOG_FREQ_BINS, LOG_FREQ_BINS) float32 tensor
        'stft_real':  (N_FREQ_BINS, T) float32 numpy array
        'stft_imag':  (N_FREQ_BINS, T) float32 numpy array
        'mag':        (N_FREQ_BINS, T) float32 — linear magnitude
    """
    assert len(wav) == AUDIO_LEN, \
        f"Expected {AUDIO_LEN} samples, got {len(wav)}"

    window = np.hanning(STFT_FRAME).astype(np.float32)
    # Manual STFT to get exact real/imag access
    frames = []
    for i in range(0, AUDIO_LEN - STFT_FRAME + 1, STFT_HOP):
        frame = wav[i:i + STFT_FRAME] * window
        frames.append(np.fft.rfft(frame))

    stft = np.stack(frames, axis=1)  # (N_FREQ_BINS, T_frames)
    mag = np.abs(stft).astype(np.float32)

    # Log-frequency resampling: linear 512 bins → log-spaced 256 bins
    log_mag = _log_freq_resample(mag)  # (LOG_FREQ_BINS, TIME_BINS_256)

    # Clip TIME dimension to LOG_FREQ_BINS (256) by centre-cropping or padding
    T = log_mag.shape[1]
    if T >= LOG_FREQ_BINS:
        start = (T - LOG_FREQ_BINS) // 2
        log_mag_sq = log_mag[:, start:start + LOG_FREQ_BINS]
    else:
        pad = LOG_FREQ_BINS - T
        log_mag_sq = np.pad(log_mag, ((0, 0), (0, pad)))

    # Log magnitude (log1p for numerical stability)
    log_mag_sq = np.log1p(log_mag_sq).astype(np.float32)

    return {
        'log_mag':   torch.from_numpy(log_mag_sq).unsqueeze(0),  # (1,256,256)
        'stft_real': stft.real.astype(np.float32),
        'stft_imag': stft.imag.astype(np.float32),
        'mag':       mag,
    }


def compute_cirm_target(
    source_stft_r: np.ndarray,
    source_stft_i: np.ndarray,
    mixture_stft_r: np.ndarray,
    mixture_stft_i: np.ndarray,
    clip_value: float = 10.0,
    C: float = COMPRESSION_C,
) -> np.ndarray:
    """
    Compute compressed Complex Ideal Ratio Mask target.

    Args:
        source_stft_r/i:  (N_FREQ_BINS, T)  source STFT real/imag
        mixture_stft_r/i: (N_FREQ_BINS, T)  mixture STFT real/imag
        clip_value:       clip cIRM before compression
        C:                compression factor (Williamson et al. 2016)

    Returns:
        (2, N_FREQ_BINS, T) float32 — channel 0=real, channel 1=imag
    """
    denom = mixture_stft_r ** 2 + mixture_stft_i ** 2 + 1e-9

    M_r = (mixture_stft_r * source_stft_r +
           mixture_stft_i * source_stft_i) / denom
    M_i = (mixture_stft_r * source_stft_i -
           mixture_stft_i * source_stft_r) / denom

    M_r = np.clip(M_r, -clip_value, clip_value)
    M_i = np.clip(M_i, -clip_value, clip_value)

    # Compress to (-1, 1)
    M_r_c = C * M_r / (1.0 + C * np.abs(M_r))
    M_i_c = C * M_i / (1.0 + C * np.abs(M_i))

    return np.stack([M_r_c, M_i_c], axis=0).astype(np.float32)


def _log_freq_resample(mag: np.ndarray,
                       n_bins_in: int = N_FREQ_BINS,
                       n_bins_out: int = LOG_FREQ_BINS,
                       fmin: float = 20.0,
                       fmax: float = 8000.0,
                       sr: int = AUDIO_RATE) -> np.ndarray:
    """Resample linear-frequency spectrogram to log-frequency scale."""
    log_freqs = np.logspace(np.log10(fmin), np.log10(fmax), n_bins_out)
    lin_freqs = np.linspace(0, sr / 2, n_bins_in)

    out = np.zeros((n_bins_out, mag.shape[1]), dtype=np.float32)
    for i, f in enumerate(log_freqs):
        idx = np.searchsorted(lin_freqs, f)
        idx = np.clip(idx, 0, n_bins_in - 1)
        out[i] = mag[idx]

    return out
