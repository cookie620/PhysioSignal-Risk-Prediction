"""ECG preprocessing and training augmentation for PTB-XL.
Input arrays have shape (channels, time_samples).
"""
import numpy as np
from scipy import signal as sp_signal


def preprocess_ecg(signal, sampling_rate=500):
    """Apply Butterworth bandpass filtering and lead-wise Z-score normalization."""
    signal = np.asarray(signal, dtype=np.float64)
    b, a = sp_signal.butter(3, [0.5, 100], btype='bandpass', fs=sampling_rate)
    filtered = np.zeros_like(signal)
    for i in range(signal.shape[0]):
        filtered[i] = sp_signal.filtfilt(b, a, signal[i])
    return (filtered - np.mean(filtered, axis=1, keepdims=True)) / (
        np.std(filtered, axis=1, keepdims=True) + 1e-8
    )


def augment_ecg(signal, noise_level=0.05):
    """Add Gaussian noise and random lead-wise scaling (training only)."""
    noise = np.random.normal(0, noise_level, signal.shape)
    augmented = signal + noise
    scale_factors = np.random.uniform(0.9, 1.1, signal.shape[0])
    return augmented * scale_factors[:, np.newaxis]
