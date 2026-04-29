"""
utils/preprocessing.py — EMG signal preprocessing.

KEY FACT: emg2pose stores EMG and pose at different sampling rates.
    EMG  : 2000 Hz  →  emg.shape  = (T_emg,  16) in HDF5, transposed to (16, T_emg)
    Pose :   60 Hz  →  pose.shape = (T_pose, J)

For a 30-second session:
    T_emg  = 30 × 2000 = 60,000 samples
    T_pose = 30 ×   60 =  1,800 frames

make_windows_aligned() handles the two rates correctly.
make_windows() is the same-rate version used only for synthetic data.
"""

import numpy as np
from scipy import signal as sp_signal


# ── Signal filters ────────────────────────────────────────────────────────────

def bandpass_filter(emg: np.ndarray, lowcut: float = 20.0,
                    highcut: float = 500.0, fs: float = 2000.0,
                    order: int = 4) -> np.ndarray:
    """
    Zero-phase Butterworth bandpass filter for sEMG.
    Removes motion artefact (<20 Hz) and high-frequency noise (>500 Hz).
    Input/output shape: (channels, time)
    """
    nyq  = fs / 2.0
    low  = lowcut / nyq
    high = min(highcut / nyq, 0.99)
    b, a = sp_signal.butter(order, [low, high], btype="band")
    return sp_signal.filtfilt(b, a, emg, axis=-1).astype(np.float32)


def notch_filter(emg: np.ndarray, notch_freq: float = 60.0,
                 fs: float = 2000.0, Q: float = 30.0) -> np.ndarray:
    """
    IIR notch filter to remove power-line interference.
    Use 60 Hz for US equipment, 50 Hz for European.
    Input/output shape: (channels, time)
    """
    b, a = sp_signal.iirnotch(notch_freq / (fs / 2.0), Q)
    return sp_signal.filtfilt(b, a, emg, axis=-1).astype(np.float32)


def instance_normalize(emg: np.ndarray) -> np.ndarray:
    """
    Zero-mean, unit-variance normalisation per channel.
    Removes inter-electrode amplitude differences and DC offset.
    Input/output shape: (channels, time)
    """
    mean = emg.mean(axis=-1, keepdims=True)
    std  = emg.std( axis=-1, keepdims=True) + 1e-8
    return ((emg - mean) / std).astype(np.float32)


def preprocess(emg: np.ndarray, fs: float = 2000.0,
               bandpass_low: float = 20.0, bandpass_high: float = 500.0,
               notch_freq: float = 60.0) -> np.ndarray:
    """
    Full preprocessing pipeline for emg2pose wrist sEMG.
    Pipeline: bandpass → notch → instance normalise
    Input/output shape: (channels, time)
    """
    emg = bandpass_filter(emg, bandpass_low, bandpass_high, fs)
    emg = notch_filter(emg, notch_freq, fs)
    emg = instance_normalize(emg)
    return emg


# ── Windowing ─────────────────────────────────────────────────────────────────

def make_windows_aligned(
    emg:  np.ndarray,      # (C, T_emg)   at emg_fs  Hz
    pose: np.ndarray,      # (T_pose, J)  at pose_fs Hz
    window_sec: float = 1.0,
    stride_sec: float = 0.5,
    emg_fs:  float = 2000.0,
    pose_fs: float = 60.0,
) -> tuple:
    """
    Slide a window over EMG and pose that have DIFFERENT sampling rates.

    For each 1-second window:
        EMG  window: 2000 samples  (16 channels)
        Pose window:   60 frames   (J joints)

    Both windows cover the SAME time interval.

    Returns:
        emg_windows:  (N, C,  emg_window_samples)   e.g. (N, 16, 2000)
        pose_windows: (N, pose_window_frames, J)     e.g. (N, 60,   20)
    """
    emg_win  = int(round(window_sec * emg_fs))
    emg_str  = int(round(stride_sec * emg_fs))
    pose_win = int(round(window_sec * pose_fs))
    pose_str = int(round(stride_sec * pose_fs))

    T_emg  = emg.shape[1]
    T_pose = pose.shape[0]

    emg_segs, pose_segs = [], []
    e_start = 0
    p_start = 0

    while (e_start + emg_win <= T_emg and
           p_start + pose_win <= T_pose):
        emg_segs.append( emg[:,  e_start : e_start + emg_win])
        pose_segs.append(pose[   p_start : p_start + pose_win])
        e_start += emg_str
        p_start += pose_str

    if not emg_segs:
        empty_emg  = np.empty((0, emg.shape[0], emg_win),   dtype=np.float32)
        empty_pose = np.empty((0, pose_win, pose.shape[1]), dtype=np.float32)
        return empty_emg, empty_pose

    return (
        np.stack(emg_segs,  axis=0).astype(np.float32),
        np.stack(pose_segs, axis=0).astype(np.float32),
    )


def make_windows(
    emg:  np.ndarray,   # (C, T)
    pose: np.ndarray,   # (T, J)  — same T as emg (synthetic data only)
    window: int = 2000,
    stride: int = 1000,
) -> tuple:
    """
    Slide a window when EMG and pose share the same length.
    Used ONLY for synthetic data where pose is generated at EMG rate.

    Returns:
        (N, C, window), (N, window, J)
    """
    T = emg.shape[1]
    emg_segs, pose_segs = [], []
    s = 0
    while s + window <= T:
        emg_segs.append( emg[:,  s : s + window])
        pose_segs.append(pose[   s : s + window])
        s += stride
    if not emg_segs:
        C, J = emg.shape[0], pose.shape[1]
        return (np.empty((0, C, window), dtype=np.float32),
                np.empty((0, window, J), dtype=np.float32))
    return (
        np.stack(emg_segs,  axis=0).astype(np.float32),
        np.stack(pose_segs, axis=0).astype(np.float32),
    )
