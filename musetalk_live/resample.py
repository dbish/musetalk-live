"""Streaming resampler with timestamp bookkeeping.

Capture runs at the device's native rate (usually 48 kHz); models want 16 kHz. The resampler is
stateful so block boundaries do not click, and it reports the monotonic timestamp of the first sample
of every output chunk so audio stays aligned with frames.
"""

from __future__ import annotations

import numpy as np

TAPS = 63


def _lowpass(cutoff: float) -> np.ndarray:
    """Windowed-sinc FIR; `cutoff` is a fraction of the source sample rate (0..0.5)."""
    n = np.arange(TAPS) - (TAPS - 1) / 2
    kernel = 2 * cutoff * np.sinc(2 * cutoff * n) * np.kaiser(TAPS, 8.0)
    return np.asarray(kernel / kernel.sum(), dtype=np.float64)


class StreamingResampler:
    def __init__(self, src_rate: int, dst_rate: int) -> None:
        if src_rate <= 0 or dst_rate <= 0:
            raise ValueError("sample rates must be positive")
        self.src_rate = src_rate
        self.dst_rate = dst_rate
        self._step = src_rate / dst_rate
        self._passthrough = src_rate == dst_rate
        self._kernel = _lowpass(min(0.5, 0.45 * dst_rate / src_rate)) if dst_rate < src_rate else None
        self._history = np.zeros(TAPS - 1, dtype=np.float64)
        self._tail = np.zeros(1, dtype=np.float64)  # last filtered sample of the previous block
        self._have_tail = False
        self._position = 0.0  # next output position, in filtered-input samples relative to this block
        self._delay = ((TAPS - 1) / 2) if self._kernel is not None else 0.0

    def process(self, block: np.ndarray, start_ns: int) -> tuple[np.ndarray, int]:
        """Resample one mono float32 block. Returns (samples, monotonic ns of the first output sample)."""
        x = np.asarray(block, dtype=np.float64).reshape(-1)
        if self._passthrough or x.size == 0:
            return x.astype(np.float32), start_ns
        if self._kernel is not None:
            padded = np.concatenate([self._history, x])
            filtered = np.convolve(padded, self._kernel, mode="valid")
            self._history = padded[-(TAPS - 1) :]
        else:
            filtered = x
        # Interpolate over [previous tail, this block] so positions that straddle blocks are exact.
        if self._have_tail:
            signal = np.concatenate([self._tail, filtered])
            offset = 1.0
        else:
            signal = filtered
            offset = 0.0
        last = signal.size - 1
        first = self._position + offset
        count = int(np.floor((last - first) / self._step)) + 1 if last >= first else 0
        positions = first + self._step * np.arange(count)
        out = np.interp(positions, np.arange(signal.size), signal) if count else np.zeros(0)
        # Time of the first output sample: block start + its position, minus the filter's group delay.
        out_start_ns = start_ns + int(round((self._position - self._delay) * 1e9 / self.src_rate))
        self._position = self._position + self._step * count - filtered.size
        self._tail = filtered[-1:].copy()
        self._have_tail = True
        return out.astype(np.float32), out_start_ns

    def reset(self) -> None:
        self._history[:] = 0.0
        self._have_tail = False
        self._position = 0.0


def downmix(block: np.ndarray) -> np.ndarray:
    """Any channel layout to mono float32."""
    arr = np.asarray(block, dtype=np.float32)
    if arr.ndim == 2:
        return np.asarray(arr.mean(axis=1), dtype=np.float32)
    return arr.reshape(-1)
