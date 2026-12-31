"""Energy voice-activity detector with hysteresis and hold, plus a bounded rolling audio buffer.

This is a prototype VAD: it follows an adaptive noise floor and needs speech to rise clearly above it.
Hysteresis (separate on/off thresholds), an attack time and a hold time keep the avatar from
flickering between speaking and idle on short pauses.
"""

from __future__ import annotations

from collections import deque

import numpy as np


def rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples.astype(np.float64)))))


class EnergyVad:
    def __init__(
        self,
        *,
        on_ratio: float = 3.0,
        off_ratio: float = 1.8,
        min_level: float = 0.008,
        attack_ms: float = 40.0,
        hold_ms: float = 350.0,
    ) -> None:
        self.on_ratio = on_ratio
        self.off_ratio = off_ratio
        self.min_level = min_level
        self.attack_ms = attack_ms
        self.hold_ms = hold_ms
        self.noise_floor = min_level / 2
        self.active = False
        self.level = 0.0
        self._above_ms = 0.0
        self._below_ms = 0.0

    def update(self, samples: np.ndarray, sample_rate: int) -> bool:
        """Feed one chunk; returns whether speech is active after it."""
        duration_ms = 1000.0 * samples.size / sample_rate if sample_rate else 0.0
        level = rms(samples)
        self.level = level
        on_threshold = max(self.min_level, self.noise_floor * self.on_ratio)
        off_threshold = max(self.min_level * 0.6, self.noise_floor * self.off_ratio)
        if not self.active:
            if level >= on_threshold:
                self._above_ms += duration_ms
                if self._above_ms >= self.attack_ms:
                    self.active = True
                    self._below_ms = 0.0
            else:
                self._above_ms = 0.0
                # Track the floor only while quiet, slowly, so speech does not raise it.
                self.noise_floor += 0.05 * (level - self.noise_floor)
        else:
            if level < off_threshold:
                self._below_ms += duration_ms
                if self._below_ms >= self.hold_ms:
                    self.active = False
                    self._above_ms = 0.0
            else:
                self._below_ms = 0.0
        return self.active

    def reset(self) -> None:
        self.active = False
        self.level = 0.0
        self._above_ms = 0.0
        self._below_ms = 0.0


class RollingAudioBuffer:
    """At most `seconds` of recent audio; older chunks fall off. Never grows without bound."""

    def __init__(self, seconds: float = 1.0) -> None:
        self.seconds = seconds
        self._chunks: deque[tuple[int, int, np.ndarray]] = deque()
        self._samples = 0
        self._rate = 16000

    def push(self, start_ns: int, sample_rate: int, samples: np.ndarray) -> None:
        self._rate = sample_rate
        self._chunks.append((start_ns, sample_rate, samples))
        self._samples += samples.size
        limit = int(self.seconds * sample_rate)
        while self._chunks and self._samples - self._chunks[0][2].size >= limit:
            _, _, old = self._chunks.popleft()
            self._samples -= old.size

    @property
    def duration_ms(self) -> float:
        return 1000.0 * self._samples / self._rate if self._rate else 0.0

    def snapshot(self) -> np.ndarray:
        if not self._chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate([c[2] for c in self._chunks])

    def clear(self) -> None:
        self._chunks.clear()
        self._samples = 0
