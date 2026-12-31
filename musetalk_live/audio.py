"""Streaming Whisper features for MuseTalk.

Upstream computes Whisper features for a whole audio file, then slices a window per video frame.
A microphone has no "whole file", so this keeps a short rolling buffer of the newest audio, runs the
Whisper encoder on it every frame, and takes the window that ends at the newest sample.

Per frame MuseTalk uses 10 feature steps (50 Hz): 4 before the frame's time and 6 from it onward, so a
frame needs 120 ms of audio after the moment it depicts. Whisper's encoder also looks at what follows
each step, and in a live stream nothing follows the newest sample. Measured against upstream's offline
features, the last steps of the window are noticeably off unless the encoder has heard a little more
audio first. `future_steps` is that total future audio (20 ms per step): 6 is the minimum for a full
window, about 10 (200 ms) is close to offline quality, and fewer than 6 zero-fills the missing steps
the way upstream pads the end of a clip. It is the main knob trading lip-sync latency for accuracy.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import torch

SAMPLE_RATE = 16000
SAMPLES_PER_STEP = 320  # one Whisper encoder step = 20 ms
N_FFT, HOP = 400, 160
MEL_FRAMES = 3000  # Whisper's fixed 30 s input
STEPS_BEFORE, STEPS_AFTER = 4, 6


class StreamingAudioFeatures:
    def __init__(
        self,
        whisper_dir: Path,
        device: torch.device,
        dtype: torch.dtype,
        *,
        window_seconds: float = 6.0,
        future_steps: int = 10,
    ) -> None:
        from transformers import WhisperFeatureExtractor, WhisperModel

        if not 0 <= future_steps <= 25:
            raise ValueError("future_steps must be between 0 and 25")
        self.device = device
        self.dtype = dtype
        self.future_steps = future_steps
        extractor = WhisperFeatureExtractor.from_pretrained(str(whisper_dir))
        self._mel_filters = torch.from_numpy(np.asarray(extractor.mel_filters)).T.to(device, torch.float32)
        self._window = torch.hann_window(N_FFT, device=device)
        model = WhisperModel.from_pretrained(str(whisper_dir))
        self.encoder = model.encoder.to(device=device, dtype=dtype).eval()
        self.encoder.requires_grad_(False)
        del model
        self._steps = int(window_seconds * SAMPLE_RATE) // SAMPLES_PER_STEP
        self._buffer = np.zeros(self._steps * SAMPLES_PER_STEP, dtype=np.float32)
        self._end_ns = 0
        self._lock = threading.Lock()
        # Lip movement: 1.0 is the model's own articulation; lower values pull every mouth shape toward
        # the closed, silent one. Smoothing mixes in the previous frame's features to calm jitter.
        self.strength = 1.0
        self.smoothing = 0.0
        self._rest: torch.Tensor | None = None
        self._previous: torch.Tensor | None = None

    def reset(self) -> None:
        with self._lock:
            self._buffer[:] = 0.0
            self._end_ns = 0
        self._previous = None

    def push(self, samples: np.ndarray, start_ns: int) -> None:
        """Append 16 kHz mono audio. Bounded: the buffer only ever holds the newest window."""
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        n = len(samples)
        if n == 0:
            return
        with self._lock:
            if n >= len(self._buffer):
                self._buffer[:] = samples[-len(self._buffer) :]
            else:
                self._buffer[:-n] = self._buffer[n:]
                self._buffer[-n:] = samples
            self._end_ns = start_ns + int(n * 1e9 / SAMPLE_RATE)

    def depicted_delay_ns(self) -> int:
        """How far behind the newest sample the depicted moment is."""
        return int(self.future_steps * SAMPLES_PER_STEP * 1e9 / SAMPLE_RATE)

    @torch.inference_mode()
    def _log_mel(self, audio: torch.Tensor) -> torch.Tensor:
        """Whisper's log-mel for a short clip, placed at the start of a 30 s (padded) input."""
        # Half a second of trailing zeros makes the last real frames see silence after them, exactly
        # as they would in Whisper's own zero-padded 30 s input.
        padded = torch.nn.functional.pad(audio, (0, SAMPLE_RATE // 2))
        stft = torch.stft(padded, N_FFT, HOP, window=self._window, return_complex=True)
        power = stft[..., :-1].abs() ** 2
        log_spec = torch.clamp(self._mel_filters @ power, min=1e-10).log10()
        floor = torch.maximum(log_spec.max() - 8.0, torch.tensor(-10.0, device=audio.device))
        log_spec = (torch.maximum(log_spec, floor) + 4.0) / 4.0
        full = torch.full((80, MEL_FRAMES), float((floor + 4.0) / 4.0), device=audio.device)
        frames = min(log_spec.shape[1], MEL_FRAMES)
        full[:, :frames] = log_spec[:, :frames]
        return full

    @torch.inference_mode()
    def features(self) -> tuple[torch.Tensor, int]:
        """(audio prompt [1, 50, 384], monotonic ns of the moment it depicts)."""
        with self._lock:
            audio = torch.from_numpy(self._buffer.copy())
            end_ns = self._end_ns
        prompt = self._prompt(audio)
        strength, smoothing = self.strength, self.smoothing
        if strength < 1.0:
            if self._rest is None:
                self._rest = self._prompt(torch.zeros_like(audio))
            prompt = self._rest + strength * (prompt - self._rest)
        if smoothing > 0.0 and self._previous is not None:
            prompt = smoothing * self._previous + (1.0 - smoothing) * prompt
        self._previous = prompt
        return prompt, end_ns - self.depicted_delay_ns()

    @torch.inference_mode()
    def _prompt(self, audio: torch.Tensor) -> torch.Tensor:
        mel = self._log_mel(audio.to(self.device))[None].to(self.dtype)
        hidden = self.encoder(mel, output_hidden_states=True).hidden_states
        stacked = torch.stack(hidden, dim=2)[:, : self._steps]  # [1, steps, 5, 384]
        center = self._steps - self.future_steps
        window = stacked[:, center - STEPS_BEFORE : min(self._steps, center + STEPS_AFTER)]
        missing = STEPS_BEFORE + STEPS_AFTER - window.shape[1]
        if missing > 0:
            window = torch.cat([window, torch.zeros_like(window[:, :missing])], dim=1)
        return window.reshape(1, (STEPS_BEFORE + STEPS_AFTER) * window.shape[2], window.shape[3])
