"""The renderer contract (spec 3.4). Implementations: mock, idle, and a process client for model workers.

The supervisor decides what is shown. A renderer only turns audio into frames; it never opens devices
and never decides whether the physical camera is used.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class AudioChunk:
    sequence: int
    start_monotonic_ns: int
    sample_rate_hz: int
    samples: np.ndarray  # mono float32
    # Extension to the spec type: the capture-side VAD decision for this chunk.
    voice_active: bool = False

    @property
    def duration_ns(self) -> int:
        return int(self.samples.size * 1e9 / self.sample_rate_hz) if self.sample_rate_hz else 0


@dataclass(frozen=True)
class RenderedFrame:
    sequence: int
    mode_revision: int
    monotonic_ns: int
    matched_audio_ns: int | None
    width: int
    height: int
    pixels: np.ndarray  # RGB uint8
    source_kind: str  # avatar | idle | mock
    voice_active: bool = False


@dataclass(frozen=True)
class RendererHealth:
    state: str  # warming | ready | degraded | failed
    unique_fps: float = 0.0
    queue_depth: int = 0
    render_p50_ms: float = 0.0
    render_p95_ms: float = 0.0
    gpu_memory_mb: float | None = None
    detail: str = ""
    restarts: int = 0
    # Face restoration in the model worker, which the app asks for while it renders a video:
    # off | loading | on | unavailable.
    restore: str = "off"
    # Models compiled for speed: off | compiling | on | failed | unavailable.
    compiled: str = "off"
    # Seconds the model worker spent in each step of starting up (diagnostics; empty for other renderers).
    timings: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class PreparationResult:
    ok: bool
    code: str = ""
    message: str = ""
    # What the renderer worked out about the avatar's frames, for the app to keep (encrypted, beside
    # the avatar) and hand back next time, so that preparing it again is quick. Empty: nothing new.
    cache: bytes = b""


@dataclass
class AvatarAssets:
    """An approved avatar handed to a renderer. Loaders decrypt into process memory only."""

    avatar_id: str
    manifest: dict[str, object]
    load_reference: Callable[[], bytes]
    load_prepared: Callable[[], bytes]
    cancelled: Callable[[], bool] = field(default=lambda: False)
    # The renderer's own notes about this avatar from an earlier preparation (PreparationResult.cache),
    # or nothing. A renderer must check them itself and may ignore them.
    load_cache: Callable[[], bytes] = field(default=lambda: b"")


class Renderer(Protocol):
    kind: str
    # A badge burned into every frame when the output is not real model inference.
    badge: str | None

    def prepare(self, avatar: AvatarAssets) -> PreparationResult: ...

    def start(self, mode_revision: int) -> None: ...

    def push_audio(self, chunk: AudioChunk) -> None: ...

    def latest_frame(self) -> RenderedFrame | None: ...

    def stop(self) -> None: ...

    def health(self) -> RendererHealth: ...

    def close(self) -> None:
        """Drop caches and release every resource (used on avatar delete and shutdown)."""
