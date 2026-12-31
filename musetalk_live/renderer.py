"""The Renderer the worker host serves: MuseTalk frames while there is speech, idle frames otherwise."""

from __future__ import annotations

import ctypes
import gc
import sys
import threading
import time
from collections import deque
from collections.abc import Callable

import cv2
import numpy as np
from musetalk_live.pack import decode_idle_pack
from musetalk_live.protocol import (
    AudioChunk,
    AvatarAssets,
    PreparationResult,
    RenderedFrame,
    RendererHealth,
)

from musetalk_live.engine import MuseTalkEngine, PreparationError, PreparedAvatar

# After speech ends (the capture-side VAD already holds ~350 ms), keep generating this long, then fade
# to the untouched idle frames. In idle no network runs, which leaves the GPU to the game.
SILENCE_TAIL_S = 0.25
FADE_S = 0.2
LIP_SMOOTHING = 0.3  # share of the previous frame's audio features kept, to calm frame-to-frame jitter


RECENT_RENDERS = 50


def fine_timer(on: bool) -> None:
    """Ask Windows for 1 ms timer ticks while rendering, and give them back afterwards.

    By default a sleeping thread wakes on a 15.6 ms tick, so a loop that waits 7 ms for its next frame
    often sleeps 15 and misses it: a 33 ms render then delivers 23 frames a second instead of 25.
    """
    if sys.platform != "win32":
        return
    try:
        winmm = ctypes.windll.winmm
        (winmm.timeBeginPeriod if on else winmm.timeEndPeriod)(1)
    except (AttributeError, OSError):
        pass


class MuseTalkRenderer:
    kind = "musetalk"
    badge: str | None = None

    def __init__(
        self, engine: MuseTalkEngine, *, target_fps: float = 25.0, idle_on_silence: bool = True
    ) -> None:
        self.engine = engine
        self.target_fps = target_fps
        self.idle_on_silence = idle_on_silence
        self._lip_strength = 1.0
        self._time_scale = 1.0
        self._always_render = False
        self._avatar: PreparedAvatar | None = None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._latest: RenderedFrame | None = None
        self._revision = -1
        self._voice = False
        self._last_voice = 0.0
        self._failure = ""
        self._render_ms: deque[float] = deque(maxlen=300)
        self._unique: deque[float] = deque(maxlen=300)
        self._queue_depth = 0
        # Called (from the render thread) the moment a frame is finished, so whoever sends frames on
        # does not have to poll for them.
        self.on_frame: Callable[[], None] | None = None
        # Face restoration: off | loading | on | unavailable (its files are not installed).
        self._restore_wanted = bool(engine.restore)
        self._restore_state = "off"
        self._restore_lock = threading.Lock()

    # ------------------------------------------------------------------ Renderer

    def prepare(self, avatar: AvatarAssets) -> PreparationResult:
        try:
            if self._avatar is not None and self._avatar.avatar_id == avatar.avatar_id:
                self.engine.load()
                return PreparationResult(ok=True)
            self.engine.load()
            header, jpegs = decode_idle_pack(avatar.load_prepared())
            fps = float(header.get("fps", 10.0))  # type: ignore[arg-type]
            self._restore_state = "off"  # the previous avatar's plans went with it
            try:
                cache = avatar.load_cache()
            except Exception:
                cache = b""
            self._avatar = self.engine.prepare_avatar(avatar.avatar_id, jpegs, fps, avatar.cancelled, cache)
            fresh = self.engine.fresh_cache  # set when the frames were worked out anew
            self.engine.fresh_cache = b""
            self._failure = ""
            if self.engine.restore:
                self._restore_state = "on"
            elif self._restore_wanted:
                self._apply_restore(True)
            return PreparationResult(ok=True, cache=fresh)
        except PreparationError as exc:
            return PreparationResult(False, exc.code, exc.message)
        except Exception as exc:  # report, never crash the host loop
            self._failure = f"{type(exc).__name__}: {exc}"[:300]
            return PreparationResult(
                False, "model_unavailable", f"The MuseTalk renderer failed to prepare ({type(exc).__name__})."
            )

    def warm(self) -> None:
        """Load the models (and face restoration, if it is wanted) before an avatar is prepared."""
        self.engine.load()
        if self._restore_wanted:
            try:
                self.engine.preload_restorer()
            except Exception:
                pass  # set_restore reports it when an avatar is prepared

    def start(self, mode_revision: int) -> None:
        self.stop()
        if self._avatar is None:
            return
        self.engine.audio.reset()
        self.engine.audio.strength = self._lip_strength
        self.engine.audio.smoothing = LIP_SMOOTHING
        self._revision = mode_revision
        self._voice = False
        self._last_voice = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, args=(self._stop, mode_revision), name="musetalk", daemon=True
        )
        self._thread.start()

    def tune(self, options: dict[str, float]) -> None:
        """Live adjustments from the control panel. Unknown keys are ignored."""
        self._lip_strength = min(1.0, max(0.3, float(options.get("lip_strength", self._lip_strength))))
        # Recording a video: audio arrives slower than real time, so the avatar's own motion slows to
        # match, and every frame is generated (no idle swap) so each one carries its audio time.
        self._time_scale = min(1.0, max(0.25, float(options.get("time_scale", self._time_scale))))
        self._always_render = bool(options.get("always_render", self._always_render))
        wanted = bool(options.get("restore", self._restore_wanted)) or self.engine.restore
        if wanted != self._restore_wanted:
            self._restore_wanted = wanted
            # Loading the model takes a second or two: not on the thread that reads the app's messages.
            threading.Thread(target=self._apply_restore, args=(wanted,), name="restore", daemon=True).start()
        if self.engine.loaded:
            self.engine.audio.strength = self._lip_strength
            self.engine.audio.smoothing = LIP_SMOOTHING

    def _apply_restore(self, on: bool) -> None:
        with self._restore_lock:
            avatar = self._avatar
            if avatar is None or not self.engine.loaded:
                self._restore_state = "off"  # prepare() turns it on when an avatar is there
                return
            if on != self._restore_wanted:
                return  # changed again while this waited
            try:
                if on:
                    self._restore_state = "loading"
                self.engine.set_restore(avatar.frames, on)
                self._restore_state = "on" if on else "off"
                if not on:
                    # A frame in progress may still hold the model for a moment; then give the memory back,
                    # so a game gets it while the avatar is live.
                    time.sleep(0.3)
                    gc.collect()
                    self.engine.release()
            except Exception:
                self._restore_state = "unavailable"

    def push_audio(self, chunk: AudioChunk) -> None:
        if self._thread is None:
            return
        self.engine.audio.push(chunk.samples, chunk.start_monotonic_ns)
        self._voice = chunk.voice_active
        if chunk.voice_active:
            self._last_voice = time.monotonic()

    def latest_frame(self) -> RenderedFrame | None:
        with self._lock:
            return self._latest

    def stop(self) -> None:
        thread, self._thread = self._thread, None
        self._stop.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        with self._lock:
            self._latest = None

    def close(self) -> None:
        """Drop the prepared avatar (its frames, latents and masks) from memory."""
        self.stop()
        self._avatar = None
        self.engine.release()

    def health(self) -> RendererHealth:
        renders = sorted(self._render_ms)
        # The median is of the last couple of seconds, so the panel can tell the streamer promptly when
        # a busy GPU slows rendering down; the 95th percentile keeps the longer view.
        recent_renders = sorted(list(self._render_ms)[-RECENT_RENDERS:])
        times = list(self._unique)
        fps = 0.0
        recent = [t for t in times if times[-1] - t <= 1.0] if times else []
        if len(recent) >= 2:
            fps = (len(recent) - 1) / (recent[-1] - recent[0])
        if self._failure:
            state = "failed"
        elif self._avatar is not None and self.engine.loaded:
            state = "ready"
        else:
            state = "warming"
        return RendererHealth(
            state=state,
            unique_fps=round(fps, 1),
            queue_depth=self._queue_depth,
            render_p50_ms=recent_renders[len(recent_renders) // 2] if recent_renders else 0.0,
            render_p95_ms=renders[min(len(renders) - 1, int(len(renders) * 0.95))] if renders else 0.0,
            gpu_memory_mb=self.engine.vram_mb() if self.engine.loaded else None,
            restore=self._restore_state,
            compiled=self.engine.compile_state,
            timings=dict(self.engine.timings),
            detail=self._failure or "MuseTalk 1.5 (research setup)",
        )

    # ------------------------------------------------------------------ render loop

    def _run(self, stop: threading.Event, revision: int) -> None:
        avatar = self._avatar
        assert avatar is not None
        interval = 1.0 / self.target_fps
        fine_timer(True)
        started_ns = time.monotonic_ns()
        next_due = time.monotonic()
        sequence = 0
        blend = 0.0  # 0 = untouched idle frame, 1 = generated frame
        last_tick = time.monotonic()
        last_idle_index = -1
        try:
            while not stop.is_set():
                now = time.monotonic()
                dt, last_tick = now - last_tick, now
                index = avatar.index_at(int((time.monotonic_ns() - started_ns) * self._time_scale))
                speaking = (
                    self._voice
                    or (now - self._last_voice) < SILENCE_TAIL_S
                    or not self.idle_on_silence
                    or self._always_render
                )
                blend = 1.0 if speaking else max(0.0, blend - dt / FADE_S)
                idle = avatar.frames[index].output_rgb
                if blend > 0.0:
                    t0 = time.perf_counter()
                    pixels, depicted_ns = self.engine.render(avatar, index)
                    if blend < 1.0:
                        pixels = cv2.addWeighted(pixels, blend, idle, 1.0 - blend, 0.0)
                    self._render_ms.append((time.perf_counter() - t0) * 1000.0)
                    kind, matched = "avatar", depicted_ns
                    unique = True
                else:
                    pixels, kind, matched = idle, "idle", None
                    unique = index != last_idle_index
                    last_idle_index = index
                if unique:
                    sequence += 1
                    self._unique.append(time.monotonic())
                frame = RenderedFrame(
                    sequence=sequence,
                    mode_revision=revision,
                    monotonic_ns=time.monotonic_ns(),
                    matched_audio_ns=matched,
                    width=pixels.shape[1],
                    height=pixels.shape[0],
                    pixels=np.ascontiguousarray(pixels),
                    source_kind=kind,
                    voice_active=self._voice,
                )
                with self._lock:
                    if not stop.is_set():
                        self._latest = frame
                notify = self.on_frame
                if notify is not None:
                    notify()
                next_due += interval
                delay = next_due - time.monotonic()
                if delay > 0:
                    stop.wait(delay)
                else:
                    next_due = time.monotonic()  # behind: skip ahead instead of building a backlog
        except Exception as exc:
            self._failure = f"{type(exc).__name__}: {exc}"[:300]
            with self._lock:
                self._latest = None
        finally:
            fine_timer(False)
