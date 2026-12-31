"""Controlled MuseTalk benchmark for this machine (spec Milestone 0).

Prepares an avatar from a short reference clip the way enrollment does (about 3 s at 25 fps), then
plays a speech recording into the renderer in real time as 20 ms microphone-style chunks and measures
what the product would see: unique frames per second, render time, microphone-to-frame latency
(including the model's lookahead) and GPU memory.

    worker\\.venv\\Scripts\\python.exe worker\\benchmark.py --video clip.mp4 --audio speech.wav

Only run it on footage whose subject has approved that use. Output frames are written locally for
visual review and are never committed.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import threading
import time
from pathlib import Path

from musetalk_live import configure_runtime

configure_runtime()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from musetalk_live.resample import StreamingResampler, downmix  # noqa: E402
from musetalk_live.vad import EnergyVad  # noqa: E402
from musetalk_live.pack import encode_idle_pack  # noqa: E402
from musetalk_live.protocol import AudioChunk, AvatarAssets  # noqa: E402
from musetalk_live.engine import MuseTalkEngine  # noqa: E402
from musetalk_live.renderer import MuseTalkRenderer  # noqa: E402


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(len(ordered) * pct))], 1) if ordered else 0.0


def reference_frames(video: Path, seconds: float, fps: float, max_height: int) -> list[bytes]:
    capture = cv2.VideoCapture(str(video))
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(source_fps / fps))
    jpegs: list[bytes] = []
    index = 0
    while len(jpegs) < int(seconds * fps):
        ok, frame = capture.read()
        if not ok:
            break
        if index % step == 0:
            if frame.shape[0] > max_height:
                scale = max_height / frame.shape[0]
                frame = cv2.resize(
                    frame, (round(frame.shape[1] * scale), max_height), interpolation=cv2.INTER_AREA
                )
            jpegs.append(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
        index += 1
    capture.release()
    return jpegs


def gpu_query() -> dict[str, object]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {}
    out = subprocess.run(
        [
            exe,
            "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout.strip()
    name, driver, total, used, util = (part.strip() for part in out.splitlines()[0].split(","))
    return {
        "gpu": name,
        "driver": driver,
        "vram_total_mb": int(total),
        "vram_used_mb": int(used),
        "gpu_util_pct": int(util),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--future-steps", type=int, default=10, help="future audio per frame, 20 ms each")
    parser.add_argument("--decoder", choices=("taesd", "sd-vae"), default="taesd")
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--reference-height", type=int, default=720)
    parser.add_argument("--reference-fps", type=float, default=25.0, help="frame rate of the base loop")
    parser.add_argument("--always-generate", action="store_true", help="never fall back to idle on silence")
    parser.add_argument("--restore", action="store_true", help="experiment: face restoration on the mouth")
    parser.add_argument("--width", type=int, default=640, help="output width")
    parser.add_argument("--height", type=int, default=360, help="output height")
    parser.add_argument(
        "--record",
        action="store_true",
        help="with --out: also write output.mp4, the picture a viewer would get (the newest frame, 30 times a second)",
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="directory for sample frames and the JSON report"
    )
    args = parser.parse_args()

    baseline = gpu_query()
    engine = MuseTalkEngine(
        width=args.width,
        height=args.height,
        future_steps=args.future_steps,
        decoder=args.decoder,
        restore=args.restore,
    )
    t0 = time.perf_counter()
    engine.load()
    load_s = time.perf_counter() - t0
    jpegs = reference_frames(args.video, 3.0, args.reference_fps, args.reference_height)
    first = cv2.imdecode(np.frombuffer(jpegs[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    pack = encode_idle_pack(jpegs, args.reference_fps, first.shape[1], first.shape[0])
    renderer = MuseTalkRenderer(engine, target_fps=args.fps, idle_on_silence=not args.always_generate)
    t0 = time.perf_counter()
    result = renderer.prepare(AvatarAssets("av_local_benchmark", {}, lambda: b"", lambda: pack))
    prepare_s = time.perf_counter() - t0
    if not result.ok:
        print(json.dumps({"error": result.code, "message": result.message}))
        return 1
    usable = len(renderer._avatar.frames) if renderer._avatar else 0

    audio, rate = sf.read(str(args.audio), dtype="float32", always_2d=False)
    audio = downmix(audio)
    resampler, vad = StreamingResampler(rate, 16000), EnergyVad()
    block = int(rate * 0.02)
    stop = threading.Event()

    def microphone() -> None:
        position, sequence, next_at = 0, 0, time.monotonic()
        while not stop.is_set():
            chunk = audio[position : position + block]
            if len(chunk) < block:  # loop the recording
                position = 0
                continue
            position += block
            start_ns = time.monotonic_ns() - int(block * 1e9 / rate)
            samples, out_ns = resampler.process(chunk, start_ns)
            if len(samples):
                sequence += 1
                renderer.push_audio(AudioChunk(sequence, out_ns, 16000, samples, vad.update(samples, 16000)))
            next_at += 0.02
            delay = next_at - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_at = time.monotonic()

    torch.cuda.reset_peak_memory_stats()
    renderer.start(1)
    feeder = threading.Thread(target=microphone, daemon=True)
    feeder.start()

    latencies: list[float] = []
    ages: list[float] = []
    kinds: dict[str, int] = {}
    unique_times: list[float] = []
    samples_out: list[tuple[float, np.ndarray, str]] = []
    util: list[int] = []
    last_sequence, last_util = -1, 0.0
    recorder = None
    if args.record and args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        recorder = cv2.VideoWriter(
            str(args.out / "output.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (args.width, args.height)
        )
    blank = np.zeros((args.height, args.width, 3), dtype=np.uint8)
    started = time.monotonic()
    next_poll = started
    while time.monotonic() - started < args.seconds:
        frame = renderer.latest_frame()  # polled at 30 Hz, like the app's output pump
        now = time.monotonic()
        if frame is not None:
            ages.append((time.monotonic_ns() - frame.monotonic_ns) / 1e6)
            if frame.sequence != last_sequence:
                last_sequence = frame.sequence
                unique_times.append(now)
                kinds[frame.source_kind] = kinds.get(frame.source_kind, 0) + 1
                if frame.matched_audio_ns is not None:
                    latencies.append((frame.monotonic_ns - frame.matched_audio_ns) / 1e6)
                if args.out and len(unique_times) % 25 == 0 and len(samples_out) < 16:
                    samples_out.append((now - started, frame.pixels.copy(), frame.source_kind))
        if recorder is not None:
            recorder.write(cv2.cvtColor(frame.pixels, cv2.COLOR_RGB2BGR) if frame is not None else blank)
        if now - last_util > 1.0:
            last_util = now
            util.append(int(gpu_query().get("gpu_util_pct", 0)))
        next_poll += 1 / 30
        time.sleep(max(0.0, next_poll - time.monotonic()))
    if recorder is not None:
        recorder.release()
    health = renderer.health()
    during = gpu_query()
    stop.set()
    renderer.stop()

    generated = kinds.get("avatar", 0)
    report = {
        "machine": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            **{k: baseline.get(k) for k in ("gpu", "driver", "vram_total_mb")},
        },
        "settings": {
            "seconds": args.seconds,
            "target_fps": args.fps,
            "future_audio_ms": args.future_steps * 20,
            "decoder": args.decoder,
            "precision": "fp16",
            "output": f"{engine.width}x{engine.height}",
            "reference": f"{first.shape[1]}x{first.shape[0]}",
            "idle_on_silence": not args.always_generate,
        },
        "setup": {
            "model_load_s": round(load_s, 1),
            "avatar_prepare_s": round(prepare_s, 1),
            "reference_frames_usable": usable,
            "reference_frames_given": len(jpegs),
        },
        "results": {
            "unique_fps_overall": round((len(unique_times) - 1) / (unique_times[-1] - unique_times[0]), 1)
            if len(unique_times) > 1
            else 0.0,
            "unique_frames": len(unique_times),
            "generated_frames": generated,
            "idle_frames": kinds.get("idle", 0),
            "render_ms_p50": round(health.render_p50_ms, 1),
            "render_ms_p95": round(health.render_p95_ms, 1),
            "mic_to_rendered_frame_ms_p50": percentile(latencies, 0.5),
            "mic_to_rendered_frame_ms_p95": percentile(latencies, 0.95),
            "frame_age_at_30hz_poll_ms_p95": percentile(ages, 0.95),
            "torch_vram_peak_mb": round(torch.cuda.max_memory_allocated() / 1e6),
            "torch_vram_reserved_mb": engine.vram_mb(),
            "gpu_vram_used_mb_before": baseline.get("vram_used_mb"),
            "gpu_vram_used_mb_during": during.get("vram_used_mb"),
            "gpu_util_pct_mean": round(sum(util) / len(util)) if util else None,
        },
        "notes": [
            "mic_to_rendered_frame includes the model's audio lookahead and render time; it excludes JPEG encoding, delivery to OBS and display.",
            "No game was running. Unique fps under game load must be measured separately.",
        ],
    }
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for stamp, pixels, kind in samples_out:
            cv2.imwrite(
                str(args.out / f"frame-{stamp:05.1f}s-{kind}.png"), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
            )
        if samples_out:
            sheet = (
                np.concatenate([s[1] for s in samples_out[:8]], axis=1)
                if len(samples_out) < 8
                else np.concatenate(
                    [
                        np.concatenate([s[1] for s in samples_out[:4]], axis=1),
                        np.concatenate([s[1] for s in samples_out[4:8]], axis=1),
                    ],
                    axis=0,
                )
            )
            cv2.imwrite(str(args.out / "contact-sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
