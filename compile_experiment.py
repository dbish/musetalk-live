"""What compiling the models with PyTorch (torch.compile) buys, and what a start costs with a cache.

    python compile_experiment.py --video face.mp4 --audio speech.wav [--background]
        [--save-artifacts FILE] [--load-artifacts FILE]

Loads the worker as the app does and renders frames, then compiles the lip model and the sharpening
model the way the worker does (`MuseTalkEngine.compile_models`). With `--background` the compile runs
on its own thread while frames go on being rendered at 25 a second, as in a live session; the report
says what those frames cost meanwhile and whether the first frames after the switch are slow. It then
renders from another thread, turns sharpening off and on, and compares the picture with the
uncompiled one. `TORCHINDUCTOR_CACHE_DIR` is PyTorch's own cache folder; `--save-artifacts` and
`--load-artifacts` carry the same cache as one file (`torch.compiler.save_cache_artifacts`).
Needs a PyTorch with torch.compile for CUDA (2.x on Linux). Nothing here changes what the app does.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
import torch
from benchmark import gpu_query, reference_frames  # also configures the runtime
from musetalk_live.resample import downmix
from musetalk_live.pack import encode_idle_pack
from musetalk_live.protocol import AvatarAssets
from musetalk_live.engine import COMPILE_MODE, MuseTalkEngine
from musetalk_live.renderer import MuseTalkRenderer
from profile_stages import median, sync, timed

T_START = time.perf_counter()


def spread(times: list[float]) -> dict[str, float]:
    ordered = sorted(times)
    if not ordered:
        return {}
    return {
        "frames": len(ordered),
        "median": median(ordered),
        "p95": round(ordered[int(len(ordered) * 0.95)], 2),
        "max": round(ordered[-1], 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--mode", default=COMPILE_MODE)
    parser.add_argument("--background", action="store_true", help="compile while frames are rendered")
    parser.add_argument("--no-restore", action="store_true", help="without the sharpening model")
    parser.add_argument("--save-artifacts", type=Path, default=None)
    parser.add_argument("--load-artifacts", type=Path, default=None)
    args = parser.parse_args()

    engine = MuseTalkEngine(width=640, height=360, decoder="taesd", restore=not args.no_restore)
    engine.load()
    jpegs = reference_frames(args.video, 3.0, 25.0, 720)
    first = cv2.imdecode(np.frombuffer(jpegs[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    renderer = MuseTalkRenderer(engine, target_fps=25.0)
    pack = encode_idle_pack(jpegs, 25.0, first.shape[1], first.shape[0])
    result = renderer.prepare(AvatarAssets("av_compile", {}, lambda: b"", lambda: pack))
    if not result.ok:
        print(json.dumps({"error": result.code, "message": result.message, "detail": renderer._failure}))
        return 1
    avatar = renderer._avatar
    assert avatar is not None
    audio, rate = sf.read(str(args.audio), dtype="float32", always_2d=False)
    assert rate == 16000
    engine.audio.reset()
    engine.audio.push(downmix(audio)[: 16000 * 3], time.monotonic_ns())
    count = len(avatar.frames)
    step = [0]

    def frame() -> np.ndarray:
        step[0] += 1
        return engine.render(avatar, step[0] % count)[0]

    def frame_ms() -> float:
        sync()
        t0 = time.perf_counter()
        frame()
        sync()
        return (time.perf_counter() - t0) * 1000.0

    def picture(index: int = 7) -> np.ndarray:
        return engine.render(avatar, index)[0].astype(np.int16)

    report: dict[str, object] = {
        "gpu": gpu_query().get("gpu"),
        "torch": torch.__version__,
        "mode": args.mode,
        "sharpening": engine.restorer is not None,
        "seconds_before_compiling": round(time.perf_counter() - T_START, 2),
    }
    normal = picture()
    report["uncompiled"] = {"live_frame_ms": timed(frame, repeats=100), "gpu_memory_mb": engine.vram_mb()}

    if args.load_artifacts is not None:
        t0 = time.perf_counter()
        data = args.load_artifacts.read_bytes()
        read = time.perf_counter() - t0
        torch.compiler.load_cache_artifacts(data)
        report["artifacts_loaded"] = {
            "mb": round(len(data) / 1e6, 1),
            "read_seconds": round(read, 2),
            "load_seconds": round(time.perf_counter() - t0 - read, 2),
        }

    t0 = time.perf_counter()
    if args.background:
        worker = threading.Thread(target=engine.compile_models, args=(args.mode,), daemon=True)
        worker.start()
        meanwhile: list[float] = []
        while worker.is_alive():
            began = time.perf_counter()
            meanwhile.append(frame_ms())
            time.sleep(max(0.0, 0.04 - (time.perf_counter() - began)))  # 25 frames a second
        report["frames_rendered_while_compiling_ms"] = spread(meanwhile)
    else:
        engine.compile_models(args.mode)
    report["compile"] = {
        "state": engine.compile_state,
        "failure": engine.compile_failure,
        "seconds": round(time.perf_counter() - t0, 1),
        "lip_model_seconds": engine.timings.get("compile_unet"),
        "sharpening_model_seconds": engine.timings.get("compile_sharpen"),
    }
    try:
        # PyTorch's own account of where the compile time went, largest first.
        from torch._dynamo.utils import compilation_time_metrics

        totals = {name: round(sum(times), 1) for name, times in compilation_time_metrics.items()}
        report["compile_phases_seconds"] = dict(sorted(totals.items(), key=lambda kv: -kv[1])[:25])
    except Exception as exc:
        report["compile_phases_seconds"] = f"not available: {type(exc).__name__}: {str(exc)[:120]}"
    # The render thread's first frames with the compiled models: is there a hitch at the switch?
    report["first_frames_after_the_switch_ms"] = [round(frame_ms(), 1) for _ in range(8)]
    report["compiled"] = {
        "live_frame_ms": spread([frame_ms() for _ in range(300)]),
        "mean_abs_difference_of_255": round(float(np.abs(picture() - normal).mean()), 3),
        "gpu_memory_mb": engine.vram_mb(),
    }

    other: dict[str, object] = {}

    def from_another_thread() -> None:
        try:
            other["first_frames_ms"] = [round(frame_ms(), 1) for _ in range(5)]
            other["live_frame_ms"] = spread([frame_ms() for _ in range(100)])
            other["mean_abs_difference_of_255"] = round(float(np.abs(picture() - normal).mean()), 3)
        except Exception as exc:
            other["failed"] = f"{type(exc).__name__}: {str(exc)[:600]}"

    thread = threading.Thread(target=from_another_thread)
    thread.start()
    thread.join()
    report["from_another_thread"] = other

    if engine.restorer is not None:
        # The switch in the panel: off (frames without sharpening), then on again.
        engine.set_restore(avatar.frames, False)
        off = spread([frame_ms() for _ in range(60)])
        engine.set_restore(avatar.frames, True)
        again = [round(frame_ms(), 1) for _ in range(5)]
        report["sharpening_switch"] = {
            "off_live_frame_ms": off,
            "on_again_first_frames_ms": again,
            "on_again_live_frame_ms": spread([frame_ms() for _ in range(60)]),
        }

    if args.save_artifacts is not None:
        t0 = time.perf_counter()
        artifacts = torch.compiler.save_cache_artifacts()
        if artifacts is None:
            report["artifacts_saved"] = "nothing to save"
        else:
            args.save_artifacts.parent.mkdir(parents=True, exist_ok=True)
            args.save_artifacts.write_bytes(artifacts[0])
            report["artifacts_saved"] = {
                "mb": round(len(artifacts[0]) / 1e6, 1),
                "seconds": round(time.perf_counter() - t0, 2),
            }
    report["seconds_in_all"] = round(time.perf_counter() - T_START, 1)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
