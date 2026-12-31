"""The models compiled ahead of time (torch.export + AOTInductor): build once, load in seconds?

    python aoti_experiment.py --video face.mp4 --audio speech.wav --build <folder>
    python aoti_experiment.py --video face.mp4 --audio speech.wav --use <folder>

`torch.compile` compiles inside the process that renders, and even with everything cached that took
minutes and made live frames stutter (compile_experiment.py). AOTInductor compiles a model into a
package file once; another process loads the package and runs it, with no tracing and no compiler.
`--build` makes `lip.pt2` (the UNet) and `sharpen.pt2` (GFPGAN under autocast) and says how long it
took. `--use`, in a fresh process, says how long loading takes, what a live frame costs with the
packaged models, and how far the picture is from the uncompiled one. Nothing here changes how frames are rendered.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import soundfile as sf
import torch
from benchmark import gpu_query, reference_frames  # also configures the runtime
from musetalk_live.resample import downmix
from musetalk_live.pack import encode_idle_pack
from musetalk_live.protocol import AvatarAssets
from compile_experiment import spread
from musetalk_live.engine import MuseTalkEngine
from musetalk_live.renderer import MuseTalkRenderer
from profile_stages import sync, timed

T_START = time.perf_counter()


class LipModel(torch.nn.Module):
    """The UNet as one call with two tensors in and one out, the timestep fixed (it is always 0)."""

    def __init__(self, unet: torch.nn.Module, timesteps: torch.Tensor) -> None:
        super().__init__()
        self.unet = unet
        self.register_buffer("timesteps", timesteps.clone())

    def forward(self, latent: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        return self.unet(latent, self.timesteps, encoder_hidden_states=audio).sample


class SharpenModel(torch.nn.Module):
    """GFPGAN as the worker runs it: mixed precision, fixed noise, the image only."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, aligned: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.float16):
            return self.model(aligned, return_rgb=False, randomize_noise=False)[0]


def first(out: object) -> torch.Tensor:
    return out[0] if isinstance(out, (list, tuple)) else out  # type: ignore[return-value]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--build", type=Path, default=None)
    parser.add_argument("--use", type=Path, default=None)
    parser.add_argument("--plain", action="store_true", help="--build without max_autotune")
    parser.add_argument("--background", action="store_true", help="--use: load while frames are rendered")
    parser.add_argument("--twice", action="store_true", help="--use: load each package two times")
    parser.add_argument(
        "--unpacked", action="store_true", help="--use: unzip each package first, load the folder"
    )
    args = parser.parse_args()

    engine = MuseTalkEngine(width=640, height=360, decoder="taesd", restore=True)
    engine.load()
    jpegs = reference_frames(args.video, 3.0, 25.0, 720)
    first_frame = cv2.imdecode(np.frombuffer(jpegs[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    renderer = MuseTalkRenderer(engine, target_fps=25.0)
    pack = encode_idle_pack(jpegs, 25.0, first_frame.shape[1], first_frame.shape[0])
    result = renderer.prepare(AvatarAssets("av_aoti", {}, lambda: b"", lambda: pack))
    if not result.ok:
        print(json.dumps({"error": result.code, "message": result.message, "detail": renderer._failure}))
        return 1
    avatar = renderer._avatar
    assert avatar is not None and engine.restorer is not None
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
        "seconds_before": round(time.perf_counter() - T_START, 2),
    }
    normal = picture()
    report["uncompiled"] = {"live_frame_ms": timed(frame, repeats=100), "gpu_memory_mb": engine.vram_mb()}
    latent = avatar.frames[0].latent
    with torch.inference_mode():
        prompt, _ = engine.audio.features()
        conditioning = engine.pe(prompt).contiguous()
    conditioning = conditioning.clone()  # an ordinary tensor, for tracing
    aligned = torch.zeros(1, 3, 512, 512, device=engine.device)

    if args.build is not None:
        args.build.mkdir(parents=True, exist_ok=True)
        configs = {} if args.plain else {"max_autotune": True}
        built: dict[str, object] = {}
        models = {
            "lip": (LipModel(engine.unet, engine.timesteps).eval(), (latent, conditioning)),
            "sharpen": (SharpenModel(engine.restorer).eval(), (aligned,)),
        }
        for name, (model, example) in models.items():
            entry: dict[str, object] = {}
            try:
                with torch.no_grad():
                    t0 = time.perf_counter()
                    exported = torch.export.export(model, example)
                    entry["export_seconds"] = round(time.perf_counter() - t0, 1)
                    t0 = time.perf_counter()
                    path = torch._inductor.aoti_compile_and_package(
                        exported, package_path=str(args.build / f"{name}.pt2"), inductor_configs=configs
                    )
                    entry["compile_seconds"] = round(time.perf_counter() - t0, 1)
                    entry["package_mb"] = round(Path(path).stat().st_size / 1e6, 1)
            except Exception as exc:
                entry["failed"] = f"{type(exc).__name__}: {str(exc)[-900:]}"
            built[name] = entry
        report["built"] = built

    if args.use is not None:
        loaded: dict[str, object] = {}
        runners: dict[str, object] = {}
        places: dict[str, Path] = {}
        for name in ("lip", "sharpen"):
            places[name] = args.use / f"{name}.pt2"
            if args.unpacked:
                import zipfile

                t0 = time.perf_counter()
                places[name] = Path("/tmp/unpacked") / name  # noqa: S108 - an experiment in a container
                with zipfile.ZipFile(args.use / f"{name}.pt2") as archive:
                    archive.extractall(places[name])
                loaded[f"{name}_unzip_seconds"] = round(time.perf_counter() - t0, 2)
        if args.twice:
            for name, place in places.items():
                t0 = time.perf_counter()
                torch._inductor.aoti_load_package(str(place))
                loaded[f"{name}_first_load_seconds"] = round(time.perf_counter() - t0, 2)
        if args.background:
            # Does loading a package stall the thread that renders? Load both on another thread while
            # frames go on at 25 a second, then throw them away (they are loaded again below).
            took: dict[str, float] = {}

            def load_all() -> None:
                for name, place in places.items():
                    t0 = time.perf_counter()
                    torch._inductor.aoti_load_package(str(place))
                    took[name] = round(time.perf_counter() - t0, 2)

            loader = threading.Thread(target=load_all)
            loader.start()
            meanwhile: list[float] = []
            while loader.is_alive():
                began = time.perf_counter()
                meanwhile.append(frame_ms())
                time.sleep(max(0.0, 0.04 - (time.perf_counter() - began)))
            loaded["in_the_background"] = {"load_seconds": took, "frames_meanwhile_ms": spread(meanwhile)}
        for name in ("lip", "sharpen"):
            path = places[name]
            entry = {}
            try:
                t0 = time.perf_counter()
                runner = torch._inductor.aoti_load_package(str(path))
                entry["load_seconds"] = round(time.perf_counter() - t0, 2)
                example = (latent, conditioning) if name == "lip" else (aligned,)
                calls = []
                with torch.inference_mode():
                    for _ in range(4):
                        t0 = time.perf_counter()
                        out = first(runner(*example))
                        out.float().sum().item()
                        calls.append(round(time.perf_counter() - t0, 3))
                entry["first_calls_seconds"] = calls
                entry["output"] = f"{out.dtype}, {tuple(out.shape)}"
                runners[name] = runner
            except Exception as exc:
                entry["failed"] = f"{type(exc).__name__}: {str(exc)[-900:]}"
            loaded[name] = entry
        report["loaded"] = loaded
        report["gpu_memory_mb_with_both_copies"] = engine.vram_mb()
        if "lip" in runners:
            lip = runners["lip"]

            def packaged_unet(latent, timesteps, encoder_hidden_states):  # type: ignore[no-untyped-def]
                return SimpleNamespace(sample=first(lip(latent, encoder_hidden_states.contiguous())))

            engine.unet = packaged_unet  # type: ignore[assignment]
            report["lip_packaged"] = {
                "live_frame_ms": spread([frame_ms() for _ in range(200)]),
                "mean_abs_difference_of_255": round(float(np.abs(picture() - normal).mean()), 3),
            }
        if "sharpen" in runners:
            sharpen = runners["sharpen"]

            def packaged_restorer(aligned, return_rgb=False, randomize_noise=False):  # type: ignore[no-untyped-def]
                return (first(sharpen(aligned)),)

            engine.restorer = packaged_restorer  # type: ignore[assignment]
            report["both_packaged"] = {
                "first_frames_ms": [round(frame_ms(), 1) for _ in range(6)],
                "live_frame_ms": spread([frame_ms() for _ in range(300)]),
                "mean_abs_difference_of_255": round(float(np.abs(picture() - normal).mean()), 3),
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
    report["seconds_in_all"] = round(time.perf_counter() - T_START, 1)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
