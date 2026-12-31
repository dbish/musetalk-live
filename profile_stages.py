"""Where the time goes on this machine: starting up, and each stage of one frame.

    worker\\.venv\\Scripts\\python.exe worker\\profile_stages.py --video clip.mp4 --audio speech.wav --restore

The live benchmark (benchmark.py) reports frames per second and voice-to-frame delay; this says where
a frame's time is spent, and how long each step of start-up takes. GPU stages are timed with the GPU
queue drained before and after, so they are not charged to the next stage; "render_as_live" is the
same frame made the way the render loop makes it, with no waiting in between.

`--try` runs experiments after the measurements and reports each one's time and how far its output is
from the normal one. Nothing here changes what the app does.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import statistics
import threading
import time
from pathlib import Path

T_PROCESS = time.perf_counter()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

T_BASICS = time.perf_counter()
import torch  # noqa: E402

T_TORCH = time.perf_counter()
from benchmark import gpu_query, reference_frames  # noqa: E402  # also configures the runtime
from musetalk_live.resample import downmix  # noqa: E402
from musetalk_live.pack import encode_idle_pack  # noqa: E402
from musetalk_live.protocol import AvatarAssets  # noqa: E402
from musetalk_live.engine import MuseTalkEngine  # noqa: E402
from musetalk_live.renderer import MuseTalkRenderer  # noqa: E402

T_IMPORTS = time.perf_counter()


def median(values: list[float]) -> float:
    return round(statistics.median(values), 2) if values else 0.0


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Clock:
    """Times consecutive GPU stages: each `lap` drains the GPU queue first."""

    def __init__(self) -> None:
        self.stages: dict[str, list[float]] = {}
        self.record = True
        sync()
        self.last = time.perf_counter()

    def start(self) -> None:
        sync()
        self.last = time.perf_counter()

    def lap(self, name: str) -> None:
        sync()
        now = time.perf_counter()
        if self.record:
            self.stages.setdefault(name, []).append((now - self.last) * 1000.0)
        self.last = now


@torch.inference_mode()
def one_frame(engine: MuseTalkEngine, prepared, clock: Clock) -> np.ndarray:  # type: ignore[no-untyped-def]
    """engine.render(), spelled out so that every stage can be timed. Keep in step with engine.py."""
    from musetalk_live import restore as face_restore
    from torch.nn import functional

    audio = engine.audio
    clock.start()
    with audio._lock:
        samples = torch.from_numpy(audio._buffer.copy())
    mel = audio._log_mel(samples.to(audio.device))[None].to(audio.dtype)
    clock.lap("1 audio: log-mel")
    hidden = audio.encoder(mel, output_hidden_states=True).hidden_states
    clock.lap("2 audio: Whisper encoder")
    prompt, _ = audio.features()  # the whole of 1 and 2 again, plus windowing and lip strength
    clock.lap("(audio.features() whole)")
    del hidden
    conditioning = engine.pe(prompt)
    predicted = engine.unet(prepared.latent, engine.timesteps, encoder_hidden_states=conditioning).sample
    clock.lap("3 UNet")
    if engine.tiny is not None:
        image = engine.tiny.decode(predicted).sample
    else:
        image = engine.vae.decode(predicted / engine.scaling).sample
    face = (image / 2 + 0.5).clamp(0, 1)[0]
    clock.lap("4 decode")
    x1, y1, x2, y2 = prepared.box
    canvas = prepared.body_gpu.clone()
    region = canvas[:, y1:y2, x1:x2].to(engine.dtype)
    face = functional.interpolate(face[None], size=(y2 - y1, x2 - x1), mode="bilinear", align_corners=False)[
        0
    ]
    region = region + prepared.mask_gpu * (face * 255.0 - region)
    canvas[:, y1:y2, x1:x2] = region.round().clamp(0, 255).to(torch.uint8)
    clock.lap("5 paste into the frame")
    if engine.restorer is not None and prepared.restore_plan is not None:
        grid_in, grid_out, mask = prepared.restore_plan
        frame = canvas[None].float() / 127.5 - 1.0
        aligned = functional.grid_sample(
            frame, grid_in, mode="bilinear", padding_mode="reflection", align_corners=False
        )
        clock.lap("6 restore: align face to 512")
        restored = engine.restorer(aligned, return_rgb=False, randomize_noise=False)[0].clamp(-1, 1)
        clock.lap("7 restore: GFPGAN")
        back = functional.grid_sample(
            restored, grid_out, mode="bilinear", padding_mode="border", align_corners=False
        )[0]
        region = canvas[:, y1:y2, x1:x2].float()
        region = region + mask * ((back + 1.0) * 127.5 - region)
        canvas[:, y1:y2, x1:x2] = region.round().clamp(0, 255).to(torch.uint8)
        clock.lap("8 restore: warp back and blend")
        del face_restore
    x, y, w, h = prepared.view
    out = canvas[:, y : y + h, x : x + w]
    if (w, h) != (engine.width, engine.height):
        mode = "area" if w > engine.width else "bilinear"
        extra = {} if mode == "area" else {"align_corners": False}
        out = functional.interpolate(
            out[None].float(), size=(engine.height, engine.width), mode=mode, **extra
        )[0]
        out = out.round().clamp(0, 255).to(torch.uint8)
    clock.lap("9 scale to output size")
    pixels = out.permute(1, 2, 0).contiguous().cpu().numpy()
    clock.lap("10 copy to the CPU")
    return pixels


def after_the_worker(pixels: np.ndarray, quality: int) -> dict[str, float]:
    """What the app does with a finished frame, timed on this machine's CPU."""
    from PIL import Image

    def as_the_app(
        frame: np.ndarray,
    ) -> bytes:  # as an app would encode it
        buf = io.BytesIO()
        Image.fromarray(frame, "RGB").save(buf, format="JPEG", quality=quality, subsampling=2)
        return buf.getvalue()

    out: dict[str, list[float]] = {"pipe": [], "jpeg_pillow": [], "jpeg_opencv": []}
    read_end, write_end = os.pipe()
    data = pixels.tobytes()
    for _ in range(40):
        t0 = time.perf_counter()
        # The worker writes the frame to a pipe and the app reads it: one copy each way.
        chunks: list[bytes] = []

        def read_all(into: list[bytes] = chunks) -> None:
            got = 0
            while got < len(data):
                piece = os.read(read_end, min(1 << 20, len(data) - got))
                into.append(piece)
                got += len(piece)

        reader = threading.Thread(target=read_all)
        reader.start()
        view = memoryview(data)
        sent = 0
        while sent < len(data):
            sent += os.write(write_end, view[sent : sent + (1 << 20)])
        reader.join()
        np.frombuffer(b"".join(chunks), dtype=np.uint8).reshape(pixels.shape)
        t1 = time.perf_counter()
        as_the_app(pixels)
        t2 = time.perf_counter()
        cv2.imencode(".jpg", pixels[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
        t3 = time.perf_counter()
        out["pipe"].append((t1 - t0) * 1000)
        out["jpeg_pillow"].append((t2 - t1) * 1000)
        out["jpeg_opencv"].append((t3 - t2) * 1000)
    os.close(read_end)
    os.close(write_end)
    return {
        "frame_through_a_pipe_ms": median(out["pipe"]),
        "jpeg_as_the_app_encodes_ms": median(out["jpeg_pillow"]),
        "jpeg_with_opencv_ms": median(out["jpeg_opencv"]),
        "jpeg_bytes": float(len(as_the_app(pixels))),
    }


@torch.inference_mode()
def short_whisper(audio, samples: torch.Tensor, mel_frames: int) -> torch.Tensor:  # type: ignore[no-untyped-def]
    """Experiment: the encoder on only the audio there is, not on Whisper's fixed 30 s input."""
    import inspect

    from musetalk_live.audio import STEPS_AFTER, STEPS_BEFORE

    encoder = audio.encoder
    mel = audio._log_mel(samples.to(audio.device))[None, :, :mel_frames].to(audio.dtype)
    x = torch.nn.functional.gelu(encoder.conv1(mel))
    x = torch.nn.functional.gelu(encoder.conv2(x)).permute(0, 2, 1)
    hidden = x + encoder.embed_positions.weight[: x.shape[1]]
    states = [hidden]
    names = inspect.signature(encoder.layers[0].forward).parameters
    for index, layer in enumerate(encoder.layers):
        kwargs = {"attention_mask": None}
        if "layer_head_mask" in names:
            kwargs["layer_head_mask"] = None
        hidden = layer(hidden, **kwargs)[0]
        states.append(hidden if index < len(encoder.layers) - 1 else encoder.layer_norm(hidden))
    stacked = torch.stack(states, dim=2)[:, : audio._steps]
    center = audio._steps - audio.future_steps
    window = stacked[:, center - STEPS_BEFORE : min(audio._steps, center + STEPS_AFTER)]
    missing = STEPS_BEFORE + STEPS_AFTER - window.shape[1]
    if missing > 0:
        window = torch.cat([window, torch.zeros_like(window[:, :missing])], dim=1)
    return window.reshape(1, (STEPS_BEFORE + STEPS_AFTER) * window.shape[2], window.shape[3])


def timed(function, repeats: int = 60, warm: int = 8) -> float:  # type: ignore[no-untyped-def]
    taken = []
    for i in range(repeats + warm):
        sync()
        t0 = time.perf_counter()
        function()
        sync()
        if i >= warm:
            taken.append((time.perf_counter() - t0) * 1000.0)
    return median(taken)


def experiments(engine: MuseTalkEngine, avatar, compile_too: bool) -> dict[str, object]:  # type: ignore[no-untyped-def]
    """Cheap things that might save time. Each: its time, the normal time, and how different the result is."""
    out: dict[str, object] = {}
    audio = engine.audio
    prepared = avatar.frames[0]

    # 1. Whisper on a short input.
    with audio._lock:
        samples = torch.from_numpy(audio._buffer.copy())
    strength, smoothing = audio.strength, audio.smoothing
    audio.strength, audio.smoothing = 1.0, 0.0
    try:
        with torch.inference_mode():
            normal = audio._prompt(samples)
            entry: dict[str, object] = {"normal_ms": timed(lambda: audio._prompt(samples))}
            for mel_frames in (700, 1000, 1500):
                try:
                    short = short_whisper(audio, samples, mel_frames)
                    similarity = torch.nn.functional.cosine_similarity(
                        normal.float().flatten(1), short.float().flatten(1)
                    ).item()
                    per_step = torch.nn.functional.cosine_similarity(
                        normal.float()[0], short.float()[0], dim=1
                    )
                    face_normal = engine._decode(prepared.latent, normal)
                    face_short = engine._decode(prepared.latent, short)
                    entry[f"{mel_frames} mel frames ({mel_frames // 100} s)"] = {
                        "ms": timed(lambda m=mel_frames: short_whisper(audio, samples, m)),
                        "cosine_to_normal": round(similarity, 4),
                        "worst_step_cosine": round(float(per_step.min()), 4),
                        "mouth_mean_abs_difference_of_255": round(
                            float((face_normal - face_short).abs().mean() * 255), 3
                        ),
                    }
                except Exception as exc:
                    entry[f"{mel_frames} mel frames"] = f"failed: {type(exc).__name__}: {str(exc)[:200]}"
            out["whisper_on_short_input"] = entry
    finally:
        audio.strength, audio.smoothing = strength, smoothing

    # 2. GFPGAN in channels-last memory format, and in half precision under autocast.
    if engine.restorer is not None and prepared.restore_plan is not None:
        from torch.nn import functional

        grid_in = prepared.restore_plan[0]
        frame = prepared.body_gpu[None].float() / 127.5 - 1.0
        with torch.inference_mode():
            aligned = functional.grid_sample(
                frame, grid_in, mode="bilinear", padding_mode="reflection", align_corners=False
            )
            model = engine.restorer

            def run(x: torch.Tensor = aligned) -> torch.Tensor:
                return model(x, return_rgb=False, randomize_noise=False)[0].clamp(-1, 1)

            normal_face = run()
            entry = {"normal_ms": timed(run)}
            try:
                with torch.autocast("cuda", dtype=torch.float16):
                    half = run().float()
                    ms = timed(run)
                entry["autocast_float16"] = {
                    "ms": ms,
                    "mean_abs_difference_of_255": round(float((half - normal_face).abs().mean() * 127.5), 3),
                    "finite": bool(torch.isfinite(half).all()),
                }
            except Exception as exc:
                entry["autocast_float16"] = f"failed: {type(exc).__name__}: {str(exc)[:200]}"
            try:
                model.to(memory_format=torch.channels_last)
                x = aligned.contiguous(memory_format=torch.channels_last)
                last = run(x)
                entry["channels_last"] = {
                    "ms": timed(lambda: run(x)),
                    "mean_abs_difference_of_255": round(float((last - normal_face).abs().mean() * 127.5), 3),
                }
                model.to(memory_format=torch.contiguous_format)
            except Exception as exc:
                entry["channels_last"] = f"failed: {type(exc).__name__}: {str(exc)[:200]}"
        out["gfpgan"] = entry

    # 3. The UNet compiled by PyTorch. Compiling takes time at every start, so it has to pay for itself.
    with torch.inference_mode():
        prompt, _ = audio.features()
        conditioning = engine.pe(prompt)

        def unet(model=engine.unet) -> torch.Tensor:  # type: ignore[no-untyped-def]
            return model(prepared.latent, engine.timesteps, encoder_hidden_states=conditioning).sample

        normal_out = unet()
        entry = {"normal_ms": timed(unet)}
        if not compile_too:
            out["unet"] = entry
            return out
        try:
            t0 = time.perf_counter()
            compiled = torch.compile(engine.unet)
            first = unet(compiled)
            sync()
            entry["torch.compile"] = {
                "seconds_to_compile": round(time.perf_counter() - t0, 1),
                "ms": timed(lambda: unet(compiled)),
                "mean_abs_difference": round(float((first.float() - normal_out.float()).abs().mean()), 5),
            }
        except Exception as exc:
            entry["torch.compile"] = f"failed: {type(exc).__name__}: {str(exc)[:300]}"
        out["unet"] = entry
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--decoder", choices=("taesd", "sd-vae"), default="taesd")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--reference-height", type=int, default=720)
    parser.add_argument("--frames", type=int, default=80)
    parser.add_argument(
        "--restore", action="store_true", help="with face restoration, as the cloud studio runs"
    )
    parser.add_argument(
        "--base-fps", type=float, default=25.0, help="frames a second in the avatar's loop"
    )
    parser.add_argument("--try", dest="experiments", action="store_true", help="also run the experiments")
    parser.add_argument(
        "--try-compile", action="store_true", help="with --try: also torch.compile (Linux; slow)"
    )
    args = parser.parse_args()

    startup: dict[str, float] = {
        "import opencv, numpy, soundfile": round(T_BASICS - T_PROCESS, 2),
        "import torch": round(T_TORCH - T_BASICS, 2),
        "import the worker (diffusers, transformers)": round(T_IMPORTS - T_TORCH, 2),
    }
    t0 = time.perf_counter()
    torch.zeros(1, device="cuda")
    startup["first use of the GPU"] = round(time.perf_counter() - t0, 2)
    engine = MuseTalkEngine(width=args.width, height=args.height, decoder=args.decoder, restore=args.restore)
    engine.load()
    jpegs = reference_frames(args.video, 3.0, args.base_fps, args.reference_height)
    first = cv2.imdecode(np.frombuffer(jpegs[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    renderer = MuseTalkRenderer(engine, target_fps=25.0)
    pack = encode_idle_pack(jpegs, args.base_fps, first.shape[1], first.shape[0])
    result = renderer.prepare(AvatarAssets("av_profile", {}, lambda: b"", lambda: pack))
    if not result.ok:
        print(json.dumps({"error": result.code, "message": result.message, "detail": renderer._failure}))
        return 1

    def fingerprint_of(frames: list) -> str:  # type: ignore[type-arg]
        """A fingerprint of what preparation produced, to compare one way of preparing with another."""
        digest = hashlib.sha256()
        for prepared in frames:
            digest.update(prepared.latent.float().cpu().numpy().tobytes())
            digest.update(np.ascontiguousarray(prepared.mask).tobytes())
            digest.update(np.asarray(prepared.box, dtype=np.int64).tobytes())
            digest.update(np.asarray(prepared.crop_box, dtype=np.int64).tobytes())
            digest.update(prepared.landmarks.tobytes())
        return digest.hexdigest()[:16]

    avatar = renderer._avatar
    assert avatar is not None
    fingerprint = fingerprint_of(avatar.frames)
    first_prepare = dict(engine.timings)
    # The same avatar again, as a returning person's is: with the notes the first time produced.
    notes = result.cache
    again_renderer = MuseTalkRenderer(engine, target_fps=25.0)
    t0 = time.perf_counter()
    again = again_renderer.prepare(
        AvatarAssets("av_profile", {}, lambda: b"", lambda: pack, load_cache=lambda: notes)
    )
    sync()
    prepared_again = {
        "seconds": round(time.perf_counter() - t0, 3),
        "first_time_seconds": first_prepare.get("prepare_total"),
        "notes_kb": round(len(notes) / 1024, 1),
        "used_the_notes": engine.timings.get("prepare_from_cache") == 1.0,
        "same_result": again.ok and fingerprint_of(again_renderer._avatar.frames) == fingerprint,  # type: ignore[union-attr]
        "handed_notes_back_again": bool(again.cache),
    }
    audio, rate = sf.read(str(args.audio), dtype="float32", always_2d=False)
    assert rate == 16000, "give 16 kHz audio"
    speech = downmix(audio)
    engine.audio.reset()
    engine.audio.push(speech[: 16000 * 3], time.monotonic_ns())
    t0 = time.perf_counter()
    engine.render(avatar, 0)
    sync()
    startup["first frame after everything is loaded"] = round(time.perf_counter() - t0, 3)
    startup["process start to first frame"] = round(time.perf_counter() - T_PROCESS, 2)

    clock = Clock()
    live: list[float] = []
    pixels = None
    for i in range(args.frames + 10):
        prepared = avatar.frames[i % len(avatar.frames)]
        clock.record = i >= 10  # skip warm-up
        pixels = one_frame(engine, prepared, clock)
        sync()
        t0 = time.perf_counter()
        engine.render(avatar, i % len(avatar.frames))
        if i >= 10:
            live.append((time.perf_counter() - t0) * 1000.0)
    assert pixels is not None
    stages = {name: median(values) for name, values in clock.stages.items()}
    counted = sum(v for k, v in stages.items() if not k.startswith("("))
    x1, y1, x2, y2 = avatar.frames[0].box
    report: dict[str, object] = {
        "gpu": gpu_query().get("gpu"),
        "cpu_count": os.cpu_count(),
        "decoder": args.decoder,
        "restore": bool(engine.restorer is not None),
        "reference": f"{first.shape[1]}x{first.shape[0]}",
        "output": f"{args.width}x{args.height}",
        "face_box_px": f"{x2 - x1}x{y2 - y1}",
        "base_frames": len(avatar.frames),
        "prepared_fingerprint": fingerprint,
        "prepared_again_with_notes": prepared_again,
        "median_ms": stages,
        "stages_added_up_ms": round(counted, 1),
        "render_as_live_ms": {"median": median(live), "p95": round(sorted(live)[int(len(live) * 0.95)], 2)},
        "after_the_worker_ms": after_the_worker(pixels, 80),
        "startup_seconds": startup,
        "engine_seconds": first_prepare,
        "gpu_memory_mb": engine.vram_mb(),
    }
    if args.experiments:
        report["experiments"] = experiments(engine, avatar, args.try_compile)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
