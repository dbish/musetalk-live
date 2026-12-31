"""MuseTalk 1.5 models, avatar preparation and single-frame rendering.

Preparation follows upstream's realtime script (crop by landmarks, encode the masked and reference
crops with the VAE, build a jaw blending mask per frame). Rendering is one UNet step and one VAE
decode per frame, pasted back with the prepared mask.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import os
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.nn import functional

from musetalk_live import MODELS, prep_cache
from musetalk_live.audio import StreamingAudioFeatures
from musetalk_live.landmarks import MIN_FACE_SCORE, FaceLandmarker, mouth_region_box

CROP = 256
MIN_USABLE_FRAMES = 3


class PreparationError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class PreparedFrame:
    frame: np.ndarray  # BGR, reference resolution
    box: tuple[int, int, int, int]
    latent: torch.Tensor  # [1, 8, 32, 32] on the GPU
    mask: np.ndarray
    crop_box: list[int]
    output_rgb: np.ndarray  # the untouched frame at output size, for idle
    view: tuple[int, int, int, int] = (0, 0, 0, 0)  # x, y, w, h of the output-aspect crop
    # For compositing on the GPU: the frame as RGB uint8 [3, H, W], and the blend mask over `box`
    # as [1, h, w] in 0..1. None when the box does not lie inside the frame (then the CPU path runs).
    body_gpu: torch.Tensor | None = None
    mask_gpu: torch.Tensor | None = None
    # Face restoration (restore.py), used when a video is rendered: the face's landmarks, kept so the
    # plan can be made when it is first wanted, and the plan itself while restoration is on.
    landmarks: np.ndarray | None = None
    restore_plan: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None


@dataclass
class PreparedAvatar:
    avatar_id: str
    fps: float
    frames: list[PreparedFrame]
    order: list[int] = field(default_factory=list)

    def index_at(self, elapsed_ns: int) -> int:
        step = int(elapsed_ns * self.fps / 1e9)
        return self.order[step % len(self.order)]


@contextlib.contextmanager
def _no_random_init() -> Iterator[None]:
    """Build a network without filling its weights with random numbers first.

    Only for a network whose every weight is then loaded from a file (`load_state_dict`, strict): the
    random fill is most of the time it takes to construct MuseTalk's UNet.
    """
    names = ("kaiming_uniform_", "kaiming_normal_", "xavier_uniform_", "xavier_normal_", "uniform_",
             "normal_", "trunc_normal_", "orthogonal_")  # fmt: skip
    saved = {name: getattr(torch.nn.init, name) for name in names}
    try:
        for name in names:
            setattr(torch.nn.init, name, lambda tensor, *args, **kwargs: tensor)
        yield
    finally:
        for name, function in saved.items():
            setattr(torch.nn.init, name, function)


# For torch.compile (compile_models). PyTorch 2.16's "default" and "reduce-overhead" modes stop in the
# GPU assembler on one kernel of the lip model; this option tries several versions of each kernel and
# keeps one that builds (L40S, one frame with sharpening: 30 -> 15 ms; 5 minutes the first time, 21 s
# from a cache). "max-autotune-no-cudagraphs" adds a tuning step that reaches 13.3 ms and runs again
# at every start: 2.5 minutes even from a cache.
COMPILE_MODE = "options:max_autotune"


def _compiled(model: torch.nn.Module, mode: str) -> torch.nn.Module:
    """torch.compile with one of its named modes, or with single options: "options:max_autotune"."""
    if mode.startswith("options:"):
        return torch.compile(model, options={name: True for name in mode[8:].split(",") if name})  # type: ignore[return-value]
    return torch.compile(model, mode=mode)  # type: ignore[return-value]


class MuseTalkEngine:
    def __init__(
        self,
        *,
        width: int = 640,
        height: int = 360,
        models: Path = MODELS,
        future_steps: int = 10,
        decoder: str = "taesd",
        device: str | None = None,
        restore: bool = False,
        packaged: Path | None | str = "env",
    ) -> None:
        # Models compiled ahead of time (packaged.py): a folder made by package_models.py. Used when
        # it is there and complete; otherwise the models are loaded and run as they always were.
        if packaged == "env":
            named = os.environ.get("MUSETALK_LIVE_PACKAGED_MODELS", "").strip()
            packaged = Path(named) if named else None
        self.packaged: Path | None = Path(packaged) if packaged else None
        # Face restoration on the generated mouth (musetalk_live/restore.py). It costs more than a
        # live frame can spare on a mid-range card, so the app turns it on only while it renders a video
        # (set_restore); `restore=True` keeps it on from the start, for measurements on bigger GPUs.
        self.restore = restore
        self.restorer: torch.nn.Module | None = None
        # Compiled models (compile_models): "off", "compiling", "on", "failed" or "unavailable".
        self.compile_state = "off"
        self.compile_failure = ""
        self._compile_lock = threading.Lock()
        self._unet_compiled = False
        self._fast_restorer: tuple[torch.nn.Module, torch.nn.Module] | None = None  # (as loaded, compiled)
        if decoder not in ("taesd", "sd-vae"):
            raise ValueError("decoder must be 'taesd' or 'sd-vae'")
        self.width = width
        self.height = height
        self.models = models
        self.future_steps = future_steps
        self.decoder = decoder
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.loaded = False
        self.load_seconds = 0.0
        # Seconds spent in each step of starting up, for the panel's diagnostics and the profilers.
        self.timings: dict[str, float] = {}
        # Notes from the last preparation that worked the frames out anew (prep_cache.py), for the app to keep.
        self.fresh_cache = b""
        self.audio: StreamingAudioFeatures

    def _took(self, name: str, started: float) -> float:
        """Add the time since `started` to a named step; returns now, to start the next one."""
        now = time.perf_counter()
        self.timings[name] = round(self.timings.get(name, 0.0) + now - started, 3)
        return now

    # ------------------------------------------------------------------ models

    def load(self) -> None:
        if self.loaded:
            return
        if self.device.type != "cuda":
            raise PreparationError(
                "model_unavailable", "MuseTalk needs an NVIDIA GPU with CUDA; none was found."
            )
        required_files = ["musetalkV15/unet.pth", "sd-vae/config.json", "whisper/model.safetensors"]
        if self.decoder == "taesd":
            required_files.append("taesd/diffusion_pytorch_model.safetensors")
        for required in required_files:
            if not (self.models / required).is_file():
                raise PreparationError(
                    "model_unavailable", "MuseTalk model files are missing. Run fetch_models.py."
                )
        started = time.perf_counter()
        from diffusers import AutoencoderKL, AutoencoderTiny, UNet2DConditionModel
        from musetalk.models.unet import PositionalEncoding

        # cuDNN's try-every-algorithm search, once per layer shape. On PyTorch 2.0 it costs a second.
        # On 2.16 it cost 15 s at start and 18 s more when an avatar was prepared, and saved nothing
        # per frame (measured both ways: see the README), so there it is off unless asked for.
        search = "1" if torch.__version__.startswith("2.0.") else "0"
        torch.backends.cudnn.benchmark = os.environ.get("MUSETALK_LIVE_CUDNN_BENCHMARK", search) != "0"
        t = self._took("load_imports", started)
        self.vae = AutoencoderKL.from_pretrained(str(self.models / "sd-vae"), use_safetensors=True)
        self.vae = self.vae.to(self.device, self.dtype).eval()
        self.vae.requires_grad_(False)
        t = self._took("load_vae", t)
        self.scaling = float(self.vae.config.scaling_factor)
        # The full VAE decoder costs about as much as the UNet. TAESD decodes the same latents an order
        # of magnitude faster and looks the same at facecam size; the VAE encoder is still used when an
        # avatar is prepared.
        self.tiny = None
        if self.decoder == "taesd":
            self.tiny = AutoencoderTiny.from_pretrained(str(self.models / "taesd"), use_safetensors=True)
            self.tiny = self.tiny.to(self.device, self.dtype).eval()
            self.tiny.requires_grad_(False)
        t = self._took("load_taesd", t)
        config = json.loads((self.models / "musetalkV15" / "musetalk.json").read_text(encoding="utf-8"))
        self.unet = self._packaged("lip") if self.dtype == torch.float16 else None
        t = self._took("load_unet_packaged", t)
        if self.unet is not None:
            self.compile_state = "on"
        else:
            self._load_unet(config, UNet2DConditionModel)
            t = time.perf_counter()
        self.pe = PositionalEncoding(d_model=384).to(self.device, self.dtype)
        self.timesteps = torch.tensor([0], device=self.device)
        self.audio = StreamingAudioFeatures(
            self.models / "whisper", self.device, self.dtype, future_steps=self.future_steps
        )
        t = self._took("load_whisper", t)
        self._warm_up()
        self._took("load_warm_up", t)
        self.loaded = True
        self.load_seconds = time.perf_counter() - started
        self.timings["load_total"] = round(self.load_seconds, 3)

    def _load_unet(self, config: dict[str, object], unet_class: type) -> None:
        """The UNet as PyTorch loads it: built empty, then given the weights from the model file."""
        t = time.perf_counter()
        with _no_random_init():
            self.unet = unet_class(**config)
        t = self._took("load_unet_build", t)
        half = self.models / "musetalkV15" / "unet.fp16.safetensors"
        assign = "assign" in inspect.signature(self.unet.load_state_dict).parameters  # PyTorch 2.1 on
        if half.is_file() and assign and self.dtype == torch.float16:
            # The half-precision copy (convert_weights.py) goes straight onto the GPU and becomes the
            # model's weights as it is: no 3.4 GB read, no conversion.
            from safetensors.torch import load_file

            state = load_file(str(half), device=str(self.device))
            t = self._took("load_unet_read", t)
            self.unet.load_state_dict(state, assign=True)
            self.timings["load_unet_half_copy"] = 1.0
        else:
            state = torch.load(str(self.models / "musetalkV15" / "unet.pth"), map_location="cpu")
            t = self._took("load_unet_read", t)
            self.unet.load_state_dict(state)
        del state
        self.unet = self.unet.to(self.device, self.dtype, memory_format=torch.channels_last).eval()
        self.unet.requires_grad_(False)
        self._took("load_unet_to_gpu", t)

    def _packaged(self, name: str) -> Any:
        """The model compiled ahead of time, or None when there is no usable package of it."""
        from musetalk_live import packaged

        if not packaged.is_ready(self.packaged):
            return None
        try:
            assert self.packaged is not None
            return packaged.load(self.packaged, name, self.device)
        except Exception as exc:
            # Not fatal: the model is then loaded and run the ordinary way. Health reports why.
            self.compile_failure = f"packaged {name} model not used: {type(exc).__name__}: {str(exc)[:160]}"
            return None

    @torch.inference_mode()
    def _warm_up(self) -> None:
        """Run each network once so the first real frame is not the slow one."""
        latent = torch.zeros(1, 8, 32, 32, device=self.device, dtype=self.dtype)
        latent = latent.contiguous(memory_format=torch.channels_last)
        for _ in range(3):
            prompt, _ = self.audio.features()
            self._generate(latent, prompt)
        torch.cuda.synchronize()

    # ------------------------------------------------------------------ preparation

    @torch.inference_mode()
    def _latents_for(self, crop_bgr: np.ndarray) -> torch.Tensor:
        """Upstream's `get_latents_for_unet`: masked (lower half hidden) + reference latents."""
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        image = torch.from_numpy(rgb).permute(2, 0, 1)
        masked = image.clone()
        masked[:, CROP // 2 :, :] = 0.0
        batch = torch.stack([masked, image]).to(self.device)
        batch = ((batch - 0.5) / 0.5).to(self.dtype)
        latents = self.vae.encode(batch).latent_dist.sample() * self.scaling
        return torch.cat([latents[0:1], latents[1:2]], dim=1).contiguous(memory_format=torch.channels_last)

    def prepare_avatar(
        self,
        avatar_id: str,
        jpegs: list[bytes],
        fps: float,
        cancelled: Callable[[], bool] = lambda: False,
        cache: bytes = b"",
    ) -> PreparedAvatar:
        """Get an avatar's frames ready to render.

        `cache` is what an earlier preparation of the same frames produced (prep_cache.py). With it,
        the landmark, mask and latent steps are skipped. Without it they run, and `fresh_cache` holds
        the notes to keep for next time.
        """
        self.load()
        whole = t = time.perf_counter()
        for name in [k for k in self.timings if k.startswith("prepare_")]:
            del self.timings[name]
        key = prep_cache.key_for(jpegs, CROP)
        known = prep_cache.unpack(cache, key, len(jpegs)) if cache else None
        t = self._took("prepare_read_cache", t)
        self.fresh_cache = b""
        landmarker: FaceLandmarker | None = None
        parser: object = None
        if known is None:
            from musetalk.utils.blending import get_image_prepare_material
            from musetalk.utils.face_parsing import FaceParsing

            landmarker = FaceLandmarker(self.models / "dwpose" / "dw-ll_ucoco_384.onnx")
            t = self._took("prepare_load_landmarks", t)
            parser = FaceParsing(left_cheek_width=90, right_cheek_width=90)
            t = self._took("prepare_load_face_parsing", t)
        frames: list[PreparedFrame] = []
        worked_out: list[prep_cache.Entry | None] = []
        took = self._took

        def work_out(frame: np.ndarray) -> prep_cache.Entry | None:
            assert landmarker is not None
            t = time.perf_counter()
            landmarks, score = landmarker.face_landmarks(frame)
            t = took("prepare_landmarks", t)
            if score < MIN_FACE_SCORE:
                return None
            margin = max(2, round(10 * frame.shape[0] / 720))
            box = mouth_region_box(landmarks, frame.shape, margin)
            if box is None:
                return None
            x1, y1, x2, y2 = box
            crop = cv2.resize(frame[y1:y2, x1:x2], (CROP, CROP), interpolation=cv2.INTER_LANCZOS4)
            latent = self._latents_for(crop)
            t = took("prepare_latents", t)
            mask, crop_box = get_image_prepare_material(frame, [x1, y1, x2, y2], fp=parser, mode="jaw")
            took("prepare_mask", t)
            return prep_cache.Entry(
                landmarks=np.asarray(landmarks, dtype=np.float32),
                box=(int(x1), int(y1), int(x2), int(y2)),
                crop_box=tuple(int(v) for v in crop_box),  # type: ignore[arg-type]
                latent=latent.to(torch.float16).cpu().numpy(),
                mask=np.asarray(mask, dtype=np.uint8),
            )

        def one(index: int, jpeg: bytes) -> PreparedFrame | None:
            if cancelled():
                raise PreparationError("busy", "Preparation was cancelled.")
            t = time.perf_counter()
            frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            t = took("prepare_decode_jpeg", t)
            if known is not None:
                entry = known[index] if frame is not None else None
            else:
                entry = work_out(frame) if frame is not None else None
                worked_out.append(entry)
            if entry is None or frame is None:
                return None
            t = time.perf_counter()
            latent = torch.from_numpy(entry.latent).to(self.device, self.dtype)
            latent = latent.contiguous(memory_format=torch.channels_last)
            view = self._view(frame.shape)
            prepared = PreparedFrame(
                frame, entry.box, latent, entry.mask, list(entry.crop_box), self._to_output(frame, view), view
            )
            self._to_gpu(prepared)
            prepared.landmarks = entry.landmarks
            took("prepare_to_gpu", t)
            return prepared

        try:
            # One frame after the other. Doing them on four threads was tried (2026-12-31) and hung on
            # the Windows development PC before finishing one avatar, so it is not offered.
            frames = [p for p in (one(i, jpeg) for i, jpeg in enumerate(jpegs)) if p is not None]
            if known is None and len(frames) >= MIN_USABLE_FRAMES:
                t = time.perf_counter()
                self.fresh_cache = prep_cache.pack(key, worked_out)
                self.timings["prepare_write_cache"] = round(time.perf_counter() - t, 3)
            if self.restore:
                self.set_restore(frames, True)
            self.timings["prepare_frames"] = float(len(frames))
            self.timings["prepare_from_cache"] = 1.0 if known is not None else 0.0
            self.timings["prepare_total"] = round(time.perf_counter() - whole, 3)
        finally:
            parser = landmarker = None  # the two models go as soon as the frames are done
            torch.cuda.empty_cache()
        if len(frames) < MIN_USABLE_FRAMES:
            raise PreparationError(
                "avatar_not_approved",
                "No clear, front-facing face was found in the avatar's idle frames. Enroll again in better light.",
            )
        count = len(frames)
        order = list(range(count)) + list(range(count - 2, 0, -1)) if count > 2 else list(range(count))
        return PreparedAvatar(avatar_id=avatar_id, fps=fps, frames=frames, order=order)

    def _view(self, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
        """The centered crop of a reference frame that has the output's aspect ratio (never stretch)."""
        h, w = shape[:2]
        target = self.width / self.height
        if w / h > target:
            new_w = max(1, round(h * target))
            return (w - new_w) // 2, 0, new_w, h
        new_h = max(1, round(w / target))
        return 0, (h - new_h) // 2, w, new_h

    def _to_output(self, frame_bgr: np.ndarray, view: tuple[int, int, int, int]) -> np.ndarray:
        x, y, w, h = view
        cropped = frame_bgr[y : y + h, x : x + w]
        if (w, h) != (self.width, self.height):
            interpolation = cv2.INTER_AREA if w > self.width else cv2.INTER_LINEAR
            cropped = cv2.resize(cropped, (self.width, self.height), interpolation=interpolation)
        return cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)

    def _to_gpu(self, prepared: PreparedFrame) -> None:
        """Put what compositing needs on the GPU, so a frame never leaves it until it is finished."""
        x1, y1, x2, y2 = prepared.box
        xs, ys = prepared.crop_box[0], prepared.crop_box[1]
        h, w = prepared.frame.shape[:2]
        mask = prepared.mask[y1 - ys : y2 - ys, x1 - xs : x2 - xs]
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h) or mask.shape[:2] != (y2 - y1, x2 - x1):
            return
        rgb = np.ascontiguousarray(prepared.frame[..., ::-1])
        prepared.body_gpu = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).contiguous()
        prepared.mask_gpu = (
            torch.from_numpy(np.ascontiguousarray(mask)).to(self.device, self.dtype) / 255.0
        )[None]

    # ------------------------------------------------------------------ rendering

    @torch.inference_mode()
    def _decode(self, latent: torch.Tensor, prompt: torch.Tensor) -> torch.Tensor:
        """The generated face as RGB [3, 256, 256] in 0..1, still on the GPU."""
        audio = self.pe(prompt)
        predicted = self.unet(latent, self.timesteps, encoder_hidden_states=audio).sample
        if self.tiny is not None:
            image = self.tiny.decode(predicted).sample
        else:
            image = self.vae.decode(predicted / self.scaling).sample
        return (image / 2 + 0.5).clamp(0, 1)[0]

    @torch.inference_mode()
    def _generate(self, latent: torch.Tensor, prompt: torch.Tensor) -> np.ndarray:
        rgb = (self._decode(latent, prompt).permute(1, 2, 0) * 255).round().to(torch.uint8).cpu().numpy()
        return rgb[..., ::-1]  # BGR, like upstream's decode_latents

    # ------------------------------------------------------------------ compiled models

    def compile_models(self, mode: str = COMPILE_MODE) -> None:
        """Compile the lip model and the sharpening model with PyTorch, then switch over to them.

        Run this on a thread of its own. A compile takes seconds with a warm cache and minutes without
        one; frames go on being rendered with the uncompiled models meanwhile. Each compiled model is
        run here with inputs of the live shapes until it is fast, and only then put in place, so the
        render thread never meets a model that still has compiling to do. A model that fails to
        compile is left as it was. `compile_state` and `timings` say how it went.
        """
        self.load()
        if not isinstance(self.unet, torch.nn.Module):
            return  # already compiled, ahead of time (packaged.py)
        if not hasattr(torch, "compile"):
            self.compile_state = "unavailable"
            return
        with self._compile_lock:
            self.compile_state = "compiling"
            failed = []
            if not self._unet_compiled:
                try:
                    t = time.perf_counter()
                    fast = _compiled(self.unet, mode)
                    # Made here, outside inference mode, as a prepared frame's latent is. A compiled
                    # model is built for the exact kind of tensor it first sees; given one made inside
                    # inference mode it would compile a second time on the first live frame (measured:
                    # a 7 s stall).
                    latent = torch.zeros(1, 8, 32, 32, device=self.device, dtype=self.dtype)
                    latent = latent.contiguous(memory_format=torch.channels_last)
                    self._run_until_fast(lambda: self._lip_model_once(fast, latent))
                    self.unet = fast
                    self._unet_compiled = True
                    self.timings["compile_unet"] = round(time.perf_counter() - t, 2)
                except Exception as exc:
                    failed.append(f"lip model: {type(exc).__name__}: {str(exc)[:160]}")
            plain = self.restorer if self.restorer is not None else (self._fast_restorer or (None,))[0]
            new = self._fast_restorer is None or self._fast_restorer[0] is not plain
            if isinstance(plain, torch.nn.Module) and new:
                try:
                    t = time.perf_counter()
                    fast = _compiled(plain, mode)
                    self._run_until_fast(lambda: self._sharpen_once(fast))
                    self._fast_restorer = (plain, fast)
                    self.timings["compile_sharpen"] = round(time.perf_counter() - t, 2)
                except Exception as exc:
                    failed.append(f"sharpening model: {type(exc).__name__}: {str(exc)[:160]}")
            self.compile_failure = "; ".join(failed)
            self.compile_state = "failed" if failed and not self._unet_compiled else "on"

    @torch.inference_mode()
    def _lip_model_once(self, unet: torch.nn.Module, latent: torch.Tensor) -> None:
        prompt = torch.zeros(1, 50, 384, device=self.device, dtype=self.dtype)
        unet(latent, self.timesteps, encoder_hidden_states=self.pe(prompt)).sample.float().sum().item()

    @torch.inference_mode()
    def _sharpen_once(self, restorer: torch.nn.Module) -> None:
        aligned = torch.zeros(1, 3, 512, 512, device=self.device)
        with torch.autocast("cuda", dtype=torch.float16):
            restorer(aligned, return_rgb=False, randomize_noise=False)[0].float().sum().item()

    @staticmethod
    def _run_until_fast(once: Callable[[], None]) -> None:
        """The first calls of a compiled model do the compiling. Call until two in a row are quick."""
        quick = 0
        for _ in range(12):
            t = time.perf_counter()
            once()
            quick = quick + 1 if time.perf_counter() - t < 0.5 else 0
            if quick >= 2:
                return
        raise RuntimeError("the compiled model never became fast")

    def _restorer_to_use(self) -> torch.nn.Module | None:
        restorer, fast = self.restorer, self._fast_restorer  # another thread may change either
        if restorer is not None and fast is not None and fast[0] is restorer:
            return fast[1]
        return restorer

    def preload_restorer(self) -> None:
        """Load the face restoration model ahead of the first avatar. It is used only with a plan."""
        if self.restorer is None:
            from musetalk_live import restore as face_restore

            t = time.perf_counter()
            self.restorer = self._packaged("sharpen") or face_restore.load_gfpgan(self.device)
            self.timings["restore_load"] = round(time.perf_counter() - t, 3)

    def set_restore(self, frames: list[PreparedFrame], on: bool) -> None:
        """Turn face restoration on (load the model, plan every base frame) or off (free both).

        Raises FileNotFoundError when its files are not installed.
        """
        if not on:
            for prepared in frames:
                prepared.restore_plan = None
            self.restorer = None
            torch.cuda.empty_cache()
            return
        from musetalk_live import restore as face_restore

        t = time.perf_counter()
        restorer = self.restorer
        if restorer is None and self._fast_restorer is not None:
            restorer = self._fast_restorer[0]  # the one that was compiled is kept for this
        if restorer is None:
            restorer = self._packaged("sharpen") or face_restore.load_gfpgan(self.device)
            self.timings["restore_load"] = round(time.perf_counter() - t, 3)
        t = time.perf_counter()
        plans = [
            face_restore.plan(p.landmarks, p.frame.shape, p.box, p.mask_gpu, self.device)
            if p.landmarks is not None and p.mask_gpu is not None
            else None
            for p in frames
        ]
        self.timings["restore_plan"] = round(time.perf_counter() - t, 3)
        self.restorer = restorer
        for prepared, planned in zip(frames, plans, strict=True):
            prepared.restore_plan = planned

    @torch.inference_mode()
    def _composite(self, prepared: PreparedFrame, face: torch.Tensor) -> np.ndarray:
        """Upstream's paste-and-blend and the scale to output size, on the GPU.

        The blend mask is zero outside the mouth box, so blending inside the box is the whole of what
        `get_image_blending` does. Only the finished frame, at output size, is copied to the CPU.
        """
        assert prepared.body_gpu is not None and prepared.mask_gpu is not None
        x1, y1, x2, y2 = prepared.box
        canvas = prepared.body_gpu.clone()
        region = canvas[:, y1:y2, x1:x2].to(self.dtype)
        face = functional.interpolate(
            face[None], size=(y2 - y1, x2 - x1), mode="bilinear", align_corners=False
        )[0]
        region = region + prepared.mask_gpu * (face * 255.0 - region)
        canvas[:, y1:y2, x1:x2] = region.round().clamp(0, 255).to(torch.uint8)
        restorer, planned = self._restorer_to_use(), prepared.restore_plan  # another thread may turn it off
        if restorer is not None and planned is not None:
            from musetalk_live import restore as face_restore

            face_restore.apply(restorer, planned, canvas, prepared.box)
        x, y, w, h = prepared.view
        out = canvas[:, y : y + h, x : x + w]
        if (w, h) != (self.width, self.height):
            mode = "area" if w > self.width else "bilinear"
            extra = {} if mode == "area" else {"align_corners": False}
            out = functional.interpolate(
                out[None].float(), size=(self.height, self.width), mode=mode, **extra
            )[0]
            out = out.round().clamp(0, 255).to(torch.uint8)
        return out.permute(1, 2, 0).contiguous().cpu().numpy()

    def render(self, avatar: PreparedAvatar, index: int) -> tuple[np.ndarray, int]:
        """One lip-synced frame (RGB, output size) and the monotonic ns of the audio it depicts."""
        prepared = avatar.frames[index]
        prompt, depicted_ns = self.audio.features()
        if prepared.body_gpu is not None:
            return self._composite(prepared, self._decode(prepared.latent, prompt)), depicted_ns
        return self.render_on_cpu(prepared, prompt), depicted_ns

    def render_on_cpu(self, prepared: PreparedFrame, prompt: torch.Tensor) -> np.ndarray:
        """The original path, with upstream's own blending. Kept as the reference and the fallback."""
        from musetalk.utils.blending import get_image_blending

        face = self._generate(prepared.latent, prompt)
        x1, y1, x2, y2 = prepared.box
        face = cv2.resize(np.ascontiguousarray(face), (x2 - x1, y2 - y1))
        combined = get_image_blending(prepared.frame, face, prepared.box, prepared.mask, prepared.crop_box)
        return self._to_output(combined, prepared.view)

    def vram_mb(self) -> float | None:
        if self.device.type != "cuda":
            return None
        return round(torch.cuda.memory_reserved() / 1e6, 1)

    def release(self) -> None:
        torch.cuda.empty_cache()
