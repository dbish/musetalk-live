"""Sharpen the generated mouth with GFPGAN v1.4. The app uses it when it renders a video, not live.

MuseTalk generates the face at 256 px, so the mouth and chin are soft. This aligns the finished frame's
face to the 512 px layout GFPGAN expects, restores it, warps it back and blends it in only where
MuseTalk generated pixels. Everything stays on the GPU. It costs about 50 ms a frame on an RTX 3060 Ti,
more than a live frame can spare, which is why only videos get it (docs/decisions.md D-42).

Its files are fetched by `fetch_models.py` with the other pinned model files: the weights into
`models/gfpgan/`, two source files and their licence into `vendor/gfpgan/`. Whether the weights may be
used commercially is not settled (NOTICE.md).
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional

WORKER = Path(__file__).resolve().parent.parent
WEIGHTS = WORKER / "models" / "gfpgan" / "GFPGANv1.4.pth"
SOURCES = WORKER / "vendor" / "gfpgan"
WEIGHTS_SHA256 = "e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad"
# The two model definition files are code from the internet that this process runs: only these bytes.
SOURCE_SHA256 = {
    "stylegan2_clean_arch": "274f6a66c0c56ee565e0df9e77a90d2a475c766419e15026273ca10f0dfd0ba0",
    "gfpganv1_clean_arch": "576f44f3aae39e21a8138fe51f8ec96c0b94559e08fc10c78416e8658ac290a9",
}
# Eyes, nose tip and mouth corners of a 512 px aligned face, as GFPGAN's own helper lays them out.
TEMPLATE = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.1936],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)
Plan = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def load_gfpgan(device: torch.device) -> torch.nn.Module:
    """GFPGAN v1.4 in float32: its output collapses in float16."""
    weights = WEIGHTS
    if not weights.is_file() or any(not (SOURCES / f"{name}.py").is_file() for name in SOURCE_SHA256):
        raise FileNotFoundError("the face restoration files are not installed (fetch_models.py --restore)")
    if hashlib.sha256(weights.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise OSError("GFPGANv1.4.pth does not match its expected hash")
    for name, expected in SOURCE_SHA256.items():
        if hashlib.sha256((SOURCES / f"{name}.py").read_bytes()).hexdigest() != expected:
            raise OSError(f"{name}.py does not match its expected hash")
    # The model files import two small helpers from a package that is not installed; stand in for them.
    registry = types.SimpleNamespace(register=lambda: lambda cls: cls)
    stand_ins = {
        "basicsr": types.ModuleType("basicsr"),
        "basicsr.utils": types.ModuleType("basicsr.utils"),
        "basicsr.utils.registry": types.SimpleNamespace(ARCH_REGISTRY=registry),
        "basicsr.archs": types.ModuleType("basicsr.archs"),
        "basicsr.archs.arch_util": types.SimpleNamespace(default_init_weights=lambda *a, **k: None),
    }
    for name, module in stand_ins.items():
        sys.modules.setdefault(name, module)  # type: ignore[arg-type]
    package = types.ModuleType("gfpgan_src")
    package.__path__ = [str(SOURCES)]
    sys.modules["gfpgan_src"] = package
    for name in ("stylegan2_clean_arch", "gfpganv1_clean_arch"):
        spec = importlib.util.spec_from_file_location(f"gfpgan_src.{name}", SOURCES / f"{name}.py")
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    model = sys.modules["gfpgan_src.gfpganv1_clean_arch"].GFPGANv1Clean(
        out_size=512, num_style_feat=512, channel_multiplier=2, decoder_load_path=None, fix_decoder=False,
        num_mlp=8, input_is_latent=True, different_w=True, narrow=1, sft_half=True,
    )  # fmt: skip
    state = torch.load(str(weights), map_location="cpu", weights_only=True)
    model.load_state_dict(state["params_ema"], strict=True)
    return model.to(device).eval()


def plan(
    face68: np.ndarray,
    frame_shape: tuple[int, ...],
    box: tuple[int, int, int, int],
    mask: torch.Tensor,
    device: torch.device,
) -> Plan | None:
    """Per base frame, once: where the aligned face samples the frame, where the box samples the
    restored face, and the blend mask (MuseTalk's own, faded out where the box leaves the aligned face)."""
    points = np.array(
        [face68[36:42].mean(axis=0), face68[42:48].mean(axis=0), face68[30], face68[48], face68[54]],
        dtype=np.float32,
    )
    affine, _ = cv2.estimateAffinePartial2D(points, TEMPLATE, method=cv2.LMEDS)
    if affine is None:
        return None
    inverse = cv2.invertAffineTransform(affine)
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = box
    u, v = np.meshgrid(np.arange(512, dtype=np.float32), np.arange(512, dtype=np.float32))
    fx = inverse[0, 0] * u + inverse[0, 1] * v + inverse[0, 2]
    fy = inverse[1, 0] * u + inverse[1, 1] * v + inverse[1, 2]
    grid_in = np.stack([(fx + 0.5) / w * 2 - 1, (fy + 0.5) / h * 2 - 1], axis=-1)
    bx, by = np.meshgrid(np.arange(x1, x2, dtype=np.float32), np.arange(y1, y2, dtype=np.float32))
    au = affine[0, 0] * bx + affine[0, 1] * by + affine[0, 2]
    av = affine[1, 0] * bx + affine[1, 1] * by + affine[1, 2]
    grid_out = np.stack([(au + 0.5) / 512 * 2 - 1, (av + 0.5) / 512 * 2 - 1], axis=-1)
    inside = cv2.GaussianBlur((np.abs(grid_out) < 0.97).all(axis=-1).astype(np.float32), (0, 0), 6)

    def to(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)

    return to(grid_in)[None], to(grid_out)[None], mask.float() * to(inside)[None]


@torch.inference_mode()
def apply(
    model: torch.nn.Module, planned: Plan, canvas: torch.Tensor, box: tuple[int, int, int, int]
) -> None:
    """Restore the face in `canvas` (RGB uint8 [3, H, W] on the GPU) in place, inside `box`."""
    grid_in, grid_out, mask = planned
    x1, y1, x2, y2 = box
    frame = canvas[None].float() / 127.5 - 1.0
    aligned = functional.grid_sample(
        frame, grid_in, mode="bilinear", padding_mode="reflection", align_corners=False
    )
    # Mixed precision: the layers that are safe in float16 run in it, the rest stay in float32. (The
    # whole model converted to float16 collapses.) Measured 0.04 of 255 from the float32 result, and
    # 20 to 30 % less time (profile_stages.py --try).
    with torch.autocast("cuda", dtype=torch.float16, enabled=canvas.is_cuda):
        restored = model(aligned, return_rgb=False, randomize_noise=False)[0]
    restored = restored.float().clamp(-1, 1)
    back = functional.grid_sample(
        restored, grid_out, mode="bilinear", padding_mode="border", align_corners=False
    )[0]
    region = canvas[:, y1:y2, x1:x2].float()
    region = region + mask * ((back + 1.0) * 127.5 - region)
    canvas[:, y1:y2, x1:x2] = region.round().clamp(0, 255).to(torch.uint8)
