"""Write the lip model as half-precision safetensors, which loads faster.

    python convert_weights.py [models folder]

`musetalkV15/unet.pth` is 3.4 GB of 32-bit floats in a pickle. The worker runs the model in 16-bit, so
every start reads twice the bytes it needs and converts them. This writes `unet.fp16.safetensors`
beside it: half the bytes, memory-mapped, already in the precision it runs in. The worker uses it
when it is there (PyTorch 2.1 or later) and the original otherwise. Nothing is downloaded, the
original is left as it is, and running this again does nothing.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from musetalk_live import legacy_weights  # noqa: E402

UNET = "musetalkV15/unet.pth"


def restricted_load(path: Path) -> dict[str, torch.Tensor]:
    """A state dict from a .pth of either format, without ever running code from the file."""
    if legacy_weights.is_legacy(path):
        state = legacy_weights.load(path)
    else:
        state = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError(f"{path.name} is not a plain state dict")
    return dict(state)


def write(state: dict[str, torch.Tensor], target: Path) -> None:
    partial = target.with_name(target.name + ".partial")
    save_file({k: v.contiguous() for k, v in state.items()}, str(partial))
    back = load_file(str(partial))
    assert back.keys() == state.keys() and all(torch.equal(back[k], state[k]) for k in state)
    partial.replace(target)


def main() -> int:
    models = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "models"
    report: dict[str, object] = {"torch": torch.__version__}
    source, target = models / UNET, models / "musetalkV15" / "unet.fp16.safetensors"
    if not source.is_file():
        report[UNET] = "missing"
    elif target.is_file():
        report[UNET] = "already converted"
    else:
        t0 = time.perf_counter()
        state = restricted_load(source)
        half = {k: (v.half() if v.is_floating_point() else v) for k, v in state.items()}
        worst = max(
            float((half[k].float() - v).abs().max()) for k, v in state.items() if v.is_floating_point()
        )
        write(half, target)
        report[UNET] = (
            f"{len(half)} tensors, {target.stat().st_size / 1e9:.2f} GB, largest rounding {worst:.2e}, "
            f"in {time.perf_counter() - t0:.1f} s"
        )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
