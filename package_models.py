"""Compile the lip model and the sharpening model ahead of time, for later processes to load.

    python package_models.py --out <folder> [--again] [--plain]

About seven minutes on an L40S (the lip model 4, sharpening 2.7), once. The folder then holds both
models as packages and `ready.json`; a worker started with MUSETALK_LIVE_PACKAGED_MODELS=<folder> loads
them in under a second and renders a frame in less than half the time (30.7 -> 13.4 ms with
sharpening, measured). A worker without the folder, or with one it cannot use, runs the models the
ordinary way, so this is never needed for things to work.

Packages fit the PyTorch version, the kind of GPU and the model files they were built from. Use a
different folder for each, and run this again when any of them changes. Needs a C++ compiler; the
CUDA headers are found in the pip packages (`musetalk_live/packaged.py`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from musetalk_live import configure_runtime

configure_runtime()

import torch  # noqa: E402
from musetalk_live import packaged  # noqa: E402
from musetalk_live.engine import MuseTalkEngine  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--again", action="store_true", help="build even if the folder is complete")
    parser.add_argument("--plain", action="store_true", help="without trying several versions of each kernel")
    args = parser.parse_args()
    if packaged.is_ready(args.out) and not args.again:
        print(json.dumps({"already": json.loads((args.out / packaged.READY).read_text(encoding="utf-8"))}))
        return 0
    started = time.perf_counter()
    # The models as they are loaded from their files, never from an earlier package.
    engine = MuseTalkEngine(width=640, height=360, decoder="taesd", restore=True, packaged=None)
    engine.load()
    engine.preload_restorer()
    assert isinstance(engine.unet, torch.nn.Module) and isinstance(engine.restorer, torch.nn.Module)
    try:
        report = packaged.build(
            engine.unet, engine.timesteps, engine.restorer, args.out, engine.device, autotune=not args.plain
        )
    except Exception as exc:
        print(json.dumps({"failed": f"{type(exc).__name__}: {str(exc)[-1500:]}"}))
        return 1
    report["seconds"] = round(time.perf_counter() - started, 1)
    (args.out / packaged.READY).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
