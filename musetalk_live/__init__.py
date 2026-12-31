"""MuseTalk 1.5 for live audio.

Runs in its own Python 3.10 / PyTorch 2.0.1 / CUDA 11.8 environment, started by the app as a worker
process. It never opens a camera or a microphone and never touches the network: it receives the
approved avatar and timestamped microphone audio over the worker pipe and returns frames.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

WORKER_ROOT = Path(__file__).resolve().parent.parent
MODELS = WORKER_ROOT / "models"
VENDOR = WORKER_ROOT / "vendor" / "MuseTalk"
APP_ROOT = WORKER_ROOT.parent


def configure_runtime() -> None:
    """Make the vendored code importable, forbid hub downloads, and refuse pickled code in weights."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    # The upstream files; and, when this is the worker folder of an app, the app beside it.
    for path in (VENDOR, APP_ROOT) if WORKER_ROOT.name == "worker" else (VENDOR,):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    # Vendored loaders use relative ./models paths.
    os.chdir(WORKER_ROOT)
    if sys.platform == "win32":
        # Windows timers default to ~15 ms steps, which would cost several frames per second in the
        # render loop's pacing. Ask for 1 ms for the life of this process.
        import ctypes

        ctypes.WinDLL("winmm").timeBeginPeriod(1)

    import torch

    from musetalk_live import legacy_weights

    if not getattr(torch.load, "_musetalk_live_safe", False):
        original = torch.load

        def safe_load(*args: object, **kwargs: object) -> object:
            # The face-parsing files are in formats from before PyTorch 1.6, which 2.6 and later will
            # not read with weights_only. They are read by a reader that accepts tensors and nothing
            # else (legacy_weights.py), the same on every PyTorch.
            source = args[0] if args else kwargs.get("f")
            if isinstance(source, (str, Path)) and legacy_weights.is_legacy(Path(source)):
                return legacy_weights.load(Path(source))
            # Checkpoints are plain state dicts: never let unpickling run arbitrary code.
            kwargs.setdefault("weights_only", True)
            return original(*args, **kwargs)  # type: ignore[arg-type]

        safe_load._musetalk_live_safe = True  # type: ignore[attr-defined]
        torch.load = safe_load  # type: ignore[assignment]
