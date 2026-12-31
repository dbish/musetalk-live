"""What preparing an avatar works out per frame, in a form the app can keep and hand back.

Finding the face's landmarks, making the mouth mask and encoding the latents is most of the time it
takes to prepare an avatar, and the answer is the same every time for the same frames. The
worker cannot store anything itself (it has no keys and no folder), so it hands these notes to the
app, which keeps them encrypted beside the avatar and sends them along the next time.

The notes are checked before use: they must be for exactly these frames (a hash of the JPEGs) and
this version of the preparation. Anything else is ignored and the frames are worked out again. The
file is NumPy's own `.npz` with pickling off, so loading it cannot run code.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass

import numpy as np

# Raise when what preparation produces changes (the crop, the mask, the landmark model, the VAE).
VERSION = 1
MAX_BYTES = 48 * 1024 * 1024


@dataclass
class Entry:
    landmarks: np.ndarray  # float32, as the landmark model gives them
    box: tuple[int, int, int, int]
    crop_box: tuple[int, int, int, int]
    latent: np.ndarray  # float16 [1, 8, 32, 32]
    mask: np.ndarray  # uint8, the blend mask for crop_box


def key_for(jpegs: list[bytes], crop: int) -> str:
    digest = hashlib.sha256(f"musetalk-live-prep-{VERSION}-{crop}-{len(jpegs)}".encode())
    for jpeg in jpegs:
        digest.update(len(jpeg).to_bytes(8, "little"))
        digest.update(jpeg)
    return digest.hexdigest()


def pack(key: str, entries: list[Entry | None]) -> bytes:
    """One entry per frame of the avatar, in order; None for a frame that could not be used."""
    used = [i for i, entry in enumerate(entries) if entry is not None]
    kept = [entries[i] for i in used]
    if not kept:
        return b""
    arrays: dict[str, np.ndarray] = {
        "meta": np.frombuffer(
            json.dumps({"version": VERSION, "key": key, "frames": len(entries)}).encode(), dtype=np.uint8
        ),
        "used": np.asarray(used, dtype=np.int32),
        "landmarks": np.stack([e.landmarks.astype(np.float32) for e in kept]),  # type: ignore[union-attr]
        "boxes": np.asarray([e.box for e in kept], dtype=np.int32),  # type: ignore[union-attr]
        "crop_boxes": np.asarray([e.crop_box for e in kept], dtype=np.int32),  # type: ignore[union-attr]
        "latents": np.stack([e.latent.astype(np.float16) for e in kept]),  # type: ignore[union-attr]
    }
    for n, entry in enumerate(kept):
        arrays[f"mask_{n}"] = np.ascontiguousarray(entry.mask, dtype=np.uint8)  # type: ignore[union-attr]
    out = io.BytesIO()
    np.savez_compressed(out, **arrays)
    data = out.getvalue()
    return data if len(data) <= MAX_BYTES else b""


def unpack(data: bytes, key: str, frames: int) -> list[Entry | None] | None:
    """The entries for these frames, or None when the notes are not usable for them."""
    if not data or len(data) > MAX_BYTES:
        return None
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as stored:
            meta = json.loads(bytes(stored["meta"]).decode())
            if meta.get("version") != VERSION or meta.get("key") != key or meta.get("frames") != frames:
                return None
            used = [int(i) for i in stored["used"]]
            landmarks, boxes, crop_boxes, latents = (
                stored["landmarks"],
                stored["boxes"],
                stored["crop_boxes"],
                stored["latents"],
            )
            if not (len(used) == len(landmarks) == len(boxes) == len(crop_boxes) == len(latents)):
                return None
            if latents.dtype != np.float16 or latents.shape[1:] != (1, 8, 32, 32):
                return None
            entries: list[Entry | None] = [None] * frames
            for n, index in enumerate(used):
                if not 0 <= index < frames:
                    return None
                mask = stored[f"mask_{n}"]
                if mask.dtype != np.uint8 or mask.ndim not in (2, 3):
                    return None
                entries[index] = Entry(
                    landmarks=np.asarray(landmarks[n], dtype=np.float32),
                    box=tuple(int(v) for v in boxes[n]),  # type: ignore[arg-type]
                    crop_box=tuple(int(v) for v in crop_boxes[n]),  # type: ignore[arg-type]
                    latent=np.asarray(latents[n]),
                    mask=np.asarray(mask),
                )
            return entries
    except Exception:
        return None
