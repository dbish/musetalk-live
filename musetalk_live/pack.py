"""The idle-pack format: the approved idle frames as length-prefixed JPEGs.

Kept free of other imports so a model worker running a different Python can read it.
"""

from __future__ import annotations

import json
import struct

PACK_MAGIC = b"COIDLE1\n"
MAX_PACK_FRAMES = 600


def encode_idle_pack(jpegs: list[bytes], fps: float, width: int, height: int) -> bytes:
    header = json.dumps(
        {"schema_version": 1, "fps": fps, "count": len(jpegs), "width": width, "height": height}
    )
    head = header.encode("utf-8")
    parts = [PACK_MAGIC, struct.pack("<I", len(head)), head]
    for jpeg in jpegs:
        parts.append(struct.pack("<I", len(jpeg)))
        parts.append(jpeg)
    return b"".join(parts)


def decode_idle_pack(data: bytes) -> tuple[dict[str, object], list[bytes]]:
    if not data.startswith(PACK_MAGIC):
        raise ValueError("not an idle pack")
    pos = len(PACK_MAGIC)
    (head_len,) = struct.unpack_from("<I", data, pos)
    pos += 4
    header = json.loads(data[pos : pos + head_len].decode("utf-8"))
    pos += head_len
    count = int(header["count"])
    if not 0 < count <= MAX_PACK_FRAMES:
        raise ValueError("idle pack frame count out of range")
    jpegs: list[bytes] = []
    for _ in range(count):
        (size,) = struct.unpack_from("<I", data, pos)
        pos += 4
        jpegs.append(data[pos : pos + size])
        pos += size
    return header, jpegs
