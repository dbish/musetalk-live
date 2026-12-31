"""The notes the lip-sync worker hands back about an avatar's frames: kept only when they fit."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "worker"))

from musetalk_live import prep_cache  # noqa: E402


def entry(seed: int) -> prep_cache.Entry:
    rng = np.random.default_rng(seed)
    return prep_cache.Entry(
        landmarks=rng.random((68, 2), dtype=np.float32) * 300,
        box=(10 + seed, 20, 110 + seed, 140),
        crop_box=(0, 5, 160 + seed, 200),
        latent=rng.standard_normal((1, 8, 32, 32)).astype(np.float16),
        mask=rng.integers(0, 256, (195, 160 + seed), dtype=np.uint8),
    )


JPEGS = [b"first frame", b"second frame", b"third frame"]


def test_what_was_worked_out_comes_back_the_same() -> None:
    key = prep_cache.key_for(JPEGS, 256)
    entries = [entry(1), None, entry(3)]  # the middle frame had no usable face
    data = prep_cache.pack(key, entries)
    assert data
    back = prep_cache.unpack(data, key, len(JPEGS))
    assert back is not None and back[1] is None
    for got, want in ((back[0], entries[0]), (back[2], entries[2])):
        assert got is not None and want is not None
        assert got.box == want.box and got.crop_box == want.crop_box
        assert np.array_equal(got.landmarks, want.landmarks)
        assert np.array_equal(got.latent, want.latent) and got.latent.dtype == np.float16
        assert np.array_equal(got.mask, want.mask)


def test_notes_for_other_frames_are_not_used() -> None:
    key = prep_cache.key_for(JPEGS, 256)
    data = prep_cache.pack(key, [entry(1), entry(2), entry(3)])
    changed = prep_cache.key_for([*JPEGS[:2], b"a different third frame"], 256)
    assert changed != key
    assert prep_cache.unpack(data, changed, 3) is None
    assert prep_cache.unpack(data, key, 4) is None
    assert prep_cache.key_for(JPEGS, 512) != key  # another crop size is another preparation
    # The same bytes split differently are different frames.
    assert prep_cache.key_for([b"ab", b"c"], 256) != prep_cache.key_for([b"a", b"bc"], 256)


def test_notes_from_another_version_or_damaged_notes_are_not_used(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    key = prep_cache.key_for(JPEGS, 256)
    data = prep_cache.pack(key, [entry(1), entry(2), entry(3)])
    for damaged in (b"", b"not a file", data[: len(data) // 2], data[:-7] + b"garbage"):
        assert prep_cache.unpack(damaged, key, 3) is None
    monkeypatch.setattr(prep_cache, "VERSION", prep_cache.VERSION + 1)
    assert prep_cache.unpack(data, key, 3) is None


def test_nothing_is_kept_when_no_frame_was_usable() -> None:
    assert prep_cache.pack(prep_cache.key_for(JPEGS, 256), [None, None, None]) == b""
