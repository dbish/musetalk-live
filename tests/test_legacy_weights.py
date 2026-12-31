"""The reader for PyTorch's pre-1.6 weight files accepts tensors and refuses everything else."""

from __future__ import annotations

import io
import pickle
import struct
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "worker"))

from musetalk_live import legacy_weights  # noqa: E402


class Runs:
    def __reduce__(self):  # type: ignore[no-untyped-def]
        return (print, ("this must never run",))


def legacy_file(path: Path, payload: object) -> Path:
    out = io.BytesIO()
    for part in (legacy_weights.MAGIC, legacy_weights.PROTOCOL, {"little_endian": True}, payload):
        pickle.dump(part, out, protocol=2)
    path.write_bytes(out.getvalue())
    return path


def test_a_file_that_names_a_function_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    evil = legacy_file(tmp_path / "evil.pth", {"weight": Runs()})
    assert legacy_weights.is_legacy(evil)
    with pytest.raises(legacy_weights.NotAStateDict, match="no use for"):
        legacy_weights.load_arrays(evil)
    assert "this must never run" not in capsys.readouterr().out


def test_a_file_that_is_not_a_state_dict_is_refused(tmp_path: Path) -> None:
    with pytest.raises(legacy_weights.NotAStateDict):
        legacy_weights.load_arrays(legacy_file(tmp_path / "list.pth", ["not", "tensors"]))
    with pytest.raises(legacy_weights.NotAStateDict):
        legacy_weights.load_arrays(legacy_file(tmp_path / "numbers.pth", {"weight": 3}))


def test_other_files_are_not_taken_for_the_old_format(tmp_path: Path) -> None:
    modern = tmp_path / "modern.pth"
    with zipfile.ZipFile(modern, "w") as archive:  # what torch.save has written since 1.6
        archive.writestr("archive/data.pkl", b"")
    assert not legacy_weights.is_legacy(modern)
    junk = tmp_path / "junk.pth"
    junk.write_bytes(b"not a model file at all")
    assert not legacy_weights.is_legacy(junk)
    assert not legacy_weights.is_legacy(tmp_path / "missing.pth")


class FloatStorage:
    """Pickles under the name the old format uses for a storage of 32-bit floats."""


FloatStorage.__module__ = "torch"


class Writer(pickle.Pickler):
    def persistent_id(self, obj: object) -> object:
        return obj if isinstance(obj, tuple) and obj and obj[0] == "storage" else None


def rebuild(*args: object) -> None:
    raise AssertionError("only its name is written")


rebuild.__module__, rebuild.__qualname__, rebuild.__name__ = (
    "torch._utils",
    "_rebuild_tensor_v2",
    "_rebuild_tensor_v2",
)


class Tensor:
    def __init__(
        self, key: str, count: int, offset: int, size: tuple[int, ...], stride: tuple[int, ...]
    ) -> None:
        self.args = (("storage", FloatStorage, key, "cpu", count, None), offset, size, stride, False, None)

    def __reduce__(self):  # type: ignore[no-untyped-def]
        return (rebuild, self.args)


def written_the_old_way(path: Path, state: dict[str, object], data: dict[str, list[float]]) -> Path:
    out = io.BytesIO()
    for part in (legacy_weights.MAGIC, legacy_weights.PROTOCOL, {"little_endian": True}):
        pickle.dump(part, out, protocol=2)
    Writer(out, protocol=2).dump(state)
    pickle.dump(list(data), out, protocol=2)
    for values in data.values():
        out.write(struct.pack("<q", len(values)))
        out.write(struct.pack(f"<{len(values)}f", *values))
    path.write_bytes(out.getvalue())
    return path


@pytest.fixture
def torch_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the test write the old format's names without PyTorch being installed."""
    import types

    fake, utils = types.ModuleType("torch"), types.ModuleType("torch._utils")
    fake.FloatStorage, utils._rebuild_tensor_v2 = FloatStorage, rebuild  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setitem(sys.modules, "torch._utils", utils)


def test_tensors_come_back_with_their_shape_and_values(tmp_path: Path, torch_names: None) -> None:
    values = [float(n) for n in range(12)]
    path = written_the_old_way(
        tmp_path / "weights.pth",
        {
            "plain": Tensor("a", 12, 0, (3, 4), (4, 1)),
            "part": Tensor("a", 12, 4, (2, 2), (4, 1)),  # a view into the same storage
            "nested": {"turned": Tensor("a", 12, 0, (4, 3), (1, 4))},  # transposed: strides swapped
        },
        {"a": values},
    )
    state = legacy_weights.load_arrays(path)
    assert state["plain"].tolist() == [values[0:4], values[4:8], values[8:12]]
    assert state["part"].tolist() == [[4.0, 5.0], [8.0, 9.0]]
    assert state["nested"]["turned"].tolist() == [
        [0.0, 4.0, 8.0],
        [1.0, 5.0, 9.0],
        [2.0, 6.0, 10.0],
        [3.0, 7.0, 11.0],
    ]
    assert str(state["plain"].dtype) == "float32"


def test_a_tensor_that_reaches_past_its_data_is_refused(tmp_path: Path, torch_names: None) -> None:
    path = written_the_old_way(tmp_path / "long.pth", {"w": Tensor("a", 4, 2, (4,), (1,))}, {"a": [0.0] * 4})
    with pytest.raises(legacy_weights.NotAStateDict, match="past the end"):
        legacy_weights.load_arrays(path)
    short = written_the_old_way(
        tmp_path / "short.pth", {"w": Tensor("a", 8, 0, (8,), (1,))}, {"a": [0.0] * 8}
    )
    short.write_bytes(short.read_bytes()[:-6])
    with pytest.raises(legacy_weights.NotAStateDict, match="ends before"):
        legacy_weights.load_arrays(short)
