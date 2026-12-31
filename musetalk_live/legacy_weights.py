"""Read a state dict saved by PyTorch before 1.6, without running anything from the file.

Before 1.6 `torch.save` wrote a run of pickles followed by the raw tensor data. PyTorch 2.6 and later
read that format only with `weights_only=False`, which lets the file name any Python function to call.
This reads the same bytes with an unpickler that knows exactly four things (an ordered dict, a tensor,
a parameter and a tensor's storage) and refuses everything else, so a file can describe tensors
and nothing more. It works the same on every PyTorch version.

Two formats, both from `torch/serialization.py`:

- 0.2 to 1.5 (`_legacy_save`): a magic number, a protocol version and a dict about the machine, each
  its own pickle; then the object itself, in which every tensor storage is a "persistent id"
  `("storage", type, key, location, element count, view)`; then a pickled list of the storage keys;
  then, per key in that order, an 8-byte little-endian element count and the raw elements.
- 0.1 (a tar archive, which torchvision's first ResNet files still are): members `storages` (a count,
  then per storage a pickled `(key, location, type)`, an 8-byte element count and the raw elements),
  `tensors` (a count, then per tensor a pickled `(key, storage key, type)`, the number of dimensions,
  the sizes, the strides and the offset) and `pickle` (the object, with tensors as persistent ids).
  The archive is read in memory; nothing is extracted to disk.
"""

from __future__ import annotations

import collections
import io
import pickle
import struct
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

MAGIC = 0x1950A86A20F9469CFC6C
PROTOCOL = 1001
STORAGE_TYPES = {
    "FloatStorage": np.dtype("<f4"),
    "DoubleStorage": np.dtype("<f8"),
    "HalfStorage": np.dtype("<f2"),
    "LongStorage": np.dtype("<i8"),
    "IntStorage": np.dtype("<i4"),
    "ShortStorage": np.dtype("<i2"),
    "CharStorage": np.dtype("i1"),
    "ByteStorage": np.dtype("u1"),
    "BoolStorage": np.dtype("?"),
}
MAX_ELEMENTS = 1 << 31


class NotAStateDict(pickle.UnpicklingError):
    pass


@dataclass(frozen=True)
class _StorageType:
    dtype: np.dtype  # type: ignore[type-arg]


@dataclass
class _Storage:
    dtype: np.dtype  # type: ignore[type-arg]
    count: int
    data: np.ndarray | None = None  # type: ignore[type-arg]


@dataclass
class _Tensor:
    storage: _Storage
    offset: int
    size: tuple[int, ...]
    stride: tuple[int, ...]


def _rebuild_tensor_v2(
    storage: Any, offset: Any, size: Any, stride: Any, requires_grad: Any = False, hooks: Any = None, *_: Any
) -> _Tensor:
    if not isinstance(storage, _Storage):
        raise NotAStateDict("a tensor without a storage")
    size, stride = tuple(int(n) for n in size), tuple(int(n) for n in stride)
    if len(size) != len(stride) or any(n < 0 for n in (*size, *stride)) or int(offset) < 0:
        raise NotAStateDict("a tensor with an impossible shape")
    return _Tensor(storage, int(offset), size, stride)


class _Parameter:
    """Stands in for torch.nn.Parameter in the 0.1 format: made empty, then given (tensor, ...)."""

    data: Any = None

    def __setstate__(self, state: Any) -> None:
        if not isinstance(state, tuple) or not state or not isinstance(state[0], _Tensor):
            raise NotAStateDict("a parameter that is not a tensor")
        self.data = state[0]


def _rebuild_parameter(data: Any, requires_grad: Any = True, hooks: Any = None, *_: Any) -> _Tensor:
    if not isinstance(data, _Tensor):
        raise NotAStateDict("a parameter that is not a tensor")
    return data


class _Unpickler(pickle.Unpickler):
    """Only what a state dict is made of. Any other name in the file ends the read."""

    def __init__(
        self, file: BinaryIO, storages: dict[str, _Storage], tensors: dict[str, _Tensor] | None = None
    ) -> None:
        super().__init__(file, encoding="utf-8")
        self.storages = storages
        self.tensors = tensors  # set for the 0.1 format, where persistent ids are tensors

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor_v2
        if (module, name) == ("torch._utils", "_rebuild_parameter"):
            return _rebuild_parameter
        if (module, name) == ("torch.nn.parameter", "Parameter"):
            return _Parameter
        if module == "torch" and name in STORAGE_TYPES:
            return _StorageType(STORAGE_TYPES[name])
        if module == "torch" and name.replace("Tensor", "Storage") in STORAGE_TYPES:
            return _StorageType(STORAGE_TYPES[name.replace("Tensor", "Storage")])
        raise NotAStateDict(f"the file names {module}.{name}, which a state dict has no use for")

    def persistent_load(self, saved_id: Any) -> Any:
        if self.tensors is not None:
            tensor = self.tensors.get(str(saved_id))
            if tensor is None:
                raise NotAStateDict("the file refers to a tensor it does not hold")
            return tensor
        if not isinstance(saved_id, tuple) or len(saved_id) != 6 or saved_id[0] != "storage":
            raise NotAStateDict("an object in the file is not a tensor storage")
        _, kind, key, _location, count, view = saved_id
        if not isinstance(kind, _StorageType) or view is not None:
            raise NotAStateDict("a storage of a kind this reader does not handle")
        count = int(count)
        if not 0 <= count <= MAX_ELEMENTS:
            raise NotAStateDict("a storage of an impossible size")
        known = self.storages.setdefault(str(key), _Storage(kind.dtype, count))
        if known.dtype != kind.dtype or known.count != count:
            raise NotAStateDict("one storage described in two ways")
        return known


def _plain(file: BinaryIO) -> Any:
    return _Unpickler(file, {}).load()


def _is_tar(path: Path) -> bool:
    with path.open("rb") as file:
        file.seek(257)
        return file.read(5) == b"ustar"


def is_legacy(path: Path) -> bool:
    """True for a file in a pre-1.6 format: not a zip archive, and a tar or the magic number."""
    try:
        with path.open("rb") as file:
            if file.read(2) == b"PK":
                return False
            file.seek(0)
            return _is_tar(path) or bool(_plain(file) == MAGIC)
    except Exception:
        return False


def _read_storage(file: BinaryIO, storage: _Storage) -> None:
    (count,) = struct.unpack("<q", file.read(8))
    if storage.count < 0:
        storage.count = count
    if count != storage.count or not 0 <= count <= MAX_ELEMENTS:
        raise NotAStateDict("a storage is not the size the file said")
    raw = file.read(count * storage.dtype.itemsize)
    if len(raw) != count * storage.dtype.itemsize:
        raise NotAStateDict("the file ends before its data does")
    storage.data = np.frombuffer(raw, dtype=storage.dtype)


def _load_tar(path: Path) -> Any:
    """The 0.1 format. Returns the described object, its tensors still as descriptions."""
    with tarfile.open(path, mode="r:") as archive:
        members = {member.name: member for member in archive.getmembers() if member.isfile()}

        def member(name: str) -> BinaryIO:
            if name not in members or members[name].size > 8 * MAX_ELEMENTS:
                raise NotAStateDict(f"the archive has no usable '{name}'")
            opened = archive.extractfile(members[name])
            assert opened is not None
            return io.BytesIO(opened.read())

        storages: dict[str, _Storage] = {}
        file = member("storages")
        for _ in range(int(_plain(file))):
            described = _plain(file)
            if not isinstance(described, tuple) or len(described) != 3:
                raise NotAStateDict("a storage described in a way this reader does not know")
            key, _location, kind = described
            if not isinstance(kind, _StorageType):
                raise NotAStateDict("a storage of a kind this reader does not handle")
            storage = storages[str(key)] = _Storage(kind.dtype, -1)
            _read_storage(file, storage)
        if _plain(file):
            raise NotAStateDict("storages that share memory, which this reader does not handle")
        tensors: dict[str, _Tensor] = {}
        file = member("tensors")
        for _ in range(int(_plain(file))):
            described = _plain(file)
            if not isinstance(described, tuple) or len(described) != 3 or str(described[1]) not in storages:
                raise NotAStateDict("a tensor described in a way this reader does not know")
            (dimensions,) = struct.unpack("<i", file.read(4))
            file.read(4)
            if not 0 <= dimensions <= 16:
                raise NotAStateDict("a tensor with an impossible shape")
            size = struct.unpack(f"<{dimensions}q", file.read(8 * dimensions))
            stride = struct.unpack(f"<{dimensions}q", file.read(8 * dimensions))
            (offset,) = struct.unpack("<q", file.read(8))
            tensors[str(described[0])] = _rebuild_tensor_v2(storages[str(described[1])], offset, size, stride)
        return _Unpickler(member("pickle"), storages, tensors).load()


def load(path: Path) -> dict[str, Any]:
    """The state dict in a pre-1.6 `.pth`, as PyTorch tensors. Raises NotAStateDict for anything else."""
    import torch

    def tensors(arrays: dict[str, Any]) -> dict[str, Any]:
        return {k: tensors(v) if isinstance(v, dict) else torch.from_numpy(v) for k, v in arrays.items()}

    return tensors(load_arrays(path))


def load_arrays(path: Path) -> dict[str, Any]:
    """The same as NumPy arrays (PyTorch is not needed to read the file, only to use it)."""
    try:
        return _read(path)
    except NotAStateDict:
        raise
    except (EOFError, pickle.UnpicklingError, struct.error, tarfile.TarError, ValueError, TypeError) as exc:
        # A damaged or malformed file: one kind of refusal, whatever tripped over it.
        raise NotAStateDict(f"the file could not be read as a state dict ({type(exc).__name__})") from exc


def _read(path: Path) -> dict[str, Any]:
    if _is_tar(path):
        return _arrays(_load_tar(path))
    storages: dict[str, _Storage] = {}
    with path.open("rb") as file:
        if _plain(file) != MAGIC:
            raise NotAStateDict("not a file in PyTorch's pre-1.6 format")
        if _plain(file) != PROTOCOL:
            raise NotAStateDict("a protocol version this reader does not know")
        machine = _plain(file)
        if not isinstance(machine, dict) or machine.get("little_endian") is not True:
            raise NotAStateDict("not written on a little-endian machine")
        described = _Unpickler(file, storages).load()
        keys = _plain(file)
        if not isinstance(keys, list) or sorted(str(k) for k in keys) != sorted(storages):
            raise NotAStateDict("the storages listed are not the ones the tensors use")
        for key in keys:
            _read_storage(file, storages[str(key)])
    return _arrays(described)


def _arrays(described: Any, depth: int = 0) -> dict[str, Any]:
    """Turn the descriptions into arrays, checking each lies inside the data that was read.

    A state dict, or a dict of state dicts (some files keep `params` and `params_ema` side by side).
    """
    if not isinstance(described, dict) or depth > 2:
        raise NotAStateDict("the file does not hold a state dict")
    state: dict[str, Any] = {}
    for name, value in described.items():
        if not isinstance(name, str):
            raise NotAStateDict("the state dict has a name that is not text")
        if isinstance(value, dict):
            state[name] = _arrays(value, depth + 1)
            continue
        if isinstance(value, _Parameter):
            value = value.data
        if not isinstance(value, _Tensor) or value.storage.data is None:
            raise NotAStateDict("the state dict holds something that is not a tensor")
        last = value.offset + sum((n - 1) * s for n, s in zip(value.size, value.stride, strict=True))
        if all(n > 0 for n in value.size) and last >= value.storage.count:
            raise NotAStateDict(f"{name} reaches past the end of its storage")
        item = value.storage.dtype.itemsize
        if 0 in value.size:
            state[name] = np.zeros(value.size, dtype=value.storage.dtype)
        else:
            view = np.lib.stride_tricks.as_strided(
                value.storage.data[value.offset :], value.size, tuple(s * item for s in value.stride)
            )
            state[name] = np.array(view)  # its own memory, in the usual layout
    return state
