"""The lip model and the sharpening model compiled ahead of time, and loaded in under a second.

PyTorch can compile a model in two ways. `torch.compile` compiles inside the process that uses the
model: minutes the first time, and still 20 s to 2.5 minutes with everything cached, during which
frames rendered in the same process stutter. AOTInductor (`torch.export` and
`torch._inductor.aoti_compile_and_package`) compiles once into a package; any later process loads
the package and runs it, with no tracing and no compiler. Measured on an L40S with PyTorch 2.16: one
frame with sharpening 30.7 ms as loaded, 13.4 ms packaged, 0.007 of 255 from the same picture.

`build` makes a folder with both packages unpacked (`lip/`, `sharpen/`) and `ready.json`, written
last. `load` gives back an object that is called exactly like the model it replaces. A package fits
the PyTorch version, the kind of GPU and the weights it was built from; keep the folder apart for
each (the caller names it) and build again when any of them changes.

Loading holds the Python interpreter for as long as it takes, so load before rendering starts, never
beside it.

A package also fits a CPU. PyTorch's default is to compile for the machine that builds
(`-march=native`), and such a package ends the process with an illegal instruction on a machine with
an older or different CPU. `build` compiles for x86-64-v3 instead and writes what that needs into
`ready.json`; `load` refuses, before any of the package's code runs, on a CPU that lacks it.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

READY = "ready.json"
NAMES = ("lip", "sharpen")
LATENT = (1, 8, 32, 32)
AUDIO = (1, 50, 384)
FACE = (1, 3, 512, 512)


class LipModel(torch.nn.Module):
    """The UNet as one call with two tensors in and one out. The timestep is always 0."""

    def __init__(self, unet: torch.nn.Module, timesteps: torch.Tensor) -> None:
        super().__init__()
        self.unet = unet
        self.register_buffer("timesteps", timesteps.clone())

    def forward(self, latent: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        return self.unet(latent, self.timesteps, encoder_hidden_states=audio).sample


class SharpenModel(torch.nn.Module):
    """GFPGAN as the worker runs it: mixed precision, fixed noise, the image only."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, aligned: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.float16):
            return self.model(aligned, return_rgb=False, randomize_noise=False)[0]


def _first(out: Any) -> torch.Tensor:
    return out[0] if isinstance(out, (list, tuple)) else out


class PackagedLip:
    """Called like the UNet: (latent, timesteps, encoder_hidden_states=...) -> .sample"""

    def __init__(self, runner: Any) -> None:
        self.runner = runner

    def __call__(self, latent: torch.Tensor, timesteps: Any, encoder_hidden_states: torch.Tensor) -> Any:
        # A package expects its inputs laid out in memory as they were when it was built.
        latent = latent.contiguous(memory_format=torch.channels_last)
        return SimpleNamespace(sample=_first(self.runner(latent, encoder_hidden_states.contiguous())))


class PackagedSharpen:
    """Called like GFPGAN: (aligned, return_rgb=False, randomize_noise=False) -> (image,)"""

    def __init__(self, runner: Any) -> None:
        self.runner = runner

    def __call__(self, aligned: torch.Tensor, **_: Any) -> tuple[torch.Tensor]:
        return (_first(self.runner(aligned.contiguous())),)


def _examples(name: str, device: torch.device, seed: int | None = None) -> tuple[torch.Tensor, ...]:
    """Inputs of the live shapes: zeros, or with a seed the same random numbers every time."""
    generator = torch.Generator(device="cpu").manual_seed(seed) if seed is not None else None

    def tensor(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        if generator is None:
            return torch.zeros(shape, device=device, dtype=dtype)
        return torch.randn(shape, generator=generator).to(device, dtype)

    if name == "lip":
        latent = tensor(LATENT, torch.float16).contiguous(memory_format=torch.channels_last)
        return latent, tensor(AUDIO, torch.float16)
    return (tensor(FACE, torch.float32).clamp(-1, 1),)


# The CPU a package is compiled for. Left alone, PyTorch compiles the C++ part of a package with
# `-march=native` and the widest vector instructions of the machine that builds it (AVX-512 on a
# current Xeon); loaded on a GPU machine whose CPU lacks them, the process dies with an illegal
# instruction and no Python error. x86-64-v3 (AVX2, FMA, BMI2) is in every server CPU since 2015.
CPU_TARGET = "x86-64-v3"
CPU_NEEDS = ("avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "abm", "movbe")  # as /proc/cpuinfo names them


def _cpu_flags() -> set[str] | None:
    """This machine's CPU features, or None where they cannot be read (not Linux)."""
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("flags"):
                return set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return None


def is_ready(folder: Path | None) -> bool:
    return folder is not None and (folder / READY).is_file()


def why_not_here(folder: Path) -> str:
    """Why the packages in `folder` must not be loaded on this machine; empty when they may be."""
    try:
        report = json.loads((folder / READY).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "the folder is not complete"
    needs = report.get("cpu_needs")
    if not isinstance(needs, list):
        return "built for the CPU of the machine that built it; build it again"
    have = _cpu_flags()
    missing = sorted(set(needs) - have) if have is not None else []
    return f"this CPU lacks {', '.join(missing)}" if missing else ""


def wide_instructions(folder: Path) -> dict[str, int] | None:
    """How often each compiled library in `folder` uses a 512-bit register; None without objdump.

    Zero for a package built for CPU_TARGET. A check on the build, not needed to use a package.
    """
    import subprocess

    if shutil.which("objdump") is None:
        return None
    counts: dict[str, int] = {}
    for library in sorted(folder.rglob("*.so")):
        listing = subprocess.run(["objdump", "-d", str(library)], capture_output=True, text=True).stdout
        counts[str(library.relative_to(folder))] = listing.count("%zmm")
    return counts


def load(folder: Path, name: str, device: torch.device) -> PackagedLip | PackagedSharpen:
    """Load one package and run it until it is quick. Raises if it is missing or does not work."""
    if not is_ready(folder) or name not in NAMES:
        raise FileNotFoundError(f"no packaged {name} model in {folder}")
    reason = why_not_here(folder)
    if reason:
        raise RuntimeError(reason)  # before any of its code runs: a wrong CPU ends the process
    runner = torch._inductor.aoti_load_package(str(folder / name))
    model: PackagedLip | PackagedSharpen = PackagedLip(runner) if name == "lip" else PackagedSharpen(runner)
    expected = (1, 4, 32, 32) if name == "lip" else FACE
    with torch.inference_mode():
        for _ in range(3):
            out = _run(model, name, _examples(name, device))
        if tuple(out.shape) != expected or not bool(torch.isfinite(out.float()).all()):
            raise RuntimeError(
                f"the packaged {name} model gave {tuple(out.shape)}, or numbers that are not finite"
            )
    return model


def _run(model: Any, name: str, example: tuple[torch.Tensor, ...]) -> torch.Tensor:
    if name == "lip":
        return model(example[0], None, encoder_hidden_states=example[1]).sample
    return model(example[0], return_rgb=False, randomize_noise=False)[0]


def _cuda_for_the_builder() -> None:
    """Point PyTorch's C++ builder at the CUDA headers when PyTorch came from pip.

    It asks for CUDA_HOME. The pip packages put the headers and libraries under `nvidia/cu<N>/`, with
    one header missing (`crt/host_defines.h`); Triton ships the same headers complete, so its folder
    is searched after. Does nothing when CUDA_HOME is already set.
    """
    if os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH"):
        return
    site = Path(torch.__file__).resolve().parent.parent
    homes = sorted(p.parent.parent for p in site.glob("nvidia/cu*/include/cuda_runtime.h"))
    if homes:
        os.environ["CUDA_HOME"] = str(homes[-1])
        rest = site / "triton" / "backends" / "nvidia" / "include"
        if rest.is_dir():
            os.environ["CPATH"] = os.pathsep.join(filter(None, [os.environ.get("CPATH", ""), str(rest)]))


def build(
    unet: torch.nn.Module,
    timesteps: torch.Tensor,
    restorer: torch.nn.Module,
    out: Path,
    device: torch.device,
    autotune: bool = True,
) -> dict[str, Any]:
    """Compile the UNet and GFPGAN, as loaded, into `out`.

    Every package is loaded back and compared with the model it was made from on the same random
    input before `ready.json` is written; a package that differs is not kept.
    """
    models: dict[str, tuple[torch.nn.Module, torch.nn.Module]] = {
        "lip": (LipModel(unet, timesteps), LipModel(unet, timesteps)),
        "sharpen": (SharpenModel(restorer), SharpenModel(restorer)),
    }
    _cuda_for_the_builder()
    out.mkdir(parents=True, exist_ok=True)
    (out / READY).unlink(missing_ok=True)  # nothing may load a half-built folder
    report: dict[str, Any] = {
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(device),
        "cpu_target": CPU_TARGET,
        "cpu_needs": list(CPU_NEEDS),
    }
    # 256-bit vectors and a named CPU level, whatever the machine that builds has (see CPU_TARGET).
    settings: dict[str, Any] = {"cpp.march": CPU_TARGET, "cpp.simdlen": 256}
    if autotune:
        settings["max_autotune"] = True
    for name, (module, _original) in models.items():
        entry: dict[str, Any] = {}
        report[name] = entry
        archive = out / f"{name}.pt2"
        with torch.no_grad():
            t = time.perf_counter()
            exported = torch.export.export(module.eval(), _examples(name, device))
            entry["export_seconds"] = round(time.perf_counter() - t, 1)
            t = time.perf_counter()
            torch._inductor.aoti_compile_and_package(
                exported,
                package_path=str(archive),
                inductor_configs=settings,
            )
            entry["compile_seconds"] = round(time.perf_counter() - t, 1)
        entry["mb"] = round(archive.stat().st_size / 1e6, 1)
        # Unpacked, a package loads in a third of a second; from the archive, in 8 to 10 s.
        shutil.rmtree(out / name, ignore_errors=True)
        with zipfile.ZipFile(archive) as packed:
            packed.extractall(out / name)
        archive.unlink()
    wide = wide_instructions(out)
    if wide is not None:
        report["uses_of_512_bit_registers"] = wide
        if any(wide.values()):
            raise RuntimeError(f"built with instructions beyond {CPU_TARGET}: {wide}")
    # load() asks for the file; it is rewritten below, or removed if a package is wrong.
    (out / READY).write_text(json.dumps(report), encoding="utf-8")
    try:
        for name, (_module, original) in models.items():
            packaged = load(out, name, device)
            with torch.inference_mode():
                example = _examples(name, device, seed=7)
                want = original.eval()(*example).float()
                got = _run(packaged, name, example).float()
            difference = float((got - want).abs().mean() / want.abs().mean().clamp_min(1e-6))
            report[name]["relative_difference"] = round(difference, 5)
            if not difference < 0.02:
                raise RuntimeError(f"the packaged {name} model differs from the original by {difference:.3f}")
    except Exception:
        (out / READY).unlink(missing_ok=True)
        raise
    report["at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / READY).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
