# musetalk-live

[MuseTalk 1.5](https://github.com/TMElyralab/MuseTalk) lip sync driven by live audio, on a current
PyTorch.

Upstream MuseTalk renders a video from an audio file, on PyTorch 2.0.1 and Python 3.10. This is its
inference path rebuilt for a microphone: audio arrives in 20 ms chunks, a frame comes out 25 times a
second, and the mouth follows the voice about a quarter of a second behind. It runs on PyTorch 2.16
and Python 3.12 (and still on 2.0.1). With the two networks compiled ahead of time, a frame with
face sharpening takes 13 ms on an L40S instead of 30.

It is an inference library and a set of measurements. There is no training code, no web server and no
weights; `fetch_models.py` downloads the pinned model files from their own hosts.

## What is different from upstream

The model itself is untouched: same weights, same UNet, same single step, same crop rule, and
upstream's own face parsing and mask code. The changes are around it. `UPSTREAMING.md` goes through
them against the pinned upstream commit, file by file and function by function: what upstream does,
what replaces it here, what was checked and what was not, and what a pull request to upstream would
have to touch. In short:

- **Streaming audio.** `StreamingAudioFeatures` keeps the last few seconds of 16 kHz audio and makes
  the Whisper features for the newest frame on every call, with a fixed look-ahead (200 ms by
  default). Upstream computes features for a whole file first.
- **Frames stay on the GPU.** The paste into the full frame, the blend mask and the scale to output
  size run on the GPU; one finished frame is copied to the CPU.
- **No mmpose, mmcv or mmdet.** Face landmarks come from the published DWPose ONNX file through
  onnxruntime. Those three packages are what stops upstream installing on a new Python.
- **Current PyTorch.** Three of the model files are in formats from before PyTorch 1.6, which PyTorch
  2.6 and later refuse to read safely. `legacy_weights.py` reads them with an unpickler that accepts
  tensors and nothing else, so no file is ever loaded with `weights_only=False`.
- **A fast decoder.** TAESD decodes the latents in 1.5 ms where the full VAE costs about as much as
  the UNet. `--decoder sd-vae` gives the original.
- **Optional sharpening.** GFPGAN on the mouth region, in mixed precision, inside the live loop.
- **A prepared avatar can be cached.** Landmarks, masks and latents for an avatar's frames come back
  as one blob (`prep_cache.py`); given it again, preparing the same frames takes under a second
  instead of 5 to 10.
- **Faster loading.** The UNet is built without its random initialisation (4 s saved) and can be
  read from a half-precision safetensors copy (`convert_weights.py`).

## Measured

One NVIDIA L40S, 640x360 output from a 720p avatar, 25 frames a second, TAESD decoder, sharpening
on, PyTorch 2.16.0+cu132 unless a row says otherwise. Run on 2026-12-31 with the scripts in this
repository, one to four runs a row; your numbers will differ.

| | One live frame | Cost |
| --- | --- | --- |
| PyTorch 2.0.1, as loaded | 29.9 ms | |
| PyTorch 2.16, as loaded | 27.8 to 34.1 ms | |
| Compiled ahead of time (`package_models.py`) | 13.3 to 13.5 ms, 95th percentile 13.6 to 14.1 | 6 minutes once; about 1 s to load in every later process |
| `torch.compile`, `options={"max_autotune": True}` | 15.0 to 16.8 ms | 5 minutes the first time, 21 s in every later process with a cache |
| `torch.compile`, `max-autotune-no-cudagraphs` | 12.6 to 14.7 ms | 8 minutes the first time, 2.5 to 3 minutes in every later process with a cache |
| `torch.compile`, `default` or `reduce-overhead` | fails | the GPU assembler (`ptxas`) crashes on one generated kernel of the UNet |
| Compiled, without sharpening | 8.8 to 11.0 ms | |

Every compiled picture differs from the uncompiled one by 0.006 to 0.007 of 255 on average.

Where an uncompiled frame goes: Whisper features 2.0 ms, UNet 15.2 ms, TAESD 1.5 ms, GFPGAN 12.3 ms,
paste, scale and copy 0.5 ms. The UNet at batch 1 and 32x32 latents is mostly the cost of launching
several hundred small operations from Python, which is why compiling more than halves it.

## Compile ahead of time

```
python package_models.py --out packaged/l40s      # export, compile, check; needs g++
MUSETALK_LIVE_PACKAGED_MODELS=packaged/l40s python benchmark.py ...
```

`packaged.py` exports the UNet and GFPGAN with `torch.export`, compiles each with AOTInductor
(`torch._inductor.aoti_compile_and_package`, `max_autotune`), loads the result back and compares it
with the model it came from before it marks the folder ready. The engine then loads the packages
instead of the models (`MuseTalkEngine(packaged=folder)`, or the environment variable). No tracing
and no compiler run in the process that renders. If the folder is missing or a package will not
load, the engine uses the ordinary models and says why in `engine.compile_failure`.

Things we ran into:

- A package fits the PyTorch version, the GPU model and the weights it was built from. Build per
  GPU model, and again after changing any of them.
- A package also fits a CPU, and PyTorch's default is the CPU that builds it (`-march=native`, and
  AVX-512 where the builder has it). We built on an Intel machine and, on the same cloud GPU type,
  3 machines in 48 had an AMD CPU without AVX-512: loading the package there ended the process with
  an illegal instruction and no Python error. `packaged.build` now compiles for x86-64-v3 with
  256-bit vectors (`cpp.march`, `cpp.simdlen`), checks the libraries it built for 512-bit registers,
  and records what the CPU must have; `packaged.load` refuses on a CPU that lacks it, and the engine
  then uses the ordinary models. Frame time did not change.
- The packages hold the weights (1.7 GB and 0.35 GB here). Do not publish them unless you may
  publish the weights.
- PyTorch's builder wants `CUDA_HOME`. With PyTorch from pip the headers are under
  `site-packages/nvidia/cu13/`, and one of them (`crt/host_defines.h`) is missing; Triton's copy of
  the headers has it. `packaged._cuda_for_the_builder` sets both up.
- Loading a `.pt2` archive took 8 to 10 s the first time; the same package unzipped loads in 0.35 s
  (`aoti_load_package` accepts a folder). The build leaves them unzipped.
- Loading a package holds the interpreter: one frame rendered on another thread meanwhile took
  1.3 s. Load before you go live.
- Inputs must have the shape, type and memory layout they had at export. The wrappers in
  `packaged.py` see to that (the latent is channels-last).

And with `torch.compile` (`engine.compile_models()`, `compile_experiment.py`):

- Frames rendered in the same process while it compiles stutter, also from a warm cache (95th
  percentile 80 to 460 ms, worst 2.7 to 3.9 s).
- Most of the 2.5 minutes that `max-autotune-no-cudagraphs` needs from a warm cache is its
  coordinate-descent tuning, which is not cached and runs at every start.
- A compiled model is built for the exact kind of tensor it first sees. Warm it with a tensor made
  the way your live ones are made (inside or outside `torch.inference_mode`), or the first live
  frame compiles again: 7 s, measured.

Also: on PyTorch 2.16 `torch.backends.cudnn.benchmark = True` cost 15 s at start-up and 18 s more
when an avatar was prepared, and saved nothing per frame. It is off by default here on PyTorch newer
than 2.0 (`MUSETALK_LIVE_CUDNN_BENCHMARK=1` turns it on).

`aoti_experiment.py`, `compile_experiment.py`, `profile_stages.py` and `benchmark.py` produced every
number above.

## Try it

An NVIDIA GPU (it has run on an 8 GB RTX 3060 Ti and on an L40S). Linux with Python 3.12 for
PyTorch 2.16, which is where compiling was measured. The PyTorch 2.0.1 lock also runs on Windows
with Python 3.10; PyTorch 2.16 on Windows has not been tried.

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.lock          # PyTorch 2.16; or requirements-torch-2.0.lock with
                                          #   --extra-index-url https://download.pytorch.org/whl/cu118
python fetch_models.py                    # about 4.5 GB, each file checked against its sha256
python benchmark.py --video sample/face.mp4 --audio sample/speech.wav --out out --record
```

`out/output.mp4` is what a viewer would see, `out/report.json` has frames a second, render time and
the voice-to-frame delay. The sample face is AI-generated and the voice is synthetic.

```
python profile_stages.py --video sample/face.mp4 --audio sample/speech.wav --restore   # per stage
python package_models.py --out packaged/mine                                           # compile ahead
python compile_experiment.py --video sample/face.mp4 --audio sample/speech.wav         # torch.compile
python convert_weights.py                                                              # fp16 UNet
pip install pytest && pytest
```

## Use it

```python
from musetalk_live import configure_runtime

configure_runtime()

from musetalk_live.engine import MuseTalkEngine

engine = MuseTalkEngine(width=640, height=360, decoder="taesd")
engine.load()
avatar = engine.prepare_avatar("me", jpegs, fps=25.0)  # a few seconds of a face, as JPEG bytes
notes = engine.fresh_cache  # keep this; pass it as cache= next time

engine.audio.push(samples_16k_float32, time.monotonic_ns())  # as audio arrives
frame_rgb, depicted_ns = engine.render(avatar, index)  # 25 times a second
```

`MuseTalkRenderer` (`renderer.py`) wraps this in the loop a live product needs: its own render
thread, idle frames during silence, a fade between idle and speech, and health numbers.

## Related

[MuseTalk](https://github.com/TMElyralab/MuseTalk) itself has `scripts/realtime_inference.py`, which
renders from an audio file against a prepared avatar. [LiveTalking](https://github.com/lipku/LiveTalking)
is a complete streaming digital-human server that includes MuseTalk among other models. This
repository is narrower: the one model, fed by a live audio stream, on a current PyTorch, with the
compile measurements. When we looked (December 2026) we did not find those published elsewhere.

## Licences, weights and people

The code here is MIT. It includes unchanged files from MuseTalk (MIT) and GFPGAN (Apache-2.0);
`UPSTREAMING.md` lists which, and what replaced the rest. No
weights are included, and two of the downloaded files have open questions for commercial use.
`NOTICE.md` has the details. Only prepare an avatar of someone who has agreed to it.
