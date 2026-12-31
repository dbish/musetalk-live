# What differs from upstream MuseTalk, piece by piece

For anyone who wants to carry a piece of this back to
[TMElyralab/MuseTalk](https://github.com/TMElyralab/MuseTalk), or check what was changed.

"Upstream" here is commit `69963839c0cdb66f63a6530c98a329dc3015138b` (the one in `REVISIONS.json`).
Upstream paths below are in that tree; add them to
`https://github.com/TMElyralab/MuseTalk/blob/69963839c0cdb66f63a6530c98a329dc3015138b/` to read them.
Line numbers are for that commit.

## In one paragraph

The model is untouched: the same UNet weights and configuration, the same positional encoding, the
same single step at timestep 0, the same 256 px crop rule, and upstream's own face parsing and mask
code, unmodified. What is new sits around the model. Upstream's inference scripts are not edited
here; they are replaced by a small library that does the same steps for a stream. Nothing in this
repository has been run inside upstream's tree, and none of it is offered as a ready pull request.
Each section below says what an upstream change would have to touch.

## Upstream files, and what became of each

| Upstream | Here |
| --- | --- |
| `musetalk/models/unet.py` | `vendor/MuseTalk/`, byte for byte. Only `PositionalEncoding` is used; the `UNet` wrapper class is replaced by `MuseTalkEngine._load_unet` (section 4) |
| `musetalk/utils/blending.py` | `vendor/MuseTalk/`, byte for byte. `get_image_prepare_material` makes every mask; `get_image_blending` is the reference path (section 3) |
| `musetalk/utils/face_parsing/` (`__init__.py`, `model.py`, `resnet.py`) | `vendor/MuseTalk/`, byte for byte. Its `torch.load` calls are served by `legacy_weights.py` (section 1) |
| `musetalk/utils/preprocessing.py` | not used. `musetalk_live/landmarks.py` does its job without mmpose and without S3FD (section 2) |
| `musetalk/utils/face_detection/` (S3FD) | not used (section 2) |
| `musetalk/utils/dwpose/` (mmpose configs) | not used; the ONNX export of the same model needs no config |
| `musetalk/utils/audio_processor.py` | not used. `musetalk_live/audio.py` computes the same features for a stream (section 5) |
| `musetalk/models/vae.py` | not used. The same steps are in `MuseTalkEngine._latents_for` and `_decode`, kept on the GPU (sections 3 and 6) |
| `musetalk/utils/utils.py` (`load_all_model`, `datagen`) | not used. Loading is `MuseTalkEngine.load`; there is no batching, one frame is rendered at a time |
| `scripts/realtime_inference.py` (`Avatar`) | not used. `prepare_material` became `MuseTalkEngine.prepare_avatar`; `inference` and `process_frames` became `MuseTalkEngine.render`, driven by `MuseTalkRenderer` |
| `scripts/inference.py`, `scripts/preprocess.py`, `app.py` | not carried: file-to-file rendering and the Gradio demo |
| `train.py`, `musetalk/models/syncnet.py`, `musetalk/utils/training_utils.py`, `musetalk/loss/`, `musetalk/data/` | not carried: training |
| `musetalk/whisper/` | not carried. Upstream's 1.5 path already uses `transformers.WhisperModel`; so does this |
| `requirements.txt` | replaced by `requirements.in` and two lock files (section 7) |

"Byte for byte" can be checked: for each file under `vendor/MuseTalk/`,
`git hash-object vendor/MuseTalk/<path>` prints the id that
`git rev-parse 69963839c0cdb66f63a6530c98a329dc3015138b:<path>` prints in a clone of upstream.

New here, with no counterpart upstream: `legacy_weights.py`, `packaged.py`, `prep_cache.py`,
`restore.py`, `renderer.py`, `convert_weights.py`, `fetch_models.py`, `package_models.py` and the
measurement scripts.

## 1. Loading on PyTorch 2.6 and later

**Upstream.** Every checkpoint is read with a bare `torch.load(path)`:
`musetalk/models/unet.py:44`, `musetalk/utils/face_parsing/resnet.py:83`,
`musetalk/utils/face_parsing/__init__.py:65` and `:67`,
`musetalk/utils/face_detection/detection/sfd/sfd_detector.py:24`. From PyTorch 2.6, `torch.load`
defaults to `weights_only=True`. `unet.pth` is a current zip-format state dict and still loads. The
two face-parsing files do not: `79999_iter.pth` is in the format PyTorch wrote from 0.2 to 1.5, and
`resnet18-5c106cde.pth` is a tar archive from PyTorch 0.1. (`GFPGANv1.4.pth`, which upstream does not
use, is a third.) The usual workaround is `weights_only=False`, which lets a weights file run code.

**Here.** `musetalk_live/legacy_weights.py` reads both old formats itself, with an unpickler that
accepts an ordered dict, tensors, parameters and their storages, and refuses anything else. It
imports only numpy and the standard library; `load()` returns a state dict of tensors,
`load_arrays()` one of numpy arrays. `configure_runtime()` in `musetalk_live/__init__.py` wraps
`torch.load` so a legacy file goes to that reader and every other file gets `weights_only=True`.
That wrapper is why the vendored face-parsing files could stay unmodified.

**To upstream.** Add `legacy_weights.py` (it has no dependency on the rest of this repository) and
change the three face-parsing lines to call `legacy_weights.load(path)`; leave the others to
PyTorch's default. Upstream should not take the `torch.load` wrapper: it is a way to avoid editing
vendored files, not something a project should do to its own code.

**Checked.** `tests/test_legacy_weights.py` (round trips of both formats, and refusal of a file that
names a function). On PyTorch 2.0.1 and 2.16 the engine loads the real files this way and renders.
Not checked: `sfd_detector.py`'s file, which this repository never loads.

## 2. Face landmarks without mmpose, mmcv, mmdet

**Upstream.** `musetalk/utils/preprocessing.py:10-19` builds the DWPose model through mmpose at
import time (`init_model` with `dwpose/rtmpose-l_8xb32-270e_coco-ubody-wholebody-384x288.py` and
`dw-ll_ucoco_384.pth`), and `get_landmark_and_bbox` (`:84`) calls `inference_topdown` on the whole
frame, takes keypoints 23 to 90 as the 68 face points, and builds the crop box from them. S3FD
(`face_detection.FaceAlignment`, `:22`) supplies a box to fall back on, and says whether there is a
face at all. mmcv 2.0.1, mmdet 3.1.0 and mmpose 1.1.0 are what pin upstream to Python 3.10 and
PyTorch 2.0.1.

**Here.** `musetalk_live/landmarks.py`:

- `FaceLandmarker.face_landmarks` runs the published ONNX export of the same DWPose model
  (`dw-ll_ucoco_384.onnx`, from yzd-v/DWPose) with onnxruntime on the CPU. Like upstream's call
  without a detector, the whole frame is the person box: the same 1.25 padding, 288x384 input, mean
  and standard deviation, and SimCC decoding (argmax, divided by 2).
- `mouth_region_box` is upstream's box rule from `get_landmark_and_bbox`, plus the 1.5
  `extra_margin` that `realtime_inference.py:174-177` adds below the chin.

Differences in behaviour, all deliberate:

- No S3FD. A frame is skipped when the mean confidence of the 68 points is under 0.35
  (`MIN_FACE_SCORE`), or when the landmark box is degenerate. Upstream falls back to the S3FD box in
  the second case.
- No `bbox_shift`, upstream's manual shift of the box's upper edge. Upstream's README describes it
  under "For 1.0"; its sample `configs/inference/realtime.yaml` still sets 5.
- `extra_margin` is 10 px at 720p and scales with frame height (`engine.py`, `work_out`). Upstream
  uses a fixed 10.

**To upstream.** Replace the module-level mmpose model in `preprocessing.py` with `FaceLandmarker`,
keep S3FD as it is, and drop the three mmlab packages and the `dwpose/` config from the install.
That one change is what lets upstream install on a current Python.

**Checked.** Avatars prepared this way render correctly on both PyTorch versions. **Not checked:**
the landmarks were not compared number for number with mmpose's output on the same frames, because
mmpose was never installed here. Someone upstreaming this should run both on a few frames first.

## 3. The frame stays on the GPU

**Upstream.** `VAE.decode_latents` (`musetalk/models/vae.py:96`) copies every decoded face to the
CPU as a uint8 BGR array. `Avatar.process_frames` (`scripts/realtime_inference.py:212`) then, on a
second thread, deep-copies the full frame, resizes the face with `cv2.resize`, and calls
`get_image_blending` (`musetalk/utils/blending.py:96`), which goes through PIL.

**Here.** `MuseTalkEngine._to_gpu` puts each prepared frame and its blend mask on the GPU once.
`_decode` returns the face as a float tensor, and `_composite` resizes it (bilinear), blends it into
the mouth box with the mask, optionally sharpens it, scales the frame to the output size and copies
that one finished RGB frame to the CPU. It relies on the mask from `get_image_prepare_material`
being zero outside the mouth box, so blending inside the box is all that `get_image_blending` does.
`render_on_cpu` is the original path with upstream's own `get_image_blending`, kept as the reference
and used when a box does not lie inside its frame.

**To upstream.** A `get_image_blending_gpu(body, face, box, mask)` beside the existing function in
`blending.py`, and a `decode_latents` variant that returns the tensor. `_composite` minus the
sharpening and the output scaling is that function.

**Checked.** Every number in the README was measured on the GPU path. **Not checked:** how far its
picture is from `render_on_cpu`'s for the same frame. The two cannot be bit-identical (PIL and
`torch.nn.functional.interpolate` round differently), and no script here compares them.

## 4. Building and loading the UNet faster

**Upstream.** `UNet.__init__` (`musetalk/models/unet.py:29-48`) constructs
`UNet2DConditionModel(**config)`, which fills every weight with random numbers, reads the 3.4 GB
float32 `unet.pth`, then halves it.

**Here.** `engine.py`:

- `_no_random_init()` turns `torch.nn.init`'s fill functions into no-ops while the UNet is
  constructed. Safe only because every weight is then loaded strictly. About 4 s saved.
- `convert_weights.py` writes `unet.fp16.safetensors` once; `_load_unet` reads it straight onto the
  GPU and adopts the tensors as the weights (`load_state_dict(assign=True)`, PyTorch 2.1 and
  later). Without that file, or on PyTorch 2.0, it reads `unet.pth` as upstream does.
- The UNet runs in `channels_last`.

**To upstream.** All three fit inside `UNet.__init__` behind the existing `use_float16` flag; none
changes a result.

## 5. Audio features for a stream

**Upstream.** `AudioProcessor.get_audio_feature` (`musetalk/utils/audio_processor.py:15`) loads a
whole file with librosa, cuts it into 30 s segments and runs `AutoFeatureExtractor` on the CPU.
`get_whisper_chunk` (`:37`) runs the Whisper encoder over all of it, stacks the hidden states, and
slices 10 steps a video frame: `audio_padding_length_left = right = 2` gives 4 steps before the
frame's time and 6 from it on.

**Here.** `musetalk_live/audio.py`, `StreamingAudioFeatures`:

- `push()` appends 16 kHz samples to a rolling 6 s buffer. `features()` computes Whisper's log-mel
  for that buffer on the GPU (`torch.stft` with the extractor's own mel filters; it matches
  `WhisperFeatureExtractor` to 5e-4), runs the encoder, stacks the hidden states the same way and
  takes the same 4 + 6 steps, ending `future_steps` before the newest sample.
- `future_steps` (default 10, which is 200 ms) is new. A frame needs 120 ms of audio after the
  moment it shows, and Whisper's encoder also looks at what follows each step; in a stream nothing
  follows the newest sample. Measured against upstream's offline features for the same speech, the
  last step of the window had a cosine similarity of 0.41 to 0.46 with no extra audio and about
  0.60 with 100 ms more, levelling off near 0.65. The remaining gap is Whisper's absolute position
  encoding, which differs between a rolling buffer and a file. Rendered side by side, mouths at
  200 ms matched the offline ones closely.
- `strength` and `smoothing` are new and off by default (1.0 and 0.0): the first pulls every mouth
  shape toward the silent one, the second mixes in the previous frame's features.

The features are therefore close to upstream's and not equal to them. This is the one place where
the picture can differ from upstream's for the same audio.

**To upstream.** A `StreamingAudioProcessor` beside `AudioProcessor`; nothing existing changes.
`realtime_inference.py`, despite its name, takes an audio file.

## 6. Preparing an avatar, and the rest

- **Preparation** (`MuseTalkEngine.prepare_avatar`) follows `Avatar.prepare_material`
  (`scripts/realtime_inference.py:148`): landmarks, box, 256 px Lanczos crop, masked and reference
  latents (`_latents_for` is `VAE.get_latents_for_unet`, `musetalk/models/vae.py:110`), and the mask
  from `get_image_prepare_material` with `FaceParsing(left_cheek_width=90, right_cheek_width=90)`
  and `mode="jaw"`, upstream's 1.5 defaults. Differences: frames arrive as JPEG bytes and nothing is
  written to disk (upstream writes PNGs, pickles and a `.pt`); the loop runs forward then backward
  without repeating the two end frames (upstream's `frame_list + frame_list[::-1]` shows each end
  frame twice); and the result can be returned as one blob and given back (`prep_cache.py`, an
  `.npz` with pickling off) so the landmark, mask and latent steps are skipped next time.
- **Decoder.** `decoder="taesd"` decodes with `AutoencoderTiny` (madebyollin/taesd): 1.5 ms where
  the full VAE costs about as much as the UNet. The picture is slightly different from the VAE's.
  `decoder="sd-vae"` is upstream's. Encoding always uses the full VAE. Upstream would need one
  option in `VAE`.
- **One frame at a time.** Upstream's `datagen` batches 20 frames (`--batch_size`), which suits a
  file. Here the batch is 1, because a live frame cannot wait for nineteen more.
- **Sharpening** (`restore.py`): GFPGAN v1.4 on the generated region. Not part of MuseTalk; its
  weights have their own open question (`NOTICE.md`).
- **Compiling** (`packaged.py`, `package_models.py`, `engine.compile_models`): the UNet and GFPGAN
  through `torch.export` and AOTInductor, or `torch.compile`. It needs PyTorch 2.16 and so depends
  on sections 1 and 2. The UNet half applies to upstream as it is: `LipModel` in `packaged.py` wraps
  `unet(latent, timesteps, encoder_hidden_states=...)` and nothing else.
- **`renderer.py`** (render thread, idle frames in silence, fades, health numbers), `vad.py`,
  `resample.py`, `pack.py` and `protocol.py` are what a live product needs around the engine. They
  are not candidates for upstream.

## 7. Packages

| | Upstream `requirements.txt` and README | `requirements.lock` here |
| --- | --- | --- |
| Python | 3.10 | 3.12 |
| PyTorch | 2.0.1, CUDA 11.8 | 2.16.0, CUDA 13 |
| diffusers, transformers | 0.30.2, 4.39.2 | 0.44.0, 5.27.1 |
| numpy | 1.23.5 | 2.6.0 |
| mmengine, mmcv, mmdet, mmpose | required | none (section 2) |
| tensorflow, tensorboard, gradio, librosa, moviepy, gdown, omegaconf, ffmpeg-python | required | none: training, the demo and file handling |
| onnxruntime, safetensors | not used | added (sections 2 and 4) |

`requirements-torch-2.0.lock` is the same code on upstream's PyTorch 2.0.1 and Python 3.10, which is
how the "PyTorch 2.0.1" row in the README was measured.

## What would be worth sending, in order

1. Section 1: small, self-contained, and without it upstream cannot load on any PyTorch from 2.6.
2. Section 2: removes the three packages that hold upstream on Python 3.10. Compare the landmarks
   with mmpose's first.
3. Section 4: three local changes inside one constructor.
4. Section 3: a second blending function and a tensor-returning decode.
5. Section 5: a new class; it changes nothing that exists.
