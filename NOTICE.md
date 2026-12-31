# Notices

This is not legal advice. It records what this repository contains, what it downloads, and what the
upstream projects say about each. Check the sources yourself before you ship anything.

## Code in this repository

| Path | From | License |
| --- | --- | --- |
| `musetalk_live/`, the scripts, `tests/` | written for this repository | MIT (`LICENSE`) |
| `vendor/MuseTalk/` | [TMElyralab/MuseTalk](https://github.com/TMElyralab/MuseTalk) at the commit in `REVISIONS.json`: `musetalk/models/unet.py`, `musetalk/utils/blending.py`, `musetalk/utils/face_parsing/`, unchanged | MIT, Copyright (c) 2024 Tencent Music Entertainment Group (`vendor/MuseTalk/LICENSE`) |
| `vendor/gfpgan/` | [TencentARC/GFPGAN](https://github.com/TencentARC/GFPGAN): the two "clean" architecture files | Apache-2.0, Copyright (C) 2021 THL A29 Limited (`vendor/gfpgan/LICENSE`) |

The face-parsing code inside `vendor/MuseTalk/` comes, through MuseTalk, from
[zllrunning/face-parsing.PyTorch](https://github.com/zllrunning/face-parsing.PyTorch) (MIT).

## Model files: downloaded, never included

No weights are in this repository. `fetch_models.py` downloads each file in `models.manifest.json`
from the host and revision named there and checks its sha256.

| File | Source | What its source says |
| --- | --- | --- |
| `musetalkV15/unet.pth`, `musetalk.json` | huggingface.co/TMElyralab/MuseTalk | Code MIT. The weights were trained on HDTF and a private dataset; upstream's NOTICE says: "Please, communicate with the HDTF owner about commercialization issues." |
| `sd-vae/` | stabilityai/sd-vae-ft-mse | MIT |
| `taesd/` | madebyollin/taesd | MIT |
| `whisper/` | openai/whisper-tiny | Apache-2.0 (model card), MIT (code) |
| `dwpose/dw-ll_ucoco_384.onnx` | yzd-v/DWPose | Apache-2.0 |
| `face-parse-bisent/79999_iter.pth` | the mirror MuseTalk's own download script uses | MIT at its origin (zllrunning/face-parsing.PyTorch); the mirror's card says WTFPL |
| `face-parse-bisent/resnet18-5c106cde.pth` | same mirror | BSD-3-Clause (torchvision) |
| `gfpgan/GFPGANv1.4.pth` (optional) | TencentARC/GFPGAN, release v1.3.0 | The repository's Apache-2.0 licence covers the code. The weights were trained on FFHQ, whose images are under non-commercial terms; whether the weights may be used commercially is not settled here |

Two questions are open for commercial use. The MuseTalk weights and HDTF: upstream's commercial-use
FAQ says the code may be used commercially and that "the commercial use of the weights needs to be
confirmed with HDTF" ([MRzzm/HDTF](https://github.com/MRzzm/HDTF)). And the optional GFPGAN weights
and FFHQ, as in the table. Sharpening is off unless you ask for it.

## The sample

`sample/face.mp4` is an AI-generated portrait and `sample/speech.wav` is a synthetic voice. No real
person appears in or is heard in this repository.

## Using this on real people

A lip-synced face says things its owner did not say on camera. Only prepare an avatar of someone who
has agreed to it, and tell viewers when what they see is generated.
