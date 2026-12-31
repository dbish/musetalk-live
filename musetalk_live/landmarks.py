"""Face landmarks with DWPose (ONNX, CPU) and MuseTalk's mouth-region box rule.

Upstream runs the same DWPose model through the mmpose stack. Running the published ONNX export with
onnxruntime gives the same landmarks without mmcv/mmdet/mmpose, which are hard to install on Windows.
This only runs while an avatar is being prepared, so CPU speed is fine.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

INPUT_W, INPUT_H = 288, 384
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
FACE = slice(23, 91)  # the 68 face points inside the 133 whole-body keypoints
MIN_FACE_SCORE = 0.35


class FaceLandmarker:
    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.log_severity_level = 3
        self._session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])

    def face_landmarks(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        """68 face landmarks in frame pixels and their mean confidence.

        Like upstream's top-down call without a detector, the whole frame is the person box.
        """
        h, w = frame_bgr.shape[:2]
        center = np.array([w / 2.0, h / 2.0], dtype=np.float32)
        scale = np.array([w * 1.25, h * 1.25], dtype=np.float32)
        aspect = INPUT_W / INPUT_H
        if scale[0] > scale[1] * aspect:
            scale[1] = scale[0] / aspect
        else:
            scale[0] = scale[1] * aspect
        origin = center - scale / 2.0
        sx, sy = INPUT_W / scale[0], INPUT_H / scale[1]
        matrix = np.array([[sx, 0.0, -origin[0] * sx], [0.0, sy, -origin[1] * sy]], dtype=np.float32)
        crop = cv2.warpAffine(frame_bgr, matrix, (INPUT_W, INPUT_H), flags=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
        tensor = ((rgb - MEAN) / STD).transpose(2, 0, 1)[None]
        simcc_x, simcc_y = self._session.run(None, {"input": tensor})
        x = simcc_x[0].argmax(axis=1) / 2.0
        y = simcc_y[0].argmax(axis=1) / 2.0
        score = np.minimum(simcc_x[0].max(axis=1), simcc_y[0].max(axis=1))
        points = np.stack([x / sx + origin[0], y / sy + origin[1]], axis=1)
        return points[FACE], float(score[FACE].mean())


def mouth_region_box(
    landmarks: np.ndarray, frame_shape: tuple[int, ...], extra_margin: int
) -> tuple[int, int, int, int] | None:
    """MuseTalk's crop: landmark extent, with the top edge mirrored around the nose bridge.

    Follows `get_landmark_and_bbox` plus the v1.5 `extra_margin` below the chin.
    """
    lm = landmarks.astype(np.int32)
    half_y = int(lm[29][1])
    half_dist = int(lm[:, 1].max()) - half_y
    x1, x2 = int(lm[:, 0].min()), int(lm[:, 0].max())
    y1, y2 = max(0, half_y - half_dist), int(lm[:, 1].max())
    y2 = min(y2 + extra_margin, frame_shape[0])
    x2 = min(x2, frame_shape[1])
    if y2 - y1 <= 8 or x2 - x1 <= 8 or x1 < 0:
        return None
    return x1, y1, x2, y2
