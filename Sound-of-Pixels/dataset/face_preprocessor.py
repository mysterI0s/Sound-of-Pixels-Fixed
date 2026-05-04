"""
MediaPipe-based mouth crop extractor.
Extracts 88x88 mouth region crops from video frames for the speech visual stream.
Runs on CPU during data loading. Falls back to zero tensor if no face detected
(instrument-only clips will have no face and should receive zero crops).

Reference: Kartynnik et al. 2019 (MediaPipe Face Mesh), Ma et al. 2021 (88x88 optimal crop).
"""

import numpy as np
import cv2
import torch

# MediaPipe import is guarded so the rest of the codebase can import
# this file even if mediapipe is not installed (graceful fallback).
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("WARNING: mediapipe not installed. Face extraction will return zero crops.")


# MediaPipe canonical mouth landmark indices (outer lip contour)
MOUTH_LANDMARKS = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146
]


class MediaPipeFaceExtractor:
    """
    Thread-unsafe: create one instance per DataLoader worker.
    Each worker calls this in __getitem__ independently.
    """

    def __init__(self, mouth_crop_size=88, expand_ratio=0.6):
        self.crop_size = mouth_crop_size
        self.expand = expand_ratio
        self._face_mesh = None  # lazy init so pickling works for DataLoader

    def _init_face_mesh(self):
        if not MEDIAPIPE_AVAILABLE:
            return
        if self._face_mesh is None:
            mp_face_mesh = mp.solutions.face_mesh
            self._face_mesh = mp_face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.4,
                min_tracking_confidence=0.4,
            )

    def extract_mouth_crop(self, frame_rgb: np.ndarray) -> np.ndarray:
        """
        Args:
            frame_rgb: (H, W, 3) uint8 numpy array in RGB order
        Returns:
            (88, 88, 3) uint8 numpy array — zero array if no face detected
        """
        self._init_face_mesh()
        zero_crop = np.zeros((self.crop_size, self.crop_size, 3), dtype=np.uint8)

        if not MEDIAPIPE_AVAILABLE or self._face_mesh is None:
            return zero_crop

        H, W = frame_rgb.shape[:2]
        results = self._face_mesh.process(frame_rgb)

        if not results.multi_face_landmarks:
            return zero_crop

        lm = results.multi_face_landmarks[0].landmark
        xs = np.array([lm[i].x * W for i in MOUTH_LANDMARKS])
        ys = np.array([lm[i].y * H for i in MOUTH_LANDMARKS])

        cx, cy = xs.mean(), ys.mean()
        w = (xs.max() - xs.min()) * (1.0 + self.expand)
        h = w  # square crop to keep aspect ratio consistent

        x1 = max(0, int(cx - w / 2))
        y1 = max(0, int(cy - h / 2))
        x2 = min(W, int(cx + w / 2))
        y2 = min(H, int(cy + h / 2))

        if x2 <= x1 or y2 <= y1:
            return zero_crop

        crop = frame_rgb[y1:y2, x1:x2]
        if crop.size == 0:
            return zero_crop

        return cv2.resize(crop, (self.crop_size, self.crop_size),
                          interpolation=cv2.INTER_LINEAR)

    def extract_sequence(self, frames: list) -> np.ndarray:
        """
        Args:
            frames: list of T (H, W, 3) uint8 numpy arrays
        Returns:
            (T, 88, 88, 3) uint8 numpy array
        """
        crops = [self.extract_mouth_crop(f) for f in frames]
        return np.stack(crops, axis=0)

    def extract_sequence_tensor(self, frames: list) -> torch.Tensor:
        """
        Args:
            frames: list of T (H, W, 3) uint8 numpy arrays
        Returns:
            (T, 3, 88, 88) float32 tensor normalized to [0, 1]
        """
        crops = self.extract_sequence(frames)          # (T, 88, 88, 3)
        tensor = torch.from_numpy(crops).float() / 255.0
        return tensor.permute(0, 3, 1, 2)             # (T, 3, 88, 88)
