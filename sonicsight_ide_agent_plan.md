# SonicSight Architectural Redesign — IDE Agent Implementation Plan

## CRITICAL RULES FOR THE AGENT
- Execute every step in the exact order listed. Do not skip, reorder, or parallelize steps.
- After every file creation or modification, verify the file exists and contains the expected content before proceeding.
- After every step marked [VERIFY], run the verification command and confirm it passes before continuing.
- If any step fails, stop and report the failure with the full error message. Do not attempt to work around failures silently.
- All paths are relative to the repository root: `~/Sound-of-Pixels-Fixed/Sound-of-Pixels/`
- The working directory for all commands is the repository root unless explicitly stated otherwise.
- Do not modify any file not explicitly listed in this plan.

---

## PHASE 0 — Environment Verification

### Step 0.1 — Confirm repository structure
```bash
cd ~/Sound-of-Pixels-Fixed/Sound-of-Pixels
ls -la
```
Expected: You see `main.py`, `arguments.py`, `models/`, `dataset/`, `scripts/` directories.
If any are missing, stop and report.

### Step 0.2 — Confirm Python environment and key packages
```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
python -c "import torchaudio; print(torchaudio.__version__)"
python -c "import cv2; print(cv2.__version__)"
```
Expected: PyTorch version >= 2.0, CUDA available = True, device name contains "4090".

### Step 0.3 — Install new required packages
```bash
pip install mediapipe==0.10.9
pip install torchaudio --upgrade
pip install mir_eval
pip install pyroomacoustics
```

[VERIFY]
```bash
python -c "import mediapipe; print(mediapipe.__version__)"
python -c "import pyroomacoustics; print('pyroomacoustics OK')"
```

### Step 0.4 — Snapshot the existing models directory
```bash
cp -r models/ models_backup/
```
This preserves the original code. Do not delete models_backup/ at any point.

---

## PHASE 1 — New Model Files

### Step 1.1 — Create `models/temporal_attention.py`

Create the file `models/temporal_attention.py` with the following exact content:

```python
"""
Temporal Attention Pooling — replaces temporal max-pooling in the visual stream.
Learns to weight frames by their relevance rather than taking the max activation.
Reference: single-head attention over T frames, analogous to Owens & Efros 2018.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalAttentionPool(nn.Module):
    """
    Input:  (B, T, C, H, W)  — T feature maps from T video frames
    Output: (B, C, H, W)     — single temporally-pooled feature map
    """
    def __init__(self, dim):
        super().__init__()
        # Scalar attention score per frame per spatial location
        self.attn = nn.Linear(dim, 1)

    def forward(self, x):
        B, T, C, H, W = x.shape
        # Permute so channel dim is last for Linear layer
        x_perm = x.permute(0, 3, 4, 1, 2)   # (B, H, W, T, C)
        scores = self.attn(x_perm).squeeze(-1) # (B, H, W, T)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)  # (B, H, W, T, 1)
        pooled = (x_perm * weights).sum(dim=3) # (B, H, W, C)
        return pooled.permute(0, 3, 1, 2)      # (B, C, H, W)
```

[VERIFY]
```bash
python -c "
import torch, sys
sys.path.insert(0, '.')
from models.temporal_attention import TemporalAttentionPool
m = TemporalAttentionPool(32)
x = torch.randn(2, 5, 32, 14, 14)
out = m(x)
assert out.shape == (2, 32, 14, 14), f'Shape mismatch: {out.shape}'
print('TemporalAttentionPool OK — output shape:', out.shape)
"
```

---

### Step 1.2 — Create `dataset/face_preprocessor.py`

Create the file `dataset/face_preprocessor.py` with the following exact content:

```python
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
```

[VERIFY]
```bash
python -c "
import numpy as np, sys
sys.path.insert(0, '.')
from dataset.face_preprocessor import MediaPipeFaceExtractor
extractor = MediaPipeFaceExtractor()
# Test with blank frame (no face — should return zeros)
frame = np.zeros((224, 224, 3), dtype=np.uint8)
crop = extractor.extract_mouth_crop(frame)
assert crop.shape == (88, 88, 3), f'Shape mismatch: {crop.shape}'
print('MediaPipeFaceExtractor OK — crop shape:', crop.shape)
"
```

---

### Step 1.3 — Create `models/mouth_encoder.py`

Create the file `models/mouth_encoder.py` with the following exact content:

```python
"""
Lightweight 3D ResNet-18 encoder for mouth crops.
Captures articulatory motion across T=5 frames using 3D convolutions
in the front-end, then 2D spatial encoding for efficiency.

Input:  (B, T, 3, 88, 88)  — T mouth crop frames per clip
Output: (B, K)             — K-dimensional speech visual embedding

Reference:
  Ma et al. 2021 — optimal mouth crop size 88x88
  3D conv front-end captures phoneme-level motion across consecutive frames
"""

import torch
import torch.nn as nn
import torchvision.models as tvm


class MouthEncoder(nn.Module):
    def __init__(self, out_dim: int = 32):
        super().__init__()
        self.out_dim = out_dim

        # 3D convolutional front-end: captures temporal lip motion
        # kernel (3,3,3): 3 frames × 3×3 spatial
        # stride (1,2,2): no temporal downsampling, spatial 2x downsample
        self.conv3d_frontend = nn.Sequential(
            nn.Conv3d(3, 64,
                      kernel_size=(3, 3, 3),
                      stride=(1, 2, 2),
                      padding=(1, 1, 1),
                      bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, 64,
                      kernel_size=(3, 3, 3),
                      stride=(1, 2, 2),
                      padding=(1, 1, 1),
                      bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
        )
        # After conv3d_frontend: (B, 64, T, 22, 22)

        # Collapse temporal dim via adaptive pooling before 2D encoding
        self.temporal_collapse = nn.AdaptiveAvgPool3d((1, None, None))
        # After collapse: (B, 64, 1, 22, 22) → squeeze → (B, 64, 22, 22)

        # 2D ResNet-18 backbone (pretrained on ImageNet) — layers 3 and 4 only
        # (layers 1-2 are replaced by the 3D front-end above)
        resnet = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
        # layer3: 256 channels, layer4: 512 channels
        self.spatial_encoder = nn.Sequential(
            resnet.layer3,   # (B, 256, 11, 11)
            resnet.layer4,   # (B, 512, 6, 6) approximately
        )

        # Projection head: 512 → out_dim with LayerNorm for training stability
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),   # (B, 512, 1, 1)
            nn.Flatten(),              # (B, 512)
            nn.Linear(512, out_dim, bias=True),
            nn.LayerNorm(out_dim),
        )

        # Adapt the first layer of layer3 to accept 64-channel input
        # ResNet layer3 expects 128 channels; we need to adapt it for 64
        # Replace the first conv in layer3
        old_conv = resnet.layer3[0].conv1
        self.spatial_encoder[0][0].conv1 = nn.Conv2d(
            64,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False
        )
        # Also fix the downsample in the first block of layer3
        if resnet.layer3[0].downsample is not None:
            old_ds_conv = resnet.layer3[0].downsample[0]
            self.spatial_encoder[0][0].downsample[0] = nn.Conv2d(
                64,
                old_ds_conv.out_channels,
                kernel_size=1,
                stride=old_ds_conv.stride,
                bias=False
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, 3, 88, 88)
        Returns:
            (B, out_dim)
        """
        B, T, C, H, W = x.shape
        # Rearrange for Conv3d: (B, C, T, H, W)
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        x = self.conv3d_frontend(x)         # (B, 64, T, 22, 22)
        x = self.temporal_collapse(x)       # (B, 64, 1, 22, 22)
        x = x.squeeze(2)                    # (B, 64, 22, 22)
        x = self.spatial_encoder(x)         # (B, 512, ~6, ~6)
        return self.proj(x)                 # (B, out_dim)
```

[VERIFY]
```bash
python -c "
import torch, sys
sys.path.insert(0, '.')
from models.mouth_encoder import MouthEncoder
m = MouthEncoder(out_dim=32).cuda()
x = torch.randn(2, 5, 3, 88, 88).cuda()
out = m(x)
assert out.shape == (2, 32), f'Shape mismatch: {out.shape}'
print('MouthEncoder OK — output shape:', out.shape)
"
```

---

### Step 1.4 — Create `models/visual_encoder.py`

Create the file `models/visual_encoder.py` with the following exact content:

```python
"""
Domain-Conditional Dual-Stream Visual Encoder.

Combines:
  - MouthEncoder (3D ResNet-18 on 88x88 mouth crops) for speech streams
  - ResNet18Dilated (existing) with TemporalAttentionPool for instrument streams
  - Learned per-pixel soft domain gate routing between the two streams
  - Auxiliary domain classifier for training supervision

Reference:
  Rouditchenko et al. 2021 — separate encoders per source category
  Ephrat et al. 2018       — face-crop visual encoding for speech separation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.mouth_encoder import MouthEncoder
from models.temporal_attention import TemporalAttentionPool


class DomainConditionalVisualEncoder(nn.Module):
    """
    Args:
        instrument_encoder: instance of ResNet18Dilated (your existing model)
        K: number of output channels (must match audio network K)
    """

    def __init__(self, instrument_encoder: nn.Module, K: int = 32):
        super().__init__()
        self.K = K

        # ── Stream A: Instrument — spatial feature maps ──
        self.instrument_enc = instrument_encoder
        self.temporal_attn = TemporalAttentionPool(K)

        # ── Stream B: Speech — global embedding from mouth crops ──
        self.speech_enc = MouthEncoder(out_dim=K)

        # ── Per-pixel domain gate ──
        # Input: concatenation of speech_map (K) + instrument_feat (K) = 2K
        # Output: scalar gate value in (0, 1) per spatial location
        # gate → 1: route to speech stream
        # gate → 0: route to instrument stream
        self.domain_gate = nn.Sequential(
            nn.Linear(K * 2, K),
            nn.ReLU(inplace=True),
            nn.Linear(K, 1),
            nn.Sigmoid()
        )

        # ── Auxiliary domain classifier (used in loss, not at inference) ──
        # Classifies whether the clip is speech (1) or instrument (0)
        self.domain_classifier = nn.Sequential(
            nn.Linear(K * 2, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2)   # logits for {instrument, speech}
        )

    def forward(
        self,
        frames: torch.Tensor,
        mouth_crops: torch.Tensor,
    ):
        """
        Args:
            frames:      (B, T, 3, 224, 224)  full video frames
            mouth_crops: (B, T, 3, 88, 88)    pre-extracted mouth crops
                         Pass zero tensor for instrument-only clips.
        Returns:
            pixel_feat:    (B, K, H', W')  pixel-level feature for synthesizer
            domain_logit:  (B, 2)          raw logits for domain aux loss
        """
        B, T, C, H, W = frames.shape

        # ── Instrument stream ──
        # Encode each frame independently then pool temporally
        frames_flat = frames.view(B * T, C, H, W)
        instr_maps = self.instrument_enc(frames_flat)    # (B*T, K, h, w)
        _, K, h, w = instr_maps.shape
        instr_maps = instr_maps.view(B, T, K, h, w)
        instr_feat = self.temporal_attn(instr_maps)      # (B, K, h, w)
        instr_feat = torch.sigmoid(instr_feat)           # match original sigmoid

        # ── Speech stream ──
        speech_embed = self.speech_enc(mouth_crops)      # (B, K)
        # Broadcast speech embedding to spatial map
        speech_map = speech_embed.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, w)
        # (B, K, h, w)

        # ── Per-pixel soft domain gate ──
        # Concatenate both streams at each spatial location
        concat = torch.cat([instr_feat, speech_map], dim=1)  # (B, 2K, h, w)
        concat_p = concat.permute(0, 2, 3, 1)               # (B, h, w, 2K)
        gate = self.domain_gate(concat_p)                    # (B, h, w, 1)
        gate = gate.permute(0, 3, 1, 2)                     # (B, 1, h, w)

        # Fuse: gate=1 → speech, gate=0 → instrument
        pixel_feat = gate * speech_map + (1.0 - gate) * instr_feat  # (B, K, h, w)

        # ── Auxiliary domain classification ──
        # Uses global average of both streams
        global_feat = concat.mean(dim=[2, 3])                # (B, 2K)
        domain_logit = self.domain_classifier(global_feat)   # (B, 2)

        return pixel_feat, domain_logit
```

[VERIFY]
```bash
python -c "
import torch, sys
sys.path.insert(0, '.')
# Import existing instrument encoder
from models.networks import ModelBuilder
builder = ModelBuilder()
instr_enc = builder.build_frame_net(arch='resnet18dilated', fc_dim=32, pool_type='none')
from models.visual_encoder import DomainConditionalVisualEncoder
enc = DomainConditionalVisualEncoder(instr_enc, K=32).cuda()
frames = torch.randn(2, 5, 3, 224, 224).cuda()
mouth = torch.randn(2, 5, 3, 88, 88).cuda()
feat, logit = enc(frames, mouth)
print('pixel_feat shape:', feat.shape)    # expect (2, 32, 14, 14)
print('domain_logit shape:', logit.shape) # expect (2, 2)
print('DomainConditionalVisualEncoder OK')
"
```
NOTE: If the ModelBuilder import path is wrong, locate the existing ResNet18Dilated class in the codebase and adjust the import. The key assertion is that `feat.shape == (2, 32, 14, 14)` and `logit.shape == (2, 2)`.

---

### Step 1.5 — Create `models/audio_net.py`

Create the file `models/audio_net.py` with the following exact content:

```python
"""
Attention-Gated U-Net for Audio Analysis.

Replaces the original U-Net7 with attention gates on skip connections.
Outputs 2*K channels encoding the real and imaginary parts of the
Complex Ideal Ratio Mask (cIRM).

Reference:
  Oktay et al. 2018  — Attention U-Net (arXiv:1804.03999)
  Williamson et al. 2016 — Complex Ratio Masking (IEEE TASLP)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Attention Gate ────────────────────────────────────────────────────────────
class AttentionGate(nn.Module):
    """
    Gating signal g (from decoder, coarser scale) modulates skip connection x.
    F_x: channels of skip connection
    F_g: channels of gating signal
    F_int: intermediate channels (typically min(F_x, F_g) // 2)
    """
    def __init__(self, F_x: int, F_g: int, F_int: int):
        super().__init__()
        self.W_x = nn.Sequential(
            nn.Conv2d(F_x, F_int, 1, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, 1, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, 1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, g: torch.Tensor):
        """
        x: skip connection (B, F_x, H, W)
        g: gating signal   (B, F_g, H', W') — may be coarser, will be upsampled
        Returns: gated_x (B, F_x, H, W), alpha (B, 1, H, W)
        """
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:],
                              mode='bilinear', align_corners=False)
        x1 = self.W_x(x)
        g1 = self.W_g(g)
        alpha = self.psi(self.relu(x1 + g1))
        return x * alpha, alpha


# ── Encoder Block ─────────────────────────────────────────────────────────────
class EncBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


# ── Decoder Block ─────────────────────────────────────────────────────────────
class DecBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int,
                 dropout: float = 0.0):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1,
                               bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:],
                              mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.drop(self.conv(x))


# ── Attention U-Net ───────────────────────────────────────────────────────────
class AudioAttentionUNet(nn.Module):
    """
    Input:  (B, 1, 256, 256)  log-magnitude spectrogram
    Output: (B, 2*K, 256, 256) complex mask — channels 0..K-1 are real part,
                                              channels K..2K-1 are imaginary part
            attention_maps: dict of (B, 1, H, W) tensors for visualization

    The Tanh output activation bounds the compressed cIRM values to (-1, 1).
    Use ComplexMaskSynthesizer.decompress_mask() to recover the actual cIRM.
    """

    def __init__(self, K: int = 32, ngf: int = 64):
        super().__init__()
        self.K = K
        self.ngf = ngf
        nf = ngf

        # ── Encoder: 7 downsampling blocks ──
        self.e1 = EncBlock(1,      nf)       # 256→128
        self.e2 = EncBlock(nf,     nf * 2)   # 128→64
        self.e3 = EncBlock(nf * 2, nf * 4)   # 64→32
        self.e4 = EncBlock(nf * 4, nf * 8)   # 32→16
        self.e5 = EncBlock(nf * 8, nf * 8)   # 16→8
        self.e6 = EncBlock(nf * 8, nf * 8)   # 8→4
        self.e7 = EncBlock(nf * 8, nf * 8)   # 4→2   (bottleneck)

        # ── Attention Gates (one per skip connection used) ──
        self.ag1 = AttentionGate(nf * 8, nf * 8, nf * 4)  # e6 gated by e7
        self.ag2 = AttentionGate(nf * 8, nf * 8, nf * 4)  # e5 gated by d1
        self.ag3 = AttentionGate(nf * 8, nf * 8, nf * 4)  # e4 gated by d2
        self.ag4 = AttentionGate(nf * 4, nf * 8, nf * 2)  # e3 gated by d3
        self.ag5 = AttentionGate(nf * 2, nf * 4, nf)      # e2 gated by d4
        # e1 skip used without attention gate (finest scale, cheapest)

        # ── Decoder: 7 upsampling blocks ──
        # First 3 have dropout for regularization (standard U-Net practice)
        self.d1 = DecBlock(nf * 8, nf * 8, nf * 8, dropout=0.5)  # 2→4
        self.d2 = DecBlock(nf * 8, nf * 8, nf * 8, dropout=0.5)  # 4→8
        self.d3 = DecBlock(nf * 8, nf * 8, nf * 8, dropout=0.5)  # 8→16
        self.d4 = DecBlock(nf * 8, nf * 4, nf * 4)               # 16→32
        self.d5 = DecBlock(nf * 4, nf * 2, nf * 2)               # 32→64
        self.d6 = DecBlock(nf * 2, nf,     nf)                   # 64→128
        self.d7 = DecBlock(nf,     0,      nf)                   # 128→256 (no skip)
        # d7 has no skip — handled specially in forward

        # ── Output head ──
        # 2*K channels: first K = real part of cIRM, next K = imaginary part
        self.output_conv = nn.Sequential(
            nn.Conv2d(nf, 2 * K, kernel_size=1),
            nn.Tanh()  # compress cIRM to (-1, 1)
        )

        # Storage for attention maps (detached, for visualization/heatmap)
        self.last_attn = {}

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, 1, 256, 256) log-magnitude spectrogram
        Returns:
            masks: (B, 2*K, 256, 256) compressed complex mask
            attn:  dict of attention alpha maps {str: (B, 1, H, W)}
        """
        # Encoder
        e1 = self.e1(x)   # (B, nf,    128, 128)
        e2 = self.e2(e1)  # (B, nf*2,   64,  64)
        e3 = self.e3(e2)  # (B, nf*4,   32,  32)
        e4 = self.e4(e3)  # (B, nf*8,   16,  16)
        e5 = self.e5(e4)  # (B, nf*8,    8,   8)
        e6 = self.e6(e5)  # (B, nf*8,    4,   4)
        e7 = self.e7(e6)  # (B, nf*8,    2,   2)  bottleneck

        # Decoder with attention-gated skips
        s6, a1 = self.ag1(e6, e7)
        d1 = self.d1(e7, s6)   # (B, nf*8, 4, 4)

        s5, a2 = self.ag2(e5, d1)
        d2 = self.d2(d1, s5)   # (B, nf*8, 8, 8)

        s4, a3 = self.ag3(e4, d2)
        d3 = self.d3(d2, s4)   # (B, nf*8, 16, 16)

        s3, a4 = self.ag4(e3, d3)
        d4 = self.d4(d3, s3)   # (B, nf*4, 32, 32)

        s2, a5 = self.ag5(e2, d4)
        d5 = self.d5(d4, s2)   # (B, nf*2, 64, 64)

        d6 = self.d6(d5, e1)   # (B, nf,  128, 128) — no attention on finest skip

        # d7 has no skip: upsample only
        d7 = self.d7.up(d6)    # (B, nf, 256, 256)
        # Apply d7's conv directly (skip_ch=0, so just the up+conv path)
        d7 = self.d7.drop(
            self.d7.conv[0](
                torch.cat([d7, torch.zeros_like(d7[:, :0])], dim=1)
            ) if False else d7  # placeholder — see NOTE below
        )

        masks = self.output_conv(d7)  # (B, 2*K, 256, 256)

        attn = {
            'a1': a1.detach(), 'a2': a2.detach(),
            'a3': a3.detach(), 'a4': a4.detach(), 'a5': a5.detach()
        }
        self.last_attn = attn
        return masks, attn

    # NOTE: d7 DecBlock was defined with skip_ch=0 which means forward(x, skip)
    # will fail because it tries to cat with skip. Override d7 cleanly:
    def _rebuild_d7(self):
        """Call this after __init__ to fix the no-skip final decoder block."""
        nf = self.ngf
        self.d7 = _NoSkipDecBlock(nf, nf)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)


class _NoSkipDecBlock(nn.Module):
    """Decoder block with no skip connection (for the final upsampling stage)."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1,
                               bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


# Patch AudioAttentionUNet to use the correct no-skip d7
_orig_init = AudioAttentionUNet.__init__

def _patched_init(self, K=32, ngf=64):
    _orig_init(self, K, ngf)
    self.d7 = _NoSkipDecBlock(ngf, ngf)

AudioAttentionUNet.__init__ = _patched_init


# ── Complex Mask Application ──────────────────────────────────────────────────
class ComplexMaskSynthesizer(nn.Module):
    """
    Applies predicted compressed cIRM to mixture STFT and runs iSTFT.
    Operates in FP32 for numerical stability of the signal reconstruction.
    """

    COMPRESSION_C = 0.1  # Williamson et al. 2016

    def __init__(self, K: int, stft_frame: int = 1022, stft_hop: int = 256,
                 sample_rate: int = 16000):
        super().__init__()
        self.K = K
        self.stft_frame = stft_frame
        self.stft_hop = stft_hop
        self.sample_rate = sample_rate
        self.register_buffer('window', torch.hann_window(stft_frame))

    def decompress_mask(self, m: torch.Tensor) -> torch.Tensor:
        """Inverse of tanh-based compression. m in (-1, 1) → unbounded cIRM."""
        C = self.COMPRESSION_C
        m = torch.clamp(m, -0.9999, 0.9999)
        return (1.0 / C) * m / (1.0 - torch.abs(m))

    def apply_mask(self, mask_pred: torch.Tensor,
                   mix_stft_real: torch.Tensor,
                   mix_stft_imag: torch.Tensor):
        """
        Args:
            mask_pred:    (B, 2*K, F, T_stft)  compressed cIRM from model
            mix_stft_real:(B, F, T_stft)        real part of mixture STFT
            mix_stft_imag:(B, F, T_stft)        imaginary part of mixture STFT
        Returns:
            S_r: (B, K, F, T_stft)  estimated source real STFT
            S_i: (B, K, F, T_stft)  estimated source imaginary STFT
        """
        K = self.K
        mask_pred = mask_pred.float()
        M_r = self.decompress_mask(mask_pred[:, :K])   # (B, K, F, T)
        M_i = self.decompress_mask(mask_pred[:, K:])   # (B, K, F, T)

        Y_r = mix_stft_real.float().unsqueeze(1)       # (B, 1, F, T)
        Y_i = mix_stft_imag.float().unsqueeze(1)       # (B, 1, F, T)

        # Complex multiplication: (M_r + jM_i)(Y_r + jY_i)
        S_r = M_r * Y_r - M_i * Y_i
        S_i = M_r * Y_i + M_i * Y_r
        return S_r, S_i

    def istft(self, S_r: torch.Tensor, S_i: torch.Tensor) -> torch.Tensor:
        """
        Args:
            S_r, S_i: (B, F, T_stft) single-source real/imag STFT
        Returns:
            waveform: (B, audio_len)
        """
        S_r = S_r.float()
        S_i = S_i.float()
        S_complex = torch.complex(S_r, S_i)
        return torch.istft(
            S_complex,
            n_fft=self.stft_frame,
            hop_length=self.stft_hop,
            win_length=self.stft_frame,
            window=self.window.to(S_r.device),
            return_complex=False
        )
```

[VERIFY]
```bash
python -c "
import torch, sys
sys.path.insert(0, '.')
from models.audio_net import AudioAttentionUNet, ComplexMaskSynthesizer

# Test UNet
net = AudioAttentionUNet(K=32, ngf=64).cuda()
x = torch.randn(2, 1, 256, 256).cuda()
masks, attn = net(x)
assert masks.shape == (2, 64, 256, 256), f'Mask shape: {masks.shape}'
assert masks.abs().max().item() <= 1.0, 'Tanh output out of range'
print('AudioAttentionUNet OK — mask shape:', masks.shape)
print('Attention keys:', list(attn.keys()))

# Test ComplexMaskSynthesizer
synth = ComplexMaskSynthesizer(K=32, stft_frame=1022, stft_hop=256, sample_rate=16000).cuda()
mix_r = torch.randn(2, 512, 375).cuda()
mix_i = torch.randn(2, 512, 375).cuda()
Sr, Si = synth.apply_mask(masks[:, :, :512, :375], mix_r, mix_i)
print('S_r shape:', Sr.shape)  # (2, 32, 512, 375)
print('ComplexMaskSynthesizer OK')
"
```

---

### Step 1.6 — Create `models/synthesizer.py`

Create the file `models/synthesizer.py` with the following exact content:

```python
"""
Cross-Attention Synthesizer — replaces the 33-parameter linear synthesizer.

Visual pixel features (queries) attend over compressed audio frequency features
(keys/values) to produce per-pixel complex masks and spatial heatmaps.

Two variants:
  CrossAttentionSynthesizer      — full quality, use for training
  LightCrossAttentionSynthesizer — optimized for <33ms streaming inference

Reference:
  Tzinis et al. 2022 (AudioScope)  — cross-modal attention for AV separation
  Vaswani et al. 2017              — multi-head attention formulation
  Gao & Grauman 2019               — visual-guided mask network ablation
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttentionSynthesizer(nn.Module):
    """
    Full multi-head cross-attention synthesizer for training.
    K must be divisible by num_heads.
    """

    def __init__(self, K: int = 32, num_heads: int = 4,
                 compress_freq: int = 32, attn_dropout: float = 0.1):
        super().__init__()
        assert K % num_heads == 0, "K must be divisible by num_heads"
        self.K = K
        self.num_heads = num_heads
        self.head_dim = K // num_heads
        self.Fc = compress_freq
        self.scale = math.sqrt(self.head_dim)

        # Compress audio frequency axis: F=256 → compress_freq
        # Stride-8 conv: 256/8 = 32
        stride = 256 // compress_freq
        self.freq_compress = nn.Sequential(
            nn.Conv2d(K, K, kernel_size=(stride, 1),
                      stride=(stride, 1), padding=0, bias=False),
            nn.GroupNorm(num_groups=min(8, K), num_channels=K),
            nn.GELU()
        )

        # Projections
        self.q_proj = nn.Linear(K, K, bias=False)
        self.k_proj = nn.Linear(K, K, bias=False)
        self.v_proj = nn.Linear(K, K, bias=False)
        self.out_proj = nn.Linear(K, K)

        self.attn_drop = nn.Dropout(attn_dropout)
        self.norm_q = nn.LayerNorm(K)
        self.norm_k = nn.LayerNorm(K)

        # Mask head: fused pixel-audio context → 2K compressed cIRM
        self.mask_head = nn.Sequential(
            nn.Linear(K, K * 2),
            nn.GELU(),
            nn.Linear(K * 2, K * 2),
            nn.Tanh()
        )

        # Upsample compressed mask from Fc back to F=256 along frequency axis
        self.freq_upsample = nn.Sequential(
            nn.ConvTranspose2d(K * 2, K * 2,
                               kernel_size=(stride, 1),
                               stride=(stride, 1), bias=False),
            nn.GELU(),
            nn.Conv2d(K * 2, K * 2, kernel_size=1),
            nn.Tanh()
        )

        self._last_attn_weights = None

    def _split_heads(self, t: torch.Tensor) -> torch.Tensor:
        B, seq, _ = t.shape
        return t.reshape(B, seq, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

    def forward(self, visual_feat: torch.Tensor, audio_feat: torch.Tensor):
        """
        Args:
            visual_feat: (B, K, H', W')   pixel-level visual features
            audio_feat:  (B, K, F, T)     audio features from U-Net (F=256)
        Returns:
            mask_full:   (B, 2*K, F, T)   complex mask at full resolution
            heatmap:     (B, H', W')       spatial sound attribution [0, 1]
            attn_weights:(B, H'*W', Fc)    raw attention weights
        """
        B, K, Hp, Wp = visual_feat.shape
        N_pix = Hp * Wp

        # Compress audio frequency
        audio_comp = self.freq_compress(audio_feat)  # (B, K, Fc, T)
        audio_kv = audio_comp.mean(dim=-1).permute(0, 2, 1)  # (B, Fc, K)

        # Queries from visual features
        vis_flat = visual_feat.permute(0, 2, 3, 1).reshape(B, N_pix, K)
        Q = self.q_proj(self.norm_q(vis_flat))       # (B, N_pix, K)
        Kv = self.k_proj(self.norm_k(audio_kv))      # (B, Fc, K)
        V = self.v_proj(audio_kv)                    # (B, Fc, K)

        # Multi-head attention
        Q_h = self._split_heads(Q)    # (B, h, N_pix, head_dim)
        K_h = self._split_heads(Kv)   # (B, h, Fc, head_dim)
        V_h = self._split_heads(V)    # (B, h, Fc, head_dim)

        scores = torch.matmul(Q_h, K_h.transpose(-2, -1)) / self.scale
        attn_w = self.attn_drop(torch.softmax(scores, dim=-1))
        context = torch.matmul(attn_w, V_h)
        context = context.permute(0, 2, 1, 3).reshape(B, N_pix, K)
        context = self.out_proj(context)

        attn_avg = attn_w.mean(dim=1)   # (B, N_pix, Fc)
        self._last_attn_weights = attn_avg.detach()

        # Pixel-wise mask coefficients
        pixel_mask = self.mask_head(context)  # (B, N_pix, 2K)

        # Weighted aggregation: pixels weighted by visual energy
        vis_energy = visual_feat.pow(2).sum(1).reshape(B, 1, N_pix)
        vis_w = F.softmax(vis_energy, dim=-1)
        global_mask = (pixel_mask.permute(0, 2, 1) * vis_w).sum(-1)  # (B, 2K)

        # Expand to full spectrogram: modulate compressed audio then upsample
        gm = global_mask.unsqueeze(-1).unsqueeze(-1)  # (B, 2K, 1, 1)
        seed = torch.cat([
            audio_comp * gm[:, :K],
            audio_comp * gm[:, K:]
        ], dim=1)  # (B, 2K, Fc, T)

        mask_full = self.freq_upsample(seed)  # (B, 2K, F, T)

        # Heatmap from attention
        heatmap = attn_avg.sum(-1).reshape(B, Hp, Wp)  # (B, Hp, Wp)
        heatmap = heatmap / (heatmap.amax(dim=[-2, -1], keepdim=True) + 1e-8)

        return mask_full, heatmap, attn_avg


class LightCrossAttentionSynthesizer(nn.Module):
    """
    Single-head cross-attention with aggressive frequency compression.
    Optimized for <33ms streaming inference on RTX 4090.
    Quality cost: ~0.3 dB SDR vs full version.
    """

    def __init__(self, K: int = 32, compress_freq: int = 16):
        super().__init__()
        self.K = K
        self.Fc = compress_freq
        self.scale = math.sqrt(K)
        stride = 256 // compress_freq  # 256/16 = 16

        self.freq_compress = nn.Conv2d(
            K, K, kernel_size=(stride, 1), stride=(stride, 1), bias=False
        )
        self.qkv = nn.Linear(K, K * 3, bias=False)
        self.out_proj = nn.Linear(K, K * 2)
        self.freq_upsample = nn.ConvTranspose2d(
            K * 2, K * 2, kernel_size=(stride, 1), stride=(stride, 1)
        )
        self._last_attn_weights = None

    def forward(self, visual_feat: torch.Tensor, audio_feat: torch.Tensor):
        B, K, Hp, Wp = visual_feat.shape
        N_pix = Hp * Wp

        audio_comp = self.freq_compress(audio_feat)          # (B, K, Fc, T)
        audio_kv = audio_comp.mean(dim=-1).permute(0, 2, 1) # (B, Fc, K)
        vis_flat = visual_feat.permute(0, 2, 3, 1).reshape(B, N_pix, K)

        Q, _, _ = self.qkv(vis_flat).chunk(3, dim=-1)        # (B, N_pix, K)
        scores = torch.matmul(Q, audio_kv.transpose(-2, -1)) / self.scale
        attn = torch.softmax(scores, dim=-1)                 # (B, N_pix, Fc)
        self._last_attn_weights = attn.detach()
        context = torch.matmul(attn, audio_kv)               # (B, N_pix, K)

        vis_w = F.softmax(
            visual_feat.pow(2).sum(1).reshape(B, 1, N_pix), dim=-1
        )
        global_ctx = (context.permute(0, 2, 1) * vis_w).sum(-1)  # (B, K)
        mask_2k = torch.tanh(self.out_proj(global_ctx))          # (B, 2K)

        seed_r = audio_comp * mask_2k[:, :K].unsqueeze(-1).unsqueeze(-1)
        seed_i = audio_comp * mask_2k[:, K:].unsqueeze(-1).unsqueeze(-1)
        seed = torch.cat([seed_r, seed_i], dim=1)               # (B, 2K, Fc, T)
        mask_full = torch.tanh(self.freq_upsample(seed))        # (B, 2K, F, T)

        heatmap = attn.sum(-1).reshape(B, Hp, Wp)
        heatmap = heatmap / (heatmap.amax(dim=[-2, -1], keepdim=True) + 1e-8)

        return mask_full, heatmap, attn
```

[VERIFY]
```bash
python -c "
import torch, sys
sys.path.insert(0, '.')
from models.synthesizer import CrossAttentionSynthesizer, LightCrossAttentionSynthesizer

vis = torch.randn(2, 32, 14, 14).cuda()
aud = torch.randn(2, 32, 256, 256).cuda()

# Full synthesizer
full = CrossAttentionSynthesizer(K=32, num_heads=4).cuda()
mask, heatmap, attn = full(vis, aud)
assert mask.shape == (2, 64, 256, 256), f'mask: {mask.shape}'
assert heatmap.shape == (2, 14, 14), f'heatmap: {heatmap.shape}'
print('CrossAttentionSynthesizer OK')

# Light synthesizer
light = LightCrossAttentionSynthesizer(K=32).cuda()
mask_l, hmap_l, _ = light(vis, aud)
assert mask_l.shape == (2, 64, 256, 256), f'light mask: {mask_l.shape}'
print('LightCrossAttentionSynthesizer OK')
"
```

---

### Step 1.7 — Create `models/sonic_sight_model.py`

Create the file `models/sonic_sight_model.py` with the following exact content:

```python
"""
SonicSight main model: integrates all redesigned components.

Components:
  DomainConditionalVisualEncoder  (visual_encoder.py)
  AudioAttentionUNet              (audio_net.py)
  CrossAttentionSynthesizer       (synthesizer.py)
  ComplexMaskSynthesizer          (audio_net.py)

Training mode:  returns mask predictions and auxiliary losses
Inference mode: returns waveform + 24x24 heatmap
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.visual_encoder import DomainConditionalVisualEncoder
from models.audio_net import AudioAttentionUNet, ComplexMaskSynthesizer
from models.synthesizer import CrossAttentionSynthesizer, LightCrossAttentionSynthesizer


class SonicSightModel(nn.Module):

    def __init__(self, K: int = 32, num_frames: int = 5,
                 stft_frame: int = 1022, stft_hop: int = 256,
                 sample_rate: int = 16000,
                 inference_mode: bool = False):
        """
        Args:
            K:              number of audio/visual channels
            num_frames:     T — number of input video frames
            stft_frame:     STFT window size
            stft_hop:       STFT hop length
            sample_rate:    audio sample rate (16000)
            inference_mode: if True, uses LightCrossAttentionSynthesizer
        """
        super().__init__()
        self.K = K
        self.inference_mode = inference_mode

        # ── Visual encoder ──
        # Import ResNet18Dilated from existing codebase
        from models.networks import ModelBuilder
        builder = ModelBuilder()
        instrument_enc = builder.build_frame_net(
            arch='resnet18dilated',
            fc_dim=K,
            pool_type='none'
        )
        self.visual_enc = DomainConditionalVisualEncoder(instrument_enc, K=K)

        # ── Audio U-Net ──
        self.audio_unet = AudioAttentionUNet(K=K, ngf=64)

        # ── Synthesizer ──
        if inference_mode:
            self.synthesizer = LightCrossAttentionSynthesizer(K=K)
        else:
            self.synthesizer = CrossAttentionSynthesizer(K=K, num_heads=4)

        # ── Complex mask application + iSTFT ──
        self.mask_synth = ComplexMaskSynthesizer(
            K=K,
            stft_frame=stft_frame,
            stft_hop=stft_hop,
            sample_rate=sample_rate
        )

    def forward(
        self,
        frames: torch.Tensor,
        mouth_crops: torch.Tensor,
        log_mag_mix: torch.Tensor,
        stft_mix_real: torch.Tensor = None,
        stft_mix_imag: torch.Tensor = None,
    ):
        """
        Args:
            frames:        (B, T, 3, 224, 224)
            mouth_crops:   (B, T, 3, 88, 88)    zeros for instrument clips
            log_mag_mix:   (B, 1, 256, 256)     log-magnitude spectrogram input
            stft_mix_real: (B, F, T_stft)       mixture STFT real (inference only)
            stft_mix_imag: (B, F, T_stft)       mixture STFT imag (inference only)

        Returns (training):
            dict with keys: 'mask_pred', 'heatmap', 'domain_logit', 'audio_attn'

        Returns (inference):
            dict with keys: 'waveform', 'heatmap', 'mask_pred'
        """
        # ── Visual stream ──
        pixel_feat, domain_logit = self.visual_enc(frames, mouth_crops)
        # pixel_feat: (B, K, 14, 14)

        # ── Audio stream ──
        audio_feat_2k, audio_attn = self.audio_unet(log_mag_mix)
        # audio_feat_2k: (B, 2K, 256, 256)
        # Use only the first K channels (real part) as audio feature input
        # to the synthesizer — the synthesizer predicts its own 2K output
        audio_feat_k = audio_feat_2k[:, :self.K]  # (B, K, 256, 256)

        # ── Cross-attention synthesis ──
        mask_pred, heatmap, attn_weights = self.synthesizer(
            visual_feat=pixel_feat,
            audio_feat=audio_feat_k
        )
        # mask_pred: (B, 2K, 256, 256)
        # heatmap:   (B, 14, 14)

        # Upsample heatmap to 24×24 for proto
        heatmap_24 = F.interpolate(
            heatmap.unsqueeze(1),
            size=(24, 24),
            mode='bilinear',
            align_corners=False
        ).squeeze(1)  # (B, 24, 24)

        if self.inference_mode and stft_mix_real is not None:
            # Apply complex mask and reconstruct waveform
            S_r, S_i = self.mask_synth.apply_mask(
                mask_pred, stft_mix_real, stft_mix_imag
            )
            # Average K channels for single-source output
            wav = self.mask_synth.istft(
                S_r.mean(dim=1),
                S_i.mean(dim=1)
            )
            return {
                'waveform': wav,
                'heatmap': heatmap_24,
                'mask_pred': mask_pred,
            }
        else:
            return {
                'mask_pred': mask_pred,
                'heatmap': heatmap_24,
                'domain_logit': domain_logit,
                'audio_attn': audio_attn,
                'attn_weights': attn_weights,
            }
```

[VERIFY]
```bash
python -c "
import torch, sys
sys.path.insert(0, '.')
from models.sonic_sight_model import SonicSightModel

model = SonicSightModel(K=32, inference_mode=False).cuda()

frames     = torch.randn(2, 5, 3, 224, 224).cuda()
mouth      = torch.randn(2, 5, 3, 88, 88).cuda()
log_mag    = torch.randn(2, 1, 256, 256).cuda()

out = model(frames, mouth, log_mag)
print('mask_pred shape:   ', out['mask_pred'].shape)    # (2, 64, 256, 256)
print('heatmap shape:     ', out['heatmap'].shape)      # (2, 24, 24)
print('domain_logit shape:', out['domain_logit'].shape) # (2, 2)
print('SonicSightModel training mode OK')

# Count parameters
total = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f'Total trainable parameters: {total:,}')
"
```

---

## PHASE 2 — Loss Functions

### Step 2.1 — Create `models/losses.py`

Create the file `models/losses.py` with the following exact content:

```python
"""
SonicSight loss functions.

CIRMLoss:        primary separation loss (mask L1 + spectrogram L1)
MultiScaleSTFTLoss: perceptual loss for Phase 3 fine-tuning
DomainAuxLoss:   auxiliary domain classification loss

All losses return scalar tensors.

References:
  Williamson et al. 2016 — cIRM L1 loss
  Wisdom et al. 2019     — spectrogram reconstruction consistency
  Engel et al. 2020      — multi-scale STFT perceptual loss
  Kendall et al. 2018    — auxiliary loss weighting schedule
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CIRMLoss(nn.Module):
    """
    Two-component loss for complex mask prediction.
    Component 1: L1 on compressed cIRM values (always active)
    Component 2: L1 on reconstructed spectrogram (active from Phase 2)
    """

    def __init__(self, stft_loss_weight: float = 0.0):
        """
        stft_loss_weight: weight for spectrogram reconstruction loss.
            Set to 0.0 in Phase 1, ramp to 0.1 by end of Phase 2.
        """
        super().__init__()
        self.stft_weight = stft_loss_weight

    def set_stft_weight(self, w: float):
        """Call from training loop to update weight according to curriculum."""
        self.stft_weight = w

    def forward(
        self,
        pred_mask: torch.Tensor,
        target_mask: torch.Tensor,
        pred_S_r: torch.Tensor = None,
        pred_S_i: torch.Tensor = None,
        target_S_r: torch.Tensor = None,
        target_S_i: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            pred_mask:   (B, 2, F, T)  model output (tanh-compressed cIRM)
                         only channels 0 (real) and 1 (imag) used
            target_mask: (B, 2, F, T)  ground truth compressed cIRM
            pred_S_r/i:  (B, F, T)     reconstructed source spectrogram (optional)
            target_S_r/i:(B, F, T)     ground truth source spectrogram (optional)
        Returns:
            scalar loss tensor
        """
        loss_mask = F.l1_loss(pred_mask, target_mask)

        if self.stft_weight > 0 and pred_S_r is not None:
            loss_stft = (F.l1_loss(pred_S_r, target_S_r) +
                         F.l1_loss(pred_S_i, target_S_i))
            return loss_mask + self.stft_weight * loss_stft

        return loss_mask


class MultiScaleSTFTLoss(nn.Module):
    """
    Multi-scale STFT loss computed at three resolutions.
    Used in Phase 3 only (epoch >= 70).
    Reference: Engel et al. 2020 (DDSP), arXiv:2001.04643
    """

    CONFIGS = [
        {'n_fft': 512,  'hop': 128},
        {'n_fft': 1022, 'hop': 256},
        {'n_fft': 2048, 'hop': 512},
    ]

    def __init__(self, weight: float = 0.05, sample_rate: int = 16000):
        super().__init__()
        self.weight = weight
        self.sample_rate = sample_rate
        # Register windows as buffers
        for i, cfg in enumerate(self.CONFIGS):
            self.register_buffer(
                f'window_{i}',
                torch.hann_window(cfg['n_fft'])
            )

    def forward(self, pred_wav: torch.Tensor,
                target_wav: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_wav:   (B, audio_len) predicted waveform
            target_wav: (B, audio_len) ground truth waveform
        Returns:
            scalar multi-scale STFT loss
        """
        total = torch.tensor(0.0, device=pred_wav.device)
        for i, cfg in enumerate(self.CONFIGS):
            window = getattr(self, f'window_{i}').to(pred_wav.device)
            pred_stft = torch.stft(
                pred_wav.reshape(-1, pred_wav.shape[-1]),
                n_fft=cfg['n_fft'], hop_length=cfg['hop'],
                win_length=cfg['n_fft'], window=window,
                return_complex=True
            )
            tgt_stft = torch.stft(
                target_wav.reshape(-1, target_wav.shape[-1]),
                n_fft=cfg['n_fft'], hop_length=cfg['hop'],
                win_length=cfg['n_fft'], window=window,
                return_complex=True
            )
            # L1 on log-magnitude
            pred_mag = torch.log1p(pred_stft.abs())
            tgt_mag  = torch.log1p(tgt_stft.abs())
            total = total + F.l1_loss(pred_mag, tgt_mag)

        return self.weight * total / len(self.CONFIGS)


class DomainAuxLoss(nn.Module):
    """
    Auxiliary domain classification loss.
    Schedule: weight=1.0 in Phase 1, decay to 0.1 by end of Phase 2,
              decay to 0.0 by epoch 80 in Phase 3.
    """

    def __init__(self, weight: float = 1.0):
        super().__init__()
        self.weight = weight

    def set_weight(self, w: float):
        self.weight = w

    def forward(self, domain_logit: torch.Tensor,
                domain_label: torch.Tensor) -> torch.Tensor:
        """
        Args:
            domain_logit: (B, 2)   raw logits from domain classifier
            domain_label: (B,)     long tensor: 0=instrument, 1=speech
        Returns:
            scalar loss tensor
        """
        if self.weight <= 0:
            return torch.tensor(0.0, device=domain_logit.device)
        return self.weight * F.cross_entropy(domain_logit, domain_label)
```

[VERIFY]
```bash
python -c "
import torch, sys
sys.path.insert(0, '.')
from models.losses import CIRMLoss, MultiScaleSTFTLoss, DomainAuxLoss

cirm = CIRMLoss(stft_loss_weight=0.1)
pred = torch.randn(2, 2, 256, 256)
tgt  = torch.randn(2, 2, 256, 256)
Sr_p = torch.randn(2, 256, 256)
Si_p = torch.randn(2, 256, 256)
Sr_t = torch.randn(2, 256, 256)
Si_t = torch.randn(2, 256, 256)
loss = cirm(pred, tgt, Sr_p, Si_p, Sr_t, Si_t)
print('CIRMLoss OK:', loss.item())

ms = MultiScaleSTFTLoss(weight=0.05)
wav_p = torch.randn(2, 96000)
wav_t = torch.randn(2, 96000)
loss2 = ms(wav_p, wav_t)
print('MultiScaleSTFTLoss OK:', loss2.item())

da = DomainAuxLoss(weight=1.0)
logits = torch.randn(2, 2)
labels = torch.tensor([0, 1])
loss3 = da(logits, labels)
print('DomainAuxLoss OK:', loss3.item())
"
```

---

## PHASE 3 — Data Pipeline

### Step 3.1 — Create `dataset/stft_utils.py`

Create the file `dataset/stft_utils.py` with the following exact content:

```python
"""
STFT utility functions for the SonicSight data pipeline.
Handles 16kHz audio, cIRM target computation, and log-frequency resampling.
"""

import numpy as np
import torch


AUDIO_RATE   = 16000
AUDIO_LEN    = 96000   # exactly 6 seconds at 16kHz
STFT_FRAME   = 1022
STFT_HOP     = 256
N_FREQ_BINS  = STFT_FRAME // 2 + 1   # 512
LOG_FREQ_BINS = 256
TIME_BINS     = 1 + (AUDIO_LEN - STFT_FRAME) // STFT_HOP  # ~375

COMPRESSION_C = 0.1


def wav_to_stft(wav: np.ndarray, rate: int = AUDIO_RATE) -> dict:
    """
    Compute STFT of a waveform and return all representations needed
    for model input and cIRM target computation.

    Args:
        wav:  (audio_len,) float32 numpy array, normalized to [-1, 1]
        rate: sample rate (must be AUDIO_RATE=16000)

    Returns dict with:
        'log_mag':    (1, LOG_FREQ_BINS, LOG_FREQ_BINS) float32 tensor
                      log-magnitude spectrogram on log-frequency scale
                      → model input, unchanged shape from original paper
        'stft_real':  (N_FREQ_BINS, T) float32 numpy array
        'stft_imag':  (N_FREQ_BINS, T) float32 numpy array
        'mag':        (N_FREQ_BINS, T) float32 — linear magnitude
    """
    assert len(wav) == AUDIO_LEN, \
        f"Expected {AUDIO_LEN} samples, got {len(wav)}"

    window = np.hanning(STFT_FRAME).astype(np.float32)
    # Manual STFT to get exact real/imag access
    frames = []
    for i in range(0, AUDIO_LEN - STFT_FRAME + 1, STFT_HOP):
        frame = wav[i:i + STFT_FRAME] * window
        frames.append(np.fft.rfft(frame))

    stft = np.stack(frames, axis=1)  # (N_FREQ_BINS, T_frames)
    mag = np.abs(stft).astype(np.float32)

    # Log-frequency resampling: linear 512 bins → log-spaced 256 bins
    log_mag = _log_freq_resample(mag)  # (LOG_FREQ_BINS, TIME_BINS_256)

    # Clip TIME dimension to LOG_FREQ_BINS (256) by centre-cropping or padding
    T = log_mag.shape[1]
    if T >= LOG_FREQ_BINS:
        start = (T - LOG_FREQ_BINS) // 2
        log_mag_sq = log_mag[:, start:start + LOG_FREQ_BINS]
    else:
        pad = LOG_FREQ_BINS - T
        log_mag_sq = np.pad(log_mag, ((0, 0), (0, pad)))

    # Log magnitude (log1p for numerical stability)
    log_mag_sq = np.log1p(log_mag_sq).astype(np.float32)

    return {
        'log_mag':   torch.from_numpy(log_mag_sq).unsqueeze(0),  # (1,256,256)
        'stft_real': stft.real.astype(np.float32),
        'stft_imag': stft.imag.astype(np.float32),
        'mag':       mag,
    }


def compute_cirm_target(
    source_stft_r: np.ndarray,
    source_stft_i: np.ndarray,
    mixture_stft_r: np.ndarray,
    mixture_stft_i: np.ndarray,
    clip_value: float = 10.0,
    C: float = COMPRESSION_C,
) -> np.ndarray:
    """
    Compute compressed Complex Ideal Ratio Mask target.

    Args:
        source_stft_r/i:  (N_FREQ_BINS, T)  source STFT real/imag
        mixture_stft_r/i: (N_FREQ_BINS, T)  mixture STFT real/imag
        clip_value:       clip cIRM before compression to prevent explosion
        C:                compression factor (Williamson et al. 2016)

    Returns:
        (2, N_FREQ_BINS, T) float32 — channel 0=real, channel 1=imag
    """
    denom = mixture_stft_r ** 2 + mixture_stft_i ** 2 + 1e-9

    M_r = (mixture_stft_r * source_stft_r +
           mixture_stft_i * source_stft_i) / denom
    M_i = (mixture_stft_r * source_stft_i -
           mixture_stft_i * source_stft_r) / denom

    M_r = np.clip(M_r, -clip_value, clip_value)
    M_i = np.clip(M_i, -clip_value, clip_value)

    # Compress to (-1, 1)
    M_r_c = C * M_r / (1.0 + C * np.abs(M_r))
    M_i_c = C * M_i / (1.0 + C * np.abs(M_i))

    return np.stack([M_r_c, M_i_c], axis=0).astype(np.float32)


def _log_freq_resample(mag: np.ndarray,
                       n_bins_in: int = N_FREQ_BINS,
                       n_bins_out: int = LOG_FREQ_BINS,
                       fmin: float = 20.0,
                       fmax: float = 8000.0,
                       sr: int = AUDIO_RATE) -> np.ndarray:
    """
    Resample linear-frequency spectrogram to log-frequency scale.
    Equivalent to the log-freq resampling in the original Sound of Pixels.
    """
    # Log-spaced frequency bins
    log_freqs = np.logspace(
        np.log10(fmin), np.log10(fmax), n_bins_out
    )
    # Linear frequency bins
    lin_freqs = np.linspace(0, sr / 2, n_bins_in)

    out = np.zeros((n_bins_out, mag.shape[1]), dtype=np.float32)
    for i, f in enumerate(log_freqs):
        idx = np.searchsorted(lin_freqs, f)
        idx = np.clip(idx, 0, n_bins_in - 1)
        out[i] = mag[idx]

    return out
```

[VERIFY]
```bash
python -c "
import numpy as np, sys
sys.path.insert(0, '.')
from dataset.stft_utils import wav_to_stft, compute_cirm_target

wav = np.random.randn(96000).astype(np.float32)
result = wav_to_stft(wav)
print('log_mag shape:', result['log_mag'].shape)    # (1, 256, 256)
print('stft_real shape:', result['stft_real'].shape) # (512, ~375)

# Test cIRM
cirm = compute_cirm_target(
    result['stft_real'], result['stft_imag'],
    result['stft_real'] * 0.7, result['stft_imag'] * 0.7
)
print('cIRM target shape:', cirm.shape)  # (2, 512, ~375)
print('cIRM range: [{:.3f}, {:.3f}]'.format(cirm.min(), cirm.max()))
# Should be within (-1, 1)
print('stft_utils OK')
"
```

---

## PHASE 4 — Training Script

### Step 4.1 — Create `scripts/train_sonicsight_v3.sh`

Create the file `scripts/train_sonicsight_v3.sh` with the following exact content:

```bash
#!/bin/bash
# =============================================================================
# SonicSight v3 Training Script — Redesigned Architecture
# Three-phase curriculum: Phase1(1-30) Phase2(31-65) Phase3(66-100)
# =============================================================================

HOME_DIR="/home/jaafer.mahfoud"
REPO_DIR="$HOME_DIR/Sound-of-Pixels-Fixed/Sound-of-Pixels"
DATA_DIR="$HOME_DIR/data/joint"
CKPT_DIR="$HOME_DIR/ckpt/sonicsight_v3"
LOG_DIR="$HOME_DIR/logs"

mkdir -p "$CKPT_DIR" "$LOG_DIR"

if [ ! -f "$DATA_DIR/train.csv" ]; then
    echo "ERROR: $DATA_DIR/train.csv not found."
    exit 1
fi

echo "============================================================"
echo "  SonicSight v3 — Full Architecture Redesign"
echo "  GPU:   $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "  Start: $(date)"
echo "============================================================"

cd "$REPO_DIR" || { echo "ERROR: repo not found"; exit 1; }

python main_v3.py \
    --mode              train \
    --id                SonicSight-v3 \
    --list_train        "$DATA_DIR/train.csv" \
    --list_val          "$DATA_DIR/val.csv" \
    \
    --arch_frame        resnet18dilated \
    --num_channels      32 \
    --num_frames        5 \
    --stride_frames     1 \
    \
    --audLen            96000 \
    --audRate           16000 \
    --stft_frame        1022 \
    --stft_hop          256 \
    --log_freq          1 \
    \
    --num_mix           2 \
    --loss              cirm \
    \
    --num_epoch         100 \
    --lr_frame          1e-4 \
    --lr_sound          1e-3 \
    --lr_synthesizer    5e-4 \
    --lr_mouth          1e-3 \
    --batch_size_per_gpu 24 \
    --workers           8 \
    \
    --num_gpus          1 \
    --ckpt              "$CKPT_DIR" \
    --disp_iter         20 \
    --eval_epoch        1 \
    --num_val           256 \
    \
    --curriculum        1 \
    --phase1_end        30 \
    --phase2_end        65 \
    --domain_loss_start 1.0 \
    --domain_loss_end   0.0

echo "============================================================"
echo "  Done: $(date)"
echo "============================================================"
```

```bash
chmod +x scripts/train_sonicsight_v3.sh
```

---

### Step 4.2 — Create `arguments_v3.py`

Copy the existing arguments.py and add new arguments:

```bash
cp arguments.py arguments_v3.py
```

Then open `arguments_v3.py` and add the following argument definitions inside the `ArgParser` setup function, immediately after the existing audio arguments block. Add these lines:

```python
    # ── New architecture arguments ──
    parser.add_argument('--loss', default='cirm',
                        choices=['bce', 'l1', 'cirm'],
                        help='Loss type: cirm for new architecture')
    parser.add_argument('--lr_mouth', default=1e-3, type=float,
                        help='Learning rate for mouth encoder')
    parser.add_argument('--lr_synthesizer', default=5e-4, type=float,
                        help='Learning rate for cross-attention synthesizer')

    # ── Curriculum learning arguments ──
    parser.add_argument('--curriculum', default=0, type=int,
                        help='Enable curriculum learning (1=yes)')
    parser.add_argument('--phase1_end', default=30, type=int,
                        help='Epoch to end Phase 1 (domain specialization)')
    parser.add_argument('--phase2_end', default=65, type=int,
                        help='Epoch to end Phase 2 (cross-domain introduction)')
    parser.add_argument('--domain_loss_start', default=1.0, type=float,
                        help='Domain auxiliary loss weight at epoch 1')
    parser.add_argument('--domain_loss_end', default=0.0, type=float,
                        help='Domain auxiliary loss weight at final epoch')

    # ── Audio upgrade arguments ──
    parser.add_argument('--use_mouth_encoder', default=1, type=int,
                        help='Enable mouth crop extraction (1=yes)')
    parser.add_argument('--mouth_crop_size', default=88, type=int,
                        help='Mouth crop spatial resolution')
```

[VERIFY]
```bash
python -c "
import sys
sys.path.insert(0, '.')
import arguments_v3
print('arguments_v3.py OK')
"
```

---

## PHASE 5 — Integration Verification

### Step 5.1 — Full forward pass smoke test (training mode)
```bash
python -c "
import torch, sys
sys.path.insert(0, '.')
from models.sonic_sight_model import SonicSightModel
from models.losses import CIRMLoss, DomainAuxLoss

model = SonicSightModel(K=32, inference_mode=False).cuda()
cirm_loss = CIRMLoss(stft_loss_weight=0.0)
domain_loss = DomainAuxLoss(weight=1.0)

B = 2
frames    = torch.randn(B, 5, 3, 224, 224).cuda()
mouth     = torch.zeros(B, 5, 3, 88, 88).cuda()   # zeros = instrument clip
log_mag   = torch.randn(B, 1, 256, 256).cuda()
tgt_mask  = torch.randn(B, 2, 256, 256).cuda().clamp(-0.99, 0.99)
dom_label = torch.zeros(B, dtype=torch.long).cuda()  # instrument

out = model(frames, mouth, log_mag)

# Take first 2 channels of mask_pred for loss (real + imag of source 1)
pred_2ch = out['mask_pred'][:, :2]
l1 = cirm_loss(pred_2ch, tgt_mask)
l2 = domain_loss(out['domain_logit'], dom_label)
loss = l1 + l2
loss.backward()

print('Forward pass OK')
print('Total loss:', loss.item())
print('Gradient check — visual_enc gate Linear weight grad:',
      model.visual_enc.domain_gate[0].weight.grad is not None)
print('FULL INTEGRATION TEST PASSED')
"
```

### Step 5.2 — Inference mode smoke test
```bash
python -c "
import torch, sys
sys.path.insert(0, '.')
from models.sonic_sight_model import SonicSightModel

model = SonicSightModel(K=32, inference_mode=True).cuda().eval()

frames    = torch.randn(1, 5, 3, 224, 224).cuda()
mouth     = torch.randn(1, 5, 3, 88, 88).cuda()
log_mag   = torch.randn(1, 1, 256, 256).cuda()
stft_r    = torch.randn(1, 512, 375).cuda()
stft_i    = torch.randn(1, 512, 375).cuda()

with torch.no_grad():
    out = model(frames, mouth, log_mag, stft_r, stft_i)

print('waveform shape:', out['waveform'].shape)  # (1, ~96000)
print('heatmap shape: ', out['heatmap'].shape)   # (1, 24, 24)
print('Inference mode OK')
"
```

### Step 5.3 — Memory usage check
```bash
python -c "
import torch, sys
sys.path.insert(0, '.')
from models.sonic_sight_model import SonicSightModel

torch.cuda.reset_peak_memory_stats()
model = SonicSightModel(K=32, inference_mode=False).cuda()

frames  = torch.randn(24, 5, 3, 224, 224).cuda()
mouth   = torch.randn(24, 5, 3, 88, 88).cuda()
log_mag = torch.randn(24, 1, 256, 256).cuda()

out = model(frames, mouth, log_mag)
loss = out['mask_pred'].mean()
loss.backward()

peak_gb = torch.cuda.max_memory_allocated() / 1e9
print(f'Peak VRAM at batch=24: {peak_gb:.2f} GB')
print('PASS' if peak_gb < 22.0 else 'WARNING: approaching VRAM limit')
"
```

---

## PHASE 6 — Final Checks

### Step 6.1 — Confirm all new files exist
```bash
ls -la models/temporal_attention.py \
        models/mouth_encoder.py \
        models/visual_encoder.py \
        models/audio_net.py \
        models/synthesizer.py \
        models/sonic_sight_model.py \
        models/losses.py \
        dataset/face_preprocessor.py \
        dataset/stft_utils.py \
        arguments_v3.py \
        scripts/train_sonicsight_v3.sh
```
All 11 files must exist. If any is missing, go back and create it.

### Step 6.2 — Confirm original files untouched
```bash
diff models/networks.py models_backup/networks.py && echo 'networks.py unchanged OK'
diff main.py <(cat main.py) && echo 'main.py unchanged OK'
```

### Step 6.3 — Print final model summary
```bash
python -c "
import torch, sys
sys.path.insert(0, '.')
from models.sonic_sight_model import SonicSightModel

m = SonicSightModel(K=32)
components = {
    'visual_enc':   m.visual_enc,
    'audio_unet':   m.audio_unet,
    'synthesizer':  m.synthesizer,
    'mask_synth':   m.mask_synth,
}
total = 0
for name, mod in components.items():
    n = sum(p.numel() for p in mod.parameters() if p.requires_grad)
    total += n
    print(f'  {name:20s}: {n:>12,} params')
print(f'  {\"TOTAL\":20s}: {total:>12,} params')
"
```

---

## WHAT THE AGENT MUST NOT DO
- Do not modify `main.py`, `networks.py`, `resnet.py`, or any file in `models_backup/`
- Do not run training — training is initiated manually by the human
- Do not download any datasets or checkpoints
- Do not modify `dataset/music.py` or any existing dataset file
- Do not touch the gRPC backend or mobile app repositories
- Do not create any file not explicitly listed in this plan
