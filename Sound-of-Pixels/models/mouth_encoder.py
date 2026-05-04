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
