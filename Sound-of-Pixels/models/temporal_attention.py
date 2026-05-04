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
