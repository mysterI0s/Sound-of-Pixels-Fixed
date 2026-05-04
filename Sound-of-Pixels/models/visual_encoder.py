"""
Domain-Conditional Dual-Stream Visual Encoder.

Combines:
  - MouthEncoder (3D ResNet-18 on 88x88 mouth crops) for speech streams
  - ResnetDilated (existing) with TemporalAttentionPool for instrument streams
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
        instrument_encoder: instance of ResnetDilated (your existing model)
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
        instr_maps = self.instrument_enc(frames_flat, pool=False)  # (B*T, K, h, w)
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
