"""
SonicSight main model: integrates all redesigned components.

Components:
  DomainConditionalVisualEncoder  (visual_encoder.py)
  AudioAttentionUNet              (audio_net_v2.py)
  CrossAttentionSynthesizer       (synthesizer.py)
  ComplexMaskSynthesizer          (audio_net_v2.py)

Training mode:  returns mask predictions and auxiliary losses
Inference mode: returns waveform + 24x24 heatmap
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.visual_encoder import DomainConditionalVisualEncoder
from models.audio_net_v2 import AudioAttentionUNet, ComplexMaskSynthesizer
from models.synthesizer import CrossAttentionSynthesizer, LightCrossAttentionSynthesizer


class SonicSightModel(nn.Module):

    def __init__(self, K: int = 32, num_frames: int = 5,
                 stft_frame: int = 1022, stft_hop: int = 256,
                 sample_rate: int = 16000,
                 inference_mode: bool = False):
        super().__init__()
        self.K = K
        self.inference_mode = inference_mode

        # ── Visual encoder ──
        # Import ResnetDilated from existing codebase
        from models import ModelBuilder
        builder = ModelBuilder()
        instrument_enc = builder.build_frame(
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
        # Use only the first K channels as audio feature input to synthesizer
        audio_feat_k = audio_feat_2k[:, :self.K]  # (B, K, 256, 256)

        # ── Cross-attention synthesis ──
        mask_pred, heatmap, attn_weights = self.synthesizer(
            visual_feat=pixel_feat,
            audio_feat=audio_feat_k
        )
        # mask_pred: (B, 2K, 256, 256)
        # heatmap:   (B, 14, 14)

        # Upsample heatmap to 24x24 for proto
        heatmap_24 = F.interpolate(
            heatmap.unsqueeze(1),
            size=(24, 24),
            mode='bilinear',
            align_corners=False
        ).squeeze(1)  # (B, 24, 24)

        if self.inference_mode and stft_mix_real is not None:
            # Resize mask to match STFT dimensions (F, T_stft)
            F_stft = stft_mix_real.shape[1]
            T_stft = stft_mix_real.shape[2]
            mask_resized = F.interpolate(
                mask_pred,
                size=(F_stft, T_stft),
                mode='bilinear',
                align_corners=False
            )
            # Apply complex mask and reconstruct waveform
            S_r, S_i = self.mask_synth.apply_mask(
                mask_resized, stft_mix_real, stft_mix_imag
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
