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
        super().__init__()
        self.stft_weight = stft_loss_weight

    def set_stft_weight(self, w: float):
        """Call from training loop to update weight according to curriculum."""
        self.stft_weight = w

    def forward(self, pred_mask, target_mask,
                pred_S_r=None, pred_S_i=None,
                target_S_r=None, target_S_i=None):
        loss_mask = F.l1_loss(pred_mask, target_mask)
        if self.stft_weight > 0 and pred_S_r is not None:
            loss_stft = F.l1_loss(pred_S_r, target_S_r) + F.l1_loss(pred_S_i, target_S_i)
            return loss_mask + self.stft_weight * loss_stft
        return loss_mask


class MultiScaleSTFTLoss(nn.Module):
    """
    Multi-scale STFT loss computed at three resolutions.
    Used in Phase 3 only (epoch >= 70).
    Reference: Engel et al. 2020 (DDSP)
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
        for i, cfg in enumerate(self.CONFIGS):
            self.register_buffer(f'window_{i}', torch.hann_window(cfg['n_fft']))

    def forward(self, pred_wav, target_wav):
        total = torch.tensor(0.0, device=pred_wav.device)
        for i, cfg in enumerate(self.CONFIGS):
            window = getattr(self, f'window_{i}').to(pred_wav.device)
            pred_stft = torch.stft(
                pred_wav.reshape(-1, pred_wav.shape[-1]),
                n_fft=cfg['n_fft'], hop_length=cfg['hop'],
                win_length=cfg['n_fft'], window=window, return_complex=True)
            tgt_stft = torch.stft(
                target_wav.reshape(-1, target_wav.shape[-1]),
                n_fft=cfg['n_fft'], hop_length=cfg['hop'],
                win_length=cfg['n_fft'], window=window, return_complex=True)
            total = total + F.l1_loss(torch.log1p(pred_stft.abs()), torch.log1p(tgt_stft.abs()))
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

    def forward(self, domain_logit, domain_label):
        if self.weight <= 0:
            return torch.tensor(0.0, device=domain_logit.device)
        return self.weight * F.cross_entropy(domain_logit, domain_label)
