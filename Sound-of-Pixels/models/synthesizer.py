"""
Cross-Attention Synthesizer — replaces the 33-parameter linear synthesizer.
Visual pixel features (queries) attend over compressed audio frequency features
(keys/values) to produce per-pixel complex masks and spatial heatmaps.
Reference: Tzinis et al. 2022, Vaswani et al. 2017, Gao & Grauman 2019
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttentionSynthesizer(nn.Module):
    """Full multi-head cross-attention synthesizer for training."""

    def __init__(self, K=32, num_heads=4, compress_freq=32, attn_dropout=0.1):
        super().__init__()
        assert K % num_heads == 0
        self.K, self.num_heads = K, num_heads
        self.head_dim = K // num_heads
        self.Fc = compress_freq
        self.scale = math.sqrt(self.head_dim)

        stride = 256 // compress_freq
        self.freq_compress = nn.Sequential(
            nn.Conv2d(K, K, kernel_size=(stride, 1), stride=(stride, 1), padding=0, bias=False),
            nn.GroupNorm(num_groups=min(8, K), num_channels=K),
            nn.GELU())

        self.q_proj = nn.Linear(K, K, bias=False)
        self.k_proj = nn.Linear(K, K, bias=False)
        self.v_proj = nn.Linear(K, K, bias=False)
        self.out_proj = nn.Linear(K, K)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.norm_q = nn.LayerNorm(K)
        self.norm_k = nn.LayerNorm(K)

        self.mask_head = nn.Sequential(
            nn.Linear(K, K * 2), nn.GELU(), nn.Linear(K * 2, K * 2), nn.Tanh())

        self.freq_upsample = nn.Sequential(
            nn.ConvTranspose2d(K*2, K*2, kernel_size=(stride, 1), stride=(stride, 1), bias=False),
            nn.GELU(),
            nn.Conv2d(K*2, K*2, kernel_size=1),
            nn.Tanh())

        self._last_attn_weights = None

    def _split_heads(self, t):
        B, seq, _ = t.shape
        return t.reshape(B, seq, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

    def forward(self, visual_feat, audio_feat):
        B, K, Hp, Wp = visual_feat.shape
        N_pix = Hp * Wp

        audio_comp = self.freq_compress(audio_feat)
        audio_kv = audio_comp.mean(dim=-1).permute(0, 2, 1)

        vis_flat = visual_feat.permute(0, 2, 3, 1).reshape(B, N_pix, K)
        Q = self.q_proj(self.norm_q(vis_flat))
        Kv = self.k_proj(self.norm_k(audio_kv))
        V = self.v_proj(audio_kv)

        Q_h = self._split_heads(Q)
        K_h = self._split_heads(Kv)
        V_h = self._split_heads(V)

        scores = torch.matmul(Q_h, K_h.transpose(-2, -1)) / self.scale
        attn_w = self.attn_drop(torch.softmax(scores, dim=-1))
        context = torch.matmul(attn_w, V_h)
        context = context.permute(0, 2, 1, 3).reshape(B, N_pix, K)
        context = self.out_proj(context)

        attn_avg = attn_w.mean(dim=1)
        self._last_attn_weights = attn_avg.detach()

        pixel_mask = self.mask_head(context)
        vis_energy = visual_feat.pow(2).sum(1).reshape(B, 1, N_pix)
        vis_w = F.softmax(vis_energy, dim=-1)
        global_mask = (pixel_mask.permute(0, 2, 1) * vis_w).sum(-1)

        gm = global_mask.unsqueeze(-1).unsqueeze(-1)
        seed = torch.cat([audio_comp * gm[:, :K], audio_comp * gm[:, K:]], dim=1)
        mask_full = self.freq_upsample(seed)

        heatmap = attn_avg.sum(-1).reshape(B, Hp, Wp)
        heatmap = heatmap / (heatmap.amax(dim=[-2, -1], keepdim=True) + 1e-8)
        return mask_full, heatmap, attn_avg


class LightCrossAttentionSynthesizer(nn.Module):
    """Single-head cross-attention optimized for <33ms streaming inference."""

    def __init__(self, K=32, compress_freq=16):
        super().__init__()
        self.K, self.Fc = K, compress_freq
        self.scale = math.sqrt(K)
        stride = 256 // compress_freq

        self.freq_compress = nn.Conv2d(K, K, kernel_size=(stride, 1), stride=(stride, 1), bias=False)
        self.qkv = nn.Linear(K, K * 3, bias=False)
        self.out_proj = nn.Linear(K, K * 2)
        self.freq_upsample = nn.ConvTranspose2d(K*2, K*2, kernel_size=(stride, 1), stride=(stride, 1))
        self._last_attn_weights = None

    def forward(self, visual_feat, audio_feat):
        B, K, Hp, Wp = visual_feat.shape
        N_pix = Hp * Wp

        audio_comp = self.freq_compress(audio_feat)
        audio_kv = audio_comp.mean(dim=-1).permute(0, 2, 1)
        vis_flat = visual_feat.permute(0, 2, 3, 1).reshape(B, N_pix, K)

        Q, _, _ = self.qkv(vis_flat).chunk(3, dim=-1)
        scores = torch.matmul(Q, audio_kv.transpose(-2, -1)) / self.scale
        attn = torch.softmax(scores, dim=-1)
        self._last_attn_weights = attn.detach()
        context = torch.matmul(attn, audio_kv)

        vis_w = F.softmax(visual_feat.pow(2).sum(1).reshape(B, 1, N_pix), dim=-1)
        global_ctx = (context.permute(0, 2, 1) * vis_w).sum(-1)
        mask_2k = torch.tanh(self.out_proj(global_ctx))

        seed_r = audio_comp * mask_2k[:, :K].unsqueeze(-1).unsqueeze(-1)
        seed_i = audio_comp * mask_2k[:, K:].unsqueeze(-1).unsqueeze(-1)
        seed = torch.cat([seed_r, seed_i], dim=1)
        mask_full = torch.tanh(self.freq_upsample(seed))

        heatmap = attn.sum(-1).reshape(B, Hp, Wp)
        heatmap = heatmap / (heatmap.amax(dim=[-2, -1], keepdim=True) + 1e-8)
        return mask_full, heatmap, attn
