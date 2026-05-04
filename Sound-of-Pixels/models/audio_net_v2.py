"""
Attention-Gated U-Net for Audio Analysis.
Replaces the original U-Net7 with attention gates on skip connections.
Outputs 2*K channels encoding the real and imaginary parts of the cIRM.
Reference: Oktay et al. 2018, Williamson et al. 2016
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionGate(nn.Module):
    def __init__(self, F_x: int, F_g: int, F_int: int):
        super().__init__()
        self.W_x = nn.Sequential(nn.Conv2d(F_x, F_int, 1, bias=True), nn.BatchNorm2d(F_int))
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, 1, bias=True), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1, bias=True), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, g):
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=False)
        alpha = self.psi(self.relu(self.W_x(x) + self.W_g(g)))
        return x * alpha, alpha


class EncBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.LeakyReLU(0.2, inplace=True))

    def forward(self, x):
        return self.conv(x)


class DecBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, dropout=0.0):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        return self.drop(self.conv(torch.cat([x, skip], dim=1)))


class _NoSkipDecBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.block(x)


class AudioAttentionUNet(nn.Module):
    def __init__(self, K=32, ngf=64):
        super().__init__()
        self.K, self.ngf = K, ngf
        nf = ngf
        self.e1 = EncBlock(1, nf)
        self.e2 = EncBlock(nf, nf*2)
        self.e3 = EncBlock(nf*2, nf*4)
        self.e4 = EncBlock(nf*4, nf*8)
        self.e5 = EncBlock(nf*8, nf*8)
        self.e6 = EncBlock(nf*8, nf*8)
        self.e7 = EncBlock(nf*8, nf*8)
        self.ag1 = AttentionGate(nf*8, nf*8, nf*4)
        self.ag2 = AttentionGate(nf*8, nf*8, nf*4)
        self.ag3 = AttentionGate(nf*8, nf*8, nf*4)
        self.ag4 = AttentionGate(nf*4, nf*8, nf*2)
        self.ag5 = AttentionGate(nf*2, nf*4, nf)
        self.d1 = DecBlock(nf*8, nf*8, nf*8, dropout=0.5)
        self.d2 = DecBlock(nf*8, nf*8, nf*8, dropout=0.5)
        self.d3 = DecBlock(nf*8, nf*8, nf*8, dropout=0.5)
        self.d4 = DecBlock(nf*8, nf*4, nf*4)
        self.d5 = DecBlock(nf*4, nf*2, nf*2)
        self.d6 = DecBlock(nf*2, nf, nf)
        self.d7 = _NoSkipDecBlock(nf, nf)
        self.output_conv = nn.Sequential(nn.Conv2d(nf, 2*K, kernel_size=1), nn.Tanh())
        self.last_attn = {}

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)
        e5 = self.e5(e4)
        e6 = self.e6(e5)
        e7 = self.e7(e6)
        s6, a1 = self.ag1(e6, e7)
        d1 = self.d1(e7, s6)
        s5, a2 = self.ag2(e5, d1)
        d2 = self.d2(d1, s5)
        s4, a3 = self.ag3(e4, d2)
        d3 = self.d3(d2, s4)
        s3, a4 = self.ag4(e3, d3)
        d4 = self.d4(d3, s3)
        s2, a5 = self.ag5(e2, d4)
        d5 = self.d5(d4, s2)
        d6 = self.d6(d5, e1)
        d7 = self.d7(d6)
        masks = self.output_conv(d7)
        attn = {'a1': a1.detach(), 'a2': a2.detach(), 'a3': a3.detach(), 'a4': a4.detach(), 'a5': a5.detach()}
        self.last_attn = attn
        return masks, attn


class ComplexMaskSynthesizer(nn.Module):
    COMPRESSION_C = 0.1

    def __init__(self, K, stft_frame=1022, stft_hop=256, sample_rate=16000):
        super().__init__()
        self.K, self.stft_frame, self.stft_hop = K, stft_frame, stft_hop
        self.sample_rate = sample_rate
        self.register_buffer('window', torch.hann_window(stft_frame))

    def decompress_mask(self, m):
        C = self.COMPRESSION_C
        m = torch.clamp(m, -0.9999, 0.9999)
        return (1.0 / C) * m / (1.0 - torch.abs(m))

    def apply_mask(self, mask_pred, mix_stft_real, mix_stft_imag):
        K = self.K
        mask_pred = mask_pred.float()
        M_r = self.decompress_mask(mask_pred[:, :K])
        M_i = self.decompress_mask(mask_pred[:, K:])
        Y_r = mix_stft_real.float().unsqueeze(1)
        Y_i = mix_stft_imag.float().unsqueeze(1)
        S_r = M_r * Y_r - M_i * Y_i
        S_i = M_r * Y_i + M_i * Y_r
        return S_r, S_i

    def istft(self, S_r, S_i):
        S_complex = torch.complex(S_r.float(), S_i.float())
        return torch.istft(S_complex, n_fft=self.stft_frame, hop_length=self.stft_hop,
                           win_length=self.stft_frame, window=self.window.to(S_r.device),
                           return_complex=False)
