"""
Attention modules for enhancing skip connections in E2VID
Adapted from SRConvNet
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class LayerNorm(nn.Module):
    r""" From ConvNeXt (https://arxiv.org/pdf/2201.03545.pdf)
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


class FourierUnit(nn.Module):
    """
    Fourier Unit using modern torch.fft API (PyTorch 1.8+)
    """
    def __init__(self, dim, groups=1, fft_norm='ortho'):
        super().__init__()
        self.groups = groups
        self.fft_norm = fft_norm

        self.conv_layer = nn.Conv2d(in_channels=dim * 2, out_channels=dim * 2, kernel_size=1, stride=1,
                                    padding=0, groups=self.groups, bias=False)
        self.act = nn.GELU()

    def forward(self, x):
        batch, c, h, w = x.size()

        # Use modern torch.fft API
        # torch.fft.rfft2 returns complex tensor
        ffted = torch.fft.rfft2(x, norm=self.fft_norm)

        # Convert complex to real representation: stack real and imaginary parts
        # ffted shape: (batch, c, h, w//2+1) complex
        # We need to convert to (batch, c*2, h, w//2+1) real
        ffted_real = torch.stack([ffted.real, ffted.imag], dim=2)  # (batch, c, 2, h, w//2+1)
        ffted_real = ffted_real.reshape(batch, c * 2, h, -1)  # (batch, c*2, h, w//2+1)

        # Apply convolution
        ffted_real = self.conv_layer(ffted_real)  # (batch, c*2, h, w//2+1)
        ffted_real = self.act(ffted_real)

        # Convert back to complex
        # (batch, c*2, h, w//2+1) -> (batch, c, 2, h, w//2+1) -> (batch, c, h, w//2+1) complex
        ffted_real = ffted_real.reshape(batch, c, 2, h, -1)
        ffted_complex = torch.complex(ffted_real[:, :, 0, :, :], ffted_real[:, :, 1, :, :])

        # Inverse FFT
        output = torch.fft.irfft2(ffted_complex, s=(h, w), norm=self.fft_norm)

        return output


class DSMB(nn.Module):
    """
    Fourier Convolution Modulation - Attention mechanism with Fourier transform
    """
    def __init__(self, dim, num_heads):
        super().__init__()
        layer_scale_init_value = 1e-6
        self.num_heads = num_heads
        self.norm = LayerNorm(dim, eps=1e-6, data_format="channels_first")
        self.a = FourierUnit(dim)
        self.v = nn.Conv2d(dim, dim, 1)
        self.act = nn.GELU()
        self.layer_scale = nn.Parameter(layer_scale_init_value * torch.ones(num_heads), requires_grad=True)
        self.CPE = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W
        shortcut = x
        pos_embed = self.CPE(x)
        x = self.norm(x)
        a = self.a(x)
        v = self.v(x)
        a = rearrange(a, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        a_all = torch.split(a, math.ceil(N // 4), dim=-1)
        v_all = torch.split(v, math.ceil(N // 4), dim=-1)
        attns = []
        for a, v in zip(a_all, v_all):
            attn = a * v
            attn = self.layer_scale.unsqueeze(-1).unsqueeze(-1) * attn
            attns.append(attn)
        x = torch.cat(attns, dim=-1)
        x = F.softmax(x, dim=-1)
        x = rearrange(x, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=H, w=W)
        x = x + pos_embed
        x = self.proj(x)
        out = x + shortcut
        
        return out

