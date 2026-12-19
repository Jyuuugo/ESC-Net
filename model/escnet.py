import torch
import numbers
import torch.nn as nn
import torch.nn.functional as f

import math
from einops import rearrange
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.utils import _pair
from torch.nn.parameter import Parameter
import functools


def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


def Normalize(in_channels):
    return torch.nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)


class LayerNorm2d(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1).contiguous()).permute(0, 3, 1, 2).contiguous()


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


##########################################################################
## Gated-Dconv Feed-Forward Network (GDFN)
class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3, stride=1, padding=1,
                                groups=hidden_features * 2, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = f.gelu(x1) * x2
        x = self.project_out(x)
        return x


##########################################################################
## Multi-DConv Head Transposed Self-Attention (MDTA)
class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out


##########################################################################
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TransformerBlock, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))

        return x


class _routing(nn.Module):
    def __init__(self, in_channels, num_experts, dropout_rate):
        super(_routing, self).__init__()

        # Define Dropout layer in routing network
        self.dropout = nn.Dropout(dropout_rate)
        # Define Fully Connected layer in routing network
        self.fc = nn.Linear(in_channels, num_experts)

    def forward(self, x):
        # Flatten input tensor
        x = torch.flatten(x)
        # Apply Dropout
        x = self.dropout(x)
        # Get routing weights through FC layer
        x = self.fc(x)
        # Sigmoid activation on routing weights
        return torch.sigmoid(x)


class CondConv2D(_ConvNd):
    def __init__(self, in_channels, out_channels, kernel_size=3,
                 stride=1, padding=1, dilation=1, groups=1,
                 bias=True, padding_mode='zeros',
                 num_experts=4, dropout_rate=0.2):

        # Convert parameters to tuple format
        kernel_size = _pair(kernel_size)
        stride = _pair(stride)
        padding = _pair(padding)
        dilation = _pair(dilation)
        super(CondConv2D, self).__init__(
            in_channels, out_channels, kernel_size, stride, padding, dilation,
            False, _pair(0), groups, bias, padding_mode)

        # Define adaptive average pooling function
        self._avg_pooling = functools.partial(f.adaptive_avg_pool2d, output_size=(1, 1))
        # Initialize routing network
        self._routing_fn = _routing(in_channels, num_experts, dropout_rate)

        # Define weights for conditional convolution
        self.weight = Parameter(torch.Tensor(
            num_experts, out_channels, in_channels // groups, *kernel_size))

        # Initialize weight parameters
        self.reset_parameters()

    def _conv_forward(self, input, weight):
        if self.padding_mode != 'zeros':
            return f.conv2d(f.pad(input, self._padding_repeated_twice, mode=self.padding_mode),
                            weight, self.bias, self.stride,
                            _pair(0), self.dilation, self.groups)
        return f.conv2d(input, weight, self.bias, self.stride,
                        self.padding, self.dilation, self.groups)

    def forward(self, inputs):
        # Get batch size of input tensor
        b, _, _, _ = inputs.size()
        res = []
        for input in inputs:
            # Add a dimension to the input tensor
            input = input.unsqueeze(0)
            # Apply adaptive average pooling to input tensor
            pooled_inputs = self._avg_pooling(input)
            # Get routing weights using the routing network
            routing_weights = self._routing_fn(pooled_inputs)
            # Calculate weighted convolution kernels
            kernels = torch.sum(routing_weights[:, None, None, None, None] * self.weight, 0)
            # Perform conditional convolution operation
            out = self._conv_forward(input, kernels)
            res.append(out)
        # Concatenate results and return
        return torch.cat(res, dim=0)

class ResDConv(nn.Module):
    def __init__(self, in_channel, out_channel):
        # Don't forget this line
        super(ResDConv, self).__init__()

        # Depth-wise convolution
        self.depth_conv = nn.Conv2d(in_channels=in_channel,
                                    out_channels=in_channel,
                                    kernel_size=3,
                                    stride=1,
                                    padding=1,
                                    groups=in_channel)
        # groups is a number; when groups=in_channel, it performs depth-wise convolution

        # Point-wise convolution
        self.point_conv = nn.Conv2d(in_channels=in_channel,
                                    out_channels=out_channel,
                                    kernel_size=1,
                                    stride=1,
                                    padding=0,
                                    groups=1)

    def forward(self, input):
        out = input + self.depth_conv(input)
        out = self.point_conv(out)
        return out


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, groups=1, act=None):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2, padding_mode='zeros',
                groups=groups
            ),
            nn.BatchNorm2d(out_channels),
        )
        if act != "no_act": self.conv.add_module("act", nn.SiLU())

    def forward(self, x):
        return self.conv(x)


class SE_Block(nn.Module):
    "credits: https://github.com/moskomule/senet.pytorch/blob/master/senet/se_module.py#L4"

    def __init__(self, c, r=12):
        super(SE_Block, self).__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(c, c // r, bias=False),
            nn.ReLU(),
            nn.Linear(c // r, c, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        bs, c, _, _ = x.shape
        y = self.squeeze(x).view(bs, c)
        y = self.excitation(y).view(bs, c, 1, 1)
        return x * y.expand_as(x)


# https://towardsdatascience.com/residual-bottleneck-inverted-residual-linear-bottleneck-mbconv-explained-89d7b7e7c6bc
# https://pytorch.org/vision/main/_modules/torchvision/models/efficientnet.html
class MBConv(nn.Module):
    def __init__(self, in_channels, out_channels, expansion=4):
        super(MBConv, self).__init__()

        expanded_channels = in_channels * expansion

        self.mbconv = nn.Sequential(
            ConvBlock(in_channels, expanded_channels, kernel_size=1),
            ConvBlock(expanded_channels, expanded_channels, kernel_size=3, groups=expanded_channels),
            SE_Block(expanded_channels),
            ConvBlock(expanded_channels, out_channels, kernel_size=1, act="no_act")
        )

    def forward(self, x):
        x1 = x

        x2 = self.mbconv(x)

        return x1 + x2 if x1.shape == x2.shape else x2


class TransformerLayer(nn.Module):
    def __init__(self, in_channels, kernel_size=3, num_heads=8, ffn_expansion_factor=2, LayerNorm_type='WithBias',
                 num_blocks=4, bias=False):
        super(TransformerLayer, self).__init__()


        # self.conv1 = nn.Conv2d(in_channels, in_channels, 1)  # 1x1 convolution nf->nf (removed for ablation)
        self.conv2 = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size, padding=(kernel_size - 1) // 2,
                               bias=False)  # 3x3 convolution
        self.sigmoid = nn.Sigmoid()
        self.conv2 = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size, padding=(kernel_size - 1) // 2,
                               bias=False)  # 3x3 convolution

        self.transformer = nn.Sequential(
            *[TransformerBlock(dim=in_channels, num_heads=num_heads, ffn_expansion_factor=ffn_expansion_factor,
                               bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks)]
        )

    def forward(self, x):
        y = self.conv2(x)
        y = self.sigmoid(y)

        out = torch.mul(self.transformer(x), y)
        out = self.conv2(out)

        return out


class SCT(nn.Module):
    """SCPA is modified from SCNet (Jiang-Jiang Liu et al. Improving Convolutional Networks with Self-Calibrated Convolutions. In CVPR, 2020)
        Github: https://github.com/MCG-NKU/SCNet
    """

    def __init__(self, in_channels, out_channels, reduction=2, dilation=1, stride=1):
        super(SCT, self).__init__()
        group_width = in_channels // reduction

        self.conv1_a = nn.Conv2d(in_channels, group_width, kernel_size=1, bias=False)
        self.conv1_b = nn.Conv2d(in_channels, group_width, kernel_size=1, bias=False)

        self.conv2 = nn.Sequential(
            nn.Conv2d(
                group_width, group_width, kernel_size=3, stride=stride,
                padding=dilation, dilation=dilation,
                bias=False)
        )

        self.trans = TransformerLayer(group_width)

        self.up = nn.Sequential(nn.Conv2d(group_width * reduction, in_channels, kernel_size=1, bias=False),
                                nn.PixelShuffle(2),
                                nn.Conv2d(in_channels // (reduction ** 2), out_channels, kernel_size=3, padding=1))

        self.res = nn.Sequential(nn.PixelShuffle(2),
                                 nn.Conv2d(in_channels // (reduction ** 2), out_channels, kernel_size=3, padding=1))

        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        residual = x

        out_a = self.conv1_a(x)
        out_b = self.conv1_b(x)
        out_a = self.lrelu(out_a)
        out_b = self.lrelu(out_b)

        out_a = self.conv2(out_a)
        out_b = self.trans(out_b)
        out_a = self.lrelu(out_a)
        out_b = self.lrelu(out_b)

        out = self.up(torch.cat([out_a, out_b], dim=1))

        residual = self.res(residual)
        out += residual

        return out