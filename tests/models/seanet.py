"""SEANet generators, written from the papers, for the compiler tests of test_onnx_seanet.py
(which gives them random weights).

Offline SEANet: Tagliasacchi et al., "SEANet: A Multi-modal Speech Enhancement Network",
Interspeech 2020 (arXiv 2009.02095), Figure 2, audio-only variant:

    Conv1D(k=7, n=32)
    Encoder block (N, S) for (64, 2), (128, 2), (256, 8), (512, 8):
        residual units (N/2, dilation 1, 3, 9), then Conv1D(k=2S, n=N, stride S)
    Conv1D(k=7, n=128), Conv1D(k=7, n=512)
    Decoder block (N, S) for (256, 8), (128, 8), (64, 2), (32, 2):
        TransposedConv1D(k=2S, n=N, stride S), then residual units (N, dilation 1, 3, 9)
    Conv1D(k=7, n=1)

A skip connection is added between each encoder block and its mirrored decoder block, and the
outermost one adds the input waveform to the output. ELU activations. The paper gives neither the
padding nor the output activation: as in MelGAN, whose generator the paper's decoder follows, the
convolutions use reflect padding, an ELU comes before every convolution but the first, and the
output goes through tanh.

Streaming SEANet: Li et al., "Real-time Speech Frequency Bandwidth Extension", ICASSP 2021
(arXiv 2010.10677): the same network with all convolutions causal (padding only on the past),
4x fewer channels in every layer, and pre-activation residual and skip connections. It makes
256 samples (16 ms at 16 kHz) per step. Here it is in its offline form: zero padding on the past
instead of the buffers of past samples that streaming inference keeps between steps.

Weight normalization and the training-only discriminator are left out: at inference, weight
normalization is folded into the convolution weights.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

STRIDES = (2, 2, 8, 8)
DILATIONS = (1, 3, 9)


class _Conv(nn.Module):
    """Conv1d with "same" output length (stride 1) or length / stride, padded either on both
    sides by reflection (offline) or with zeros on the past only (causal)."""

    def __init__(self, cin, cout, kernel, stride=1, dilation=1, causal=False):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, kernel, stride=stride, dilation=dilation)
        total = dilation * (kernel - 1) - (stride - 1)
        if causal:
            self.pad = nn.ConstantPad1d((total, 0), 0.0)
        else:
            self.pad = nn.ReflectionPad1d((total // 2, total - total // 2))

    def forward(self, x):
        return self.conv(self.pad(x))


class _ConvTranspose(nn.Module):
    """ConvTranspose1d(k=2S, stride S) that makes length * S samples: crops S/2 samples on each
    side (offline), or the last S samples (causal)."""

    def __init__(self, cin, cout, stride, causal=False):
        super().__init__()
        self.causal = causal
        self.stride = stride
        padding = 0 if causal else stride // 2
        self.conv = nn.ConvTranspose1d(cin, cout, 2 * stride, stride=stride, padding=padding)

    def forward(self, x):
        x = self.conv(x)
        return x[..., :-self.stride] if self.causal else x


class ResidualUnit(nn.Module):
    """x + Conv1D(k=1)(ELU(Conv1D(k=3, dilation)(ELU(x)))): pre-activation."""

    def __init__(self, channels, dilation, causal):
        super().__init__()
        self.conv1 = _Conv(channels, channels, 3, dilation=dilation, causal=causal)
        self.conv2 = _Conv(channels, channels, 1, causal=causal)

    def forward(self, x):
        return x + self.conv2(F.elu(self.conv1(F.elu(x))))


class EncoderBlock(nn.Module):
    def __init__(self, channels, stride, causal):
        super().__init__()
        self.residuals = nn.Sequential(
            *[ResidualUnit(channels // 2, d, causal) for d in DILATIONS])
        self.down = _Conv(channels // 2, channels, 2 * stride, stride=stride, causal=causal)

    def forward(self, x):
        return self.down(F.elu(self.residuals(x)))


class DecoderBlock(nn.Module):
    def __init__(self, channels, stride, causal):
        super().__init__()
        self.up = _ConvTranspose(2 * channels, channels, stride, causal=causal)
        self.residuals = nn.Sequential(
            *[ResidualUnit(channels, d, causal) for d in DILATIONS])

    def forward(self, x):
        return self.residuals(self.up(F.elu(x)))


class Seanet(nn.Module):
    """SEANet generator: x [batch, 1, length] -> enhanced x, same shape. length must be a multiple
    of 256 (the product of the strides).

    base: channels of the first convolution (32 in SEANet, 8 in the streaming model);
    bottleneck: channels between the two bottleneck convolutions (128, and 32 when streaming);
    causal: causal convolutions with zero padding, else reflect padding on both sides."""

    def __init__(self, base=32, bottleneck=128, causal=False):
        super().__init__()
        channels = [base * 2**i for i in range(len(STRIDES) + 1)]
        self.first = _Conv(1, base, 7, causal=causal)
        self.encoder = nn.ModuleList(
            [EncoderBlock(c, s, causal) for c, s in zip(channels[1:], STRIDES)])
        self.bottleneck1 = _Conv(channels[-1], bottleneck, 7, causal=causal)
        self.bottleneck2 = _Conv(bottleneck, channels[-1], 7, causal=causal)
        self.decoder = nn.ModuleList(
            [DecoderBlock(c, s, causal)
             for c, s in zip(reversed(channels[:-1]), reversed(STRIDES))])
        self.last = _Conv(base, 1, 7, causal=causal)

    def forward(self, audio):
        x = self.first(audio)
        skips = [x]
        for block in self.encoder:
            x = block(x)
            skips.append(x)
        x = self.bottleneck2(F.elu(self.bottleneck1(F.elu(x))))
        for block, skip in zip(self.decoder, reversed(skips[1:])):
            x = block(x + skip)
        x = self.last(F.elu(x + skips[0]))
        return torch.tanh(x + audio)


def seanet():
    """The offline SEANet of the paper (audio only)."""
    return Seanet(base=32, bottleneck=128, causal=False)


def seanet_streaming():
    """The streaming SEANet of the bandwidth extension paper (offline form: causal padding)."""
    return Seanet(base=8, bottleneck=32, causal=True)
