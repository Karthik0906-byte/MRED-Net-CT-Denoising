
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.conv1 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1
        )

        self.bn1 = nn.BatchNorm2d(channels)

        self.conv2 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1
        )

        self.bn2 = nn.BatchNorm2d(channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        return self.relu(out + identity)


class EncoderBlock(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=3, padding=1
        )

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.residual = ResidualBlock(out_channels)

        self.pool = nn.MaxPool2d(2)

    def forward(self, x):

        x = self.relu(self.bn(self.conv(x)))
        features = self.residual(x)

        return self.pool(features), features


class DecoderBlock(nn.Module):

    def __init__(self, in_channels, skip_channels, out_channels):

        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels, out_channels,
            kernel_size=2, stride=2
        )

        self.conv = nn.Sequential(
            nn.Conv2d(
                out_channels + skip_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            ResidualBlock(out_channels)
        )

    def forward(self, x, skip):

        x = self.up(x)

        x = torch.cat([x, skip], dim=1)

        return self.conv(x)


class MREDNet_ResUNet(nn.Module):

    """
    Modified MRED-Net using a Residual U-Net architecture.

    Input:  Quarter-dose CT image
    Output: Denoised CT image
    """

    def __init__(self, in_channels=1, base_channels=32):

        super().__init__()

        self.enc1 = EncoderBlock(
            in_channels, base_channels
        )

        self.enc2 = EncoderBlock(
            base_channels, base_channels * 2
        )

        self.enc3 = EncoderBlock(
            base_channels * 2, base_channels * 4
        )

        self.bottleneck = nn.Sequential(
            nn.Conv2d(
                base_channels * 4,
                base_channels * 8,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(inplace=True),

            ResidualBlock(base_channels * 8)
        )

        self.dec3 = DecoderBlock(
            base_channels * 8,
            base_channels * 4,
            base_channels * 4
        )

        self.dec2 = DecoderBlock(
            base_channels * 4,
            base_channels * 2,
            base_channels * 2
        )

        self.dec1 = DecoderBlock(
            base_channels * 2,
            base_channels,
            base_channels
        )

        self.output = nn.Conv2d(
            base_channels, in_channels,
            kernel_size=1
        )

    def forward(self, x):

        e1, skip1 = self.enc1(x)
        e2, skip2 = self.enc2(e1)
        e3, skip3 = self.enc3(e2)

        b = self.bottleneck(e3)

        d3 = self.dec3(b, skip3)
        d2 = self.dec2(d3, skip2)
        d1 = self.dec1(d2, skip1)

        # Residual image reconstruction
        residual = self.output(d1)

        return x + residual
