import torch
import torch.nn as nn
import torch.nn.functional as F

class FasterGhostModule(nn.Module):
    """
    FasterGhostModule: Lightweight convolutional block used in EUAVDet FFPN.
    Generates intrinsic + cheap ghost feature maps to reduce computation.
    """

    def __init__(self, in_channels, out_channels, ratio=2, kernel_size=1, stride=1, use_act=True):
        super(FasterGhostModule, self).__init__()
        self.out_channels = out_channels
        self.init_channels = int(out_channels / ratio)
        self.new_channels = out_channels - self.init_channels

        # Primary (intrinsic) conv
        self.primary_conv = nn.Sequential(
            nn.Conv2d(in_channels, self.init_channels, kernel_size, stride, kernel_size // 2, bias=False),
            nn.BatchNorm2d(self.init_channels),
            nn.SiLU(inplace=True) if use_act else nn.Identity()
        )

        # Cheap operation: depthwise conv to generate ghost maps
        self.cheap_conv = nn.Sequential(
            nn.Conv2d(self.init_channels, self.new_channels, 3, 1, 1, groups=self.init_channels, bias=False),
            nn.BatchNorm2d(self.new_channels),
            nn.SiLU(inplace=True) if use_act else nn.Identity()
        )

    def forward(self, x):
        # Step 1: Generate intrinsic features
        x1 = self.primary_conv(x)

        # Step 2: Generate cheap ghost features
        x2 = self.cheap_conv(x1)

        # Step 3: Concatenate and trim if necessary
        out = torch.cat([x1, x2], dim=1)
        out = out[:, :self.out_channels, :, :]  # Ensure output channel match

        return out
