import torch
import torch.nn as nn

class SPPF(nn.Module):
    """
    Spatial Pyramid Pooling - Fast (SPPF)
    Used in YOLOv5/YOLOv8 to capture multi-scale features efficiently.
    """

    def __init__(self, in_channels, out_channels, kernel_size=5):
        super(SPPF, self).__init__()
        hidden_channels = in_channels // 2  # reduce channels to save compute
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, 1, 1)
        self.conv2 = nn.Conv2d(hidden_channels * 4, out_channels, 1, 1)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=kernel_size, stride=1, padding=kernel_size // 2)

    def forward(self, x):
        x = self.act(self.bn1(self.conv1(x)))
        y1 = self.pool(x)
        y2 = self.pool(y1)
        y3 = self.pool(y2)
        out = torch.cat([x, y1, y2, y3], 1)
        out = self.act(self.bn2(self.conv2(out)))
        return out
