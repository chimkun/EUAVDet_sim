import torch
import torch.nn as nn
import torch.nn.functional as F

class EFD(nn.Module):
    """
    Efficient Feature Downsampling (EFD) module.
    Downsamples spatial resolution (e.g., stride=2) while preserving more detail than a standard Conv2d-stride2.
    """
    def __init__(self, in_channels, out_channels, stride=2, expansion=1.0): # in = 3, out = 32
        super(EFD, self).__init__()
        self.stride = stride
        mid_channels = int(in_channels * expansion)
        
        # 1x1 conv to expand (or preserve) channels
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        # activation
        self.act = nn.ReLU(inplace=True)
        
        # 3x3 conv with stride for downsampling
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        
        # 1x1 conv to project to out_channels
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        # shortcut path: if in_channels != out_channels or stride !=1 then a conv path else identity
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()
    

    def forward(self, x):
        shortcut = self.shortcut(x)

        out = self.act(self.bn1(self.conv1(x)))
        out = self.act(self.bn2(self.conv2(out)))   # <— add activation here
        out = self.bn3(self.conv3(out))

        out += shortcut
        return self.act(out)
