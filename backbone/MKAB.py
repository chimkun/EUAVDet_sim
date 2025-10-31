import torch
import torch.nn as nn
import torch.nn.functional as F

class CBS(nn.Module):
    """Conv + BatchNorm + SiLU"""
    def __init__(self, in_ch, out_ch, k=3, s=1, p=None):
        super().__init__()
        if p is None:
            p = k // 2  # same padding
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, s, p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True)
        )
    def forward(self, x):
        return self.block(x)

class MKAB(nn.Module):
    """Multi-Kernel Attention Block (as described in EUAVDet)"""
    def __init__(self, in_ch, out_ch, kernel_sizes=(3, 5, 7)):
        super().__init__()
        self.branches = nn.ModuleList([
            CBS(in_ch, out_ch, k=ks) for ks in kernel_sizes
        ])

        # Attention: compress channels → compute weights for each branch
        self.attention_conv = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch, out_ch // 4, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch // 4, len(kernel_sizes), 1, bias=True)
        )
        self.softmax = nn.Softmax(dim=1)  # across branches

    def forward(self, x):
        # 1️⃣ Multi-kernel feature extraction
        branch_outs = [branch(x) for branch in self.branches]  # list of tensors [B,C,H,W]
        stack = torch.stack(branch_outs, dim=1)  # [B, num_branches, C, H, W]

        # 2️⃣ Global attention weighting
        attn_input = sum(branch_outs) / len(branch_outs)  # [B,C,H,W]
        attn = self.attention_conv(attn_input)             # [B, num_branches, 1, 1]
        attn = self.softmax(attn)                          # normalize weights

        # 3️⃣ Weighted sum of branches
        out = (stack * attn.unsqueeze(2)).sum(dim=1)       # [B,C,H,W]
        return out
