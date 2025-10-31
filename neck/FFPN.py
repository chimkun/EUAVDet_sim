import torch
import torch.nn as nn
import torch.nn.functional as F
from backbone.MKAB import CBS
from neck.FGM import FasterGhostModule

class EUAVDet_FFPN(nn.Module):
    """
    Focused Feature Pyramid Network (FFPN) for EUAVDet.
    Lightweight neck that fuses backbone features (C2, C3, C5)
    using FasterGhostModules for efficient multi-scale feature fusion.
    """

    def __init__(self, ch_in=[64, 128, 256, 256]):
        """
        Args:
            ch_in: list of input channels from backbone stages [C1, C2, C3, C4/C5].
                   For example, backbone returns [x2, x3, x4, x5].
        """
        super(EUAVDet_FFPN, self).__init__()

        # === 1. Channel reduction for alignment ===
        self.reduce_c5 = CBS(ch_in[3], ch_in[2], k=1, s=1)  # C5 → C3 channels
        self.reduce_c3 = CBS(ch_in[2], ch_in[2], k=1, s=1)  # C3 identity
        self.reduce_c2 = CBS(ch_in[1], ch_in[2], k=1, s=1)  # C2 → C3 channels

        # === 2. Fusion blocks ===
        # Top-down: fuse C5→C3
        self.fuse_topdown_1 = FasterGhostModule(ch_in[2] * 2, ch_in[2])
        # Then fuse C3→C2
        self.fuse_topdown_2 = FasterGhostModule(ch_in[2] * 2, ch_in[2])

        # === 3. Bottom-up refinement (PAN-like)
        self.downsample_1 = CBS(ch_in[2], ch_in[2], k=3, s=2)  # P2 → down
        self.fuse_bottomup_1 = FasterGhostModule(ch_in[2] * 2, ch_in[2])

        self.downsample_2 = CBS(ch_in[2], ch_in[2], k=3, s=2)  # P3 → down
        self.fuse_bottomup_2 = FasterGhostModule(ch_in[2] * 2, ch_in[2])

    def forward(self, feats):
        """
        Args:
            feats: list of feature maps from backbone [C2, C3, C4, C5]
            returns: list of fused multi-scale features [P2, P3, P5]
        """
        c2, c3, _, c5 = feats  # discard c4 as requested
        # print("shape:", c2.shape, c3.shape, _.shape, c5.shape)
        # === 1. Channel alignment ===
        c5r = self.reduce_c5(c5)
        c3r = self.reduce_c3(c3)
        c2r = self.reduce_c2(c2)

        # === 2. Top-down path ===
        up_c5 = F.interpolate(c5r, size=c3r.shape[-2:], mode='nearest')
        p3 = torch.cat([c3r, up_c5], dim=1)
        p3 = self.fuse_topdown_1(p3)

        up_p3 = F.interpolate(p3, size=c2r.shape[-2:], mode='nearest')
        p2 = torch.cat([c2r, up_p3], dim=1)
        p2 = self.fuse_topdown_2(p2)

        # === 3. Bottom-up refinement (PAN-style) ===
        down_p2 = self.downsample_1(p2)
        n3 = torch.cat([down_p2, p3], dim=1)
        n3 = self.fuse_bottomup_1(n3)

        # n3 and c5r both are 40×40 → fuse directly
        n5 = torch.cat([n3, c5r], dim=1)
        n5 = self.fuse_bottomup_2(n5)

        return [p2, n3, n5]
    # def forward(self, feats):
    #     """
    #     Args:
    #         feats: [C2, C3, C4, C5] from backbone
    #     Returns:
    #         [P3, P4] fused feature maps for detection heads
    #             - P3: stride 8
    #             - P4: stride 16
    #     """
    #     c2, c3, c4, c5 = feats  # we only use C3, C4
    #     print("tensors:", c2.shape, c3.shape, c4.shape, c5.shape)

    #     # === 1. Reduce ===
    #     c4r = self.reduce_c4(c4)  # [B, 256, H/16, W/16]
    #     c3r = self.reduce_c3(c3)  # [B, 256, H/8,  W/8]

    #     # === 2. Top-down fusion ===
    #     up_c4 = F.interpolate(c4r, scale_factor=2, mode='nearest')
    #     p3 = torch.cat([c3r, up_c4], dim=1)
    #     p3 = self.fuse_topdown(p3)  # [B, 256, H/8, W/8]

    #     # === 3. Bottom-up refinement ===
    #     down_p3 = F.max_pool2d(p3, kernel_size=2, stride=2)
    #     p4 = torch.cat([c4r, down_p3], dim=1)
    #     p4 = self.fuse_bottomup(p4)  # [B, 512, H/16, W/16]

    #     return [p3, p4]

# if __name__ == "__main__":
#     feats = [
#         torch.randn(1, 256, 32, 32),  # P3
#         torch.randn(1, 512, 16, 16),  # P4
#     ]
#     head = EUAVDet_Head(ch=[256, 512], num_classes=10)
#     outs = head(feats)
#     for o in outs:
#         print(o.shape)