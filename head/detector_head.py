import torch
import torch.nn as nn
from backbone.MKAB import CBS

class EUAVDet_Head(nn.Module):
    """
    EUAVDet Detection Head.
    Anchor-free multi-scale head with lightweight conv layers for classification,
    regression, and objectness prediction.

    Expects features in order: [P2, P3, P5] (low -> mid -> high level)
    Typical strides for these: [8, 16, 32] (for 640x640 input)
    """

    def __init__(self, ch=[256, 256, 256], num_classes=20, width=1.0):
        """
        Args:
            ch: list of input channels from neck outputs [P2, P3, P5]
            num_classes: number of object classes
            width: width scaling factor (for lightweight variants)
        """
        super(EUAVDet_Head, self).__init__()

        assert isinstance(ch, (list, tuple)) and len(ch) == 3, "ch must be a list of three channel sizes [P2, P3, P5]"

        self.num_classes = num_classes
        self.strides = [8, 16, 32]  # match P2, P3, P5
        self.num_outputs = num_classes + 5  # [x, y, w, h, obj] + classes

        # build detection branches
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()

        for ch_in in ch:
            ch_mid = max(1, int(ch_in * width))

            # Shared lightweight conv layers
            self.cls_convs.append(
                nn.Sequential(
                    CBS(ch_in, ch_mid, k=3, s=1),
                    CBS(ch_mid, ch_mid, k=3, s=1),
                )
            )
            self.reg_convs.append(
                nn.Sequential(
                    CBS(ch_in, ch_mid, k=3, s=1),
                    CBS(ch_mid, ch_mid, k=3, s=1),
                )
            )

            # Prediction layers
            self.cls_preds.append(
                nn.Conv2d(ch_mid, num_classes, 1)
            )
            self.reg_preds.append(
                nn.Conv2d(ch_mid, 4, 1)
            )
            self.obj_preds.append(
                nn.Conv2d(ch_mid, 1, 1)
            )
    
    def make_grid(self, H, W, device):
        """Helper to create coordinate grid for decoding."""
        yv, xv = torch.meshgrid(
            [torch.arange(H, device=device), torch.arange(W, device=device)],
            indexing='ij'
        )
        grid = torch.stack((xv, yv), 0).unsqueeze(0).float()  # [1, 2, H, W]
        return grid
    def forward(self, feats):
        """
        Args:
            feats: list of feature maps from neck in order [P2, P3, P5]
                shapes: [B, C_p2, H2, W2], [B, C_p3, H3, W3], [B, C_p5, H5, W5]
        Returns:
            boxes: Tensor [B, T, 4] where T = total number of boxes across all feature maps
        """
        assert len(feats) == 3, "Expecting 3 feature maps [P2, P3, P5]"

        batch_size = feats[0].shape[0]
        decoded_boxes = []

        for i, x in enumerate(feats):
            # classification branch
            cls_feat = self.cls_convs[i](x)
            cls_out = self.cls_preds[i](cls_feat)   # [B, num_classes, H, W]

            # regression branch
            reg_feat = self.reg_convs[i](x)
            reg_out = self.reg_preds[i](reg_feat)   # [B, 4, H, W]
            obj_out = self.obj_preds[i](reg_feat)   # [B, 1, H, W]

            # concat all predictions: [x,y,w,h,obj,cls...]
            out = torch.cat([reg_out, obj_out, cls_out], dim=1)  # [B, 5+num_classes, H, W]

            # --- decode bounding boxes ---
            stride = self.strides[i]
            B, C, H, W = out.shape

            # split (no in-place ops)
            xywh = out[:, :4, :, :].sigmoid()  # [B,4,H,W]
            grid = self.make_grid(H, W, x.device)

            # compute out-of-place
            xy = (xywh[:, :2, :, :] + grid) * stride
            wh = torch.exp(xywh[:, 2:, :, :]) * stride
            xywh = torch.cat([xy, wh], dim=1)  # reassembled safely

            # flatten spatial dims
            xywh = xywh.view(B, 4, -1).permute(0, 2, 1)  # [B, HW, 4]
            decoded_boxes.append(xywh)

        # concat all scales
        boxes = torch.cat(decoded_boxes, dim=1)  # [B, T, 4]
        return boxes



if __name__ == "__main__":
    feats = [
        torch.randn(1, 256, 32, 32),  # P2
        torch.randn(1, 256, 16, 16),  # P4
        torch.randn(1, 256, 16, 16)  # P5
    ]
    head = EUAVDet_Head(num_classes=10)
    outs = head(feats)
    print("type:", type(outs))
    for o in outs:
        print(o.shape)
