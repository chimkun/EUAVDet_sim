import cv2
import torchvision.transforms as T
import torch 
import torch.nn as nn
import torch.nn.functional as F
from backbone.model_backbone import EUAVDetBackbone
from PIL import Image
from backbone.model_backbone import EUAVDetBackbone
from neck.FFPN import EUAVDet_FFPN
from head.detector_head import EUAVDet_Head


class EUAVDet(nn.Module):
    def __init__(self, num_classes=20):
        super(EUAVDet, self).__init__()
        self.backbone = EUAVDetBackbone()           # your MKAB backbone
        self.neck = EUAVDet_FFPN()
        self.head = EUAVDet_Head(num_classes=num_classes)

    def forward(self, x):
        feats = self.backbone(x)
        # print("len feats:", len(feats))
        neck_outs = self.neck(feats)
        preds = neck_outs
        # print("to head:", len(preds))
        # for pred in preds: print(" pred shape:", pred.shape)
        preds = self.head(neck_outs)
        return preds


# model = EUAVDet(num_classes=7)
# model.eval()

# img = cv2.imread("screenshot.jpg")
# img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# # Convert NumPy array -> PIL image
# img_pil = Image.fromarray(img)

# # Define transform
# transform = T.Compose([
#     T.Resize((640, 640)),
#     T.ToTensor()
# ])

# # Apply transform and add batch dimension
# x = transform(img_pil).unsqueeze(0)

# with torch.no_grad():
#     outputs = model(x)

# for i, feat in enumerate(outputs):
#     print(f"Feature {i}: shape = {feat.shape}")
