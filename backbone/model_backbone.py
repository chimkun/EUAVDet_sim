from backbone.EFD import EFD
from backbone.MKAB import MKAB, CBS
from backbone.SPPF import SPPF
from PIL import Image
import torch 
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import cv2

class EUAVDetBackbone(nn.Module):
    def __init__(self, channels_list=[32, 64, 128, 256]):
        super(EUAVDetBackbone, self).__init__()
        
        # EFD: input RGB (3) → channels_list[0]
        self.efd = EFD(3, channels_list[0], stride=2, expansion=1.5)

        # MKAB + CBS 1
        self.stage1 = nn.Sequential(
            MKAB(channels_list[0], channels_list[0]),
            CBS(channels_list[0], channels_list[1], k=3, s=2)  # downsample
        )

        # MKAB + CBS 2
        self.stage2 = nn.Sequential(
            MKAB(channels_list[1], channels_list[1]),
            CBS(channels_list[1], channels_list[2], k=3, s=2)
        )

        # MKAB + CBS 3
        self.stage3 = nn.Sequential(
            MKAB(channels_list[2], channels_list[2]),
            CBS(channels_list[2], channels_list[3], k=3, s=2)
        )

        # Final MKAB (no CBS after)
        self.stage4 = MKAB(channels_list[3], channels_list[3])

        # SPPF
        self.sppf = SPPF(channels_list[3], channels_list[3], kernel_size=5)

    def forward(self, x):
        x = self.efd(x)
        x1 = self.stage1(x) # MKAB + CBS 1 
        x2 = self.stage2(x1) # MKAB + CBS 2
        x3 = self.stage3(x2) # MKAB + CBS 3
        x4 = self.stage4(x3) # MKAB only
        x5 = self.sppf(x4)
        return [x2, x3, x4, x5]
    
if __name__ == "__main__":
    model = EUAVDetBackbone()
    model.eval()

    img = cv2.imread("screenshot.jpg")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Convert NumPy array -> PIL image
    img_pil = Image.fromarray(img)

    # Define transform
    transform = T.Compose([
        T.Resize((640, 640)),
        T.ToTensor()
    ])

    # Apply transform and add batch dimension
    x = transform(img_pil).unsqueeze(0)

    with torch.no_grad():
        outputs = model(x)

    for i, feat in enumerate(outputs):
        print(f"Feature {i}: shape = {feat.shape}")

