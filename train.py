# train_detector.py
import torch
import os, cv2
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from model import EUAVDet
from torchvision import transforms

def iou_per_box(pred_boxes, gt_boxes, eps=1e-6):
    # Convert to tensors
    # print("boxes:", len(pred_boxes), len(gt_boxes), type(pred_boxes))
    if not isinstance(pred_boxes, torch.Tensor):
        pred_boxes = torch.as_tensor(pred_boxes, dtype=torch.float32)
    if not isinstance(gt_boxes, torch.Tensor):
        gt_boxes = torch.as_tensor(gt_boxes, dtype=torch.float32)

    # If gt_boxes has shape [N, 4], match batch dim
    if gt_boxes.ndim == 2 and pred_boxes.ndim == 3:
        gt_boxes = gt_boxes.unsqueeze(0).expand(pred_boxes.size(0), -1, -1)

    # Ensure same number of boxes
    if pred_boxes.size(1) != gt_boxes.size(1):
        T = min(pred_boxes.size(1), gt_boxes.size(1))
        pred_boxes = pred_boxes[:, :T, :]
        gt_boxes = gt_boxes[:, :T, :]

    # Compute IoU
    x1 = torch.max(pred_boxes[..., 0], gt_boxes[..., 0])
    y1 = torch.max(pred_boxes[..., 1], gt_boxes[..., 1])
    x2 = torch.min(pred_boxes[..., 2], gt_boxes[..., 2])
    y2 = torch.min(pred_boxes[..., 3], gt_boxes[..., 3])

    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area_pred = (pred_boxes[..., 2] - pred_boxes[..., 0]) * (pred_boxes[..., 3] - pred_boxes[..., 1])
    area_gt = (gt_boxes[..., 2] - gt_boxes[..., 0]) * (gt_boxes[..., 3] - gt_boxes[..., 1])
    union = area_pred + area_gt - inter + eps

    return inter / union

class SpatioTemporalIoULoss(nn.Module):
    """Differentiable ST-IoU loss for training temporal detectors."""
    def __init__(self):
        super().__init__()

    def forward(self, preds, gts, mask=None):
        """
        preds, gts: [B, T, 4]
        mask: [B, T] where 1 = valid frame, 0 = ignored (optional)
        """
        ious = iou_per_box(preds, gts)  # [B, T]

        if mask is not None:
            ious = ious * mask
            valid_count = mask.sum(dim=1).clamp(min=1)
        else:
            valid_count = torch.tensor(preds.size(1), device=preds.device)

        st_iou = ious.sum(dim=1) / valid_count  # average per video
        loss = 1 - st_iou.mean()  # batch mean
        return loss

# ===== Dataset Loader =====
import os
import cv2
import torch
from torch.utils.data import Dataset
from PIL import Image

class YoloDataset(Dataset):
    def __init__(self, img_dir, label_dir, img_size=640, transform=None):
        """
        Args:
            img_dir: directory with training images
            label_dir: directory with YOLO-style labels
            img_size: target resize (int)
            transform: optional torchvision transforms (e.g., augmentations)
        """
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.img_files = sorted(os.listdir(img_dir))
        self.img_size = img_size
        self.transform = transform

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        # === Load image ===
        img_path = os.path.join(self.img_dir, self.img_files[idx])
        img = Image.open(img_path).convert("RGB")  # use PIL for better transform support

        # if self.transform:
        #     img = self.transform(img)
        # else:
        #     # Fallback: manual resize + tensor conversion
        #     img = img.resize((self.img_size, self.img_size))
        #     img = torch.tensor(np.array(img)).permute(2, 0, 1).float() / 255.0
        
        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img.resize((self.img_size, self.img_size)))

        # === Load label ===
        label_path = os.path.join(
            self.label_dir,
            os.path.splitext(self.img_files[idx])[0] + ".txt"
        )

        boxes = []
        if os.path.exists(label_path):
            with open(label_path, "r") as f:
                for line in f.readlines():
                    parts = list(map(float, line.strip().split()))
                    boxes.append(parts)  # [class, x, y, w, h]
        boxes = torch.tensor(boxes) if len(boxes) > 0 else torch.zeros((0, 5))

        return img, boxes[0]


# ===== Training =====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((640, 640)),
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
    transforms.ToTensor()
])

def collate_fn(batch):
    imgs, targets = zip(*batch)  # unzip list of tuples
    imgs = torch.stack(imgs, dim=0)  # stack images (same size)
    return imgs, list(targets)       # keep gt_boxes as list (variable-length)

train_dataset = YoloDataset("dataset/images/train", "dataset/labels/train", transform=transform)
train_loader = DataLoader(
    train_dataset, 
    batch_size=4, 
    shuffle=True, 
    collate_fn=collate_fn
)

model = EUAVDet(num_classes=1).to(device)
criterion = SpatioTemporalIoULoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# ==========================================
# 5️⃣  Training loop
# ==========================================

num_epochs = 10
for epoch in range(num_epochs):
    print("epoch:", epoch)
    model.train()
    total_loss = 0.0
    cnt = 0
    for imgs, gt_boxes in train_loader:
        cnt = cnt + 1
        # print("cnt:", cnt)
        # if cnt % 1000 == 1: print("  iter", cnt)
        # for i, b in enumerate(gt_boxes):
        #     if b.shape[0] != 1:
        #         print(f"[!] Sample {i} has {b.shape[0]} boxes:", b)
        imgs = imgs.to(device)             # [B, T, 3, H, W]
        gt_boxes = torch.stack(gt_boxes).to(device)   # [B, T, 4]

        preds = model(imgs)                # should output [B, T, 4] bounding boxes

        loss = criterion(preds, gt_boxes)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{num_epochs}] | Loss: {avg_loss:.4f}\n")

print("✅ Training finished successfully!")