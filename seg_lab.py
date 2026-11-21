"""
Project 2: Crack Segmentation with a tiny U-Net (UCS668)
Mehul Khanna, 102323034

Project 1 answered "is there a crack in this image?" (classification).
Project 2 answers "WHICH PIXELS are crack?" (segmentation).

  input : road photo, 3 x 256 x 256
  output: mask,       1 x 256 x 256   (each pixel: probability of crack)

Run:   python seg_lab.py
"""
import glob
import json
import os

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
EPOCHS = 25
BATCH_SIZE = 8
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- 1. DATA
class CrackMasks(Dataset):
    """Pairs of (image, mask). Mask pixel = 1 for crack, 0 for background."""
    def __init__(self, names):
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        img = Image.open(f"{HERE}/data/images/{name}.jpg").convert("RGB")
        mask = Image.open(f"{HERE}/data/masks/{name}.png")
        x = torch.tensor(np.array(img), dtype=torch.float32).permute(2, 0, 1) / 255  # 3x256x256
        y = torch.tensor(np.array(mask) > 127, dtype=torch.float32).unsqueeze(0)     # 1x256x256
        return x, y


def get_loaders():
    names = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{HERE}/data/images/*.jpg"))
    order = torch.randperm(len(names), generator=torch.Generator().manual_seed(SEED)).tolist()
    n_test = int(0.2 * len(names))
    test = [names[i] for i in order[:n_test]]
    train = [names[i] for i in order[n_test:]]
    return (DataLoader(CrackMasks(train), batch_size=BATCH_SIZE, shuffle=True),
            DataLoader(CrackMasks(test), batch_size=BATCH_SIZE), test)


# ---------------------------------------------------------------- 2. MODEL
def block(c_in, c_out):
    """Two 3x3 convs with padding=1, so height and width stay the same."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
    )


class TinyUNet(nn.Module):
    """Encoder shrinks the image (what is there), decoder grows it back (where it is).
    Skip connections copy encoder features to the decoder to keep thin details.

    256 -enc1-> 16x256 -pool-> 128 -enc2-> 32x128 -pool-> 64 -bottleneck-> 64x64
        -up-> 32x128 (+skip enc2) -dec2-> 32x128 -up-> 16x256 (+skip enc1) -dec1-> 16x256 -> 1x256
    """
    def __init__(self):
        super().__init__()
        self.enc1 = block(3, 16)
        self.enc2 = block(16, 32)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = block(32, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)   # doubles height and width
        self.dec2 = block(64, 32)                            # 64 = 32 (up) + 32 (skip)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = block(32, 16)                            # 32 = 16 (up) + 16 (skip)
        self.out = nn.Conv2d(16, 1, 1)                       # 1 score per pixel

    def forward(self, x):
        e1 = self.enc1(x)                                    # 16 x 256 x 256
        e2 = self.enc2(self.pool(e1))                        # 32 x 128 x 128
        b = self.bottleneck(self.pool(e2))                   # 64 x  64 x  64
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))  # skip connection
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1)) # skip connection
        return self.out(d1)                                  # logits, 1 x 256 x 256


# ---------------------------------------------------------------- 3. LOSS + METRICS
def dice_loss(logits, target, eps=1.0):
    """1 - Dice. Dice = 2|A n B| / (|A| + |B|): overlap of predicted and true crack."""
    p = torch.sigmoid(logits)
    inter = (p * target).sum()
    return 1 - (2 * inter + eps) / (p.sum() + target.sum() + eps)


bce = nn.BCEWithLogitsLoss()


def loss_fn(logits, target):
    # Only about 3% of pixels are crack. BCE alone can score 97% by saying "no crack"
    # everywhere; Dice only cares about the crack pixels, so we add both.
    return bce(logits, target) + dice_loss(logits, target)


def evaluate(model, loader):
    """Pixel accuracy, IoU and Dice over the whole test set (crack = positive)."""
    model.eval()
    tp = fp = fn = tn = 0
    with torch.no_grad():
        for x, y in loader:
            pred = (torch.sigmoid(model(x.to(DEVICE))) > 0.5).float().cpu()
            tp += (pred * y).sum().item()
            fp += (pred * (1 - y)).sum().item()
            fn += ((1 - pred) * y).sum().item()
            tn += ((1 - pred) * (1 - y)).sum().item()
    return {"pixel_acc": 100 * (tp + tn) / (tp + tn + fp + fn),
            "iou": tp / (tp + fp + fn), "dice": 2 * tp / (2 * tp + fp + fn),
            "all_background_acc": 100 * (tn + fp) / (tp + tn + fp + fn)}


# ---------------------------------------------------------------- 4. TRAIN
def main():
    torch.manual_seed(SEED)
    train_loader, test_loader, test_names = get_loaders()
    model = TinyUNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters, "
          f"{len(train_loader.dataset)} train / {len(test_loader.dataset)} test images")

    history = []
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for x, y in train_loader:                      # same 5-step loop as Project 1
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item()
        m = evaluate(model, test_loader)
        history.append({"epoch": epoch + 1, "loss": total / len(train_loader), **m})
        print(f"epoch {epoch + 1:2d}  loss {history[-1]['loss']:.3f}  "
              f"IoU {m['iou']:.3f}  Dice {m['dice']:.3f}  pixel acc {m['pixel_acc']:.2f}%")

    torch.save(model.state_dict(), f"{HERE}/results/tiny_unet.pt")
    json.dump({"history": history, "final": history[-1], "test_names": test_names,
               "params": sum(p.numel() for p in model.parameters()), "device": DEVICE},
              open(f"{HERE}/results/seg_results.json", "w"), indent=2)


if __name__ == "__main__":
    main()
