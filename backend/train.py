import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from model import get_model
from tqdm import tqdm
import numpy as np

# ─────────────────────────────────────────────────────────────────
# Improved Training Pipeline — v2.1
#   • Richer data augmentation (colour jitter, sharpness, erasing)
#   • Balanced sampling via WeightedRandomSampler
#   • Class-weighted CrossEntropyLoss for imbalanced datasets
#   • Unfreeze last 2 feature blocks (not just the last one)
#   • LR scheduler (ReduceLROnPlateau)
#   • Best-model checkpoint by val accuracy
# ─────────────────────────────────────────────────────────────────

def train_model(
    dataset_path: str,
    model_save_path: str,
    epochs: int = 25,
    batch_size: int = 8,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # ── Data Augmentation ────────────────────────────────────────
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.4),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    if not os.path.exists(dataset_path):
        print(f"[ERROR] Dataset path does not exist: {dataset_path}")
        return

    # ── Dataset Split ────────────────────────────────────────────
    full_dataset = datasets.ImageFolder(root=dataset_path, transform=train_transform)
    n_classes = len(full_dataset.classes)
    print(f"[INFO] Classes: {full_dataset.classes}  |  Total samples: {len(full_dataset)}")

    train_size = int(0.8 * len(full_dataset))
    val_size   = len(full_dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    # Apply val-only transform to validation subset
    val_ds.dataset = datasets.ImageFolder(root=dataset_path, transform=val_transform)

    # ── Balanced Sampler (handles class imbalance) ───────────────
    class_counts = np.bincount([full_dataset.targets[i] for i in train_ds.indices])
    class_weights  = 1.0 / class_counts
    sample_weights = [class_weights[full_dataset.targets[i]] for i in train_ds.indices]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,     num_workers=0)

    # ── Model — Unfreeze last 2 feature blocks ───────────────────
    model = get_model(num_classes=n_classes, pretrained=True).to(device)
    for param in model.features.parameters():
        param.requires_grad = False
    for param in model.features[-1].parameters():
        param.requires_grad = True
    for param in model.features[-2].parameters():
        param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True

    # ── Class-weighted loss ───────────────────────────────────────
    cw = torch.tensor(class_weights / class_weights.sum() * n_classes, dtype=torch.float).to(device)
    criterion = nn.CrossEntropyLoss(weight=cw)

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=5e-4, weight_decay=1e-4
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=4, factor=0.5, verbose=True
    )

    best_acc = 0.0
    print("[INFO] Starting training…")

    for epoch in range(epochs):
        # ── Train ────────────────────────────────────────────────
        model.train()
        running_loss = correct = total = 0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted  = torch.max(outputs, 1)
            total         += labels.size(0)
            correct       += (predicted == labels).sum().item()

        train_acc = 100 * correct / total

        # ── Validate ─────────────────────────────────────────────
        model.eval()
        val_loss = val_correct = val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs  = model(images)
                val_loss += criterion(outputs, labels).item()
                _, pred   = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (pred == labels).sum().item()

        val_acc = 100 * val_correct / val_total
        scheduler.step(val_acc)

        print(
            f"  Epoch [{epoch+1}/{epochs}]"
            f"  Train Loss: {running_loss/len(train_loader):.4f}"
            f"  Train Acc: {train_acc:.2f}%"
            f"  |  Val Loss: {val_loss/len(val_loader):.4f}"
            f"  Val Acc: {val_acc:.2f}%"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), model_save_path)
            print(f"  ✓ Saved best model  (Val Acc: {best_acc:.2f}%)")

    print(f"\n[INFO] Training complete. Best Val Acc: {best_acc:.2f}%")
    print(f"[INFO] Model saved to: {model_save_path}")


if __name__ == "__main__":
    DATASET_DIR  = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'dataset'))
    MODEL_PATH   = os.path.join(os.path.dirname(__file__), 'saved_model.pth')
    train_model(dataset_path=DATASET_DIR, model_save_path=MODEL_PATH, epochs=25, batch_size=8)
