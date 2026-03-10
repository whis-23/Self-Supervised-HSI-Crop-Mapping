import os
import time
import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import SalinasDataset
from models.classifier import SpectralClassifier

# ─────────────────────────────────────────────────────────────────────────────
# Hyperparameters  (Keep ROOT_DIR in sync with train/dataset)
# ─────────────────────────────────────────────────────────────────────────────
ROOT_DIR   = "."
CROP_SIZE  = 224
BATCH_SIZE = 16       # Can be larger than pre-training since Decoder is deleted
EPOCHS     = 100
LR         = 1e-4     # Linear probing / finetuning learning rate
NUM_CLASSES = 17      # 16 crops + 1 background (0)

# ─────────────────────────────────────────────────────────────────────────────
# Dataset Loaders
# ─────────────────────────────────────────────────────────────────────────────
def build_dataloader(mode: str, batch_size: int, num_workers: int = 4) -> DataLoader:
    ds = SalinasDataset(
        root_dir=ROOT_DIR,
        mode=mode,
        crop_size=CROP_SIZE,
        samples_per_epoch=2000 if mode == "train" else None,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=(mode == "train"),
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=(mode == "train"),
    )

# ─────────────────────────────────────────────────────────────────────────────
# Training Routine
# ─────────────────────────────────────────────────────────────────────────────
def finetune(pretrained_ckpt: str = "checkpoints/mae_epoch_400.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Starting Fine-Tuning on {device} ...")

    # 1. Load Data
    train_loader = build_dataloader("train", BATCH_SIZE)
    val_loader   = build_dataloader("val", BATCH_SIZE)
    test_loader  = build_dataloader("test", BATCH_SIZE * 2)

    # 2. Build Model & Load MAE Backbone
    model = SpectralClassifier(
        pretrained_mae_path=pretrained_ckpt if os.path.exists(pretrained_ckpt) else None,
        num_classes=NUM_CLASSES
    ).to(device)

    # Note: CrossEntropyLoss ignores class 0 (background pixels without labels)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler    = torch.amp.GradScaler("cuda", enabled=True)

    os.makedirs("checkpoints_ft", exist_ok=True)
    best_oa = 0.0

    epoch_bar = tqdm(range(EPOCHS), desc="Fine-Tuning", unit="ep", position=0)

    for epoch in epoch_bar:
        t0 = time.time()
        
        # ── TRAIN ─────────────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        
        train_inner = tqdm(train_loader, desc=f"  Train {epoch+1:>3}/{EPOCHS}", leave=False, position=1)
        for data, target in train_inner:
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(data)  # (B, 17, 224, 224)
                loss   = criterion(logits, target)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            train_inner.set_postfix(loss=f"{loss.item():.4f}")

        # ── VALIDATION ────────────────────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        correct  = 0
        total    = 0
        
        val_inner = tqdm(val_loader, desc=f"  Val   {epoch+1:>3}/{EPOCHS}", leave=False, position=1)
        with torch.no_grad():
            for data, target in val_inner:
                data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
                
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(data)
                    loss   = criterion(logits, target)
                    
                val_loss += loss.item()
                val_inner.set_postfix(loss=f"{loss.item():.4f}")
                
                # Calculate Accuracy (ignoring background 0)
                preds = torch.argmax(logits, dim=1)
                valid_mask = (target != 0)
                
                correct += (preds[valid_mask] == target[valid_mask]).sum().item()
                total   += valid_mask.sum().item()

        scheduler.step()
        
        avg_t_loss = train_loss / len(train_loader)
        avg_v_loss = val_loss / len(val_loader)
        oa = (correct / total * 100.0) if total > 0 else 0.0
        elapsed = time.time() - t0

        epoch_bar.set_postfix(t_loss=f"{avg_t_loss:.3f}", v_loss=f"{avg_v_loss:.3f}", OA=f"{oa:.2f}%")
        tqdm.write(
            f"Epoch {epoch+1:>3}/{EPOCHS} │ "
            f"Loss: {avg_t_loss:.4f} / {avg_v_loss:.4f} │ OA: {oa:>5.2f}% │ {elapsed:.1f}s"
        )

        # ── Save Best Checkpoint ─────────────────────────────────────────────
        if oa > best_oa or epoch == EPOCHS - 1:
            best_oa = max(best_oa, oa)
            torch.save(model.state_dict(), f"checkpoints_ft/classifier_best.pth")

    print(f"\nFine-Tuning Complete! Best Validation OA: {best_oa:.2f}%")
    print("Run test evaluation logic or inference script next.")


if __name__ == "__main__":
    finetune()
