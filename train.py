import torch
from torch.utils.data import DataLoader
from dataset import SalinasDataset
from models.mae import MaskedAutoencoderViT
from tqdm import tqdm
import math
import time
import os

# ─────────────────────────────────────────────────────────────────────────────
# Central config – change ROOT_DIR / DATASET_DIR here once to affect everything
# ─────────────────────────────────────────────────────────────────────────────
ROOT_DIR = "."          # project root; dataset/ subfolder lives here
CROP_SIZE = 224
IN_CHANS  = 204         # Salinas corrected has 204 spectral bands


def build_dataloader(mode: str, batch_size: int, num_workers: int) -> DataLoader:
    kwargs = dict(root_dir=ROOT_DIR, mode=mode, crop_size=CROP_SIZE)
    if mode == "train":
        kwargs["samples_per_epoch"] = 4000
    ds = SalinasDataset(**kwargs)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=(mode == "train"),
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        # drop_last only for train so fixed batch sizes stay consistent in the loss
        drop_last=(mode == "train"),
    )


def train():
    # --------------------------------------------------------------------------
    # Configuration
    # ─────────────────────────────────────────────────────────────────────────
    # Device & Hyperparameters (Optimized for HSI-MAE on 32GB VRAM)
    # ─────────────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Gradient Accumulation
    # MAE requires a large effective batch size for stable gradients. 
    # Since a single 204x224x224 crop is ~41MB, we use a small physical batch 
    # to avoid OOM, but accumulate over many steps.
    physical_batch_size = 4
    accum_iter          = 16
    eff_batch_size      = physical_batch_size * accum_iter  # Effective: 64

    epochs        = 400
    warmup_epochs = 60    # Increased warmup for stability

    # 2. Canonical MAE Learning Rate Scaling
    # base_lr = 1.5e-4. Actual LR scales linearly with effective batch size.
    lr = 1.5e-4 * (eff_batch_size / 256)

    weight_decay  = 0.05
    
    # 3. Masking Ratio
    # Natural images (ImageNet) use 0.75. HSI data is spatially smoother and 
    # spectrally denser, so 0.50 - 0.60 often yields better downstream features.
    mask_ratio    = 0.50
    
    num_workers   = 4

    # --------------------------------------------------------------------------
    print("Building pixel-level datasets …")
    train_loader = build_dataloader("train", physical_batch_size, num_workers)
    val_loader   = build_dataloader("val",   physical_batch_size, num_workers)

    print(
        f"  train: {len(train_loader.dataset):,} pixels  ({len(train_loader)} batches/epoch)\n"
        f"  val  : {len(val_loader.dataset):,} pixels  ({len(val_loader)} batches/epoch)"
    )

    # --------------------------------------------------------------------------
    # Model
    # --------------------------------------------------------------------------
    model = MaskedAutoencoderViT(
        img_size=CROP_SIZE,
        patch_size=16,
        in_chans=IN_CHANS,
        embed_dim=768,  depth=12,        num_heads=12,
        decoder_embed_dim=384, decoder_depth=12, decoder_num_heads=6,
    ).to(device)

    # --------------------------------------------------------------------------
    # Optimizer & Scheduler
    # --------------------------------------------------------------------------
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay
    )

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler    = torch.amp.GradScaler("cuda", enabled=True)

    # --------------------------------------------------------------------------
    # Training Loop
    # --------------------------------------------------------------------------
    os.makedirs("checkpoints", exist_ok=True)
    print(f"Starting pre-training on {device}  |  split: 10%/10%/80%\n")

    epoch_bar = tqdm(range(epochs), desc="Epochs", unit="ep", position=0)

    for epoch in epoch_bar:
        t0 = time.time()

        # ── Train ──────────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()  # Reset gradients at start of epoch
        
        train_bar  = tqdm(
            train_loader,
            desc=f"  Train {epoch+1:>3}/{epochs}",
            leave=False,
            unit="batch",
            position=1,
        )
        for data_idx, (data, _) in enumerate(train_bar):
            data = data.to(device, non_blocking=True)
            
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss, _, _ = model(imgs=data, mask_ratio=mask_ratio)
            
            # Scale loss by accumulation steps so the gradients average out correctly
            loss = loss / accum_iter
            scaler.scale(loss).backward()
            
            # Step optimizer only when accum_iter is reached (or at end of epoch)
            if ((data_idx + 1) % accum_iter == 0) or ((data_idx + 1) == len(train_loader)):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                
            # Un-scale loss for logging so it represents the true batch loss
            train_loss += (loss.item() * accum_iter)
            train_bar.set_postfix(loss=f"{(loss.item() * accum_iter):.4f}")

        # ── Validation ─────────────────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        val_bar  = tqdm(
            val_loader,
            desc=f"  Val   {epoch+1:>3}/{epochs}",
            leave=False,
            unit="batch",
            position=1,
        )
        with torch.no_grad():
            for data, _ in val_bar:
                data = data.to(device, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss, _, _ = model(imgs=data, mask_ratio=mask_ratio)
                val_loss += loss.item()
                val_bar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()

        avg_train = train_loss / max(1, len(train_loader))
        avg_val   = val_loss   / max(1, len(val_loader))
        elapsed   = time.time() - t0

        # Update the outer epoch bar with the summary metrics
        epoch_bar.set_postfix(
            train=f"{avg_train:.3e}",
            val=f"{avg_val:.3e}",
            t=f"{elapsed:.1f}s",
        )
        tqdm.write(
            f"Epoch {epoch+1:>4}/{epochs} │ "
            f"Train: {avg_train:.6f}  Val: {avg_val:.6f}  │  {elapsed:.1f}s"
        )

        # ── Checkpoint every 50 epochs (and at the end) ────────────────────
        if (epoch + 1) % 50 == 0 or epoch == epochs - 1:
            ckpt_path = f"checkpoints/mae_epoch_{epoch+1}.pth"
            torch.save(
                {
                    "epoch":                epoch,
                    "model_state_dict":     model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss":           avg_train,
                    "val_loss":             avg_val,
                },
                ckpt_path,
            )
            tqdm.write(f"  ✓ Checkpoint saved → {ckpt_path}")


if __name__ == "__main__":
    train()
