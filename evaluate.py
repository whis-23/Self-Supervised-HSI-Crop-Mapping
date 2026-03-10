import torch
import numpy as np
import math
from models.mae import MaskedAutoencoderViT
from dataset import SalinasDataset
from torch.utils.data import DataLoader

# ─────────────────────────────────────────────────────────────────────────────
# Central config – keep in sync with train.py
# ─────────────────────────────────────────────────────────────────────────────
ROOT_DIR  = "."
CROP_SIZE = 224
IN_CHANS  = 204   # Salinas corrected: 204 spectral bands


# ─────────────────────────────────────────────────────────────────────────────
# Metric helpers
# ─────────────────────────────────────────────────────────────────────────────

def calculate_psnr(mse: float) -> float:
    """PSNR for data normalised to [0, 1]."""
    return float("inf") if mse == 0 else 10 * math.log10(1.0 / mse)


def calculate_sam(true: np.ndarray, pred: np.ndarray) -> float:
    """Spectral Angle Mapper (SAM) in radians.  Inputs: (H, W, C)."""
    true = true.astype(np.float64) + 1e-8
    pred = pred.astype(np.float64) + 1e-8
    num  = np.sum(true * pred, axis=-1)
    den  = np.linalg.norm(true, axis=-1) * np.linalg.norm(pred, axis=-1)
    return float(np.mean(np.arccos(np.clip(num / den, -1.0, 1.0))))


def ssim_1d(a: np.ndarray, b: np.ndarray) -> float:
    c1, c2 = 0.01**2, 0.03**2
    mu1, mu2   = a.mean(), b.mean()
    s1, s2     = a.var(),  b.var()
    cov        = np.cov(a.flatten(), b.flatten())[0, 1]
    num = (2*mu1*mu2 + c1) * (2*cov + c2)
    den = (mu1**2 + mu2**2 + c1) * (s1 + s2 + c2)
    return num / den


def calculate_ssim(true: np.ndarray, pred: np.ndarray, win_size: int = 7) -> float:
    """Mean SSIM over all bands.  Inputs: (H, W, C)."""
    H, W, C = true.shape
    total, count = 0.0, 0
    for c in range(C):
        for i in range(0, H - win_size + 1, win_size):
            for j in range(0, W - win_size + 1, win_size):
                total += ssim_1d(true[i:i+win_size, j:j+win_size, c],
                                 pred[i:i+win_size, j:j+win_size, c])
                count += 1
    return total / max(1, count)


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation routine
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(checkpoint_path: str = "checkpoints/mae_epoch_400.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Test split = locked bottom 80 % of rows (all pixels) ────────────────
    print("Loading test split (bottom 80 % of Salinas rows, pixel-level) …")
    test_dataset = SalinasDataset(
        root_dir=ROOT_DIR,
        mode="test",
        crop_size=CROP_SIZE,
    )
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
    print(f"  test pixels: {len(test_dataset):,}  ({len(test_loader)} batches)")

    # ── Model ────────────────────────────────────────────────────────────────
    model = MaskedAutoencoderViT(
        img_size=CROP_SIZE,
        patch_size=16,
        in_chans=IN_CHANS,
        embed_dim=768,  depth=12,        num_heads=12,
        decoder_embed_dim=384, decoder_depth=12, decoder_num_heads=6,
    ).to(device)

    if checkpoint_path and torch.cuda.is_available():
        try:
            ckpt = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"])
            print(f"Loaded checkpoint: {checkpoint_path}")
        except FileNotFoundError:
            print(f"[WARNING] Checkpoint not found at '{checkpoint_path}'. "
                  "Evaluating with random weights.")
    else:
        print("[WARNING] Running with random weights (no checkpoint loaded).")

    model.eval()

    # ── Inference on a single crop ────────────────────────────────────────────
    data, gt = test_dataset[0]              # random crop from test zone
    data = data.unsqueeze(0).to(device)     # (1, C, 224, 224)

    p = 16                                  # patch size
    c = IN_CHANS
    h = w = CROP_SIZE // p                  # number of patches per side (14)

    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss, pred, mask = model(imgs=data, mask_ratio=0.75)

    # ── Reconstruct spatial image from patch tokens ───────────────────────────
    # pred : (1, L, p*p*C)   →   (1, C, H, W)
    pred_reshaped = pred.reshape(1, h, w, p, p, c)
    pred_img      = torch.einsum("nhwpqc->nchpwq", pred_reshaped)
    pred_img      = pred_img.reshape(1, c, h * p, w * p)

    # ── Convert to numpy (H, W, C) for metric computation ────────────────────
    true_np = data.squeeze().permute(1, 2, 0).cpu().float().numpy()
    pred_np = pred_img.squeeze().permute(1, 2, 0).cpu().float().numpy()

    mse  = float(np.mean((true_np - pred_np) ** 2))
    psnr = calculate_psnr(mse)

    print("Calculating SAM …")
    sam  = calculate_sam(true_np, pred_np)

    print("Calculating SSIM …")
    ssim = calculate_ssim(true_np, pred_np)

    print("-" * 40)
    print("Evaluation Results  (locked test split – bottom 80 %):")
    print(f"  MSE  : {mse:.6f}")
    print(f"  PSNR : {psnr:.2f} dB")
    print(f"  SSIM : {ssim:.4f}")
    print(f"  SAM  : {sam:.4f} radians")
    print("-" * 40)

    return dict(mse=mse, psnr=psnr, ssim=ssim, sam=sam)


if __name__ == "__main__":
    evaluate()
