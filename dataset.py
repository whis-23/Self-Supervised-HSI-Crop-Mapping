import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import numpy as np
import scipy.io
import urllib.request
import urllib.error
import time
from typing import Tuple

# ─────────────────────────────────────────────────────────────────────────────
# Robust downloader – retries on ContentTooShortError / network hiccups
# ─────────────────────────────────────────────────────────────────────────────
def _download_with_retry(url: str, dest: str, max_retries: int = 5, chunk_size: int = 1 << 20):
    """Download *url* to *dest* using chunked streaming with automatic retry."""
    for attempt in range(1, max_retries + 1):
        try:
            print(f"  Attempt {attempt}/{max_retries}: {url}")
            req = urllib.request.urlopen(url, timeout=60)
            total = int(req.headers.get("Content-Length", 0))
            downloaded = 0
            tmp = dest + ".part"
            with open(tmp, "wb") as f:
                while True:
                    chunk = req.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = downloaded / total * 100
                        print(f"\r  {downloaded/1e6:.1f}/{total/1e6:.1f} MB  ({pct:.1f}%)", end="", flush=True)
            print()
            if total and downloaded < total:
                raise urllib.error.ContentTooShortError(
                    f"Got only {downloaded} of {total} bytes", None)
            os.replace(tmp, dest)
            return  # success
        except (urllib.error.ContentTooShortError, ConnectionError, TimeoutError) as e:
            print(f"\n  Warning: {e}. Retrying in {attempt * 2}s …")
            if os.path.exists(dest + ".part"):
                os.remove(dest + ".part")
            time.sleep(attempt * 2)
    raise RuntimeError(f"Download failed after {max_retries} attempts: {url}")


class SalinasDataset(Dataset):
    """Salinas Hyperspectral Dataset with pixel-level centered sampling.

    Sampling strategy
    ─────────────────
    At construction time we enumerate every (row, col) pixel belonging to the
    requested split.  For each data item we:
      1. Pick a pixel (randomly for train, sequentially for val/test).
      2. Extract a ``crop_size × crop_size`` window *centered* on that pixel.
      3. Reflect-pad any area that falls outside the full image boundary.

    This guarantees every pixel contributes equally and that each returned crop
    is always exactly (C, crop_size, crop_size) — regardless of how narrow the
    split strip is.

    Split convention  (applied along H axis)
    ─────────────────────────────────────────
    train : first 10 % of rows
    val   : next  10 % of rows
    test  : remaining 80 % of rows
    """

    URL_DATA = "https://www.ehu.eus/ccwintco/uploads/a/a3/Salinas_corrected.mat"
    URL_GT   = "https://www.ehu.eus/ccwintco/uploads/f/fa/Salinas_gt.mat"

    SPLIT = (0.10, 0.10, 0.80)   # train / val / test fractions

    def __init__(
        self,
        root_dir: str = ".",
        mode: str = "train",
        crop_size: int = 224,
        samples_per_epoch: int = 4000,
    ):
        super().__init__()
        assert mode in ("train", "val", "test"), \
            f"mode must be 'train', 'val', or 'test' — got '{mode}'"

        # Files are stored inside <root_dir>/dataset/
        self.dataset_dir = os.path.join(root_dir, "dataset")
        self.data_path   = os.path.join(self.dataset_dir, "salinas_corrected.mat")
        self.gt_path     = os.path.join(self.dataset_dir, "salinas_gt.mat")

        self.mode              = mode
        self.crop_size         = crop_size
        self.samples_per_epoch = samples_per_epoch
        self.half              = crop_size // 2   # half-window for centering

        self._ensure_downloaded()

        # ── Load & normalise ────────────────────────────────────────────────
        self.data, self.gt = self._load_data()
        self.H, self.W, self.C = self.data.shape

        lo, hi = self.data.min(), self.data.max()
        self.data = (self.data - lo) / (hi - lo + 1e-8)

        self.data_tensor = torch.from_numpy(self.data).float()   # (H, W, C)
        self.gt_tensor   = torch.from_numpy(self.gt).long()      # (H, W)

        # ── Split row boundaries ─────────────────────────────────────────────
        train_end = int(self.H * self.SPLIT[0])
        val_end   = int(self.H * (self.SPLIT[0] + self.SPLIT[1]))

        if mode == "train":
            row_start, row_end = 0, train_end
        elif mode == "val":
            row_start, row_end = train_end, val_end
        else:   # test
            row_start, row_end = val_end, self.H

        # ── Pixel index: every (row, col) in this split ──────────────────────
        rows = np.arange(row_start, row_end)
        cols = np.arange(0, self.W)
        rr, cc = np.meshgrid(rows, cols, indexing="ij")
        self.pixel_coords = np.stack([rr.ravel(), cc.ravel()], axis=1)  # (N, 2)

        # Pre-shuffle so sequential access during training is still random
        if mode == "train":
            np.random.shuffle(self.pixel_coords)

        print(
            f"[SalinasDataset] mode={mode} | "
            f"rows {row_start}–{row_end} (of {self.H}) | "
            f"pixels={len(self.pixel_coords):,} | C={self.C}"
        )

    # ── Private helpers ──────────────────────────────────────────────────────

    def _ensure_downloaded(self):
        os.makedirs(self.dataset_dir, exist_ok=True)
        if not os.path.exists(self.data_path):
            print("Downloading Salinas hyperspectral data …")
            _download_with_retry(self.URL_DATA, self.data_path)
        if not os.path.exists(self.gt_path):
            print("Downloading Salinas ground-truth labels …")
            _download_with_retry(self.URL_GT, self.gt_path)

    def _load_data(self):
        data = scipy.io.loadmat(self.data_path)["salinas_corrected"].astype(np.float32)
        gt   = scipy.io.loadmat(self.gt_path)["salinas_gt"].astype(np.int64)
        return data, gt

    def _centered_crop(self, h: int, w: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return a (C, crop_size, crop_size) crop centered on pixel (h, w).

        When the window extends beyond the full image boundary (H × W), we
        replicate-pad using the actual image edge — not the split boundary.
        This means neighbouring-split rows may appear in the padding area,
        which is fine for unsupervised pre-training.
        """
        half = self.half

        # Desired window in full-image coordinates
        h0 = h - half;  h1 = h0 + self.crop_size
        w0 = w - half;  w1 = w0 + self.crop_size

        # Amount of padding needed on each side
        pad_top    = max(0, -h0)
        pad_bottom = max(0,  h1 - self.H)
        pad_left   = max(0, -w0)
        pad_right  = max(0,  w1 - self.W)

        # Clamped slice into the actual tensor
        h0c = max(0, h0);   h1c = min(self.H, h1)
        w0c = max(0, w0);   w1c = min(self.W, w1)

        crop_data = self.data_tensor[h0c:h1c, w0c:w1c, :]   # (H', W', C)
        crop_gt   = self.gt_tensor[h0c:h1c, w0c:w1c]        # (H', W')

        crop_data = crop_data.permute(2, 0, 1)               # (C, H', W')

        if pad_top or pad_bottom or pad_left or pad_right:
            pad = (pad_left, pad_right, pad_top, pad_bottom)
            # replicate: repeats edge pixels — no minimum input-size restriction
            # (unlike reflect which requires padding < input_size, broken when
            #  crop_size=224 > image width W=217)
            crop_data = F.pad(crop_data, pad, mode="replicate")
            crop_gt   = F.pad(crop_gt,   pad, mode="constant", value=0)

        return crop_data, crop_gt   # (C, crop_size, crop_size), (crop_size, crop_size)

    # ── PyTorch Dataset interface ────────────────────────────────────────────

    def __len__(self) -> int:
        if self.mode == "train":
            # Epoch length is decoupled from pixel count for training stability
            return self.samples_per_epoch
        # val / test: one item per pixel in the split
        return len(self.pixel_coords)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "train":
            # Wrap around so every epoch samples different pixels
            coord = self.pixel_coords[idx % len(self.pixel_coords)]
        else:
            coord = self.pixel_coords[idx]

        h, w = int(coord[0]), int(coord[1])
        return self._centered_crop(h, w)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    for split in ("train", "val", "test"):
        ds = SalinasDataset(root_dir=".", mode=split)
        d, g = ds[0]
        print(f"  [{split}]  data={tuple(d.shape)}  gt={tuple(g.shape)}  "
              f"len={len(ds):,}  pixels={len(ds.pixel_coords):,}")
