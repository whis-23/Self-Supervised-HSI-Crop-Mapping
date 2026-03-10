# SpectraClean / AgriMap Execution Guide

This document outlines the correct order of execution for running the self-supervised hyperspectral Masked Autoencoder (MAE) pipeline.

## System Requirements
1. Copy the entire `HSI-MAE` directory to your target machine (e.g., Alienware with RTX 5090).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Order of Execution

### Step 1: Initial Dataset Downlad & Verification 
**Script:** `dataset.py`
**Purpose:** Ensure the raw `Salinas_corrected.mat` and ground truth (`Salinas_gt.mat`) files download successfully to your target machine. This script tests the 70/30 spatial split and the custom padding logic.
**Command:**
```bash
python dataset.py
```
*Expected Output:* It should print the shape of the data, the ground truth, and the split index after downloading the `.mat` files in the same directory.

### Step 2: MAE Pre-Training
**Script:** `train.py`
**Purpose:** Core training phase. This script initializes the MAE on the RTX 5090 using `torch.bfloat16` and starts training the transformer encoder-decoder exclusively on the Top 70% of the Salinas map to reconstruct the missing patches.
**Command:** 
```bash
python train.py
```
*Expected Output:* Model checkpoints will automatically save to a non-existent `checkpoints/` folder inside the `HSI-MAE` directory (e.g. `checkpoints/mae_epoch_50.pth`).

### Step 3: Model Evaluation
**Script:** `evaluate.py`
**Purpose:** Validates the frozen, pre-trained MAE on the strictly locked "Test Zone" (Bottom 30% of the map). It quantifies generation quality through custom HSI mathematics.
**Command:**
```bash
python evaluate.py
```
*Expected Output:* Prints scalar metrics for Mean Squared Error (MSE), Peak Signal-to-Noise Ratio (PSNR), Structural Similarity (SSIM), and Spectral Angle Mapper (SAM).

### Step 4: Downstream App Visualization
**Script:** `app.py`
**Purpose:** Spin up the interactive Streamlit Dashboard to visualize the Masking vs. Ground-Truth vs. Reconstruction and interact with the 224-band chemical signature plots.
**Command:**
```bash
streamlit run app.py
```
*Expected Output:* The console will provide a local `localhost` IP to port forward or connect to in your browser.
