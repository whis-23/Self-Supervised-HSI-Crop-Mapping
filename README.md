# SpectraClean / AgriMap Pipeline

This repository implements an end-to-end self-supervised Masked Autoencoder (MAE) pipeline and a downstream Semantic Segmentation (AgriMap) workflow for Hyperspectral Datacubes.

## System Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/whis-19/Self-Supervised-HSI-Crop-Mapping.git
   cd Self-Supervised-HSI-Crop-Mapping
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Order of Execution

### Step 1: Initial Dataset Download & Verification 
**Script:** `dataset.py`
**Purpose:** Ensure the raw `Salinas_corrected.mat` and ground truth (`Salinas_gt.mat`) files download successfully into the `dataset/` folder. This tests the 10/10/80 spatial split and the custom padding logic.
**Command:**
```bash
python dataset.py
```
*Expected Output:* It should print the shape of the data, the ground truth, and the split index after downloading the `.mat` files in the same directory.

### Step 2: MAE Pre-Training (SpectraClean)
**Script:** `train.py`
**Purpose:** Core self-supervised pre-training phase. Initializes the MAE on the GPU using `torch.bfloat16`, accumulating gradients to simulate an effective batch size of 64. The model learns to reconstruct 75%-masked patches using only the Top 10% Train spatial zone.
**Command:** 
```bash
python train.py
```
*Expected Output:* Model checkpoints will automatically save to a non-existent `checkpoints/` folder inside the `HSI-MAE` directory (e.g. `checkpoints/mae_epoch_50.pth`).

### Step 3: Model Evaluation
**Script:** `evaluate.py`
**Purpose:** Validates the frozen, pre-trained MAE on the strictly locked "Test Zone" (Bottom 80% of the map). It quantifies reconstruction quality using HSI metrics.
**Command:**
```bash
python evaluate.py
```
*Expected Output:* Prints scalar metrics for Mean Squared Error (MSE), Peak Signal-to-Noise Ratio (PSNR), Structural Similarity (SSIM), and Spectral Angle Mapper (SAM).

### Step 4: Semantic Segmentation Fine-Tuning (AgriMap)
**Script:** `finetune.py`
**Purpose:** Attaches the classification head to the frozen/unfrozen MAE encoder. It transfers the spectral representations to perform supervised pixel-level classification on the 16 distinct Salinas crop classes, evaluating Overall Accuracy (OA) on the separated Validation/Test splits.
**Command:**
```bash
python finetune.py
```
*Expected Output:* Saves downstream model weights to the `checkpoints_ft/` directory upon achieving peak validation accuracy.

### Step 5: Downstream App Visualization
**Script:** `app.py`
**Purpose:** Spin up an interactive Streamlit Dashboard to visualize the Masking vs. Ground-Truth vs. Reconstruction, navigate the Semantic maps, and interact with the 204-band chemical signature plots.
**Command:**
```bash
streamlit run app.py
```
*Expected Output:* The console provides a local `localhost` URL to access the visualizer in your browser.
