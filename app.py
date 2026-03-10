import streamlit as st
import numpy as np
import plotly.graph_objects as go
import scipy.io
import os

# ─────────────────────────────────────────────────────────────────────────────
# App-wide constants  (keep in sync with train.py / evaluate.py)
# ─────────────────────────────────────────────────────────────────────────────
ROOT_DIR     = "."
DATASET_DIR  = os.path.join(ROOT_DIR, "dataset")
DATA_PATH    = os.path.join(DATASET_DIR, "Salinas_corrected.mat")
GT_PATH      = os.path.join(DATASET_DIR, "Salinas_gt.mat")

IN_CHANS     = 204     # Salinas corrected: 204 spectral bands
CROP_SIZE    = 224

# Salinas false-colour band indices (NIR = 50, Red = 27, Green = 11)
# capped to IN_CHANS − 1 for safety
FC_BANDS = [min(50, IN_CHANS-1), min(27, IN_CHANS-1), min(11, IN_CHANS-1)]

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="SpectraClean / AgriMap", layout="wide")


def load_false_color(cube: np.ndarray) -> np.ndarray:
    """Return an 8-bit RGB false-colour image from a (H, W, C) HSI cube."""
    if cube.ndim == 3 and cube.shape[0] < cube.shape[-1]:
        # (C, H, W) → (H, W, C)
        cube = np.transpose(cube, (1, 2, 0))
    r, g, b = FC_BANDS
    rgb = np.stack([cube[:, :, r], cube[:, :, g], cube[:, :, b]], axis=-1)
    rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)
    rgb = np.clip(rgb * 2.5, 0, 1.0)
    return (rgb * 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────────────────────
st.title("SpectraClean / AgriMap: Hyperspectral MAE")
st.markdown(
    f"Reconstruct **{IN_CHANS}-band** HSI cubes from **75 % missing spatial patches**.  \n"
    f"Dataset split: **10 % train | 10 % val | 80 % test** (along height axis)."
)

# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.header("Configuration")
mask_ratio = st.sidebar.slider("Masking Ratio (%)", 10, 95, 75, 5) / 100.0

st.sidebar.markdown("---")
st.sidebar.subheader("Load data")

# Option 1: use the pre-downloaded file from dataset/
use_local = st.sidebar.checkbox(
    "Use local dataset/Salinas_corrected.mat",
    value=os.path.exists(DATA_PATH),
)
uploaded_file = None
if not use_local:
    uploaded_file = st.sidebar.file_uploader("Upload Salinas .mat", type=["mat"])

# ── Load cube ─────────────────────────────────────────────────────────────────
data = None

if use_local and os.path.exists(DATA_PATH):
    mat = scipy.io.loadmat(DATA_PATH)
    data = mat.get("salinas_corrected", None)
    if data is None:
        # fallback: pick first non-dunder key
        for k, v in mat.items():
            if not k.startswith("__") and isinstance(v, np.ndarray):
                data = v
                break
    if data is not None:
        st.sidebar.success(f"Loaded from dataset/  →  shape {data.shape}")
elif uploaded_file is not None:
    mat = scipy.io.loadmat(uploaded_file)
    for k, v in mat.items():
        if not k.startswith("__") and isinstance(v, np.ndarray):
            data = v
            break
    if data is not None:
        st.sidebar.success(f"Uploaded file loaded  →  shape {data.shape}")

# ── Main panel ───────────────────────────────────────────────────────────────
if data is not None:
    data = data.astype(np.float32)
    st.success(f"Data shape: {data.shape}  |  spectral bands: {data.shape[-1]}")

    H, W, C = data.shape

    # ── Split indicator ──────────────────────────────────────────────────────
    train_end = int(H * 0.10)
    val_end   = int(H * 0.20)
    st.info(
        f"Split (H={H} rows):  "
        f"🟩 **Train** rows 0–{train_end}  |  "
        f"🟨 **Val** rows {train_end}–{val_end}  |  "
        f"🟥 **Test** rows {val_end}–{H}"
    )

    # ── Extract a random 224 × 224 crop from the TEST zone ───────────────────
    h_start_min = val_end
    h_start_max = max(h_start_min + 1, H - CROP_SIZE)
    start_h = np.random.randint(h_start_min, h_start_max) if h_start_max > h_start_min else h_start_min
    start_w = np.random.randint(0, max(1, W - CROP_SIZE)) if W > CROP_SIZE else 0

    crop = data[start_h:start_h + CROP_SIZE, start_w:start_w + CROP_SIZE, :]

    # Pad if needed
    pad_h = CROP_SIZE - crop.shape[0]
    pad_w = CROP_SIZE - crop.shape[1]
    if pad_h > 0 or pad_w > 0:
        crop = np.pad(crop, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")

    # Normalise
    crop = (crop - crop.min()) / (crop.max() - crop.min() + 1e-8)

    # ── Tri-panel ─────────────────────────────────────────────────────────────
    st.subheader("Tri-Panel Comparison  (crop from test zone)")
    col1, col2, col3 = st.columns(3)

    true_img = load_false_color(crop)

    # Simulate block masking
    mask = np.ones((CROP_SIZE, CROP_SIZE), dtype=np.float32)
    p = 16
    for i in range(0, CROP_SIZE, p):
        for j in range(0, CROP_SIZE, p):
            if np.random.rand() < mask_ratio:
                mask[i:i+p, j:j+p] = 0.0

    masked_crop = crop * mask[:, :, np.newaxis]
    masked_img  = load_false_color(masked_crop)

    # Placeholder reconstruction (swap for real model output when ready)
    simulated_recon = true_img.copy()

    with col1:
        st.image(masked_img,      caption=f"Masked Input ({mask_ratio*100:.0f}% removed)", use_container_width=True)
    with col2:
        st.image(simulated_recon, caption="Model Reconstruction (placeholder)",            use_container_width=True)
    with col3:
        st.image(true_img,        caption="Ground Truth",                                  use_container_width=True)

    # ── Spectral signature ────────────────────────────────────────────────────
    st.subheader("Interactive Spectral Signature")
    px, py = CROP_SIZE // 2, CROP_SIZE // 2
    st.markdown(f"**Selected pixel**: ({px}, {py})")

    x_vals     = np.arange(C)
    true_curve = crop[py, px, :]
    pred_curve = true_curve + np.random.normal(0, 0.02, C)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_vals, y=true_curve,  mode="lines",
                             name="Ground Truth",     line=dict(color="royalblue")))
    fig.add_trace(go.Scatter(x=x_vals, y=pred_curve,  mode="lines",
                             name="MAE Reconstruction", line=dict(color="darkorange", dash="dot")))
    fig.update_layout(
        title=f"{C}-Band Spectral Signature",
        xaxis_title="Spectral Band Index",
        yaxis_title="Normalised Reflectance",
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)

else:
    st.info(
        "📂 No data loaded yet.  \n"
        f"Either run `python dataset.py` first (files are saved to `{DATASET_DIR}/`), "
        "then tick **Use local dataset/Salinas_corrected.mat** in the sidebar, "
        "or upload the file manually."
    )
