import torch
import torch.nn as nn
from models.mae import MaskedAutoencoderViT

# Keep in sync with train.py / evaluate.py / dataset.py
IN_CHANS = 204   # Salinas corrected: 204 spectral bands

class SpectralClassifier(nn.Module):
    """
    Downstream Semantic Segmentation Head using a pre-trained MAE Encoder.
    Configured for the 16 classes (+1 background) of Salinas.
    """
    def __init__(self, pretrained_mae_path=None, num_classes=17):
        super().__init__()
        
        # Instantiate ViT Base backbone
        self.encoder = MaskedAutoencoderViT(
            img_size=224, patch_size=16, in_chans=IN_CHANS,
            embed_dim=768, depth=12, num_heads=12
        )
        
        if pretrained_mae_path:
            checkpoint = torch.load(pretrained_mae_path)
            self.encoder.load_state_dict(checkpoint['model_state_dict'], strict=False)
            print("Loaded pre-trained MAE backbone.")
            
        # Delete the lightweight decoder purely for memory efficiency since we only need features
        del self.encoder.decoder_embed
        del self.encoder.decoder_blocks
        del self.encoder.decoder_norm
        del self.encoder.decoder_pred
        
        # Classification Head: Projecting exactly to per-pixel semantics
        # The encoder outputs (B, 196, 768).
        # We un-patchify it to (B, 768, 14, 14) and apply a transposed Conv / Interpolation
        # Or simple MLP since 1 patch = 16x16 pixels. We predict 16x16 labels per token.
        self.head = nn.Linear(768, 16 * 16 * num_classes)

    def forward(self, x):
        # Full visibility: mask_ratio = 0.0
        # No patches are dropped.
        latent, mask, _ = self.encoder.forward_encoder(x, mask_ratio=0.0)
        
        # latent is (B, 196, 768)
        logits = self.head(latent) # (B, 196, 16*16*num_classes)
        
        p = self.encoder.patch_embed.patch_size # 16
        c = 17 # num_classes
        h = w = 224 // p # 14
        
        # Un-patchify the sequence back to spatial image dimensions
        logits_reshaped = logits.reshape(logits.shape[0], h, w, p, p, c)
        logits_img = torch.einsum('nhwpqc->nchpwq', logits_reshaped)
        
        # Target shape: (B, 17, 224, 224)
        logits_img = logits_img.reshape(logits_img.shape[0], c, h * p, w * p)
        
        return logits_img
