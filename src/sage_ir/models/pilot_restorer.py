import torch
import torch.nn as nn
from .predictor import LearnedRiskPredictor
from .selectors import RandomSelector, LocalVarianceSelector, SobelSaliencySelector, LearnedRiskSelector, OracleRiskSelector

class PixelShuffleDecoder(nn.Module):
    def __init__(self, in_channels, out_channels=3, upscale_factor=8):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels * (upscale_factor ** 2), 3, 1, 1)
        self.ps = nn.PixelShuffle(upscale_factor)
    def forward(self, x):
        return self.ps(self.conv(x))

class SparseViTBlock(nn.Module):
    def __init__(self, embed_dim=64, num_heads=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim)
        )
        self.reconstruct_conv = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)

    def forward(self, x, keep_mask=None, H=None, W=None):
        B, N, C = x.shape
        if keep_mask is None or keep_mask.all():
            x_norm = self.norm1(x)
            attn_out, _ = self.attn(x_norm, x_norm, x_norm)
            x = x + attn_out
            x = x + self.mlp(self.norm2(x))
            return x

        # 1. Sparse token processing
        retained_x = []
        for b in range(B):
            retained_x.append(x[b:b+1, keep_mask[b]])
        # We process separately if mask sizes vary, but for batch_size=1 it's simple
        if B == 1:
            sparse_x = retained_x[0] # [1, k, C]
            x_norm = self.norm1(sparse_x)
            attn_out, _ = self.attn(x_norm, x_norm, x_norm)
            sparse_x = sparse_x + attn_out
            sparse_x = sparse_x + self.mlp(self.norm2(sparse_x))
            
            # Scatter back
            out_x = x.clone()
            out_x[0, keep_mask[0]] = sparse_x[0]
        else:
            raise NotImplementedError("Batch size > 1 sparse scattering not implemented for pilot.")

        # 2. Dense reconstruction using neighbors for skipped tokens
        out_2d = out_x.transpose(1, 2).view(B, C, H, W)
        reconstructed = self.reconstruct_conv(out_2d)
        reconstructed_flat = reconstructed.flatten(2).transpose(1, 2)
        
        # Keep processed tokens, use reconstruction for skipped tokens
        final_x = torch.where(keep_mask.unsqueeze(-1), out_x, reconstructed_flat)
        return final_x

class PilotRestorer(nn.Module):
    def __init__(self, patch_size=8, embed_dim=64, num_blocks=4):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        
        self.blocks = nn.ModuleList([SparseViTBlock(embed_dim) for _ in range(num_blocks)])
        self.decoder = PixelShuffleDecoder(embed_dim, 3, patch_size)
        
        # Predictor for learned risk strategy
        self.risk_predictor = LearnedRiskPredictor(embed_dim, embed_dim)
        
        # Selectors
        self.selectors = {
            'random': RandomSelector(patch_size),
            'variance': LocalVarianceSelector(patch_size),
            'saliency': SobelSaliencySelector(patch_size),
            'learned': LearnedRiskSelector(self.risk_predictor, patch_size),
            'oracle': OracleRiskSelector(patch_size)
        }

    def forward(self, x, selector_type='dense', retention_ratio=1.0, oracle_scores=None):
        B, C, ImgH, ImgW = x.shape
        H, W = ImgH // self.patch_size, ImgW // self.patch_size
        N = H * W
        
        feat_2d = self.patch_embed(x) # [B, embed_dim, H, W]
        feat = feat_2d.flatten(2).transpose(1, 2) # [B, N, embed_dim]
        
        # Determine mask
        if selector_type == 'dense' or retention_ratio == 1.0:
            mask = None
        else:
            selector = self.selectors[selector_type]
            if selector_type == 'learned':
                mask = selector.get_mask(feat, retention_ratio, H=H, W=W)
            elif selector_type == 'oracle':
                mask = selector.get_mask(feat, retention_ratio, oracle_scores=oracle_scores)
            elif selector_type in ['variance', 'saliency']:
                mask = selector.get_mask(x, retention_ratio)
            else: # random
                mask = selector.get_mask(feat, retention_ratio)
                
        # Forward through sparse blocks
        for block in self.blocks:
            feat = block(feat, keep_mask=mask, H=H, W=W)
            
        feat_out = feat.transpose(1, 2).view(B, self.embed_dim, H, W)
        out = self.decoder(feat_out)
        return out
