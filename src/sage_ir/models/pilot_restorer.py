import torch
import torch.nn as nn
from .predictor import LearnedRiskPredictor
from .selectors import RandomSelector, LocalVarianceSelector, SobelSaliencySelector, LearnedRiskSelector, OracleRiskSelector, CoherenceSelector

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

    def forward(self, x, keep_mask=None, topk_idx=None, H=None, W=None):
        B, N, C = x.shape
        if keep_mask is None or keep_mask.all():
            x_norm = self.norm1(x)
            attn_out, _ = self.attn(x_norm, x_norm, x_norm)
            x = x + attn_out
            x = x + self.mlp(self.norm2(x))
            return x

        # 1. Sparse token processing via torch.gather
        # topk_idx: [B, K] sorted indices
        K = topk_idx.shape[1]
        
        # Runtime assertions
        assert N == H * W, f"Original token count N ({N}) does not match H*W ({H*W})"
        assert keep_mask.sum(dim=1).eq(K).all(), f"Retained token mask counts do not match K ({K})"
        
        # Gather into shorter tensor [B, K, C]
        # topk_idx expanded to [B, K, C]
        gather_idx = topk_idx.unsqueeze(-1).expand(B, K, C)
        sparse_x = torch.gather(x, 1, gather_idx) # [B, K, C]
        
        # Expensive operations strictly on [B, K, C]
        x_norm = self.norm1(sparse_x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        sparse_x = sparse_x + attn_out
        sparse_x = sparse_x + self.mlp(self.norm2(sparse_x))
        
        assert sparse_x.shape[1] == K, f"Processed token count {sparse_x.shape[1]} != K {K}"
        
        # 2. Scatter processed tokens back to dense grid [B, N, C]
        out_x = x.clone() # Keep un-updated values for skipped tokens
        out_x.scatter_(1, gather_idx, sparse_x)
        
        # 3. Dense reconstruction using neighbors for skipped tokens
        out_2d = out_x.transpose(1, 2).view(B, C, H, W)
        reconstructed = self.reconstruct_conv(out_2d)
        reconstructed_flat = reconstructed.flatten(2).transpose(1, 2) # [B, N, C]
        
        # Keep processed tokens (from mask), use reconstruction for skipped tokens
        final_x = torch.where(keep_mask.unsqueeze(-1), out_x, reconstructed_flat)
        
        assert final_x.shape == (B, N, C), f"Final dense-grid size {final_x.shape} != {(B, N, C)}"
        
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
            'sobel': SobelSaliencySelector(patch_size),
            'coherence': CoherenceSelector(patch_size),
            'learned': LearnedRiskSelector(self.risk_predictor, patch_size),
            'oracle': OracleRiskSelector(patch_size)
        }

    def forward(self, x, selector_type='dense', retention_ratio=1.0, oracle_scores=None, manual_mask=None):
        B, C, ImgH, ImgW = x.shape
        H, W = ImgH // self.patch_size, ImgW // self.patch_size
        N = H * W
        
        feat_2d = self.patch_embed(x) # [B, embed_dim, H, W]
        feat = feat_2d.flatten(2).transpose(1, 2) # [B, N, embed_dim]
        
        # Determine mask
        if manual_mask is not None:
            mask = manual_mask
            # Construct topk_idx from manual_mask. mask is [B, N] bool.
            # Convert to indices
            topk_idx_list = []
            for b in range(B):
                idx = mask[b].nonzero(as_tuple=True)[0]
                topk_idx_list.append(idx)
            # torch.stack enforces that every batch element retained the same
            # token count (raises RuntimeError otherwise). For Oracle
            # generation B=1 anyway.
            topk_idx = torch.stack(topk_idx_list)
        elif selector_type == 'dense' or retention_ratio == 1.0:
            mask = None
            topk_idx = None
        else:
            if selector_type not in self.selectors:
                raise ValueError(f"Unsupported selector '{selector_type}'.")
            selector = self.selectors[selector_type]
            if selector_type == 'learned':
                mask, topk_idx = selector.get_mask(feat, retention_ratio, H=H, W=W)
            elif selector_type == 'oracle':
                mask, topk_idx = selector.get_mask(feat, retention_ratio, oracle_scores=oracle_scores)
            elif selector_type in ['variance', 'sobel', 'coherence']:
                mask, topk_idx = selector.get_mask(x, retention_ratio)
            elif selector_type == 'random':
                mask, topk_idx = selector.get_mask(feat, retention_ratio)
            else:
                raise ValueError(f"Selector '{selector_type}' has no valid implementation mapping.")
                
        # Forward through sparse blocks
        self.last_active_tokens = topk_idx.shape[1] if topk_idx is not None else N
        
        for block in self.blocks:
            feat = block(feat, keep_mask=mask, topk_idx=topk_idx, H=H, W=W)
            
        feat_out = feat.transpose(1, 2).view(B, self.embed_dim, H, W)
        out = self.decoder(feat_out)
        return out
