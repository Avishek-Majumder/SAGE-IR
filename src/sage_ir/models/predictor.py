import torch
import torch.nn as nn
import torch.nn.functional as F

class LearnedRiskPredictor(nn.Module):
    """
    A lightweight learned risk estimator that predicts the restoration-quality damage 
    caused by sparsely processing each token.
    
    Inputs:
    - degraded image features (or raw patch pixels)
    - intermediate features (e.g. local variance, gradient magnitude)
    
    Output:
    - Continuous token-risk score (0 to 1) per token.
    """
    def __init__(self, in_channels, embed_dim=64):
        super().__init__()
        # 1. Feature extraction from degraded inputs and features
        # We assume the input to the predictor is an embedding per token
        self.feature_proj = nn.Sequential(
            nn.Linear(in_channels, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim)
        )
        
        # 2. Local context aggregation (Neighboring-token disagreement / context)
        # We can simulate this with a small Depthwise Conv if we reshape to 2D
        self.local_context = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim)
        
        # 3. Final risk score projection
        self.risk_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 1),
            nn.Sigmoid() # Bound risk to [0, 1]
        )
        
    def forward(self, x, H, W):
        """
        Args:
            x: Input token features [B, N, C]
            H: Spatial height in patches
            W: Spatial width in patches
        Returns:
            risk_scores: [B, N] representing the predicted continuous risk
        """
        B, N, C = x.shape
        assert N == H * W, "Token sequence length must match spatial dimensions."
        
        # Project features
        feat = self.feature_proj(x) # [B, N, embed_dim]
        
        # Apply local context
        feat_2d = feat.transpose(1, 2).view(B, -1, H, W) # [B, embed_dim, H, W]
        feat_2d = self.local_context(feat_2d)
        feat_2d = feat_2d.flatten(2).transpose(1, 2) # [B, N, embed_dim]
        
        # Combine local context and raw projected features (residual)
        feat = feat + feat_2d
        
        # Predict continuous risk
        risk_scores = self.risk_head(feat).squeeze(-1) # [B, N]
        return risk_scores
