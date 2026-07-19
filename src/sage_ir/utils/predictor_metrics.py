import torch
import torch.nn.functional as F

class PredictorLoss(torch.nn.Module):
    def __init__(self, mse_weight=1.0, rank_weight=1.0):
        super().__init__()
        self.mse_weight = mse_weight
        self.rank_weight = rank_weight

    def forward(self, preds, targets):
        """
        preds, targets: [B, N]
        """
        # 1. MSE
        mse_loss = F.mse_loss(preds, targets)
        
        # 2. Pairwise Ranking Loss
        # We sample pairs to keep it efficient if N is large.
        B, N = preds.shape
        
        # Calculate pairwise diffs for a subset or full
        # For N=16x16=256, N^2 = 65536. We can compute it fully.
        preds_diff = preds.unsqueeze(2) - preds.unsqueeze(1) # [B, N, N]
        targets_diff = targets.unsqueeze(2) - targets.unsqueeze(1) # [B, N, N]
        
        # We want preds_diff to have the same sign as targets_diff.
        # target_sign: 1 if targets_diff > 0, -1 if < 0, 0 if == 0
        target_sign = torch.sign(targets_diff)
        
        # MarginRankingLoss formulation: max(0, -y * (x1 - x2) + margin)
        # Here x1 - x2 is preds_diff, y is target_sign. We use margin=0
        rank_loss = torch.clamp(-target_sign * preds_diff, min=0.0).mean()
        
        return self.mse_weight * mse_loss + self.rank_weight * rank_loss

def calculate_spearman(preds, targets):
    """Calculates Spearman correlation per batch item and averages."""
    B, N = preds.shape
    corrs = []
    for b in range(B):
        p = preds[b]
        t = targets[b]
        # Calculate ranks
        p_ranks = torch.argsort(torch.argsort(p)).float()
        t_ranks = torch.argsort(torch.argsort(t)).float()
        
        p_diff = p_ranks - p_ranks.mean()
        t_diff = t_ranks - t_ranks.mean()
        
        cov = (p_diff * t_diff).sum()
        std_p = torch.sqrt((p_diff**2).sum())
        std_t = torch.sqrt((t_diff**2).sum())
        
        if std_p == 0 or std_t == 0:
            corrs.append(0.0)
        else:
            corrs.append((cov / (std_p * std_t)).item())
    return sum(corrs) / B

def calculate_predictor_metrics(preds, targets, retention_ratio=0.25):
    """
    Returns a dict of metrics:
    - top_k_overlap: Intersection over K
    - spearman: Spearman rank correlation
    - risk_map_mae: Mean Absolute Error
    - retained_oracle_mass: Sum of oracle risks in the predicted top-K / total oracle risk
    """
    B, N = preds.shape
    K = max(1, int(N * retention_ratio))
    
    # 1. MAE
    mae = F.l1_loss(preds, targets).item()
    
    # 2. Spearman
    spearman = calculate_spearman(preds, targets)
    
    # 3. Top-K overlap
    _, p_topk = torch.topk(preds, K, dim=-1)
    _, t_topk = torch.topk(targets, K, dim=-1)
    
    overlaps = []
    retained_masses = []
    for b in range(B):
        p_set = set(p_topk[b].tolist())
        t_set = set(t_topk[b].tolist())
        overlap = len(p_set.intersection(t_set)) / K
        overlaps.append(overlap)
        
        # 4. Retained Oracle Mass
        total_risk = targets[b].sum().clamp(min=1e-8)
        retained_risk = targets[b][p_topk[b]].sum()
        retained_masses.append((retained_risk / total_risk).item())
        
    return {
        "risk_mae": mae,
        "spearman": spearman,
        "topk_overlap": sum(overlaps) / B,
        "retained_oracle_mass": sum(retained_masses) / B
    }
