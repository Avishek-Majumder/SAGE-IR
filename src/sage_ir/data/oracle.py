import torch
import torch.nn.functional as F

class OracleRiskGenerator:
    """
    Generates training labels for the Learned Restoration-Risk Predictor.
    It measures the exact reconstruction loss increase caused by skipping tokens.
    """
    def __init__(self, model, loss_fn=F.mse_loss):
        self.model = model
        self.loss_fn = loss_fn

    @torch.no_grad()
    def generate_risk_map(self, deg_img, clean_img, patch_size=8, group_size=1):
        B, C, H, W = deg_img.shape
        assert B == 1, "Oracle generator only supports batch size 1 currently."
        N = (H // patch_size) * (W // patch_size)

        self.model.eval()
        
        # 1. Measure the dense baseline output
        base_pred = self.model(deg_img, manual_mask=None)
        base_loss = self.loss_fn(base_pred, clean_img).item()

        risks = torch.zeros(N, dtype=torch.float32, device=deg_img.device)
        
        # 2. Bypass grouped tokens and measure loss increase
        for i in range(0, N, group_size):
            mask = torch.ones(N, dtype=torch.bool, device=deg_img.device)
            # Disable a group of tokens
            end_idx = min(i + group_size, N)
            mask[i:end_idx] = False
            
            pred = self.model(deg_img, manual_mask=mask.unsqueeze(0))
            loss = self.loss_fn(pred, clean_img).item()
            
            risk = max(0, loss - base_loss)
            # Assign same group risk to all tokens in the group
            risks[i:end_idx] = risk

        # 3. Normalize risk scores per image
        if risks.max() > 0:
            risks = risks / risks.max()
            
        return risks
