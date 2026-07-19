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
    def generate_risk_map(self, deg_img, clean_img, patch_size=8):
        """
        Computes the token-level restoration risk for a given image.
        Args:
            deg_img (Tensor): [1, C, H, W]
            clean_img (Tensor): [1, C, H, W]
            patch_size (int): Size of the token patches (e.g., 8x8)
        Returns:
            Tensor: Normalized risk scores [N]
        """
        B, C, H, W = deg_img.shape
        assert B == 1, "Oracle generator only supports batch size 1 currently."
        N = (H // patch_size) * (W // patch_size)

        self.model.eval()
        
        # 1. Measure the dense baseline output
        base_pred = self.model(deg_img, keep_mask=None)
        base_loss = self.loss_fn(base_pred, clean_img).item()

        risks = []
        
        # 2. Bypass individual tokens and measure loss increase
        # For a full model, we group patches to save computational cost if N is large.
        # But for this pilot, we can do it exactly.
        for i in range(N):
            mask = torch.ones(N, dtype=torch.bool, device=deg_img.device)
            mask[i] = False
            
            pred = self.model(deg_img, keep_mask=mask.unsqueeze(0))
            loss = self.loss_fn(pred, clean_img).item()
            
            risk = max(0, loss - base_loss)
            risks.append(risk)

        risks = torch.tensor(risks, dtype=torch.float32, device=deg_img.device)
        
        # 3. Normalize risk scores per image
        if risks.max() > 0:
            risks = risks / risks.max()
            
        return risks
