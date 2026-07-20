import torch
import torch.nn.functional as F

class TokenSelector:
    """
    Base class for token selection strategies.
    Given an image and retention ratio, returns a boolean mask of tokens to retain.
    """
    def __init__(self, patch_size=8):
        self.patch_size = patch_size
        
    def get_mask(self, x, retention_ratio, **kwargs):
        """
        x: [B, C, H, W] degraded image or [B, N, C] features
        retention_ratio: float between 0.0 and 1.0
        Returns:
            Boolean mask [B, N] where True indicates retention.
            Sorted indices [B, K] of the retained tokens.
        """
        raise NotImplementedError

class RandomSelector(TokenSelector):
    def get_mask(self, x, retention_ratio, **kwargs):
        if x.dim() == 4:
            B, C, H, W = x.shape
            N = (H // self.patch_size) * (W // self.patch_size)
        else:
            B, N, C = x.shape
            
        k = max(1, int(N * retention_ratio))
        scores = torch.rand(B, N, device=x.device)
        _, topk_idx = torch.topk(scores, k, dim=-1)
        topk_idx, _ = torch.sort(topk_idx, dim=-1)
        mask = torch.zeros(B, N, dtype=torch.bool, device=x.device)
        mask.scatter_(1, topk_idx, True)
        return mask, topk_idx

class LocalVarianceSelector(TokenSelector):
    def get_mask(self, x, retention_ratio, **kwargs):
        B, C, H, W = x.shape
        N = (H // self.patch_size) * (W // self.patch_size)
        
        # Calculate variance per patch
        patches = F.unfold(x, kernel_size=self.patch_size, stride=self.patch_size)
        # patches: [B, C * patch_size**2, N]
        var = patches.var(dim=1) # [B, N]
        
        k = max(1, int(N * retention_ratio))
        _, topk_idx = torch.topk(var, k, dim=-1)
        topk_idx, _ = torch.sort(topk_idx, dim=-1)
        mask = torch.zeros(B, N, dtype=torch.bool, device=x.device)
        mask.scatter_(1, topk_idx, True)
        return mask, topk_idx

class SobelSaliencySelector(TokenSelector):
    def get_mask(self, x, retention_ratio, **kwargs):
        B, C, H, W = x.shape
        N = (H // self.patch_size) * (W // self.patch_size)
        
        # Convert to grayscale roughly
        gray = x.mean(dim=1, keepdim=True)
        
        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=x.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], device=x.device).view(1, 1, 3, 3)
        
        grad_x = F.conv2d(gray, sobel_x, padding=1)
        grad_y = F.conv2d(gray, sobel_y, padding=1)
        grad_mag = torch.sqrt(grad_x**2 + grad_y**2 + 1e-6)
        
        # Pool to patch level
        saliency = F.avg_pool2d(grad_mag, self.patch_size, stride=self.patch_size).view(B, N)
        
        k = max(1, int(N * retention_ratio))
        _, topk_idx = torch.topk(saliency, k, dim=-1)
        topk_idx, _ = torch.sort(topk_idx, dim=-1)
        mask = torch.zeros(B, N, dtype=torch.bool, device=x.device)
        mask.scatter_(1, topk_idx, True)
        return mask, topk_idx

class OracleRiskSelector(TokenSelector):
    def get_mask(self, x, retention_ratio, oracle_scores=None, **kwargs):
        B = x.shape[0]
        N = oracle_scores.shape[1]
        
        k = max(1, int(N * retention_ratio))
        _, topk_idx = torch.topk(oracle_scores, k, dim=-1)
        topk_idx, _ = torch.sort(topk_idx, dim=-1)
        mask = torch.zeros(B, N, dtype=torch.bool, device=x.device)
        mask.scatter_(1, topk_idx, True)
        return mask, topk_idx

class LearnedRiskSelector(TokenSelector):
    def __init__(self, predictor, patch_size=8):
        super().__init__(patch_size)
        self.predictor = predictor
        
    def get_mask(self, features, retention_ratio, H=None, W=None, **kwargs):
        B, N, C = features.shape
        predicted_risk = self.predictor(features, H, W)
        
        k = max(1, int(N * retention_ratio))
        _, topk_idx = torch.topk(predicted_risk, k, dim=-1)
        topk_idx, _ = torch.sort(topk_idx, dim=-1)
        mask = torch.zeros(B, N, dtype=torch.bool, device=features.device)
        mask.scatter_(1, topk_idx, True)
        return mask, topk_idx

class CoherenceSelector(TokenSelector):
    def get_mask(self, x, retention_ratio, **kwargs):
        B, C, H, W = x.shape
        N = (H // self.patch_size) * (W // self.patch_size)
        
        gray = x.mean(dim=1, keepdim=True)
        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=x.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], device=x.device).view(1, 1, 3, 3)
        
        grad_x = F.conv2d(gray, sobel_x, padding=1)
        grad_y = F.conv2d(gray, sobel_y, padding=1)
        
        J11 = grad_x ** 2
        J22 = grad_y ** 2
        J12 = grad_x * grad_y
        
        # Smooth over patch
        S11 = F.avg_pool2d(J11, self.patch_size, stride=self.patch_size)
        S22 = F.avg_pool2d(J22, self.patch_size, stride=self.patch_size)
        S12 = F.avg_pool2d(J12, self.patch_size, stride=self.patch_size)
        
        # Coherence measure: (lambda1 - lambda2)^2 = (S11 - S22)^2 + 4 * S12^2
        coherence = ((S11 - S22)**2 + 4 * S12**2).view(B, N)
        
        k = max(1, int(N * retention_ratio))
        _, topk_idx = torch.topk(coherence, k, dim=-1)
        topk_idx, _ = torch.sort(topk_idx, dim=-1)
        mask = torch.zeros(B, N, dtype=torch.bool, device=x.device)
        mask.scatter_(1, topk_idx, True)
        return mask, topk_idx
