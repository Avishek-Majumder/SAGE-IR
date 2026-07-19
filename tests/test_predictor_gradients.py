import torch
from sage_ir.utils.predictor_metrics import PredictorLoss
from sage_ir.models.predictor import LearnedRiskPredictor

def test_predictor_gradient_flow_with_staged_supervision():
    predictor = LearnedRiskPredictor(in_channels=16, embed_dim=16)
    loss_fn = PredictorLoss(mse_weight=1.0, rank_weight=1.0)
    
    # Degraded features from backbone (simulated)
    features = torch.randn(2, 16, 16, requires_grad=True) # B, N, C
    
    # Oracle risk generated offline from clean targets
    oracle_risk = torch.rand(2, 16)
    
    predicted_risk = predictor(features, H=4, W=4)
    loss = loss_fn(predicted_risk, oracle_risk)
    
    loss.backward()
    
    # Check that gradients flow back into predictor weights
    has_grad = False
    for param in predictor.parameters():
        if param.grad is not None and (param.grad != 0).any():
            has_grad = True
            break
            
    assert has_grad, "No gradients flowing to LearnedRiskPredictor under Oracle MSE + Rank loss"
