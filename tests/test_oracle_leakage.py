import torch
import inspect
from sage_ir.models.pilot_restorer import PilotRestorer

def test_oracle_not_used_in_learned_selector():
    model = PilotRestorer(patch_size=8, embed_dim=16, num_blocks=1)
    
    # Check that learned risk selector does not take oracle labels
    selector = model.selectors['learned']
    
    # Inspect the get_mask signature
    sig = inspect.signature(selector.get_mask)
    assert 'oracle_scores' not in sig.parameters, "LearnedRiskSelector must not accept oracle_scores to prevent leakage."

def test_inference_mode_no_oracle():
    model = PilotRestorer(patch_size=8, embed_dim=16, num_blocks=1)
    x = torch.randn(1, 3, 32, 32)
    
    # Inference should run without passing oracle_scores for 'learned' selector
    # If it leaked, it would crash or demand oracle_scores.
    try:
        out = model(x, selector_type='learned', retention_ratio=0.5)
        success = True
    except TypeError:
        success = False
        
    assert success, "Learned selector should run without oracle_scores."
