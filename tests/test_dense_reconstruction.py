import torch
import pytest
from sage_ir.models.pilot_restorer import PilotRestorer

@pytest.mark.parametrize("retention", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_dense_reconstruction_retentions(retention):
    model = PilotRestorer(patch_size=8, embed_dim=16, num_blocks=1)
    x = torch.randn(2, 3, 32, 32)
    # Even at 0.0 retention, max(1, ...) handles k >= 1 in selector
    out = model(x, selector_type='variance', retention_ratio=retention)
    assert out.shape == x.shape

@pytest.mark.parametrize("resolution", [(32, 32), (32, 48), (48, 32)])
def test_dense_reconstruction_sizes(resolution):
    model = PilotRestorer(patch_size=8, embed_dim=16, num_blocks=1)
    H, W = resolution
    x = torch.randn(1, 3, H, W)
    out = model(x, selector_type='variance', retention_ratio=0.5)
    assert out.shape == x.shape

def test_clean_vs_noisy_images():
    model = PilotRestorer(patch_size=8, embed_dim=16, num_blocks=1)
    clean = torch.ones(1, 3, 32, 32)
    noisy = clean + torch.randn(1, 3, 32, 32) * 0.5
    
    out_clean = model(clean, selector_type='variance', retention_ratio=0.5)
    out_noisy = model(noisy, selector_type='variance', retention_ratio=0.5)
    
    assert out_clean.shape == clean.shape
    assert out_noisy.shape == noisy.shape
