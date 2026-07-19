import torch
from sage_ir.models.pilot_restorer import PilotRestorer

def test_sparse_sequence_reduction():
    model = PilotRestorer(patch_size=8, embed_dim=16, num_blocks=1)
    # Mock image 32x32 -> 4x4 patches = 16 tokens
    x = torch.randn(1, 3, 32, 32)
    
    # 50% retention -> K = 8
    # Should not raise any assertion errors from pilot_restorer runtime checks
    out = model(x, selector_type='random', retention_ratio=0.5)
    
    assert out.shape == x.shape, "Output shape must match input shape"
    
def test_dense_match_at_100_percent():
    model = PilotRestorer(patch_size=8, embed_dim=16, num_blocks=1)
    x = torch.randn(1, 3, 32, 32)
    
    # Dense selector (baseline)
    out_dense = model(x, selector_type='dense')
    
    # Random selector at 100% retention
    out_100 = model(x, selector_type='random', retention_ratio=1.0)
    
    # Max difference should be extremely small
    diff = torch.abs(out_dense - out_100).max().item()
    assert diff < 1e-5, f"100% retention must match dense path. Max diff: {diff}"

def test_batch_size_support():
    model = PilotRestorer(patch_size=8, embed_dim=16, num_blocks=1)
    x = torch.randn(2, 3, 32, 32)
    
    out = model(x, selector_type='variance', retention_ratio=0.5)
    assert out.shape == x.shape, "Batch size > 1 must process successfully"
