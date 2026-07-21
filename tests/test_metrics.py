import torch
from sage_ir.utils.metrics import calculate_psnr, calculate_ssim
from sage_ir.utils.predictor_metrics import calculate_predictor_metrics, PredictorLoss

def test_psnr_identical():
    img1 = torch.rand(1, 3, 64, 64)
    img2 = img1.clone()
    psnr = calculate_psnr(img1, img2, data_range=1.0)
    assert psnr == float('inf') or psnr >= 100.0, f"Expected infinite or capped PSNR for identical, got {psnr}"

def test_psnr_known_error():
    # If error is 0.1 across all pixels, MSE is 0.01.
    # PSNR = 10 * log10(1.0 / 0.01) = 10 * 2 = 20 dB
    img1 = torch.zeros(1, 3, 64, 64)
    img2 = torch.full((1, 3, 64, 64), 0.1)
    psnr = calculate_psnr(img1, img2, data_range=1.0)
    assert abs(psnr - 20.0) < 1e-4, f"Expected 20.0 dB, got {psnr}"

def test_ssim_identical():
    img1 = torch.rand(1, 3, 64, 64)
    img2 = img1.clone()
    ssim = calculate_ssim(img1, img2, window_size=11)
    assert abs(ssim - 1.0) < 1e-4, f"Expected SSIM ~ 1.0, got {ssim}"

def test_ssim_mismatched_dtype():
    """Regression test: on Kaggle, `out` comes out of torch.amp.autocast as
    float16 while clean_crop stays float32. F.conv2d requires input/weight
    dtypes to match exactly, so calculate_ssim must normalize dtypes itself
    rather than relying on img1's dtype for the window.
    """
    img1 = torch.rand(1, 3, 64, 64).half()
    img2 = img1.clone().float()
    ssim = calculate_ssim(img1, img2, window_size=11)
    assert abs(ssim - 1.0) < 1e-2, f"Expected SSIM ~ 1.0, got {ssim}"

def test_psnr_mismatched_dtype():
    img1 = torch.rand(1, 3, 64, 64).half()
    img2 = img1.clone().float()
    psnr = calculate_psnr(img1, img2, data_range=1.0)
    assert psnr == float('inf') or psnr >= 40.0, f"Expected high PSNR for near-identical, got {psnr}"

def test_predictor_metrics():
    preds = torch.tensor([[0.9, 0.1, 0.8, 0.2]])
    targets = torch.tensor([[1.0, 0.0, 0.9, 0.1]])
    
    # K = 1 (25% of 4)
    metrics = calculate_predictor_metrics(preds, targets, retention_ratio=0.25)
    
    # MAE should be 0.1
    assert abs(metrics['risk_mae'] - 0.1) < 1e-4
    
    # Top-1 is index 0 for both -> overlap 1.0
    assert metrics['topk_overlap'] == 1.0
    
    # Retained mass: target at index 0 is 1.0. Total target is 2.0 -> 0.5
    assert abs(metrics['retained_oracle_mass'] - 0.5) < 1e-4

def test_predictor_gradient_flow():
    loss_fn = PredictorLoss(mse_weight=1.0, rank_weight=1.0)
    preds = torch.tensor([[0.5, 0.6]], requires_grad=True)
    targets = torch.tensor([[0.1, 0.9]])
    
    loss = loss_fn(preds, targets)
    loss.backward()
    
    assert preds.grad is not None
    assert (preds.grad != 0).any()
