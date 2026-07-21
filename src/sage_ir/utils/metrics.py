import torch
import torch.nn.functional as F
import time
import math

def calculate_psnr(img1, img2, data_range=1.0):
    # Cast to float32: img1/img2 may come from an autocast forward pass
    # (float16) while the clean target stays float32, or vice versa.
    img1, img2 = img1.float(), img2.float()
    mse = F.mse_loss(img1, img2)
    if mse == 0:
        return float('inf')
    return 10 * torch.log10((data_range ** 2) / mse).item()

def gaussian_window(window_size, sigma):
    gauss = torch.Tensor([math.exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
    return gauss/gauss.sum()

def create_window(window_size, channel=1):
    _1D_window = gaussian_window(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window

def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size//2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size//2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1*img1, window, padding=window_size//2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2*img2, window, padding=window_size//2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1*img2, window, padding=window_size//2, groups=channel) - mu1_mu2

    C1 = 0.01**2
    C2 = 0.03**2

    ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2)) / ((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

def calculate_ssim(img1, img2, window_size=11, size_average=True):
    # img1/img2 can arrive with mismatched dtypes (e.g. img1 produced inside
    # torch.amp.autocast as float16 while img2 is the untouched float32
    # target); F.conv2d requires input and weight to match exactly, so
    # normalize both images -- and therefore the window -- to float32.
    img1, img2 = img1.float(), img2.float()
    (_, channel, _, _) = img1.size()
    window = create_window(window_size, channel)
    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)
    return _ssim(img1, img2, window, window_size, channel, size_average).item()

_lpips_model = None
_lpips_available = None

def calculate_lpips(img1, img2, net='alex'):
    """Computes LPIPS perceptual distance between two [B, 3, H, W] images in [0, 1].

    The `lpips` package downloads pretrained weights on first use, so it is
    optional: if it is not installed, this returns NaN (once, with a printed
    warning) instead of raising or fabricating a value.
    """
    global _lpips_model, _lpips_available
    if _lpips_available is False:
        return float('nan')

    if _lpips_model is None:
        try:
            import lpips as lpips_pkg
            _lpips_model = lpips_pkg.LPIPS(net=net)
            _lpips_model.eval()
            for p in _lpips_model.parameters():
                p.requires_grad = False
            _lpips_available = True
        except ImportError:
            print("WARNING: `lpips` package not installed; reporting LPIPS as NaN. "
                  "Install it via requirements-kaggle.txt / requirements-dev.txt.")
            _lpips_available = False
            return float('nan')

    model = _lpips_model.to(img1.device)
    # Same mismatched-dtype hazard as calculate_ssim: normalize to float32
    # since the LPIPS backbone's conv weights are float32.
    img1, img2 = img1.float(), img2.float()
    with torch.no_grad():
        # LPIPS expects inputs scaled to [-1, 1].
        dist = model(img1 * 2 - 1, img2 * 2 - 1)
    return dist.mean().item()

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def estimate_analytical_macs(model, input_tensor, retention_ratio=1.0, selector_type='dense'):
    B, C_in, ImgH, ImgW = input_tensor.shape
    P = model.patch_size
    embed_dim = model.embed_dim
    num_blocks = len(model.blocks)
    
    H, W = ImgH // P, ImgW // P
    N = H * W
    K = max(1, int(N * retention_ratio)) if selector_type != 'dense' else N
    
    macs = 0
    # Patch embedding (Conv2d, stride P)
    macs += N * embed_dim * C_in * (P ** 2)
    
    # Predictor
    if selector_type == 'learned':
        # feature_proj
        macs += N * embed_dim * embed_dim
        # local_context (Depthwise Conv 3x3)
        macs += N * embed_dim * 9
        # risk_head
        macs += N * embed_dim * (embed_dim // 2) + N * (embed_dim // 2) * 1
    
    # Top-k / Scatter / Gather (ignoring MACs for data movement/sorting, but can add sorting estimate)
    if selector_type != 'dense' and retention_ratio < 1.0:
        macs += N * math.log2(N + 1e-5) # rough estimate for sorting
    
    # Sparse blocks
    for _ in range(num_blocks):
        # QKV
        macs += 3 * K * (embed_dim ** 2)
        # Attn matrix
        macs += 2 * (K ** 2) * embed_dim
        # Out proj
        macs += K * (embed_dim ** 2)
        # MLP (embed_dim -> 4*embed_dim -> embed_dim)
        macs += 8 * K * (embed_dim ** 2)
        # Reconstruct conv (Dense)
        if selector_type != 'dense' and retention_ratio < 1.0:
            macs += N * (embed_dim ** 2) * 9
            
    # Output projection (PixelShuffleDecoder conv)
    macs += N * (3 * (P ** 2)) * embed_dim * 9
    
    return macs * B

def measure_latency(model, input_tensor, num_runs=50, num_warmup=10):
    model.eval()
    if torch.cuda.is_available():
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        with torch.no_grad():
            for _ in range(num_warmup):
                _ = model(input_tensor)
            torch.cuda.synchronize()
            
            start_event.record()
            for _ in range(num_runs):
                _ = model(input_tensor)
            end_event.record()
            torch.cuda.synchronize()
            
        avg_latency = start_event.elapsed_time(end_event) / num_runs
        return avg_latency # elapsed_time is already in milliseconds
    else:
        with torch.no_grad():
            for _ in range(num_warmup):
                _ = model(input_tensor)
                
            start_time = time.time()
            for _ in range(num_runs):
                _ = model(input_tensor)
            end_time = time.time()
            
        avg_latency = (end_time - start_time) / num_runs
        return avg_latency * 1000  # Return in milliseconds
