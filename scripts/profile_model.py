import torch
from torch.profiler import profile, record_function, ProfilerActivity
from sage_ir.models.pilot_restorer import PilotRestorer

def profile_retention(retention):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = PilotRestorer(patch_size=8, embed_dim=16, num_blocks=1).to(device)
    x = torch.randn(1, 3, 128, 128, device=device)
    
    # Warmup
    for _ in range(3):
        _ = model(x, selector_type='random', retention_ratio=retention)
        
    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)
        
    with profile(activities=activities, record_shapes=True) as prof:
        with record_function("forward_pass"):
            _ = model(x, selector_type='random', retention_ratio=retention)
            
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))

if __name__ == "__main__":
    print("Profiling Dense (100%)...")
    profile_retention(1.0)
    print("\nProfiling Sparse (50%)...")
    profile_retention(0.5)
