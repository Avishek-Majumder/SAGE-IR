import torch
import time
import numpy as np
from sage_ir.models.pilot_restorer import PilotRestorer

def benchmark_mode(model, x, num_runs=100, num_warmup=10, retention=1.0):
    model.eval()
    
    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(x, selector_type='random', retention_ratio=retention)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        
    latencies = []
    with torch.no_grad():
        for _ in range(num_runs):
            if torch.cuda.is_available():
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
            else:
                t0 = time.time()
                
            _ = model(x, selector_type='random', retention_ratio=retention)
            
            if torch.cuda.is_available():
                end_event.record()
                torch.cuda.synchronize()
                latencies.append(start_event.elapsed_time(end_event))
            else:
                latencies.append((time.time() - t0) * 1000)
                
    latencies = np.array(latencies)
    metrics = {
        "mean": np.mean(latencies),
        "median": np.median(latencies),
        "std": np.std(latencies),
        "p90": np.percentile(latencies, 90),
        "p95": np.percentile(latencies, 95)
    }
    
    if torch.cuda.is_available():
        metrics['max_memory_mb'] = torch.cuda.max_memory_allocated() / (1024**2)
    else:
        metrics['max_memory_mb'] = 0.0
        
    return metrics

if __name__ == "__main__":
    print("Running Efficiency Benchmarks...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Tiny model for testing script quickly
    model = PilotRestorer(patch_size=8, embed_dim=16, num_blocks=1).to(device)
    
    for res in [(64, 64), (128, 128)]:
        x = torch.randn(1, 3, *res, device=device)
        print(f"\n--- Resolution {res} ---")
        
        # Eager execution
        print("\n[Eager Execution]")
        for retention in [1.0, 0.5, 0.25]:
            print(f"Testing Retention {retention * 100}%...")
            res_eager = benchmark_mode(model, x, num_runs=50, num_warmup=5, retention=retention)
            print(f"Median: {res_eager['median']:.2f}ms, P95: {res_eager['p95']:.2f}ms, Peak Mem: {res_eager['max_memory_mb']:.2f}MB")
            
        # Compiled execution
        # Compile each retention separately because torch.compile specializes shapes
        if hasattr(torch, 'compile'):
            print("\n[Compiled Execution]")
            for retention in [1.0, 0.5, 0.25]:
                print(f"Testing Retention {retention * 100}%...")
                
                # We create a new compiled object per retention to avoid recompilation cascades
                # Note: in real deployment, model might have dynamic shapes enabled.
                compiled_model = torch.compile(model)
                
                # Warmup heavily to ensure compilation finishes
                res_compiled = benchmark_mode(compiled_model, x, num_runs=50, num_warmup=15, retention=retention)
                print(f"Median: {res_compiled['median']:.2f}ms, P95: {res_compiled['p95']:.2f}ms, Peak Mem: {res_compiled['max_memory_mb']:.2f}MB")
        else:
            print("torch.compile not available in this PyTorch version.")

