import nbformat as nbf
import os
import re
import argparse

def create_kaggle_notebook(commit_hash):
    nb = nbf.v4.new_notebook()

    # Cell 1: Environment, Hardware Validation, and Git Setup
    setup_cell = f"""\
# SAGE-IR Phase 3A: Kaggle Real-Data Pilot Gate
import os
import sys
import subprocess
import warnings
warnings.filterwarnings('ignore')

print("--- SAGE-IR Kaggle Initialization ---")
try:
    import torch
    print(f"PyTorch Version: {{torch.__version__}}")
    print(f"CUDA Available: {{torch.cuda.is_available()}}")
    
    # 1. Hardware Validation Cell
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        capability = torch.cuda.get_device_capability(0)
        arch_list = torch.cuda.get_arch_list()
        
        print(f"GPU Name: {{device_name}}")
        print(f"Capability: {{capability}}")
        print(f"Architectures Compiled: {{arch_list}}")
        
        # Real CUDA matrix operation test
        print("Testing CUDA Matrix Multiplication...")
        a = torch.randn(1000, 1000, device='cuda')
        b = torch.randn(1000, 1000, device='cuda')
        c = torch.matmul(a, b)
        print("CUDA Matrix operation succeeded.")
        
        arch_str = f"sm_{{capability[0]}}{{capability[1]}}"
        if arch_str not in arch_list and not any(arch.startswith(f"sm_{{capability[0]}}") for arch in arch_list):
            raise RuntimeError(f"GPU Capability {{arch_str}} is incompatible with PyTorch architectures: {{arch_list}}")
except ImportError:
    raise RuntimeError("PyTorch is required but not installed.")
except Exception as e:
    raise RuntimeError(f"Hardware Validation Failed: {{e}}")

# Installation Strategy
repo_url = "https://github.com/Avishek-Majumder/SAGE-IR.git"
commit_hash = "{commit_hash}" # Exact 40-char hash generated dynamically

# Check if we are running locally (smoke test) or in Kaggle
if 'KAGGLE_KERNEL_RUN_TYPE' not in os.environ:
    print("Local execution detected. Skipping GitHub clone and using current directory.")
    sys.path.append(os.path.abspath("src"))
    sys.path.append(os.path.abspath("."))
else:
    if not os.path.exists("/kaggle/working/SAGE-IR"):
        try:
            print("Attempting to clone from GitHub...")
            os.chdir("/kaggle/working")
            subprocess.check_call(["git", "clone", repo_url])
            os.chdir("SAGE-IR")
            subprocess.check_call(["git", "checkout", commit_hash])
            print(f"Successfully checked out commit {{commit_hash}}")
        except Exception as e:
            print(f"GitHub clone failed: {{e}}")
            print("Fallback: Look for mounted repository ZIP/Dataset...")
            if os.path.exists("../input/sage-ir-repo"):
                subprocess.check_call(["cp", "-r", "../input/sage-ir-repo", "./SAGE-IR"])
                os.chdir("SAGE-IR")
            else:
                raise RuntimeError("Fallback repository not found.")
    else:
        os.chdir("/kaggle/working/SAGE-IR")

    # Ensure Python path is set
    sys.path.append(os.path.abspath("/kaggle/working/SAGE-IR/src"))
    sys.path.append(os.path.abspath("/kaggle/working/SAGE-IR"))

    # Install the package and its pinned Kaggle dependencies (golden workflow,
    # docs/project_plan.md section 12.2). Notebooks must not silently rely on
    # whatever happens to already be on the base image.
    print("Installing sage_ir and its dependencies...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-kaggle.txt"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", ".", "--no-deps"])
    with open("/kaggle/working/environment-freeze.txt", "w") as freeze_f:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=freeze_f, check=True)
print("Current Working Directory:", os.getcwd())
"""

    # Cell 2: Dataset Discovery and Validation
    dataset_cell = """\
# --- Dataset Discovery and Validation ---
import os
import glob
from scripts.data.prepare_div2k_pilot import generate_div2k_manifests, DIV2KPilotDataset

# 1. Discover DIV2K training directory (assuming Dataset is https://www.kaggle.com/datasets/soumikrakshit/div2k-high-resolution-images)
# Kaggle mirrors of this dataset nest the extracted folder inside itself, e.g.
# .../datasets/soumikrakshit/div2k-high-resolution-images/DIV2K_train_HR/DIV2K_train_HR/0001.png
# so the directory that *matches the name* is not necessarily the directory
# that *contains the images* -- descend through same-named nesting until we
# actually find .png files.
def _resolve_leaf_image_dir(path):
    for _ in range(4):
        try:
            entries = os.listdir(path)
        except OSError:
            return path
        if any(e.lower().endswith(".png") for e in entries):
            return path
        nested = os.path.join(path, os.path.basename(path))
        if os.path.isdir(nested):
            path = nested
            continue
        return path
    return path

kaggle_input = "/kaggle/input"
div2k_dir = None

for root, dirs, files in os.walk(kaggle_input):
    if "DIV2K_train_HR" in dirs:
        div2k_dir = _resolve_leaf_image_dir(os.path.join(root, "DIV2K_train_HR"))
        break
    if os.path.basename(root) == "DIV2K_train_HR":
        div2k_dir = _resolve_leaf_image_dir(root)
        break

if not div2k_dir or not os.path.exists(div2k_dir):
    print("WARNING: Could not find DIV2K_train_HR in /kaggle/input. This is expected during local smoke test.")
else:
    # 2. Count HR images
    hr_images = glob.glob(os.path.join(div2k_dir, "*.png"))
    print(f"Discovered DIV2K path: {div2k_dir}")
    print(f"Found {len(hr_images)} HR images.")

# 3. Call generate_div2k_manifests and verify hashes
train_ids, val_ids = generate_div2k_manifests(output_dir="manifests", seed=42)

assert len(train_ids) == 64, f"Expected 64 train IDs, got {len(train_ids)}"
assert len(val_ids) == 16, f"Expected 16 val IDs, got {len(val_ids)}"
assert len(set(train_ids).intersection(set(val_ids))) == 0, "Overlapping source IDs detected!"

import hashlib
import json
train_hash = hashlib.sha256(json.dumps(train_ids).encode()).hexdigest()
val_hash = hashlib.sha256(json.dumps(val_ids).encode()).hexdigest()

assert train_hash == "d93ea8b9e374f04b508ae6341ad5a526a37a0be801a1d09e4325444181570f85", f"Train hash mismatch! {train_hash}"
assert val_hash == "6e7f39bac048861c188d1535bd0394095e2b83a4539641c5e2696c204be80f8f", f"Val hash mismatch! {val_hash}"
print(f"Full Train Hash: {train_hash}")
print(f"Full Val Hash: {val_hash}")

import shutil
os.makedirs("/kaggle/working/outputs", exist_ok=True)
if os.path.exists("manifests/div2k_pilot_val_degradations.json"):
    shutil.copy("manifests/div2k_pilot_val_degradations.json", "/kaggle/working/outputs/validation_degradation_manifest.json")

with open("/kaggle/working/outputs/manifest_hashes.json", "w") as f:
    json.dump({"train_hash": train_hash, "val_hash": val_hash}, f)
"""

    # Cell 3: Configuration and Output Dirs
    config_cell = """\
# --- Configuration and Outputs ---
OUTPUT_DIR = "/kaggle/working/outputs"
CHECKPOINT_DIR = "/kaggle/working/checkpoints"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
print(f"Outputs will be saved to {OUTPUT_DIR}")

import random
import numpy as np
import torch
import sys
from sage_ir.utils.seed import set_deterministic_seed as seed_everything

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

env_info = {
    "python": sys.version,
    "pytorch": torch.__version__,
    "cuda_available": torch.cuda.is_available()
}
with open(f"{OUTPUT_DIR}/environment.json", "w") as f:
    json.dump(env_info, f)

# Explicit reproducible rules
config = {
    "max_epochs": 100,
    "early_stopping_patience": 10,
    "minimum_improvement": 0.01,
    "batch_size": 4,
    "learning_rate": 1e-4,
    "predictor_max_epochs": 10,
    "predictor_patience": 3,
    "predictor_min_improvement": 0.001
}
"""

    # Cell 4: Run A (Infrastructure Check)
    run_a_cell = """\
# --- Run A: Infrastructure Validation (AMP, Checkpointing, Resumption) ---
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sage_ir.models.pilot_restorer import PilotRestorer
import time
import json

print("Running Infrastructure Validation (Run A)...")
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load actual DIV2K images (online degradations)
train_dataset = DIV2KPilotDataset(train_ids[:32], data_dir=div2k_dir, crop_size=128, split='train')
val_dataset = DIV2KPilotDataset(val_ids[:16], data_dir=div2k_dir, crop_size=128, split='val')

g = torch.Generator()
g.manual_seed(42)
train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True, worker_init_fn=seed_worker, generator=g)
seed_everything(42)

val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

# 2. Run initialization
torch.manual_seed(42)
model = PilotRestorer(patch_size=8, embed_dim=16, num_blocks=1).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
scaler = torch.amp.GradScaler("cuda") if device == 'cuda' else None

from sage_ir.utils.metrics import calculate_ssim

# Train Dense 1 Epoch with AMP
model.train()
t0 = time.time()
for deg_crop, clean_crop, img_id, metadata in train_loader:
    deg_crop, clean_crop = deg_crop.to(device), clean_crop.to(device)
    optimizer.zero_grad()
    
    if device == 'cuda':
        with torch.amp.autocast("cuda"):
            out = model(deg_crop, selector_type='dense')
            loss = F.mse_loss(out, clean_crop)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        out = model(deg_crop, selector_type='dense')
        loss = F.mse_loss(out, clean_crop)
        loss.backward()
        optimizer.step()
    # Train full epoch (no break)

t1 = time.time()
peak_mem_mb = torch.cuda.max_memory_allocated() / 1024**2 if device == 'cuda' else 0

# Eval Step
model.eval()
run_a_results = []
import math

with torch.no_grad():
    # Evaluate 100% and 50% for dense, random, learned
    for sel in ['dense', 'random', 'learned']:
        for ret in [1.0, 0.5]:
            if sel == 'dense' and ret < 1.0: continue
            
            if torch.cuda.is_available(): 
                torch.cuda.reset_peak_memory_stats()
                start_evt = torch.cuda.Event(enable_timing=True)
                end_evt = torch.cuda.Event(enable_timing=True)
                start_evt.record()
            else:
                t_eval_start = time.time()
            
            psnrs, ssims = [], []
            
            for deg_crop, clean_crop, img_id, metadata in val_loader:
                deg_crop, clean_crop = deg_crop.to(device), clean_crop.to(device)
                if device == 'cuda':
                    with torch.amp.autocast("cuda"):
                        out = model(deg_crop, selector_type=sel, retention_ratio=ret)
                else:
                    out = model(deg_crop, selector_type=sel, retention_ratio=ret)
                mse = F.mse_loss(out, clean_crop).item()
                psnrs.append(10 * math.log10(1.0 / mse) if mse > 0 else 100.0)
                
                # Real SSIM
                ssim_val = calculate_ssim(out, clean_crop, window_size=11, size_average=True)
                ssims.append(ssim_val)
                # Evaluate all patches (no break)
                
            if torch.cuda.is_available():
                end_evt.record()
                torch.cuda.synchronize()
                latency = start_evt.elapsed_time(end_evt) / len(val_loader)
            else:
                latency = (time.time() - t_eval_start) * 1000.0 / len(val_loader)
            peak_mem = torch.cuda.max_memory_allocated() / 1024**2 if device == 'cuda' else 0
            
            run_a_results.append({
                "selector": f"{sel}-{int(ret*100)}",
                "mean_psnr": sum(psnrs) / len(psnrs),
                "mean_ssim": sum(ssims) / len(ssims),
                "latency_ms": latency,
                "peak_mem_mb": peak_mem,
                "sample_count": len(psnrs)
            })

import pandas as pd
df_run_a = pd.DataFrame(run_a_results)
df_run_a.to_csv(f"{OUTPUT_DIR}/run_a_metrics.csv", index=False)

# Checkpoint Resumption Test
chk_path = f"{CHECKPOINT_DIR}/run_a_test.pth"
torch.save({
    'epoch': 1, 
    'model_state': model.state_dict(), 
    'opt_state': optimizer.state_dict(),
    'scaler_state': scaler.state_dict() if scaler else None
}, chk_path)

model2 = PilotRestorer(patch_size=8, embed_dim=16, num_blocks=1).to(device)
opt2 = torch.optim.Adam(model2.parameters(), lr=config["learning_rate"])
scaler2 = torch.amp.GradScaler("cuda") if device == 'cuda' else None

ckpt = torch.load(chk_path, map_location=device)
model2.load_state_dict(ckpt['model_state'])
opt2.load_state_dict(ckpt['opt_state'])
if scaler2 and ckpt['scaler_state']:
    scaler2.load_state_dict(ckpt['scaler_state'])

# Verify resumption by performing one step
model2.train()
# Get a real batch
try:
    deg_crop, clean_crop, _, _ = next(iter(train_loader))
except StopIteration:
    deg_crop, clean_crop, _, _ = next(iter(DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)))
    
deg_crop, clean_crop = deg_crop.to(device), clean_crop.to(device)
opt2.zero_grad()

if device == 'cuda':
    with torch.amp.autocast("cuda"):
        out2 = model2(deg_crop, selector_type='dense')
        loss2 = F.mse_loss(out2, clean_crop)
    scaler2.scale(loss2).backward()
    scaler2.step(opt2)
    scaler2.update()
else:
    out2 = model2(deg_crop, selector_type='dense')
    loss2 = F.mse_loss(out2, clean_crop)
    loss2.backward()
    opt2.step()

assert torch.isfinite(loss2), "Resumed loss is not finite!"

# Prove parameter updates
changed = False
for p1, p2 in zip(model.parameters(), model2.parameters()):
    if p1.requires_grad and not torch.allclose(p1, p2):
        changed = True
        break
assert changed, "No parameters changed after resumed step!"

print("Run A Completed Successfully.")
"""

    # Cell 5: Run B (Controlled Pilot)
    run_b_cell = """\
# --- Run B: Controlled Pilot (Oracle & Learned Risk) ---
from sage_ir.utils.predictor_metrics import PredictorLoss
from sage_ir.data.oracle import OracleRiskGenerator
from sage_ir.utils.metrics import calculate_ssim, calculate_lpips, estimate_analytical_macs
import pandas as pd
import numpy as np
import copy
import math

print("Run B Controlled Pilot Initialization...")
seeds = [42, 100, 1024] if 'KAGGLE_KERNEL_RUN_TYPE' in os.environ else [42]
retentions = [1.0, 0.75, 0.50, 0.35, 0.25]
selectors = ['dense', 'random', 'sobel', 'variance', 'coherence', 'learned', 'oracle']
device = 'cuda' if torch.cuda.is_available() else 'cpu'

results = []
pred_metrics_list = []
loss_fn = PredictorLoss()

pred_train_ids = train_ids[:-8]
pred_val_ids = train_ids[-8:]
pred_train_dataset = DIV2KPilotDataset(pred_train_ids, data_dir=div2k_dir, crop_size=128, split='train')
pred_val_dataset = DIV2KPilotDataset(pred_val_ids, data_dir=div2k_dir, crop_size=128, split='val')

# Run B trains on the complete hash-verified pilot manifest (64 train / 16 val).
# Run A's train_loader/val_loader above are a 32/16-image infra-check subset
# and must not be reused as the actual pilot training data.
pilot_train_dataset = DIV2KPilotDataset(train_ids, data_dir=div2k_dir, crop_size=128, split='train')
pilot_val_dataset = DIV2KPilotDataset(val_ids, data_dir=div2k_dir, crop_size=128, split='val')
pilot_val_loader = DataLoader(pilot_val_dataset, batch_size=1, shuffle=False)

for seed in seeds:
    print(f"\\n=== Testing Seed {seed} ===")
    seed_everything(seed)
    model = PilotRestorer(patch_size=8, embed_dim=16, num_blocks=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    scaler = torch.amp.GradScaler("cuda") if device == 'cuda' else None

    # Fresh per-seed loader so data order varies with the seed like model init does.
    g_pilot = torch.Generator()
    g_pilot.manual_seed(seed)
    pilot_train_loader = DataLoader(pilot_train_dataset, batch_size=config["batch_size"], shuffle=True, worker_init_fn=seed_worker, generator=g_pilot)

    # 1. Train Dense Backbone
    best_psnr = 0.0
    patience_counter = 0
    best_model_state = None

    # We do just 2 epochs for smoke test
    max_e = 2 if not torch.cuda.is_available() else config["max_epochs"]
    for epoch in range(max_e):
        model.train()
        for deg_crop, clean_crop, img_id, metadata in pilot_train_loader:
            deg_crop, clean_crop = deg_crop.to(device), clean_crop.to(device)
            optimizer.zero_grad()
            if device == 'cuda':
                with torch.amp.autocast("cuda"):
                    out = model(deg_crop, selector_type='dense')
                    loss = F.mse_loss(out, clean_crop)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(deg_crop, selector_type='dense')
                loss = F.mse_loss(out, clean_crop)
                loss.backward()
                optimizer.step()

        # Validation PSNR
        model.eval()
        val_psnr = 0.0
        with torch.no_grad():
            for deg_crop, clean_crop, img_id, metadata in pilot_val_loader:
                deg_crop, clean_crop = deg_crop.to(device), clean_crop.to(device)
                if device == 'cuda':
                    with torch.amp.autocast("cuda"):
                        out = model(deg_crop, selector_type='dense')
                else:
                    out = model(deg_crop, selector_type='dense')
                mse = F.mse_loss(out, clean_crop).item()
                val_psnr += 10 * math.log10(1.0 / mse) if mse > 0 else 100
        val_psnr /= len(pilot_val_loader)
        
        if val_psnr > best_psnr + config["minimum_improvement"]:
            best_psnr = val_psnr
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config["early_stopping_patience"]:
                break
                
    # 2. Freeze dense backbone
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        
    for name, param in model.named_parameters():
        if 'predictor' not in name:
            param.requires_grad = False
            
    # 3. Generate oracle-risk supervision
    model.eval()
    oracle_generator = OracleRiskGenerator(model, loss_fn=F.mse_loss)
    
    # 4. Train learned-risk predictor
    pred_opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
    model.eval()
    model.risk_predictor.train()
    assert not any(m.training for name, m in model.named_modules() if 'predictor' not in name), "Non-predictor modules must remain in eval mode"
    
    best_pred_loss = float('inf')
    pred_patience = 0
    best_pred_state = None
    
    g = torch.Generator()
    g.manual_seed(seed)
    pred_train_loader = DataLoader(pred_train_dataset, batch_size=config["batch_size"], shuffle=True, worker_init_fn=seed_worker, generator=g)
    pred_val_loader = DataLoader(pred_val_dataset, batch_size=config["batch_size"], shuffle=False)
    
    pred_max_epochs = 2 if not torch.cuda.is_available() else config.get("predictor_max_epochs", 10)
    for _ in range(pred_max_epochs):
        for deg_crop, clean_crop, img_id, metadata in pred_train_loader:
            deg_crop, clean_crop = deg_crop.to(device), clean_crop.to(device)
            pred_opt.zero_grad()
            
            # Isolated Oracle Evaluator: Uses eval mode, grouped perturbation if needed
            # For B > 1, process per item
            real_oracle_targets = []
            for b in range(deg_crop.size(0)):
                d_c = deg_crop[b:b+1]
                c_c = clean_crop[b:b+1]
                r_map = oracle_generator.generate_risk_map(d_c, c_c)
                real_oracle_targets.append(r_map)
            real_oracle_targets = torch.stack(real_oracle_targets)
            
            if device == 'cuda':
                with torch.amp.autocast("cuda"):
                    predicted_risks = model.risk_predictor(model.patch_embed(deg_crop).flatten(2).transpose(1, 2), 16, 16)
                    p_loss = loss_fn(predicted_risks, real_oracle_targets)
                scaler.scale(p_loss).backward()
                scaler.step(pred_opt)
                scaler.update()
            else:
                predicted_risks = model.risk_predictor(model.patch_embed(deg_crop).flatten(2).transpose(1, 2), 16, 16)
                p_loss = loss_fn(predicted_risks, real_oracle_targets)
                p_loss.backward()
                pred_opt.step()
                
        # Eval predictor
        model.risk_predictor.eval()
        val_pred_loss = 0.0
        with torch.no_grad():
            for deg_crop, clean_crop, img_id, metadata in pred_val_loader:
                deg_crop, clean_crop = deg_crop.to(device), clean_crop.to(device)
                
                real_oracle_targets = []
                for b in range(deg_crop.size(0)):
                    d_c = deg_crop[b:b+1]
                    c_c = clean_crop[b:b+1]
                    r_map = oracle_generator.generate_risk_map(d_c, c_c)
                    real_oracle_targets.append(r_map)
                r_map_batch = torch.stack(real_oracle_targets)
                
                pred_r = model.risk_predictor(model.patch_embed(deg_crop).flatten(2).transpose(1, 2), 16, 16)
                val_pred_loss += loss_fn(pred_r, r_map_batch).item()
        val_pred_loss /= len(pred_val_loader)
        
        if val_pred_loss < best_pred_loss - config.get("predictor_min_improvement", 0.001):
            best_pred_loss = val_pred_loss
            best_pred_state = copy.deepcopy(model.risk_predictor.state_dict())
            pred_patience = 0
        else:
            pred_patience += 1
            if pred_patience >= config.get("predictor_patience", 3):
                break
        model.risk_predictor.train()
        
    if best_pred_state is not None:
        model.risk_predictor.load_state_dict(best_pred_state)
            
    # 5. Freeze Predictor
    for param in model.risk_predictor.parameters():
        param.requires_grad = False
        
    # 6. Evaluate all selectors
    model.eval()
    assert not any(m.training for m in model.modules()), "All modules must be in eval mode for validation"
    val_batches = list(pilot_val_loader) # Cache for byte-identical inputs across selectors
    with torch.no_grad():
        for sel in selectors:
            for ret in retentions:
                if sel == 'dense' and ret < 1.0: continue

                # Reset memory before configuration
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()

                for deg_crop, clean_crop, img_id, deg_type in pilot_val_loader:
                    deg_crop, clean_crop = deg_crop.to(device), clean_crop.to(device)
                    
                    if torch.cuda.is_available():
                        start_evt = torch.cuda.Event(enable_timing=True)
                        end_evt = torch.cuda.Event(enable_timing=True)
                        start_evt.record()
                    else:
                        t0 = time.time()
                        
                    if sel == 'oracle':
                        oracle_map = oracle_generator.generate_risk_map(deg_crop, clean_crop).unsqueeze(0)
                        out = model(deg_crop, selector_type=sel, retention_ratio=ret, oracle_scores=oracle_map)
                    else:
                        out = model(deg_crop, selector_type=sel, retention_ratio=ret)
                        
                    if torch.cuda.is_available():
                        end_evt.record()
                        torch.cuda.synchronize()
                        latency_ms = start_evt.elapsed_time(end_evt)
                    else:
                        latency_ms = (time.time() - t0) * 1000.0
                        
                    mse = F.mse_loss(out, clean_crop).item()
                    psnr = 10 * math.log10(1.0 / mse) if mse > 0 else 100
                    ssim_val = calculate_ssim(out, clean_crop)
                    lpips_val = calculate_lpips(out, clean_crop)
                    macs = estimate_analytical_macs(model, deg_crop, retention_ratio=ret, selector_type=sel)
                    
                    # Track predictor metrics if learned
                    if sel == 'learned':
                        # Get predicted risk and real oracle target for this item
                        H_p, W_p = deg_crop.shape[2] // model.patch_size, deg_crop.shape[3] // model.patch_size
                        pred_r = model.risk_predictor(model.patch_embed(deg_crop).flatten(2).transpose(1,2), H_p, W_p)
                        real_r = oracle_generator.generate_risk_map(deg_crop, clean_crop).unsqueeze(0)
                        
                        mae = F.l1_loss(pred_r, real_r).item()
                        var_score = pred_r.var(dim=1).mean().item()
                        collapsed = float((pred_r.var(dim=1) < 1e-5).float().mean().item())
                        
                        # Real Spearman rank correlation
                        from scipy.stats import spearmanr
                        pred_r_np = pred_r.flatten().cpu().numpy()
                        real_r_np = real_r.flatten().cpu().numpy()
                        spearman_rho, _ = spearmanr(pred_r_np, real_r_np)
                        
                        # top-k overlap
                        k_val = max(1, int(pred_r.shape[1] * ret))
                        _, pred_topk = torch.topk(pred_r, k_val, dim=-1)
                        _, real_topk = torch.topk(real_r, k_val, dim=-1)
                        overlap = float(len(set(pred_topk[0].tolist()).intersection(set(real_topk[0].tolist()))) / k_val)
                        
                        retained_mass = real_r.gather(1, pred_topk).sum().item()
                        total_mass = real_r.sum().item() + 1e-6
                        normalized_mass = retained_mass / total_mass
                        
                        pred_metrics_list.append({
                            "seed": seed, "retention": ret, "image_id": img_id[0], 
                            "mae": mae, "score_variance": var_score, "collapsed_pct": collapsed,
                            "spearman_rho": spearman_rho, "topk_overlap": overlap, "retained_oracle_mass": normalized_mass
                        })
                        
                    meta = {k: v[0].item() if isinstance(v[0], torch.Tensor) else v[0] for k, v in metadata.items()}
                    results.append({
                        "seed": seed, "selector": sel, "retention": ret, 
                        "image_id": img_id[0], "deg_type": meta["deg_type"],
                        "severity": float(meta["severity"]),
                        "op_order": meta["op_order"],
                        "deg_seed": int(meta["seed"]),
                        "crop_top": int(meta["crop_top"]),
                        "crop_left": int(meta["crop_left"]),
                        "psnr": float(psnr),
                        "ssim": float(ssim_val),
                        "lpips": float(lpips_val),
                        "active_tokens": getattr(model, 'last_active_tokens', int(ret * (deg_crop.shape[2]//8)*(deg_crop.shape[3]//8))),
                        "latency_ms": float(latency_ms),
                        "peak_mem_mb": float(torch.cuda.max_memory_allocated()/1024**2 if device=='cuda' else 0),
                        "analytical_macs": float(macs)
                    })
                        
df_results = pd.DataFrame(results)
df_results.to_csv(f"{OUTPUT_DIR}/run_b_results.csv", index=False)
df_pred_metrics = pd.DataFrame(pred_metrics_list)
df_pred_metrics.to_csv(f"{OUTPUT_DIR}/predictor_metrics.csv", index=False)

import matplotlib.pyplot as plt

# Generate a sample risk-map visualization
if len(val_batches) > 0 and 'oracle_map' in locals():
    # Only visualize the last processed one as an example
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(clean_crop[0].permute(1, 2, 0).cpu().numpy())
    plt.title("Clean")
    plt.subplot(1, 3, 2)
    plt.imshow(deg_crop[0].permute(1, 2, 0).cpu().numpy())
    plt.title("Degraded")
    plt.subplot(1, 3, 3)
    H_p = deg_crop.shape[2] // model.patch_size
    W_p = deg_crop.shape[3] // model.patch_size
    plt.imshow(oracle_map[0].view(H_p, W_p).cpu().numpy(), cmap='hot')
    plt.title("Oracle Risk Map")
    plt.savefig(f"{OUTPUT_DIR}/risk_map_visualization.png")
    plt.close()


plt.figure(figsize=(10,6))
for sel in df_results['selector'].unique():
    subset = df_results[df_results['selector'] == sel].groupby('retention')['psnr'].mean().reset_index()
    plt.plot(subset['retention'], subset['psnr'], label=sel, marker='o')
plt.title('Quality vs Retention')
plt.xlabel('Retention')
plt.ylabel('PSNR')
plt.legend()
plt.savefig(f"{OUTPUT_DIR}/quality_vs_retention.png")
plt.close()

plt.figure(figsize=(10,6))
for sel in df_results['selector'].unique():
    subset = df_results[df_results['selector'] == sel].groupby('latency_ms')['psnr'].mean().reset_index()
    plt.plot(subset['latency_ms'], subset['psnr'], label=sel, marker='o')
plt.title('Latency vs Quality')
plt.xlabel('Latency (ms)')
plt.ylabel('PSNR')
plt.legend()
plt.savefig(f"{OUTPUT_DIR}/latency_vs_quality.png")
plt.close()

print("Run B Completed Successfully.")
"""

    # Cell 6: Statistics
    stats_cell = """\
# --- Statistical Analysis ---
from scripts.stats_analysis import paired_permutation_test, bootstrap_ci, holm_correction
from scipy.stats import wilcoxon
import math
import pandas as pd

print("Running Statistical Tests on Paired Differences...")

stats_rows = []
for ret in [0.75, 0.50, 0.35, 0.25]:
    learned_df = df_results[(df_results['selector'] == 'learned') & (df_results['retention'] == ret)]
    
    for baseline in ['random', 'sobel', 'variance', 'coherence']:
        base_df = df_results[(df_results['selector'] == baseline) & (df_results['retention'] == ret)]
        merged_df = pd.merge(learned_df, base_df, on=['seed', 'image_id', 'deg_type'], suffixes=('_learned', '_base'))
        
        if len(merged_df) > 0:
            # Aggregate across seeds for each unique image/degradation
            agg_df = merged_df.groupby(['image_id', 'deg_type'])[['psnr_learned', 'psnr_base']].mean().reset_index()
            diffs = agg_df['psnr_learned'].values - agg_df['psnr_base'].values
            
            p_perm = paired_permutation_test(agg_df['psnr_learned'].values, agg_df['psnr_base'].values)
            stat_w, p_wilc = wilcoxon(diffs) if sum(diffs!=0)>0 else (0, 1.0)
            ci_lower, ci_upper = bootstrap_ci(diffs) # Bootstrapping the DIFFERENCE
            
            stats_rows.append({
                "retention": ret,
                "comparison": f"learned_vs_{baseline}",
                "perm_p": p_perm,
                "wilcoxon_p": p_wilc,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper
            })

if len(stats_rows) > 0:
    stats_df = pd.DataFrame(stats_rows)
    # Holm correction on the non-dense comparisons
    stats_df['holm_p_perm'] = holm_correction(stats_df['perm_p'].values)
    stats_df.to_csv(f"{OUTPUT_DIR}/stats_results.csv", index=False)
    print("Statistical testing completed.")
else:
    print("Insufficient data for statistical tests.")
"""

    # Cell 7: Benchmarking
    bench_cell = """\
# --- Latency and Memory Benchmarks ---
from scripts.benchmark_efficiency import benchmark_mode
import gc

print("Running Compiled Benchmarks...")
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model.eval()

res_bench = []
for res in [128, 256]:
    x = torch.randn(1, 3, res, res, device=device)
    for mode in ['eager', 'compile']:
        if mode == 'compile' and (not hasattr(torch, 'compile') or sys.platform == 'win32'):
            continue
            
        for ret in [1.0, 0.75, 0.50, 0.35, 0.25]:
            print(f"Benchmarking Res: {res}, Mode: {mode}, Retention: {ret}")
            if mode == 'compile':
                import torch._dynamo
                torch._dynamo.reset()
                import logging
                torch._logging.set_logs(recompiles=True)
                # Use official recompilation logging (as an alternative, we set env var)
                # We compile specifically per retention shape
                c_model = torch.compile(model)
                bench_data = benchmark_mode(c_model, x, num_runs=100, num_warmup=10, retention=ret)
            else:
                bench_data = benchmark_mode(model, x, num_runs=100, num_warmup=10, retention=ret)
                
            res_bench.append({
                "resolution": res, "mode": mode, "retention": ret,
                "median_ms": bench_data['median'], "mean_ms": bench_data['mean'],
                "p90_ms": bench_data.get('p90', 0), "p95_ms": bench_data.get('p95', 0),
                "std_ms": bench_data.get('std', 0),
                "peak_mem_mb": bench_data.get('peak_mem', 0)
            })

df_bench = pd.DataFrame(res_bench)
df_bench.to_csv(f"{OUTPUT_DIR}/latency_summary.csv", index=False)
"""

    nb.cells = [
        nbf.v4.new_code_cell(setup_cell),
        nbf.v4.new_code_cell(dataset_cell),
        nbf.v4.new_code_cell(config_cell),
        nbf.v4.new_code_cell(run_a_cell),
        nbf.v4.new_code_cell(run_b_cell),
        nbf.v4.new_code_cell(stats_cell),
        nbf.v4.new_code_cell(bench_cell)
    ]
    
    # 1. Validate the notebook structure
    print("Validating Notebook schema...")
    nbf.validate(nb)
    
    # 2. Strict text search for illegal words, but only for assignments of torch.rand to oracle targets.
    print("Checking for illegal forbidden text...")
    banned_phrases = [
        "USER/SAGE-IR",
        "placeholder",
        "todo",
        "simulated convergence",
        "ssim: 0.95",
        "latency_ms: 10.0",
        "analytical_macs: 1e9"
    ]
    
    # regex for oracle targets random assignment
    bad_rand = re.compile(r"(oracle_targets|oracle_scores|risk_targets|oracle_risk_map)\s*=\s*torch\.rand")
    
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == 'code':
            content = cell.source.lower()
            for phrase in banned_phrases:
                if phrase in content:
                    raise ValueError(f"Illegal phrase '{phrase}' found in Cell {i + 1}.")
            if bad_rand.search(content):
                raise ValueError(f"Illegal torch.rand assignment to oracle target found in Cell {i + 1}.")
            
    # Validate retentions and seeds presence
    full_text = "\n".join([c.source for c in nb.cells if c.cell_type == 'code'])
    if "seeds = [42, 100, 1024]" not in full_text:
        raise ValueError("Multi-seed Kaggle setup [42, 100, 1024] missing.")
    if "0.35" not in full_text:
        raise ValueError("Missing 0.35 retention.")
    for sel in ['dense', 'random', 'sobel', 'variance', 'coherence', 'learned', 'oracle']:
        if f"'{sel}'" not in full_text and f'"{sel}"' not in full_text:
            raise ValueError(f"Selector '{sel}' missing from registry.")

    os.makedirs("notebooks/kaggle", exist_ok=True)
    nb_path = "notebooks/kaggle/phase3a_div2k_pilot.ipynb"
    with open(nb_path, 'w') as f:
        nbf.write(nb, f)
    print(f"Notebook generated and validated successfully at {nb_path}")
    return nb_path

def run_local_smoke_test(nb_path):
    print("Running local CPU smoke execution with nbclient...")
    import nbclient
    from nbclient.exceptions import CellExecutionError
    import json
    
    with open(nb_path, 'r') as f:
        nb = nbf.read(f, as_version=4)
        
    client = nbclient.NotebookClient(nb, timeout=600)
    
    try:
        client.execute()
        print("Smoke test execution completed successfully.")
        status = "success"
    except CellExecutionError as e:
        print(f"Smoke test execution failed: {e}")
        status = "failed"
        
    out_nb_path = "notebooks/kaggle/smoke_executed_phase3a.ipynb"
    with open(out_nb_path, 'w') as f:
        nbf.write(nb, f)
        
    report = {"status": status, "notebook": out_nb_path}
    with open("notebooks/kaggle/smoke_report.json", "w") as f:
        json.dump(report, f)
    
    if status == "failed":
        raise RuntimeError("Smoke test failed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", default=None)
    args = parser.parse_args()
    
    commit_hash = args.commit
    if commit_hash is None:
        import subprocess
        commit_hash = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    
    nb_path = create_kaggle_notebook(commit_hash)
    run_local_smoke_test(nb_path)
