import os
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader, TensorDataset
from sage_ir.models.pilot_restorer import PilotRestorer
from sage_ir.utils.predictor_metrics import PredictorLoss, calculate_predictor_metrics

# Simulate a small dataset of 32 train, 16 val patches (128x128)
def create_dummy_datasets():
    print("[Dry Run] Creating dummy DIV2K-derived dataset splits...")
    train_x = torch.randn(32, 3, 128, 128)
    train_y = train_x + 0.1 * torch.randn_like(train_x)
    val_x = torch.randn(16, 3, 128, 128)
    val_y = val_x + 0.1 * torch.randn_like(val_x)
    
    # Deterministic loading test
    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=4, shuffle=False)
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=4, shuffle=False)
    return train_loader, val_loader

def main():
    print("--- SAGE-IR Kaggle Dry Run ---")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Validation constraints
    print("[Dry Run] Validating repository installation and mixed precision...")
    scaler = GradScaler() if torch.cuda.is_available() else None
    
    model = PilotRestorer(patch_size=8, embed_dim=16, num_blocks=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = PredictorLoss()
    
    train_loader, val_loader = create_dummy_datasets()
    
    # Epoch 1 (Simulated 1 Epoch)
    print("\n[Dry Run] Starting 1-epoch training loop (Dense + Sparse Learned)...")
    model.train()
    for batch_idx, (x, y) in enumerate(train_loader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        
        if scaler:
            with autocast():
                # 1. Forward Dense (simulate dense backbone training or feature extraction)
                out_dense = model(x, selector_type='dense')
                loss_dense = F.mse_loss(out_dense, y)
                
                # 2. Forward Sparse (simulate learned predictor supervision)
                # To train the predictor properly, we would generate oracle labels here offline.
                # For dry-run, we simulate oracle targets.
                oracle_targets = torch.rand(x.size(0), (128//8)*(128//8), device=device)
                
                # We need a forward pass that outputs predicted risks to calculate predictor loss
                predicted_risks = model.risk_predictor(model.patch_embed(x).flatten(2).transpose(1, 2), 16, 16)
                loss_pred = loss_fn(predicted_risks, oracle_targets)
                
                total_loss = loss_dense + loss_pred
                
            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            out_dense = model(x, selector_type='dense')
            loss_dense = F.mse_loss(out_dense, y)
            oracle_targets = torch.rand(x.size(0), (128//8)*(128//8), device=device)
            predicted_risks = model.risk_predictor(model.patch_embed(x).flatten(2).transpose(1, 2), 16, 16)
            loss_pred = loss_fn(predicted_risks, oracle_targets)
            total_loss = loss_dense + loss_pred
            total_loss.backward()
            optimizer.step()
            
        if batch_idx == 0:
            print(f"Batch 0: Loss Dense {loss_dense.item():.4f}, Loss Pred {loss_pred.item():.4f}")
            
    print("\n[Dry Run] Validating Checkpoint Saving/Restart...")
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/dry_run.pth")
    model.load_state_dict(torch.load("checkpoints/dry_run.pth"))
    print("Checkpoint saved and reloaded successfully.")

    print("\n[Dry Run] Validation Loop (50% Retention)...")
    model.eval()
    val_losses = []
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            if scaler:
                with autocast():
                    out = model(x, selector_type='learned', retention_ratio=0.5)
                    loss = F.mse_loss(out, y)
            else:
                out = model(x, selector_type='learned', retention_ratio=0.5)
                loss = F.mse_loss(out, y)
            val_losses.append(loss.item())
    
    print(f"Validation complete. Mean Val Loss: {sum(val_losses)/len(val_losses):.4f}")
    
    if torch.cuda.is_available():
        print(f"Peak GPU Memory: {torch.cuda.max_memory_allocated() / (1024**2):.2f} MB")
        
    print("\n[Dry Run] Exporting Results...")
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/dry_run_log.txt", "w") as f:
        f.write("Dry run completed successfully.\n")
    print("Export complete. Ready for real pilot.")

if __name__ == "__main__":
    main()
