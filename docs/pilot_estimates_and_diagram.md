# Kaggle Pilot: Estimates and Model Diagram

## Storage Estimate
- **Local (Laptop)**:
  - Manifests: ~1MB
  - Thumbnails/Smoke Data: ~20MB
  - **Total Local**: < 50MB (Well under 500MB limit).
- **Kaggle Cloud**:
  - SIDD Pilot Subset: ~2GB
  - LOL-v2-real: ~1.5GB
  - GoPro: ~10GB
  - DIV2K: ~7GB
  - **Total Kaggle Storage**: ~20.5GB (Fits within 30GB Kaggle temp disk limit, or can be mounted directly as Kaggle Datasets consuming 0 disk space).

## Compute Estimate
- **Hardware**: Standard Kaggle P100 or T4x2 GPU.
- **Oracle Generation**: ~1024 passes per image. For 800 training images, this is ~800k forward passes. At 5ms per pass on T4, oracle generation takes ~1.1 hours per dataset.
- **Learned Predictor Training**: <1M parameters. Training time estimated at ~2 hours per dataset.
- **Evaluation**: Inference on 1,000 test images takes ~2-5 minutes per selector. Total evaluation time ~30 minutes.
- **Total Compute**: Well within the 30-hour weekly Kaggle quota.

## Model Diagram (Pilot Only)
```mermaid
graph TD
    A[Degraded Input Image] --> B[Patch Embedding 8x8]
    B --> C[Sparse ViT Block 1]
    
    A --> P1[Learned Risk Predictor]
    B --> P1
    P1 -->|Risk Scores| S[Token Selector]
    S -->|Boolean Mask| C
    
    C -->|Retained Tokens| Attn[Self-Attention]
    Attn -->|Sparse Updates| D[Scatter to Output]
    
    D --> E[Dense Reconstruct Conv]
    E --> F[Skip-Token Fill]
    F --> G[Next Blocks...]
    G --> H[PixelShuffle Decoder]
    H --> I[Restored Image]
```
