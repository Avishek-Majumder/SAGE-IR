# Research Gap & Hypothesis Evaluation

## Evaluation of Current Working Proposal (SAGE-IR)
The current hypothesis—"SAGE-IR: Semantic-Aligned Gated Experts for All-in-One Image Restoration"—has been provisionally invalidated or is at high novelty-collision risk.
- **Semantic Alignment:** Strongly collides with QuReC (arXiv, July 2026), which uses spatially adaptive semantic degradation guidance.
- **Gated Experts:** Heavily explored by FAPE-IR (CVPR 2026) and UniLDiff (CVPR 2026).
- **Dual Verifier:** "Restore, Assess, Repeat" (RAR) (CVPR 2026) already published an iterative assessment and refinement loop.

## Proposed Research Directions (Ranked)

### 1. Dynamic Sparsity and Token-Dropping for Edge Restoration (Recommended)
- **Research Question**: Can we dynamically drop redundant spatial tokens during all-in-one restoration to achieve sub-linear scaling without sacrificing detail?
- **Hypothesis**: Redundant background regions can be skipped during deep feature processing based on early semantic uncertainty.
- **Exact Unresolved Problem**: Current efficient models (ACL, MaIR) still process all pixels uniformly; Retrieve-to-Restore improves efficiency but still processes full dense features.
- **Proposed Mechanism**: A lightweight token-dropping predictor that operates on early degraded features to select top-k informative tokens.
- **Difference from Closest Papers**: Unlike MoE (which selects *which* parameters to use), this selects *where* to compute, and explicitly routes skipped tokens through a dense reconstruction path (similar to CoReDiT) to preserve pixel-level fidelity without visual discontinuities.
- **Minimum Viable Experiment**: Train a small U-Net with token dropping on DIV2K and evaluate PSNR vs MACs on CBSD68.
- **Failure Criteria**: Cannot achieve >30% MAC reduction without >0.5 dB PSNR drop.
- **Compute Estimate**: Low (Trainable on Kaggle GPUs).
- **Possible Title**: "Token-Adaptive Sparse Processing for Efficient All-in-One Image Restoration" (TASP-IR).

### 2. Cross-Modality Contrastive Alignment
- **Research Question**: Can contrastive learning between text prompts and image degradations yield a better shared latent space than diffusion?
- **Hypothesis**: Contrastive alignment of intermediate features with language priors outperforms pixel-space L1 losses.
- **Difference from Closest Papers**: DFPIR uses CLIP for perturbation; we would use it for direct feature alignment without channel shuffling.
- **Minimum Viable Experiment**: Add a contrastive loss head to a baseline model.
- **Failure Criteria**: No improvement in zero-shot degradation combinations.
- **Compute Estimate**: Medium (Requires freezing large text encoders).

### 3. Continuous Online Adaptation Adapters
- **Research Question**: Can lightweight LoRA-style adapters be updated at test time continuously without catastrophic forgetting?
- **Hypothesis**: A meta-learned adapter can adjust to new environments without redegradation (unlike DCTTA).
- **Difference from Closest Papers**: DCTTA uses diffusion redegradation; this would use unsupervised consistency losses.
- **Minimum Viable Experiment**: Train base model, evaluate zero-shot vs 5-step test-time update on unseen noise.
- **Failure Criteria**: Fails to beat DCTTA in compute time or performance.
- **Compute Estimate**: High (Requires meta-learning setup).
