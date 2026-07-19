# Literature Review: All-in-One Image Restoration (2024-2026)

## 1. QuReC (arXiv Preprint, July 16, 2026)
- **Title**: QuReC: All-in-One Image Restoration with Query-Specific Guidance and Local-Global Response Calibration
- **Authors**: Zhou et al.
- **Venue**: arXiv Preprint (contains ACM MM 2026 metadata but pending verification)
- **Status**: arXiv preprint
- **Code**: https://github.com/zhoushen1/QuReC
- **Tasks**: Denoising, Deblurring, Deraining, Dehazing, Low-light
- **Architecture**: Degradation-Guided Query Reconstruction Module (DQRM) + Local-Global Response Calibration Module (LGRCM)
- **Mechanisms**: Spatially adaptive semantic guidance, local-global feature aggregation.
- **Strengths**: Handles spatially heterogeneous mixed degradations well.
- **Limitations**: Prototype matching can be unstable.
- **Overlap with SAGE-IR**: High collision with "semantic-aligned local-global" processing.
- **Novelty Constraint**: We must not claim spatially adaptive semantic degradation guidance as our primary novelty.

## 2. Retrieve-to-Restore (CVPR 2026)
- **Title**: Retrieve-to-Restore: Efficient All-in-One Image Restoration with a Retrieval-Based Degradation Bank
- **Venue**: CVPR 2026
- **Architecture**: NAFNet backbone with Degradation Bank
- **Mechanisms**: Encode-Retrieve-Decode paradigm.

## 3. FAPE-IR (CVPR 2026)
- **Title**: FAPE-IR: Frequency-Aware Planning and Execution Framework for All-in-One Image Restoration
- **Venue**: CVPR 2026
- **Architecture**: Frozen MLLM Planner + Diffusion Executor (LoRA-MoE)
- **Mechanisms**: High/low frequency routing, MoE, diffusion.
- **Overlap**: High collision with frequency-aware routing and expert gating.

## 4. Restore, Assess, Repeat (RAR) (CVPR 2026)
- **Title**: Restore, Assess, Repeat: A Unified Framework for Iterative Image Restoration
- **Venue**: CVPR 2026
- **Architecture**: Latent IQA + IR loop
- **Mechanisms**: Iterative assessment and refinement.
- **Overlap**: High collision with SAGE-IR's "dual verifier" and refinement pass.

## 5. UniLDiff (CVPR 2026)
- **Title**: UniLDiff: Unlocking the Power of Diffusion Priors for All-in-One Image Restoration
- **Venue**: CVPR 2026
- **Mechanisms**: Degradation-Aware Feature Fusion (DAFF), Detail-Aware Expert Module (DAEM).

## 6. DCTTA (CVPR 2026)
- **Title**: Degradation-Consistent Test-Time Adaptation
- **Mechanisms**: Test-time adaptation via redegradation generation.

## 7. ACL (CVPR 2025)
- **Title**: ACL: Activating Capability of Linear Attention for Image Restoration
- **Mechanisms**: Linear attention blocks replacing SSM/Mamba for efficiency.

## 8. MaIR & MambaIRv2 (CVPR 2025)
- **Title**: MaIR / MambaIRv2
- **Mechanisms**: Locality-preserving scanning, non-causal Mamba modeling.

## 9. DFPIR
- **Mechanisms**: Degradation-aware feature perturbation via CLIP prompts and channel shuffling.

## 10. Defusion (CVPR 2025)
- **Mechanisms**: Visual-instructed degradation diffusion via visual grounds.

## 11. OPIR
- **Mechanisms**: Physical degradation modeling with inverse operators.
