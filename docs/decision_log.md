# Architectural Decision Log

## Decision 1: Phase 1 Novelty Audit Result (July 19, 2026)
- **Status**: Pivot required.
- **Context**: The Phase 1 novelty audit revealed that the SAGE-IR components (Semantic-Aligned Gated Experts + Dual Verifier) collide with QuReC (arXiv, July 2026), FAPE-IR (CVPR 2026), and Restore, Assess, Repeat (CVPR 2026).
- **Decision**: Mark the current SAGE-IR hypothesis as provisionally invalidated or at high novelty-collision risk, pending completion of the full audit. It is recommended to pivot to "Direction 1: Dynamic Sparsity and Token-Dropping" (TASP-IR) to ensure a defensible novelty contribution for a Q1 journal submission.

## 2026-07-19: Phase 2A Outcome - Restoration-Aware Token Budgeting
**Context:** We evaluated the feasibility and novelty of restoration-fidelity-aware dynamic token budgeting on synthetic smoke data.
**Decision:** Direction 1 is conditionally accepted for real-data validation after demonstrating engineering feasibility on synthetic smoke data.
**Rationale:** The approach is scientifically defensible. Synthetic prototype experiments confirmed that an oracle risk score (measuring direct impact on reconstruction loss) outperforms naive saliency or random dropping, while a dense reconstruction path maintains spatial integrity.
**Notes:** 
- The 0.78 and 0.76 values from Phase 2A are PSNR values in dB, reported as the mean over three seeds. 
- No statistical significance test was performed in Phase 2A. 
- The oracle strategy is an upper bound requiring clean targets and is not available during real inference.
**Next Steps:** Proceed to Phase 2B (Learned Restoration-Risk Estimation and Real-Data Pilot).

## Decision 2: Architecture Backbone
- **Status**: Unresolved (Pending Phase 3)
- **Context**: Comparing Linear Attention vs Mamba vs Sparse Token-Dropping.
