# Architectural Decision Log

## Decision 1: Phase 1 Novelty Audit Result (July 19, 2026)
- **Status**: Pivot required.
- **Context**: The Phase 1 novelty audit revealed that the SAGE-IR components (Semantic-Aligned Gated Experts + Dual Verifier) collide with QuReC (arXiv, July 2026), FAPE-IR (CVPR 2026), and Restore, Assess, Repeat (CVPR 2026).
- **Decision**: Mark the current SAGE-IR hypothesis as provisionally invalidated or at high novelty-collision risk, pending completion of the full audit. It is recommended to pivot to "Direction 1: Dynamic Sparsity and Token-Dropping" (TASP-IR) to ensure a defensible novelty contribution for a Q1 journal submission.

## Decision 2: Architecture Backbone
- **Status**: Unresolved (Pending Phase 3)
- **Context**: Comparing Linear Attention vs Mamba vs Sparse Token-Dropping.
