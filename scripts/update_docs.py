import os

docs_dir = 'docs'

lit_additions = """
## 12. SANA-SR (2026)
- **Mechanisms**: Linear DiT, 32x autoencoder compression. Token compression via VAE, not dynamic dropping.

## 13. ATD: Adaptive Token Dictionary (CVPR 2024 / TPAMI)
- **Mechanisms**: Token Dictionary Cross-Attention, groups tokens based on category. No pixel-level dynamic dropping.

## 14. Continuous Expert Assembly (2026)
- **Mechanisms**: Token-wise adapter probing for expert residuals. Synthesizes instance-conditioned residuals without dropping tokens.

## 15. Token Cropr (CVPR 2025)
- **Mechanisms**: Token pruning via auxiliary heads for classification/segmentation. Does not recover dropped information; no pixel-level reconstruction.

## 16. Dyna-ViT (CVPR 2026)
- **Mechanisms**: Parameter-free pre-encoder pruning based on unsupervised saliency. Drops tokens entirely.

## 17. CPL: Contrastive Prompt Learning (TPAMI)
- **Mechanisms**: Top-k sparse prompt routing, contrastive regularization. No spatial token dropping.

## 18. SDHDM / UP-ZeroIR (CVPR 2026)
- **Mechanisms**: Dynamic sampling trajectories in diffusion. No token dropping.

## 19. NanoSD (CVPR 2026)
- **Mechanisms**: Edge-efficient foundation model, structured pruning and distillation.

## 20. Hi-Lo Prune (CVPR 2026)
- **Mechanisms**: MLLM token pruning. Transfers information from tokens before removing them via attention-guided merge.

## 21. When Token Pruning Is Worse than Random (CVPR 2026)
- **Mechanisms**: Highlights vanishing token information in deeper layers, showing heuristics fail later in network.

## 22. DToP
- **Mechanisms**: Early exit for dense prediction based on token-level difficulty (prediction confidence).
"""

with open(os.path.join(docs_dir, 'literature_review.md'), 'a', encoding='utf-8') as f:
    f.write(lit_additions)

matrix_additions = """SANA-SR,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0
ATD,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0
Continuous Expert Assembly,0,0,0,0,0,1,0,0,0,0,0,0,0,1,1
Token Cropr,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0
Dyna-ViT,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0
CPL,0,0,1,0,1,1,0,0,0,0,0,0,0,0,1
SDHDM,0,0,0,0,0,0,0,0,0,1,0,0,0,0,1
NanoSD,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0
Hi-Lo Prune,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0
When Token Pruning Is Worse than Random,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
DToP,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0
"""
with open(os.path.join(docs_dir, 'novelty_matrix.csv'), 'a', encoding='utf-8') as f:
    f.write(matrix_additions)

baseline_yaml = """  - name: SANA-SR
    venue: arXiv (2026)
    repository: unknown
    parameters: 344M
  - name: ATD
    venue: TPAMI
    repository: unknown
    parameters: unknown
  - name: Continuous Expert Assembly
    venue: arXiv 2026
    repository: unknown
    parameters: unknown
  - name: Token Cropr
    venue: CVPR 2025
    repository: unknown
    parameters: unknown
  - name: Dyna-ViT
    venue: CVPR 2026
    repository: unknown
    parameters: unknown
  - name: CPL
    venue: TPAMI
    repository: unknown
    parameters: unknown
  - name: SDHDM
    venue: CVPR 2026
    repository: unknown
    parameters: unknown
  - name: NanoSD
    venue: CVPR 2026
    repository: unknown
    parameters: unknown
  - name: Hi-Lo Prune
    venue: CVPR 2026
    repository: unknown
    parameters: unknown
  - name: DToP
    venue: CVPR
    repository: unknown
    parameters: unknown
"""
with open(os.path.join(docs_dir, 'baseline_registry.yaml'), 'a', encoding='utf-8') as f:
    f.write(baseline_yaml)

with open(os.path.join(docs_dir, 'research_gap.md'), 'r', encoding='utf-8') as f:
    rg = f.read()

rg = rg.replace("local variance/error proxy", "an oracle or learned restoration-risk score (measured increase in reconstruction loss when each token is bypassed)")
rg = rg.replace("selects *where* to compute.", "selects *where* to compute, and explicitly routes skipped tokens through a dense reconstruction path (similar to CoReDiT) to preserve pixel-level fidelity without visual discontinuities.")

with open(os.path.join(docs_dir, 'research_gap.md'), 'w', encoding='utf-8') as f:
    f.write(rg)

print('Docs updated.')
