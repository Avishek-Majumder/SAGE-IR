# Decision Log

- **Architecture**: U-shaped encoder-decoder.
- **Global Context**: Linear attention (Mamba is optional ablation).
- **Semantics**: Frozen DINOv3 semantic teacher.
- **Routing**: Semantic-risk-conditioned sparse expert routing.
- **Refinement**: Dual verifier for conditional one-step refinement.
