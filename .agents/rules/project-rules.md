# SAGE-IR Research Project Rules

## Current Milestone and Acceptance Criteria
- Complete Project Initialization Phase 0. No model implementation yet.

## File Ownership Map
- Data logic: `src/sage_ir/data/`
- Model backbone/experts/routing/semantic/verifier: `src/sage_ir/models/`
- Losses: `src/sage_ir/losses/`
- Metrics: `src/sage_ir/metrics/`
- Training/Evaluation engine: `src/sage_ir/engine/`

## Prohibited Actions
- DO NOT download datasets to the local repository.
- DO NOT expose API keys or Kaggle/GitHub tokens.
- DO NOT invent metrics, claim SOTA, or hallucinate evaluation results.
- DO NOT execute unreviewed destructive commands.
- DO NOT copy code without license review.

## Required Commands
- Formatting/Linting: `ruff`
- Testing: `pytest`
- Smoke test: Model smoke script before committing.

## Branch Naming Conventions
- `feat/`: New feature
- `fix/`: Bug fix
- `exp/`: Experiment
- `docs/`: Documentation
- `release/`: Release package

## Commits
- One task per branch; no mega-commits combining architecture, datasets, and paper changes.
