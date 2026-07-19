---
name: sage-ir-research
description: Implements and validates the SAGE-IR computer-vision research project.
---
# Sage Ir Research

## Rules
1. Follow the global project rules in .agents/rules/project-rules.md.
2. Do not invent metrics or claim SOTA unverified.

## Required workflow
1. Read AGENTS.md, the active milestone, relevant config, and novelty statement.
2. Propose a small implementation plan before editing files.
3. Keep reusable logic in src/sage_ir; notebooks must remain thin launchers.
4. Add or update tests with every model/data/metric change.
5. Run formatting, linting, unit tests, and a CPU smoke forward pass.
6. Never download datasets or pretrained weights to the repository.
7. Never expose API keys, Kaggle credentials, GitHub tokens, or private paths.
8. Never claim SOTA, Q1 acceptance, or superiority without completed comparable experiments.
9. Record architectural decisions in docs/decisions and experiments in docs/experiment_registry.csv.
10. Stop and report uncertainty when a requested block duplicates a recent paper or cannot be verified.
