SAGE-IR
Semantic-Aligned Gated Experts forAll-in-One Image Restoration
Full Research, Engineering, Dataset, Kaggle, Antigravity,Experiment and Q1 Submission Blueprint
Document item
Value
Status
Execution-ready planning document; model novelty remains a research hypothesis until tested
Target
A reproducible Q1-journal-quality research submission
Primary compute
Kaggle GPU notebooks; Colab as backup
Local constraint
Only 20 GB free space; no full dataset storage locally
Development environment
Google Antigravity + GitHub
Prepared date
19 July 2026
Planning horizon
28 weeks, adjusted to free-GPU quota and experimental results
Important: Q1 acceptance and state-of-the-art performance cannot be guaranteed in advance.This plan creates the conditions required to make a credible attempt.
Contents
1. Executive decision and project identity
2. Research motivation, gap and hypotheses
3. 2025-2026 literature and novelty audit
4. Scope, deliverables and non-goals
5. Proposed SAGE-IR architecture
6. Dataset selection and exact acquisition workflow
7. Storage plan for a laptop with 20 GB remaining
8. Antigravity, GitHub and Kaggle operating model
9. Repository and folder structure
10. Paste-ready PowerShell bootstrap command
11. Antigravity project setup and agent rules
12. Kaggle notebook workflow and starter commands
13. Model implementation stages
14. Training curriculum and checkpoint strategy
15. Evaluation, baselines, ablations and statistics
16. 28-week execution schedule and gates
17. Risks, pivots and failure criteria
18. Q1 paper and submission strategy
19. Final deliverables and definition of done
Appendices: configs, prompts, commands and references
1. Executive decision and project identity
Final working title: SAGE-IR: Semantic-Aligned Gated Experts for All-in-One Image Restoration.
The project will develop a compact all-in-one restoration model that improves visual quality while preserving features needed by downstream computer-vision systems. The model will combine low-level degradation reasoning, sparse expert routing, spatial-frequency processing and semantic alignment from a frozen vision foundation model. The proposed semantic teacher is DINOv3, introduced by Meta in 2025 as a self-supervised vision foundation model with strong dense visual features [R1].
The earlier expansion “Spatial-Frequency Adaptive Gated Experts” is retired. A 2025-2026 novelty audit shows that spatial-frequency adaptation, Mamba/CNN fusion, mixture-of-experts routing and frequency-aware planning are already crowded directions through AnyIR, M2Restore, FAPE-IR and related work [R2-R8]. The revised name keeps the accepted SAGE-IR identity but moves the research claim toward semantic preservation for both human and machine vision.
Project element
Decision
Core problem
Blind all-in-one restoration for noise, rain, haze, blur and low-light degradation.
Primary novelty hypothesis
Semantic-risk-conditioned sparse expert routing that preserves both perceptual quality and machine-vision features.
Secondary novelty
A dual verifier that detects residual visual degradation and semantic damage, allowing at most one additional refinement pass.
Backbone strategy
Stable CNN/local branch + efficient linear-attention global branch; Mamba is an ablation, not a mandatory dependency.
Data policy
Only publicly released research datasets and their permitted mirrors; dataset provenance and licenses recorded.
Compute strategy
Code locally; train and evaluate in Kaggle; Colab used only when Kaggle is unavailable.
Publication position
Q1-target journal paper after reproducible baselines, statistically defensible ablations and open-source release.
1.1 Success definition
Scientific success: A clearly novel method with defensible motivation, reproducible results and a measurable advantage over strong recent baselines.
Restoration success: Competitive or better PSNR/SSIM and perceptual metrics on at least four of five restoration tasks.
Machine-vision success: Improved downstream detection/segmentation performance on degraded images without damaging clean-image performance.
Efficiency success: A useful quality-versus-active-compute trade-off, reported through parameters, active parameters, MACs, latency and peak VRAM.
Reproducibility success: Clean repository, exact splits, configs, seeds, checkpoints, logs and evaluation scripts.
1.2 Non-negotiable research honesty
The project may target state-of-the-art results, but the repository, paper and presentations must never claim “state of the art” until identical-protocol experiments demonstrate it. Similarly, Q1 is a submission target rather than a promised outcome. Journal quartiles must be checked again in the submission year because rankings change.
2. Research motivation, gap and hypotheses
All-in-one image restoration has become highly competitive. Recent work covers visual degradation instructions, Mamba restoration, linear attention, progressive frequency learning, task uncertainty, degradation retrieval, test-time adaptation and diffusion priors [R2-R12]. A simple “Mamba + frequency + MoE” model is therefore unlikely to be a convincing Q1 contribution.
2.1 Proposed gap
Most all-in-one restoration systems are optimized primarily for pixel or perceptual quality. However, visually attractive restoration can alter object boundaries, small structures or semantic features that downstream detectors and segmenters rely on. Task-driven restoration research is growing, including ICCV 2025 work that uses diffusion priors for high-level tasks and UniRestore, which explores perceptual and task-oriented restoration [R13-R14]. The remaining research opportunity is a compact, task-agnostic all-in-one model that preserves generic semantic representations without requiring task labels during restoration training.
2.2 Research questions
Can frozen dense features from DINOv3 guide an all-in-one restoration network to preserve machine-relevant structures without sacrificing standard restoration metrics?
Can a sparse expert router conditioned on degradation features and semantic-risk features outperform uniform processing while activating fewer expert parameters?
Does a dual verifier improve robustness on mixed and unseen degradations through a single conditional refinement pass?
Does the model generalize across synthetic and real degradations better than prompt-only or degradation-only baselines?
Can the complete model be trained reproducibly with free Kaggle/Colab resources using staged training, mixed precision and patch sampling?
2.3 Testable hypotheses
ID
Hypothesis
Pass criterion
H1
Semantic alignment improves downstream performance.
Detection mAP and/or segmentation mIoU improves over the same backbone without semantic alignment, with no material average restoration loss.
H2
Semantic-risk routing is better than degradation-only routing.
Full router exceeds degradation-only router on downstream metrics and at least three restoration tasks.
H3
Sparse experts improve efficiency.
Top-k routing activates fewer parameters/MACs than dense experts while retaining or improving quality.
H4
Verifier improves hard cases.
Conditional refinement improves mixed/unseen degradation results more than unconditional two-pass inference at lower average compute.
H5
The model is reproducible.
Critical results reproduced across at least three seeds or supported by bootstrap confidence intervals.
3. 2025-2026 literature and novelty audit
The following papers define the closest competitive landscape. “Venue paper” means peer-reviewed conference/journal publication; “preprint” means the idea is relevant but its review status must not be overstated.
Work
Year
Status
Why it matters
DINOv3
2025
Meta technical report / official release
Dense self-supervised visual features; proposed frozen semantic teacher.
MaIR
2025
CVPR
Locality- and continuity-preserving Mamba scanning for restoration.
MambaIRv2
2025
CVPR
Attentive state-space restoration; relevant Mamba baseline.
ACL
2025
CVPR
Efficient linear attention for image restoration; preferred implementation-friendly global block.
UHD-Processor
2025
CVPR
Progressive low-to-high frequency learning for efficient UHD restoration.
Defusion
2025
CVPR
Visual-instruction-guided degradation diffusion for mixed/unknown restoration.
Complexity Experts
2025
CVPR
Expert specialization by restoration complexity; relevant routing baseline.
GenDeg
2025
CVPR
Degradation synthesis for generalizable all-in-one restoration.
Task-driven diffusion restoration
2025
ICCV
Uses generative priors to improve high-level vision after restoration.
M2Restore
2025
IEEE TIP / paper listing
Mamba-CNN fusion, CLIP-guided MoE and edge-aware gating; strongly overlaps old SAGE concept.
AnyIR
2025
Preprint
Efficient spatial-frequency degradation adaptation; strongly overlaps old SAGE concept.
Retrieve-to-Restore
2026
CVPR
Retrieval-based degradation bank for efficient all-in-one restoration.
DCTTA
2026
CVPR
Test-time adaptation through redegradation consistency and selective parameter updates.
UniLDiff
2026
CVPR
Diffusion priors with expert routing for multitask and mixed degradation.
FAPE-IR
2026
CVPR
Frequency-aware planning plus expert execution; strongly overlaps old SAGE concept.
ClearAIR
2026
AAAI
Human-visual-perception-inspired coarse-to-fine all-in-one restoration.
M2IR
2026
Preprint
Mamba-style modulation and mixture-of-experts; another overlap warning.
TPAMI all-in-one survey
2025
IEEE TPAMI
Current taxonomy and continuously maintained paper index.
3.1 Mandatory novelty gate before full development
Build a structured literature spreadsheet covering at least 40 directly related papers, including all entries above and the newest entries in the TPAMI survey repository.
For each paper, record modules, training data, degradation setting, metrics, parameter count, FLOPs, code availability and limitations.
Run exact-name and keyword searches for “semantic aligned restoration”, “semantic-risk routing”, “foundation-model feature consistency”, “task-agnostic task-driven restoration” and the final acronym.
Write a two-page novelty statement that identifies what no close method already does.
Proceed to the full model only after the novelty statement passes an advisor/reviewer-style critique. Otherwise revise the core contribution before expensive training.
Go/no-go rule: If a 2025-2026 paper already combines generic foundation-model semantic alignment, sparse degradation experts and dual verification in the same all-in-one setting, SAGE-IR must be redesigned before training.
4. Scope, deliverables and non-goals
4.1 Included restoration tasks
Task
Primary training source
Primary test source
Reason
Denoising
Synthetic noise from clean images; SIDD Medium for real-noise fine-tuning
CBSD68/Urban100 and SIDD validation
Covers synthetic and real sensor noise.
Deraining
Rain100L first; optional RealRain-1K/SynRain-13K extension
Rain100L and real-rain validation
Small initial benchmark and later real-domain test.
Dehazing
RESIDE-6K or official RESIDE OTS subset
SOTS indoor/outdoor
Standard paired dehazing protocol.
Deblurring
GoPro training split
GoPro official test split
Realistic motion blur with paired sharp targets.
Low-light enhancement
LOL-v2-real training split
LOL-v2-real test split
Real paired low/normal-light images.
4.2 Included system outputs
One compact base model and one larger research model.
Unified training, validation and test pipeline.
Downstream detection/segmentation evaluation on degraded and restored images.
Quantitative reports, qualitative figures, failure cases and compute benchmarks.
Kaggle notebooks for every reproducible stage.
Clean GitHub repository, model card, dataset registry and paper source.
4.3 Explicit non-goals for version 1
Training a diffusion foundation model from scratch.
Training DINOv3 or any other vision foundation model.
Super-resolution, inpainting, compression and video restoration in the first paper.
Claiming universal restoration for every possible corruption.
Downloading all datasets to the laptop.
Building a commercial web product before the research pipeline is stable.
5. Proposed SAGE-IR architecture
Figure 1. Working architecture. Every optional component must earn its place through ablation.
5.1 Module A - multi-scale restoration encoder
Use a U-shaped encoder-decoder with three or four scales. The default local block should be simple and stable: depthwise convolution, pointwise expansion, gated activation, residual scaling and normalization. This keeps the base model trainable on Kaggle. Do not begin with custom CUDA code.
5.2 Module B - efficient global context block
The primary global block should be a PyTorch-native linear-attention design inspired by the efficiency motivation of ACL [R5]. A MaIR/Mamba-style block is implemented only as an experimental alternative because Mamba packages and selective-scan kernels may create installation or GPU-compatibility problems in temporary notebook environments [R3-R4].
5.3 Module C - degradation and severity representation
Predict a soft degradation mixture instead of a single hard label.
Estimate severity at image and feature-pyramid levels.
Use low-level statistics such as noise energy, gradients, luminance and frequency bands only as auxiliary signals; do not make hand-crafted features the sole decision maker.
Provide learned tokens to the router at each encoder/decoder stage.
5.4 Module D - frozen DINOv3 semantic teacher
DINOv3 remains frozen. During training, dense features from the restored output are aligned with dense features from the clean target. The model may also derive a semantic-saliency/risk map from the degraded input, allowing the router to allocate more restoration capacity to object boundaries and structurally important regions. Meta reports DINOv3 as a versatile self-supervised backbone with strong dense features across segmentation, tracking and other tasks [R1].
Compute safeguard: Start with the smallest suitable DINOv3 model, low-resolution teacher inputs, no gradients and semantic loss on only a configurable fraction of batches. If this is still too slow, precompute compressed teacher targets in a separate Kaggle notebook or use DINOv2-small as the fallback.
5.5 Module E - sparse expert bank
Expert
Purpose
Suggested block
Shared expert
Always-on general restoration
Local gated convolution
Local-detail expert
Edges, textures, rain streaks and fine noise
Depthwise convolution + local attention
Global-context expert
Haze, motion blur and long-range structure
Linear attention or Mamba ablation
Frequency expert
Lost high frequencies, periodic/compression-like artifacts
Wavelet or FFT modulation
Illumination/color expert
Low-light, color cast and smooth illumination
Low-frequency/color-space modulation
The router activates the shared expert plus one or two specialized experts. Load-balancing and sparsity losses prevent collapse into a single expert.
5.6 Module F - dual verifier and one-step refinement
The verifier estimates two quantities: residual degradation risk and semantic damage risk. If both are below thresholds, inference stops. Otherwise, the output is passed through one lightweight refinement step with updated routing. The second pass is capped at one to prevent uncontrolled compute and hallucination. The verifier must be calibrated and evaluated as a failure detector, not treated as a decorative confidence score.
5.7 Loss design
Loss
Purpose
Initial weight rule
L1/Charbonnier
Pixel fidelity
Primary loss; weight 1.0
SSIM or MS-SSIM
Structural fidelity
Small auxiliary weight
LPIPS/perceptual
Perceptual similarity
Enable after stable pixel training
Frequency loss
Match low/high frequency spectra
Moderate weight; ablate FFT vs wavelet
DINO semantic loss
Preserve dense semantic features
Warm up gradually after baseline convergence
Router balance/sparsity
Prevent expert collapse and control compute
Small regularizer, monitored every epoch
Verifier calibration/ranking
Predict when refinement helps
Train after restoration backbone has usable checkpoints
6. Dataset selection and exact acquisition workflow
Storage rule: Do not download full datasets to the laptop. Add them directly to Kaggle notebooks as input datasets or download them inside Kaggle. Keep only code, tiny smoke-test samples and final lightweight artifacts locally.
6.1 Dataset registry
Dataset
Role
Known scale
Cloud acquisition
When attached
DIV2K HR
Clean-image source for synthetic degradations and smoke subsets
800 train, 100 val, 100 test; HR train archive about 3.29 GB
Kaggle attach: soumikrakshit/div2k-high-resolution-images; original ETH page
Phase 1 onward
SIDD Small/Medium
Real smartphone denoising
160 or 320 pairs; mirror size varies
Official SIDD page or Kaggle mirror rajat95gupta/smartphone-image-denoising-dataset
Real-noise fine-tune and test
GoPro Deblur
Motion deblurring
2,103 train + 1,111 test; HF mirror 6.49 GB
Kaggle attach: rahulbhalley/gopro-deblur or HF mirror
Phase 3
RESIDE-6K / RESIDE
Dehazing
RESIDE-6K: 6,000 training images; mirror size varies
Kaggle attach: kmljts/reside-6k; original RESIDE site for provenance
Phase 2
Rain100L
Deraining baseline
200 train + 100 test
Kaggle attach: bshaurya/rain-dataset or adeshpal/rain-100l
Phase 2
LOL-v2-real
Low-light enhancement
689 train + 100 test; HF mirror 588 MB
Kaggle attach: tanhyml/lol-v2-dataset or HF okhater/lolv2-real
Phase 3
CBSD68 + Urban100
Denoising tests
Small benchmark sets
Use AirNet/PromptIR preparation links and record checksums
Evaluation
COCO val2017
Optional downstream detection/instance segmentation evaluation
Validation subset only
Official COCO download or Kaggle input
Phase 6 only
ADE20K validation
Optional semantic-segmentation evaluation
Validation subset only
Official MIT dataset or approved mirror
Phase 6 only
6.2 Why the project begins with a three-task protocol
AirNet and PromptIR use a widely recognized three-task protocol covering denoising, deraining and dehazing [R15-R16]. Reproducing this protocol first creates a fast comparison point and catches pipeline bugs before GoPro and LOL-v2 increase data and training time. The Q1-target model then expands to five tasks by adding deblurring and low-light enhancement.
6.3 Exact Kaggle acquisition steps
Create a Kaggle notebook named 00-data-audit-sage-ir.
Open the notebook settings and enable Internet only while installing packages or accessing official sources.
Click Add Input. Search each Kaggle dataset slug from the registry and attach only the datasets required for the current phase.
Confirm the resulting directory names by running the path-inspection cell below. Never hardcode an assumed folder name before inspecting it.
Run the dataset audit script to count files, identify paired input/target naming, detect corrupt images, record image dimensions and produce checksums for split files.
Write the confirmed paths and dataset version URLs to configs/data/dataset_registry.yaml.
Keep /kaggle/input read-only. Write temporary files, checkpoints and reports only to /kaggle/working.
Save a Kaggle notebook version after a successful audit so the output manifest remains reproducible.
from pathlib import PathINPUT_ROOT = Path('/kaggle/input')for dataset_dir in sorted(INPUT_ROOT.iterdir()):    print(f'\nDATASET: {dataset_dir.name}')    files = [p for p in dataset_dir.rglob('*') if p.is_file()]    print('files:', len(files))    for p in files[:10]:        print('  ', p.relative_to(dataset_dir))
6.4 Local download policy
Item
Allowed locally?
Maximum guidance
Full training datasets
No
0 GB locally; use Kaggle input.
Smoke-test images
Yes
100-200 MB total, committed only if licensing permits; otherwise downloaded by script.
Model checkpoints
Only selected best checkpoint
Prefer less than 500 MB locally; archive older checkpoints in Kaggle outputs.
Experiment logs/CSVs
Yes
Normally below 500 MB.
Plots and paper figures
Yes
Keep optimized PNG/PDF/SVG files.
Python environment
Lightweight local dev only
Avoid a second full CUDA environment; use Kaggle for GPU dependencies.
6.5 Split and leakage rules
Use official test splits exactly where provided.
Create validation splits by scene or sequence, not by random crops from the same scene.
Generate synthetic degradations only after assigning clean images to train/validation/test groups.
Do not use test images for teacher-feature statistics, router threshold tuning or qualitative cherry-picking.
Persist every split as a CSV with path, task, scene ID, source dataset, seed and checksum.
Never re-upload a dataset publicly unless its license explicitly permits redistribution; cite the original creators even when a mirror is used.
7. Storage plan for a laptop with 20 GB remaining
Local component
Budget
Action
Git repository and documents
< 1 GB
Keep data, checkpoints, cache and notebook outputs ignored.
Lightweight dev environment
2-4 GB
Install formatting/testing tools locally; avoid local CUDA/PyTorch unless already installed.
Smoke dataset
< 0.2 GB
Use tiny samples only.
Best checkpoint and figures
< 1 GB
Keep only current release candidate locally.
Safety buffer
At least 10 GB
Do not allow experiments to reduce free space below this buffer.
Remaining contingency
Approximately 4-6 GB
Used for Git history, temporary exports and document tools.
7.1 What must never be stored in Git
Raw or processed datasets
Model checkpoints and optimizer states
Kaggle API tokens, GitHub tokens or secret files
Experiment caches and TensorBoard/W&B offline runs
Generated patch directories
Large notebook outputs
7.2 Disk-cleaning routine
# Run from PowerShell inside the repository after reviewing paths.git clean -ndX                 # Preview ignored files only# git clean -fdX               # Delete ignored files only after previewGet-ChildItem -Recurse -File |  Sort-Object Length -Descending |  Select-Object -First 25 FullName, @{Name='MB';Expression={[math]::Round($_.Length/1MB,1)}}
8. Antigravity, GitHub and Kaggle operating model
System
Responsibility
Rule
Antigravity
Planning, code generation, refactoring, tests, documentation and Git operations
Works only inside the repository project; every change must be reviewed and tested.
GitHub
Source of truth for code, configs, issues, milestones and releases
No datasets or secrets. Main branch stays releasable.
Kaggle
GPU training, dataset access, evaluation and checkpoint outputs
One notebook per reproducible stage; save versions with configs and commit SHA.
Colab
Backup GPU environment and occasional compatibility test
Do not create a separate uncontrolled codebase. Clone the same Git commit.
Weights & Biases or CSV logs
Experiment tracking
Use one canonical run ID and export final tables to repository reports.
Overleaf/LaTeX
Paper writing
Figures and tables generated from scripts, not manually copied numbers.
8.1 Golden workflow
Create or modify code in Antigravity on a feature branch.
Run local static checks and lightweight unit tests.
Push the branch to GitHub.
Open the matching Kaggle notebook and clone or update to the exact commit SHA.
Attach only the datasets required by that notebook.
Run smoke test, then full training/evaluation.
Save the Kaggle version and export metrics/checkpoints.
Copy only small reports and selected artifacts into the repository.
Review results, merge the branch, tag the milestone and update the research log.
9. Repository and folder structure
sage-ir/├── .agents/│   └── skills/│       └── sage-ir-research/│           ├── SKILL.md│           ├── resources/│           └── scripts/├── .github/│   ├── ISSUE_TEMPLATE/│   ├── pull_request_template.md│   └── workflows/ci.yml├── configs/│   ├── data/│   ├── model/│   ├── train/│   └── eval/├── docs/│   ├── project_plan.md│   ├── literature_matrix.csv│   ├── novelty_statement.md│   ├── dataset_registry.yaml│   ├── experiment_registry.csv│   └── decisions/├── notebooks/│   ├── kaggle/│   │   ├── 00_data_audit.ipynb│   │   ├── 01_smoke_test.ipynb│   │   ├── 02_baseline_3task.ipynb│   │   ├── 03_sage_core.ipynb│   │   ├── 04_semantic_alignment.ipynb│   │   ├── 05_five_task_train.ipynb│   │   ├── 06_ablation.ipynb│   │   ├── 07_downstream_eval.ipynb│   │   └── 08_export_release.ipynb│   └── colab/├── scripts/│   ├── audit_data.py│   ├── prepare_splits.py│   ├── train.py│   ├── evaluate.py│   ├── benchmark_compute.py│   ├── export_onnx.py│   └── make_paper_tables.py├── src/sage_ir/│   ├── data/│   ├── models/│   │   ├── backbone/│   │   ├── experts/│   │   ├── routing/│   │   ├── semantic/│   │   ├── verifier/│   │   └── sage_ir.py│   ├── losses/│   ├── metrics/│   ├── engine/│   ├── deployment/│   └── utils/├── tests/│   ├── unit/│   ├── integration/│   └── smoke/├── experiments/│   ├── README.md│   └── templates/├── reports/│   ├── metrics/│   ├── figures/│   ├── ablations/│   └── failures/├── paper/│   ├── main.tex│   ├── sections/│   ├── figures/│   └── tables/├── demo/├── assets/├── pyproject.toml├── requirements-kaggle.txt├── requirements-dev.txt├── README.md├── LICENSE├── CITATION.cff├── CONTRIBUTING.md├── AGENTS.md└── .gitignore
9.1 Repository rules
All executable research code lives under src/sage_ir; notebooks call scripts and package functions rather than containing hidden model logic.
Every experiment has a config file, commit SHA, seed, dataset version, output folder and registry row.
No metric is manually typed into the paper. Tables are generated from report CSV/JSON files.
Every new module needs a shape/unit test and one small forward/backward smoke test.
No file over 20 MB is committed without an explicit reason; Git LFS is reserved for release assets, not routine checkpoints.
10. Paste-ready PowerShell bootstrap command
Run the following in Windows PowerShell from the parent folder where the repository should be created. The script creates the Antigravity workspace skill location defined by Google documentation, the complete research structure and starter files [R17-R19].
$ErrorActionPreference = "Stop"$root = "sage-ir"$dirs = @(  ".agents/skills/sage-ir-research/resources",  ".agents/skills/sage-ir-research/scripts",  ".github/ISSUE_TEMPLATE", ".github/workflows",  "configs/data", "configs/model", "configs/train", "configs/eval",  "docs/decisions",  "notebooks/kaggle", "notebooks/colab",  "scripts",  "src/sage_ir/data", "src/sage_ir/models/backbone",  "src/sage_ir/models/experts", "src/sage_ir/models/routing",  "src/sage_ir/models/semantic", "src/sage_ir/models/verifier",  "src/sage_ir/losses", "src/sage_ir/metrics", "src/sage_ir/engine",  "src/sage_ir/deployment", "src/sage_ir/utils",  "tests/unit", "tests/integration", "tests/smoke",  "experiments/templates", "reports/metrics", "reports/figures",  "reports/ablations", "reports/failures",  "paper/sections", "paper/figures", "paper/tables",  "demo", "assets", "local_samples")New-Item -ItemType Directory -Force -Path $root | Out-Nullforeach ($dir in $dirs) {  New-Item -ItemType Directory -Force -Path (Join-Path $root $dir) | Out-Null}$files = @(  "README.md", "LICENSE", "CITATION.cff", "CONTRIBUTING.md", "AGENTS.md",  ".gitignore", "pyproject.toml", "requirements-dev.txt",  "requirements-kaggle.txt", ".github/pull_request_template.md",  ".github/workflows/ci.yml",  ".agents/skills/sage-ir-research/SKILL.md",  "docs/project_plan.md", "docs/novelty_statement.md",  "docs/literature_matrix.csv", "docs/dataset_registry.yaml",  "docs/experiment_registry.csv", "experiments/README.md",  "src/sage_ir/__init__.py", "src/sage_ir/models/sage_ir.py",  "scripts/audit_data.py", "scripts/prepare_splits.py",  "scripts/train.py", "scripts/evaluate.py",  "scripts/benchmark_compute.py", "scripts/make_paper_tables.py")foreach ($file in $files) {  $path = Join-Path $root $file  if (-not (Test-Path $path)) { New-Item -ItemType File -Path $path | Out-Null }}Set-Content -Path (Join-Path $root ".gitignore") -Value @"# Data and large artifactsdata/local_samples/*!local_samples/README.mdcheckpoints/weights/*.ckpt*.pth*.pt*.onnx*.engine# Experiments and cacheswandb/mlruns/.cache/__pycache__/.pytest_cache/.ruff_cache/.ipynb_checkpoints/outputs/artifacts/# Secrets.env.kaggle/kaggle.json*.token# Environments and OS.venv/venv/.DS_StoreThumbs.db"@Set-Content -Path (Join-Path $root "local_samples/README.md") -Value "Tiny smoke-test samples only. Never place full datasets here."Set-Content -Path (Join-Path $root "src/sage_ir/__init__.py") -Value '__version__ = "0.1.0"'Set-Location $rootgit initgit branch -M maingit add .git commit -m "chore: initialize SAGE-IR research repository"Write-Host "Repository created at: $((Get-Location).Path)"Write-Host "Next: open this folder as a Project in Google Antigravity."
10.1 After the script finishes
Create an empty GitHub repository named sage-ir.
Add the remote: git remote add origin <your-repository-url>.
Push: git push -u origin main.
Open Google Antigravity, create a New Project and add the local sage-ir folder.
Enable planning mode for complex milestones and inspect permissions before allowing commands.
Fill AGENTS.md and the workspace skill before asking Antigravity to implement the model.
11. Antigravity project setup and agent rules
Google documents that Antigravity Projects define the folders and repositories an agent can access. Workspace-specific skills are stored under .agents/skills/<skill-folder>/ and require a SKILL.md file [R17-R18].
11.1 Project creation
Open Antigravity and click the folder-plus icon.
Choose New Project, then Add Folder.
Select the local sage-ir repository only. Do not add the entire Downloads or user-profile directory.
Create the project and keep non-workspace file access disabled.
Use /planning before every multi-file milestone.
Use /permissions to review command/file access.
Use /skills to confirm the sage-ir-research workspace skill is loaded.
Use /tasks to inspect long-running command logs.
11.2 Paste into .agents/skills/sage-ir-research/SKILL.md
---name: sage-ir-researchdescription: Implements and validates the SAGE-IR computer-vision research project with reproducible PyTorch, Kaggle, dataset, experiment, and paper conventions.---# SAGE-IR Research Skill## Required workflow1. Read AGENTS.md, the active milestone, relevant config, and novelty statement.2. Propose a small implementation plan before editing files.3. Keep reusable logic in src/sage_ir; notebooks must remain thin launchers.4. Add or update tests with every model/data/metric change.5. Run formatting, linting, unit tests, and a CPU smoke forward pass.6. Never download datasets or pretrained weights to the repository.7. Never expose API keys, Kaggle credentials, GitHub tokens, or private paths.8. Never claim SOTA, Q1 acceptance, or superiority without completed comparable experiments.9. Record architectural decisions in docs/decisions and experiments in docs/experiment_registry.csv.10. Stop and report uncertainty when a requested block duplicates a recent paper or cannot be verified.## Coding conventions- Python 3.10+ with type hints.- PyTorch modules must document tensor shapes.- Config-driven training; no hidden notebook hyperparameters.- Deterministic seeds where supported.- AMP, gradient accumulation, resume-safe checkpoints, and clear error messages.- Metrics and paper tables must be generated by scripts.## Completion checklist- Tests pass.- Smoke training completes.- Config and README are updated.- No large files or secrets are staged.- Git diff is reviewed before commit.
11.3 AGENTS.md rules
Current milestone and acceptance criteria.
File ownership map: where data/model/loss/metric/training code belongs.
Prohibited actions: local dataset downloads, secret exposure, unreviewed destructive commands, invented metrics and copying code without license review.
Required commands: ruff, pytest and the model smoke script.
Branch naming: feat/, fix/, exp/, docs/ and release/.
One task per branch; no mega-commit combining architecture, datasets and paper changes.
11.4 Example Antigravity task prompt
Use the sage-ir-research skill.Milestone: implement the base local restoration block only.Read AGENTS.md and configs/model/sage_tiny.yaml first.Create typed PyTorch code under src/sage_ir/models/backbone/local_block.py.Document input/output tensor shapes.Add unit tests for shape preservation, gradient flow, odd image sizes, and AMP compatibility.Do not implement routing, DINOv3, Mamba, training loops, or dataset code in this task.Run the required checks and summarize changed files and unresolved risks.
12. Kaggle notebook workflow and starter commands
Main principle: Kaggle executes the repository; Kaggle notebooks do not become the repository. All important logic must remain importable from src/sage_ir.
12.1 Notebook responsibilities
Notebook
Purpose
Required output
00_data_audit
Inspect attached inputs and produce registry/split manifests
dataset_report.json, split CSVs, sample grid
01_smoke_test
Install package and run one tiny batch
smoke log, tensor shapes, memory report
02_baseline_3task
Reproduce standard denoise/rain/haze baseline
checkpoint, metrics JSON, config snapshot
03_sage_core
Train base backbone + router without semantic teacher
checkpoint and ablation-ready baseline
04_semantic_alignment
Add frozen DINOv3 losses and semantic-risk map
semantic ablation metrics
05_five_task_train
Add GoPro and LOL-v2; train final candidate
best and last checkpoint
06_ablation
Automated component experiments
single consolidated ablation CSV
07_downstream_eval
Detection/segmentation tests and failure analysis
mAP/mIoU tables and plots
08_export_release
Compute benchmark, ONNX export and release package
model card, release checkpoint, figures
12.2 Standard first cells for every Kaggle notebook
# Cell 1 - environment informationimport os, sys, subprocess, platformprint(platform.platform())print(sys.version)subprocess.run(['nvidia-smi'], check=False)print('KAGGLE INPUT:', os.listdir('/kaggle/input')[:20])# Cell 2 - clone exact codeREPO_URL = 'https://github.com/<USERNAME>/sage-ir.git'COMMIT = '<EXACT_COMMIT_SHA>'!git clone --quiet {REPO_URL} /kaggle/working/sage-ir%cd /kaggle/working/sage-ir!git checkout {COMMIT}# Cell 3 - install package and only missing dependencies!pip install -q -e .!pip freeze > /kaggle/working/environment-freeze.txt# Cell 4 - verify package and pathsfrom sage_ir.utils.seed import seed_everythingseed_everything(42)!python scripts/audit_data.py --config configs/data/<phase>.yaml --quick!python -m pytest tests/smoke -q
12.3 Training command pattern
!python scripts/train.py \  --config configs/train/stage_02_baseline_3task.yaml \  --data-root /kaggle/input \  --output /kaggle/working/runs/stage_02 \  --seed 42 \  --amp \  --resume auto
12.4 Resume and checkpoint rules
Save last.ckpt regularly and best_<metric>.ckpt only when validation improves.
Keep optimizer state only in last.ckpt; release checkpoints contain model weights and metadata only.
Every checkpoint stores Git commit SHA, config text, dataset registry hash, epoch/step and metric summary.
At the end of a Kaggle session, Save Version. Do not rely on an uncommitted interactive state.
Download only the best release candidate and small reports to the laptop.
12.5 Colab fallback
Use the same Git commit and configs. Mount Google Drive only for checkpoints if necessary. Do not create Colab-only code. Record the hardware and package environment because Colab resources and limits are dynamic.
13. Model implementation stages
Milestone
Build
Work
Exit criterion
M0
Infrastructure
Config loader, logging, seed, checkpoint, metrics, CI and smoke data.
All tests pass; one-batch train/eval works on CPU and Kaggle GPU.
M1
Base restoration model
U-Net style local blocks; no experts or semantics.
Matches expected tensor shapes and learns on one task.
M2
Three-task baseline
Balanced denoise/rain/haze loader and conventional task conditioning.
Reproduces a credible baseline within documented tolerance.
M3
Efficient global block
Add linear attention; implement Mamba only as optional ablation.
Improves at least one metric or efficiency without destabilizing training.
M4
Sparse experts
Shared + specialized experts, top-k router, balance loss.
No expert collapse; active-compute statistics are correct.
M5
Semantic alignment
Frozen DINOv3 target features and semantic-risk conditioning.
Downstream metrics improve over M4 on validation.
M6
Dual verifier
Residual-risk and semantic-risk prediction; conditional second pass.
Verifier AUROC/calibration and compute benefit are demonstrated.
M7
Five-task model
Add GoPro and LOL-v2 with balanced curriculum.
Stable joint training and task-balanced validation.
M8
Release candidate
Ablations, statistics, export and clean evaluation.
All paper numbers regenerated from scripts.
13.1 Implementation order inside the model
Implement image-to-image baseline before adding any routing.
Add one global-context block and prove that it trains.
Add dense experts first, then turn on sparse top-k routing.
Log expert usage by task, severity, layer and image region.
Add DINOv3 semantic loss only after the non-semantic model converges.
Add semantic-risk inputs to the router after semantic loss has shown value.
Train the verifier last using stored model outputs and hard examples.
Only then test one-step refinement and export.
14. Training curriculum and checkpoint strategy
Stage
Data
Crop/batch starting point
Training objective
Notes
T0 smoke
Tiny samples from each task
64-128 px; batch 1-2
Catch shape/path/NaN errors
Minutes, not hours.
T1 single-task sanity
One dataset at a time
128 px; batch 4-8 + accumulation
Verify each task can learn
Use AMP.
T2 three-task baseline
Noise + Rain100L + RESIDE
128 then 192 px
Stable multi-task restoration
Balanced task sampler.
T3 core SAGE
Same three tasks
192-256 px
Experts + routing
No DINO teacher yet.
T4 semantic warm-up
Same three tasks
192-224 px
Add semantic loss gradually
Teacher on subset of batches.
T5 five-task joint
Add GoPro + LOL-v2
192-256 px
Full all-in-one model
Task curriculum and gradient balancing.
T6 verifier
Hard validation outputs
Patch and full-image features
Calibrated failure prediction
Backbone frozen initially.
T7 final fine-tune
All training tasks
256 px; full-image validation
Final joint objective
Low learning rate.
14.1 Starting hyperparameter policy
Optimizer: AdamW as the initial default.
Learning rate: begin around 2e-4 for the restoration network and lower for router/verifier additions; confirm through short sweeps.
Schedule: cosine decay with warm-up or a stable step schedule; use one method consistently for comparisons.
Precision: automatic mixed precision.
Batching: use gradient accumulation instead of reducing crop size below the method’s needs.
Gradient clipping: enable if Mamba/attention or routing causes spikes.
Seeds: 42 for development; 3 seeds for critical final comparisons.
Early stopping: based on a balanced validation score, not one favorable task.
14.2 Balanced task sampling
Do not let GoPro or synthetic clean-image data dominate because they contain more possible crops. Start with equal probability per task, then test uncertainty- or difficulty-aware sampling as an ablation. Store per-task gradient and validation trends to detect negative transfer.
14.3 Mixed and unseen degradation generation
Create synthetic combinations from clean validation images using degradation operators with recorded parameters.
Keep the order of operations in metadata even though order-aware planning is not the main novelty.
Hold out specific parameter ranges and combinations from training.
Examples: low-light + noise, blur + JPEG, haze + rain, blur + low-light + noise.
Use these sets for robustness testing, not to replace real paired datasets.
15. Evaluation, baselines, ablations and statistics
15.1 Baseline families
Family
Methods to include
How to compare
Classic strong restoration
NAFNet, Restormer
Retrain or use official checkpoints under matched datasets.
All-in-one prompting/representation
AirNet, PromptIR, Perceive-IR
Use official protocol and available code.
Recent efficient adaptation
AnyIR, Complexity Experts
Run official code/checkpoints where available.
State-space/attention
MaIR, MambaIRv2, ACL
Compare backbone quality and compute; not all need full five-task retraining.
Recent 2026 methods
Retrieve-to-Restore, DCTTA, UniLDiff, FAPE-IR
Use published/official code when available; clearly distinguish direct reruns from reported numbers.
Task-driven semantic methods
ICCV 2025 task-driven diffusion, UniRestore
Compare downstream preservation and computational cost.
15.2 Restoration and efficiency metrics
Category
Metrics
Full-reference quality
PSNR, SSIM; task-standard crop/color conventions must be documented.
Perceptual quality
LPIPS and optionally DISTS.
No-reference/real images
MUSIQ or CLIP-IQA plus qualitative blinded review; never use no-reference metrics alone.
Machine vision
COCO detection/instance-segmentation mAP; ADE20K segmentation mIoU if included.
Semantic preservation
DINOv3 feature cosine distance and boundary/feature consistency.
Efficiency
Parameters, active parameters, MACs/FLOPs, peak VRAM, latency, throughput and average number of passes.
Verifier quality
AUROC/AUPRC for failure detection, ECE or reliability plots, refinement precision.
Robustness
Seen, unseen severity, unseen combination, real-domain and clean-image preservation.
15.3 Required ablation matrix
ID
Variant
Question answered
A0
Base local U-Net
Reference
A1
A0 + linear attention
Global context value
A2
A1 + dense experts
Expert capacity
A3
A2 + sparse top-k routing
Sparse routing
A4
A3 + frequency expert
Frequency branch
A5
A4 + DINO semantic loss
Semantic target alignment
A6
A5 + semantic-risk router input
Risk-conditioned routing
A7
A6 + verifier, no refinement
Failure prediction
A8
A7 + conditional one-pass refinement
Final method
A9
A8 with Mamba replacing linear attention
Backbone comparison
A10
A8 without load-balance loss
Expert-collapse test
A11
A8 top-1 vs top-2 experts
Compute-quality trade-off
15.4 Statistical and reporting rules
Use identical data, crops, augmentations and training budgets for architecture ablations.
Report mean and standard deviation over three seeds for the most important comparisons where compute permits.
Use image-level bootstrap confidence intervals for final test metrics.
Report all five tasks, including regressions; do not average away a failed task.
Publish failure cases and clean-image overprocessing tests.
Separate numbers rerun by this project from numbers copied from papers.
Record exact inference resolution and tiling/overlap policy.
16. 28-week execution schedule and gates
Weeks
Focus
Actions
Exit gate
1-2
Novelty and setup
40-paper literature matrix; final novelty statement; repo and Antigravity skill.
Gate N: novelty approved.
3-4
Data audit
Attach datasets in Kaggle; registry, checksums, splits and sample visualizations.
Gate D: no leakage/path ambiguity.
5-6
Infrastructure and base model
Training engine, metrics, checkpoints, local block and smoke tests.
Gate B0: reliable one-task learning.
7-8
Three-task baseline
Denoise, derain, dehaze baseline; compare with AirNet/PromptIR protocol.
Gate B1: credible reproduction.
9-10
Global block
Linear attention and optional Mamba compatibility experiment.
Choose primary backbone.
11-13
Expert bank and router
Shared/specialized experts, top-k routing, load balance, active compute.
Gate R: no expert collapse.
14-16
Semantic alignment
DINOv3 teacher, semantic loss, saliency/risk representation.
Gate S: downstream validation benefit.
17-18
Five-task expansion
GoPro and LOL-v2 loaders, curriculum and joint training.
Gate F: stable five-task model.
19-20
Verifier and refinement
Train/calibrate verifier and conditional second pass.
Gate V: verifier improves hard cases.
21-23
Main experiments
Baselines, ablations, three seeds/bootstraps and robustness sets.
Gate E: paper claim supported.
24-25
Downstream and efficiency
COCO/ADE tests, latency, VRAM, active parameters and export.
Gate M: machine/compute evidence.
26
Failure analysis
Clean-input behavior, unseen combinations, qualitative and error taxonomy.
No hidden critical failure.
27
Paper draft
Introduction through experiments, figures, tables and supplementary material.
Internal reviewer pass.
28
Release and submission package
Clean code, model card, data instructions, reproducibility audit and journal selection.
Submission-ready package.
16.1 Weekly working rhythm
Day/block
Action
Research block
Read 2-3 papers and update literature/decision log.
Engineering block
One small Antigravity task on a feature branch.
Verification block
Run tests and one short Kaggle experiment.
Main compute block
Launch one planned full run; do not run unregistered experiments.
Analysis block
Update registry, plots, failures and next decision.
Weekly review
Compare progress against gate; stop low-value branches.
17. Risks, pivots and failure criteria
Risk
Signal
Response
Novelty overlap
A new paper matches the proposed method.
Immediate literature update; freeze coding and revise claim/module.
Free GPU quota insufficient
Five-task training cannot complete.
Use smaller model, staged training, resumable runs and fewer but pre-registered sweeps; seek institutional compute if required.
Mamba installation failure
Custom selective scan fails in Kaggle.
Use linear attention as primary; keep Mamba as optional ablation.
Semantic loss hurts restoration
PSNR/SSIM falls without downstream gain.
Reduce/warm up semantic loss, apply it to selected scales/regions, or remove it.
Expert collapse
Router sends nearly all tokens to one expert.
Increase balancing loss, router temperature, capacity constraints or expert dropout.
Negative task transfer
One or two tasks regress badly.
Task-balanced sampler, uncertainty weighting, adapters or partial expert specialization.
Verifier is uncalibrated
Confidence does not predict failures.
Train on held-out hard examples; use calibration; remove refinement if unreliable.
Dataset leakage
Scene overlap or synthetic crop leakage discovered.
Invalidate affected runs, repair splits and rerun.
Cannot beat recent methods
No advantage after controlled attempts.
Reframe contribution toward semantic preservation/efficiency if evidence is strong; otherwise pivot before paper writing.
17.1 Stop criteria
After three controlled runs, semantic alignment produces no downstream improvement and consistently reduces restoration quality.
Sparse routing gives no measurable compute benefit or collapses despite documented fixes.
The final contribution is indistinguishable from a recent peer-reviewed method.
The model cannot be reproduced from a clean Kaggle notebook and exact commit.
Dataset licensing or provenance cannot be resolved.
18. Q1 paper and submission strategy
18.1 Paper contribution structure
A task-agnostic semantic-alignment objective for all-in-one restoration using a frozen dense vision foundation model.
A semantic-risk-conditioned sparse expert router that allocates restoration capacity according to both degradation and machine-relevant structure.
A calibrated dual verifier that selectively performs one additional refinement pass.
A comprehensive human-quality, machine-vision, robustness and active-compute evaluation across five restoration tasks.
These are planned contributions, not final claims. Any contribution that fails ablation must be removed from the paper rather than defended through wording.
18.2 Candidate journals
Candidate
Best fit when
Submission note
IEEE Transactions on Image Processing
Algorithmic image-restoration novelty and strong standard benchmarks dominate.
Very demanding; prioritize precise protocol and broad restoration results.
Pattern Recognition
Semantic preservation, recognition impact and generalization are central.
Strong fit if downstream CV evidence is substantial.
IEEE Transactions on Multimedia
Perceptual and machine-oriented visual processing are balanced.
Good fit for joint human/machine evaluation.
IEEE TCSVT
Efficiency, deployment and image/video processing systems are emphasized.
Good alternative if compute/implementation is a major contribution.
International Journal of Computer Vision
Contribution becomes broad, deep and conceptually general.
Most ambitious; only target if results and analysis are exceptional.
Quartile verification: Before submission, verify the journal’s current JCR/Scopus quartile and scope. Do not rely on a historical Q1 label.
18.3 Q1 readiness checklist
☐ Novelty statement survives comparison against all directly related 2025-2026 work.
☐ At least two strong recent baselines are rerun under identical conditions.
☐ Five-task results include mixed/unseen and clean-input behavior.
☐ Critical modules have controlled ablations and statistical support.
☐ Downstream task improvement is not achieved by hallucinating or oversharpening structures.
☐ Compute claims use measured active compute and latency, not parameter count alone.
☐ Repository reproduces tables from configs and released checkpoints.
☐ Limitations and failure modes are explicit.
☐ All datasets and pretrained models are cited with license/provenance notes.
☐ Paper figures are readable, consistent and generated from final data.
19. Final deliverables and definition of done
Deliverable
Definition of done
Research blueprint
This plan plus updated novelty statement and decision records.
Dataset package
Registry, provenance, license notes, audit report and deterministic split files; no redistributed data unless permitted.
Software
Installable package, configs, scripts, tests, CI and documented Kaggle notebooks.
Models
Base, ablation and final release checkpoints with model cards.
Results
Raw metrics, compute profiles, statistical summaries, failures and reproducible paper tables.
Paper
Journal-formatted manuscript, supplementary material and response-ready evidence.
Release
Tagged GitHub version, CITATION.cff, license, environment freeze and clear reproduction instructions.
19.1 Immediate next actions - first 72 hours
Run the PowerShell bootstrap script and create the GitHub repository.
Open the repository as an Antigravity Project and add the workspace skill.
Create GitHub issues for Weeks 1-4 only.
Populate the literature matrix with the 18 core works in Section 3.
Write the first novelty statement comparing revised SAGE-IR against M2Restore, AnyIR, FAPE-IR, task-driven diffusion and UniRestore.
Create Kaggle notebook 00_data_audit and attach only DIV2K, Rain100L and RESIDE-6K.
Run the input-path audit; do not start model training before the dataset registry and split rules are committed.
Appendix A. Recommended starter files
A.1 Minimal pyproject.toml direction
[build-system]requires = ["setuptools>=68", "wheel"]build-backend = "setuptools.build_meta"[project]name = "sage-ir"version = "0.1.0"description = "Semantic-Aligned Gated Experts for All-in-One Image Restoration"requires-python = ">=3.10"dependencies = [  "torch",  "torchvision",  "numpy",  "opencv-python-headless",  "Pillow",  "PyYAML",  "tqdm",  "scikit-image",  "einops",][project.optional-dependencies]dev = ["pytest", "pytest-cov", "ruff", "mypy"][tool.ruff]line-length = 100[tool.pytest.ini_options]testpaths = ["tests"]
Do not pin a fragile CUDA/PyTorch build in the first commit. Record the exact Kaggle environment with pip freeze, then lock a tested environment after the first reproducible GPU run.
A.2 Dataset registry example
datasets:  div2k:    source: "ETH DIV2K / Kaggle mirror"    kaggle_slug: "soumikrakshit/div2k-high-resolution-images"    role: [clean_base, synthetic_degradation]    local_download: false  rain100:    kaggle_slug: "bshaurya/rain-dataset"    role: [derain_train, derain_test]    local_download: false  reside6k:    kaggle_slug: "kmljts/reside-6k"    role: [dehaze_train, dehaze_test]    local_download: falsesplit:  seed: 42  strategy: "official_or_scene_holdout"  manifest_hash: "TO_BE_GENERATED
A.3 Experiment registry columns
run_id, date, git_sha, config, seed, kaggle_notebook_version,dataset_registry_hash, tasks, model_variant, active_experts,train_steps, best_checkpoint, psnr_by_task, ssim_by_task,lpips_by_task, downstream_map, downstream_miou, params,active_params, macs, latency_ms, peak_vram_mb, status, notes
Appendix B. Useful commands
B.1 Git workflow
git checkout maingit pullgit checkout -b feat/base-restoration-block# Work through Antigravity, then reviewgit statusgit diffpython -m ruff check .python -m pytest -qgit add .git commit -m "feat: add tested local restoration block"git push -u origin feat/base-restoration-block
B.2 Official Kaggle CLI - optional, not for full local data
The official Kaggle CLI can list and download datasets and notebook outputs [R20]. Use it for small files or saved outputs, not to fill the laptop with full training data.
pip install kagglekaggle datasets list -s "LOL v2"kaggle datasets files -d tanhyml/lol-v2-dataset# Example only: download a dataset inside a cloud environmentkaggle datasets download -d tanhyml/lol-v2-dataset -p /kaggle/working/downloads
B.3 Kaggle output packaging
# Create a small release archive; exclude optimizer-heavy last checkpoint.cd /kaggle/working/sage-irpython scripts/evaluate.py --config configs/eval/final.yaml --checkpoint /kaggle/working/runs/final/best.ckptpython scripts/make_paper_tables.py --input /kaggle/working/runs --output reportszip -r /kaggle/working/sage-ir-release.zip reports configs environment-freeze.txt
References and verified web sources
[R1] Meta AI, DINOv3 official research page and technical report (2025). Source
[R2] IEEE TPAMI 2025, A Survey on All-in-One Image Restoration; maintained paper index. Source
[R3] Li et al., MaIR: A Locality- and Continuity-Preserving Mamba for Image Restoration, CVPR 2025. Source
[R4] Guo et al., MambaIRv2: Attentive State Space Restoration, CVPR 2025. Source
[R5] Gu et al., ACL: Activating Capability of Linear Attention for Image Restoration, CVPR 2025. Source
[R6] Liu et al., UHD-Processor: Unified UHD Image Restoration with Progressive Frequency Learning, CVPR 2025. Source
[R7] Luo et al., Visual-Instructed Degradation Diffusion for All-in-One Image Restoration, CVPR 2025. Source
[R8] Wang et al., M2Restore: Mixture-of-Experts-based Mamba-CNN Fusion Framework for All-in-One Image Restoration, 2025. Source
[R9] Ren et al., Any Image Restoration via Efficient Spatial-Frequency Degradation Adaptation, 2025. Source
[R10] Wang et al., Retrieve-to-Restore: Efficient All-in-One Image Restoration with a Retrieval-Based Degradation Bank, CVPR 2026. Source
[R11] Tang et al., Degradation-Consistent Test-Time Adaptation for All-in-One Image Restoration, CVPR 2026. Source
[R12] Cheng et al., UniLDiff: Unlocking the Power of Diffusion Priors for All-in-One Image Restoration, CVPR 2026. Source
[R13] Kim et al., Exploiting Diffusion Prior for Task-driven Image Restoration, ICCV 2025. Source
[R14] UniRestore: Unified Perceptual and Task-Oriented Image Restoration, 2025 preprint. Source
[R15] AirNet official repository and three-task data protocol. Source
[R16] PromptIR official repository and data-preparation guidance. Source
[R17] Google Antigravity documentation: creating a Project and starting an agent. Source
[R18] Google Antigravity documentation: workspace Agent Skills under .agents/skills. Source
[R19] Google Antigravity CLI reference: planning, permissions, skills and tasks commands. Source
[R20] Official Kaggle CLI repository and command documentation. Source
[R21] Official SIDD dataset page. Source
[R22] Official RESIDE dataset page. Source
[R23] Official DIV2K dataset page. Source
[R24] GoPro deblurring dataset mirror showing 6.49 GB total file size. Source
[R25] LOL-v2-real mirror showing 689 train pairs, 100 test pairs and 588 MB. Source
[R26] RealRain-1K/SynRain-13K project and paper. Source
Document maintenance: Update the literature matrix and source list before every major milestone. The 2026 research landscape is moving quickly; architecture and naming remain working decisions until the novelty gate is complete.