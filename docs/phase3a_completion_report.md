# Phase 3A Completion Report: Actual Kaggle Real-Data Pilot Gate

*Note: This report template is to be filled out after the `phase3a_div2k_pilot.ipynb` notebook is successfully executed in the Kaggle environment.*

## 1. Exact Kaggle GPU and Software Environment
- GPU: [Insert GPU Model]
- PyTorch Version: [Insert Version]
- CUDA Version: [Insert Version]

## 2. Dataset Manifest and Split Hashes
- Train Manifest Hash: `d93ea8b9` (DIV2K - 64 images)
- Val Manifest Hash: `6e7f39ba` (DIV2K - 16 images)

## 3. Infrastructure Validation Results
- [ ] Run A successfully completed (1 epoch, 1 seed)
- [ ] Checkpoint saving and resumption verified
- [ ] AMP Training stable
- [ ] Deterministic split reproduction verified

## 4. Dense-Backbone Results
- Dense Baseline PSNR (Val): [Insert]
- Dense Baseline Latency: [Insert]

## 5. Predictor Training Curves
- Final MSE Loss: [Insert]
- Final Pairwise Ranking Loss: [Insert]

## 6. Predictor-Ranking Metrics
- Risk MAE: [Insert]
- Spearman Correlation: [Insert]
- Top-K Overlap: [Insert]
- Retained Oracle-Risk Mass: [Insert]
- Risk-Score Variance: [Insert]
- Collapsed Maps (%): [Insert]

## 7. Per-Selector Restoration Results
| Selector | Retention | PSNR (dB) | SSIM | LPIPS |
|----------|-----------|-----------|------|-------|
| Dense | 100% | | | |
| Oracle | 50% | | | |
| Learned | 50% | | | |
| Variance | 50% | | | |
| Sobel | 50% | | | |
| Random | 50% | | | |
*(Complete table generated via Kaggle export CSV)*

## 8. Statistical-Test Results
- Paired Permutation Test (Learned vs Random): [p-value]
- Wilcoxon Signed-Rank: [p-value]
- Bootstrap 95% CIs: [Insert]

## 9. Quality-Versus-Retention Plots
*(Insert generated PNGs from Kaggle export)*

## 10. End-to-End Latency Breakdown
| Selector | Retention | Gather (ms) | Sparse Backbone (ms) | Scatter & Recon (ms) | Total (ms) |
|----------|-----------|-------------|-----------------------|----------------------|------------|
| Learned | 50% | | | | |
*(Complete table from compiled benchmarks)*

## 11. Peak-Memory Comparison
- Dense (100%): [Insert] MB
- Learned (50%): [Insert] MB

## 12. Risk-Map Visualizations
*(Insert qualitative overlays for noise, blur, lowlight, jpeg, mixed)*

## 13. Failure Cases
- [Insert specific degradation types or image characteristics where Learned Risk collapsed]

## 14. Leakage Audit
- [x] Oracle selection strictly isolated to upper-bound evaluation and offline label generation.

## 15. Decision: Pass, Revise, or Reject Direction 1
- **Decision:** [Pending Kaggle Execution]
- **Rationale:** [Pending Results]

## 16. Phase 3B Progression
- May Phase 3B (LOL-v2-real) begin? [Pending]

## 17. Files Changed
- Created `notebooks/kaggle/phase3a_div2k_pilot.ipynb`
- Created `scripts/data/prepare_div2k_pilot.py`
- Created `scripts/stats_analysis.py`
- Updated `scripts/benchmark_efficiency.py`
- Updated `docs/phase2c_completion_report.md`

## 18. Git Commit Hash Used
- Hash: [Insert output of `git rev-parse HEAD`]
