# Kaggle Real-Data Pilot Workflow

This document outlines the workflow for running the SAGE-IR real-data pilot securely and efficiently on Kaggle.

## Local vs Cloud Data Policy
- **Local (Laptop)**: Only manifests, dataset thumbnails, and smoke-test dummy data (< 500MB) are kept locally.
- **Kaggle**: The full datasets (SIDD, LOL-v2-real, GoPro, DIV2K) are loaded directly into Kaggle kernels via public datasets or authorized mirrors.

## Data Leakage Prevention
1. **Scene/Sequence Disjoint Splits**:
   - **SIDD**: Ensure training and testing splits contain completely disjoint scenes.
   - **GoPro**: Ensure training and testing splits use different sequences.
   - **Crops**: Patches from a single original image must never be mixed between splits.
2. **Oracle Labeling Constraint**:
   - Oracle-risk labels (reconstruction loss increase targets) are generated **strictly for the training split**.
3. **Threshold Selection**:
   - The validation split is used exclusively to select retention thresholds and budgets.
4. **Test Evaluation**:
   - The test split remains untouched until the final inference pass.

## Statistical Evaluation Plan
- **Primary Metric**: Paired permutation test between the learned risk selector and each non-oracle selector (e.g. saliency, random).
- **Secondary Check**: Wilcoxon signed-rank test.
- **Confidence**: Paired bootstrap 95% confidence intervals over test images.
- **Multiple Comparisons**: Apply Holm correction when testing across multiple selectors and retention ratios (100%, 75%, 50%, 35%, 25%).
- **Seed Aggregation**: Seeds measure training variability. They are reported separately and do not artificially inflate the statistical sample size of the paired image results.
