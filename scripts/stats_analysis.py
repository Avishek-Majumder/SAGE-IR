import numpy as np
from scipy import stats

def paired_permutation_test(metric_a, metric_b, num_permutations=10000, seed=42):
    """
    Performs a paired permutation test on two arrays of metrics.
    metric_a, metric_b: 1D numpy arrays of the same length
    Returns the p-value.
    """
    np.random.seed(seed)
    diffs = np.array(metric_a) - np.array(metric_b)
    observed_mean_diff = np.abs(np.mean(diffs))
    
    n = len(diffs)
    count_greater = 0
    
    for _ in range(num_permutations):
        # Randomly flip signs
        signs = np.random.choice([-1, 1], size=n)
        permuted_diffs = diffs * signs
        permuted_mean_diff = np.abs(np.mean(permuted_diffs))
        
        if permuted_mean_diff >= observed_mean_diff:
            count_greater += 1
            
    p_value = count_greater / num_permutations
    return p_value

def bootstrap_ci(metrics, num_bootstraps=1000, ci=95, seed=42):
    """
    Calculates the bootstrap confidence interval for the mean.
    """
    np.random.seed(seed)
    metrics = np.array(metrics)
    n = len(metrics)
    
    means = []
    for _ in range(num_bootstraps):
        sample = np.random.choice(metrics, size=n, replace=True)
        means.append(np.mean(sample))
        
    lower = np.percentile(means, (100 - ci) / 2)
    upper = np.percentile(means, 100 - (100 - ci) / 2)
    return lower, upper

def compare_selectors(learned_metrics, other_metrics):
    """
    learned_metrics, other_metrics: list of metric values for each image at matched retention.
    Returns statistical results.
    """
    p_perm = paired_permutation_test(learned_metrics, other_metrics)
    stat_wilcoxon, p_wilcoxon = stats.wilcoxon(learned_metrics, other_metrics, zero_method='wilcox', correction=False)
    
    # Calculate CIs
    l_lower, l_upper = bootstrap_ci(learned_metrics)
    o_lower, o_upper = bootstrap_ci(other_metrics)
    
    return {
        'permutation_p': p_perm,
        'wilcoxon_p': p_wilcoxon,
        'learned_mean': np.mean(learned_metrics),
        'learned_ci': (l_lower, l_upper),
        'other_mean': np.mean(other_metrics),
        'other_ci': (o_lower, o_upper)
    }

def holm_correction(p_values):
    """
    Applies Holm-Bonferroni correction to a list of p-values.
    """
    n = len(p_values)
    sorted_indices = np.argsort(p_values)
    corrected_p = np.zeros(n)
    
    for i, idx in enumerate(sorted_indices):
        multiplier = n - i
        adj_p = min(1.0, p_values[idx] * multiplier)
        if i > 0:
            adj_p = max(adj_p, corrected_p[sorted_indices[i-1]])
        corrected_p[idx] = adj_p
        
    return corrected_p.tolist()
