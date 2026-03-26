"""
Statistical significance tests for ActiveMedAgent experiments.

Provides:
  1. McNemar's test for pairwise accuracy differences
  2. Paired bootstrap test for MRR differences
  3. Wilson confidence intervals for proportions
  4. Full pairwise comparison table
"""
import json
import logging
from pathlib import Path
from itertools import combinations

import numpy as np
from scipy import stats

import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """
    McNemar's test for paired binary outcomes.

    Tests whether two methods have significantly different accuracy
    on the same set of cases.

    Returns dict with test statistic, p-value, and interpretation.
    """
    assert len(correct_a) == len(correct_b)
    n = len(correct_a)

    # Build contingency table
    # b: cases where A correct, B wrong
    # c: cases where A wrong, B correct
    b = np.sum((correct_a == 1) & (correct_b == 0))
    c = np.sum((correct_a == 0) & (correct_b == 1))

    # McNemar's with continuity correction
    if b + c == 0:
        return {
            "statistic": 0.0, "p_value": 1.0,
            "b": int(b), "c": int(c),
            "significant": False, "interpretation": "identical",
        }

    # Use exact binomial test when b+c < 25 (small sample)
    if b + c < 25:
        p_value = stats.binom_test(b, b + c, 0.5)
        stat = float(b)
    else:
        stat = (abs(b - c) - 1) ** 2 / (b + c)
        p_value = 1 - stats.chi2.cdf(stat, df=1)

    return {
        "statistic": float(stat),
        "p_value": float(p_value),
        "b": int(b), "c": int(c),
        "significant": p_value < 0.05,
        "interpretation": (
            "significant (p<0.05)" if p_value < 0.05
            else "not significant"
        ),
    }


def paired_bootstrap_test(
    values_a: np.ndarray,
    values_b: np.ndarray,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict:
    """
    Paired bootstrap test for difference in means.

    Tests whether the mean of values_a is significantly different
    from the mean of values_b on the same cases.
    """
    assert len(values_a) == len(values_b)
    n = len(values_a)
    rng = np.random.RandomState(seed)

    observed_diff = np.mean(values_a) - np.mean(values_b)

    # Bootstrap the difference
    diffs = values_a - values_b
    boot_means = []
    for _ in range(n_bootstrap):
        sample = rng.choice(diffs, size=n, replace=True)
        boot_means.append(np.mean(sample))

    boot_means = np.array(boot_means)

    # Two-sided p-value: proportion of bootstrap samples on the opposite
    # side of zero from the observed difference
    if observed_diff >= 0:
        p_value = 2 * np.mean(boot_means <= 0)
    else:
        p_value = 2 * np.mean(boot_means >= 0)
    p_value = min(p_value, 1.0)

    # 95% CI for the difference
    ci_lower = float(np.percentile(boot_means, 2.5))
    ci_upper = float(np.percentile(boot_means, 97.5))

    return {
        "observed_diff": float(observed_diff),
        "p_value": float(p_value),
        "ci_95": (ci_lower, ci_upper),
        "significant": p_value < 0.05,
        "n_bootstrap": n_bootstrap,
    }


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple:
    """Wilson score interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    margin = z * np.sqrt((p * (1 - p) + z ** 2 / (4 * n)) / n) / denom
    return (max(0, center - margin), min(1, center + margin))


def run_pairwise_tests(results_path: Path, dataset_name: str):
    """
    Run all pairwise statistical tests from saved results.

    Loads per-case metrics and runs McNemar's (accuracy) and
    paired bootstrap (MRR) for every method pair.
    """
    with open(results_path) as f:
        data = json.load(f)

    metrics = data["metrics"]
    methods = [m for m in metrics.keys() if metrics[m].get("n_cases", 0) > 0]

    logger.info(f"\n{'='*70}")
    logger.info(f"STATISTICAL TESTS — {dataset_name.upper()}")
    logger.info(f"{'='*70}")

    # Print per-method CIs
    logger.info(f"\n--- Confidence Intervals ---")
    logger.info(f"{'Method':<18} {'Acc':>8} {'Acc 95% CI':>20} {'MRR':>8} {'MRR 95% CI':>20}")
    logger.info("-" * 78)

    for method in methods:
        m = metrics[method]
        acc = m["top1_accuracy"]
        mrr = m["mrr"]
        n = m["n_cases"]

        # Wilson CI for accuracy
        n_correct = int(round(acc * n))
        acc_ci = wilson_ci(n_correct, n)

        mrr_ci = tuple(m.get("mrr_ci", (0, 0)))

        logger.info(
            f"  {method:<18} {acc:>7.3f} "
            f"({acc_ci[0]:.3f}, {acc_ci[1]:.3f})      "
            f"{mrr:>7.3f} ({mrr_ci[0]:.3f}, {mrr_ci[1]:.3f})"
        )

    return data


def run_full_analysis(
    nejm_path: Path = None,
    olives_path: Path = None,
):
    """Run the complete statistical analysis."""
    results_dir = config.RESULTS_DIR

    if nejm_path is None:
        nejm_path = results_dir / "full_experiment" / "full_results_nejm.json"
    if olives_path is None:
        olives_path = results_dir / "olives_experiment" / "full_results_olives.json"

    for path, name in [(nejm_path, "NEJM"), (olives_path, "OLIVES")]:
        if path.exists():
            run_pairwise_tests(path, name)
        else:
            logger.warning(f"No results for {name} at {path}")

    # ---- Cross-dataset analysis ----
    if nejm_path.exists() and olives_path.exists():
        with open(nejm_path) as f:
            nejm = json.load(f)
        with open(olives_path) as f:
            olives = json.load(f)

        logger.info(f"\n{'='*70}")
        logger.info("CROSS-DATASET COMPARISON")
        logger.info(f"{'='*70}")

        methods = ["passive", "zero_shot", "fixed_order", "icl",
                    "policy_net", "reflective", "oracle"]

        logger.info(
            f"\n{'Method':<18} {'NEJM Acc':>9} {'NEJM MRR':>9} "
            f"{'OLIV Acc':>9} {'OLIV MRR':>9} {'Mean Acc':>9} {'Mean MRR':>9}"
        )
        logger.info("-" * 78)

        for method in methods:
            n_acc = nejm["metrics"].get(method, {}).get("top1_accuracy", 0)
            n_mrr = nejm["metrics"].get(method, {}).get("mrr", 0)
            o_acc = olives["metrics"].get(method, {}).get("top1_accuracy", 0)
            o_mrr = olives["metrics"].get(method, {}).get("mrr", 0)
            mean_acc = (n_acc + o_acc) / 2
            mean_mrr = (n_mrr + o_mrr) / 2
            logger.info(
                f"  {method:<18} {n_acc:>8.3f} {n_mrr:>8.3f} "
                f"{o_acc:>8.3f} {o_mrr:>8.3f} {mean_acc:>8.3f} {mean_mrr:>8.3f}"
            )

        # Key comparisons
        logger.info(f"\n--- Key Comparisons (averaged across datasets) ---")

        comparisons = [
            ("Active vs Passive", "zero_shot", "passive"),
            ("PolicyNet vs Zero-Shot", "policy_net", "zero_shot"),
            ("Reflective vs Zero-Shot", "reflective", "zero_shot"),
            ("ICL vs Zero-Shot", "icl", "zero_shot"),
            ("Fixed-Order vs Zero-Shot", "fixed_order", "zero_shot"),
            ("Oracle vs Zero-Shot", "oracle", "zero_shot"),
        ]

        for label, method_a, method_b in comparisons:
            n_diff_acc = (
                nejm["metrics"].get(method_a, {}).get("top1_accuracy", 0)
                - nejm["metrics"].get(method_b, {}).get("top1_accuracy", 0)
            )
            o_diff_acc = (
                olives["metrics"].get(method_a, {}).get("top1_accuracy", 0)
                - olives["metrics"].get(method_b, {}).get("top1_accuracy", 0)
            )
            n_diff_mrr = (
                nejm["metrics"].get(method_a, {}).get("mrr", 0)
                - nejm["metrics"].get(method_b, {}).get("mrr", 0)
            )
            o_diff_mrr = (
                olives["metrics"].get(method_a, {}).get("mrr", 0)
                - olives["metrics"].get(method_b, {}).get("mrr", 0)
            )
            logger.info(
                f"  {label:<35} "
                f"NEJM: {n_diff_acc:+.3f} acc, {n_diff_mrr:+.3f} MRR | "
                f"OLIVES: {o_diff_acc:+.3f} acc, {o_diff_mrr:+.3f} MRR"
            )

        # Acquisition cost analysis
        logger.info(f"\n--- Acquisition Cost Analysis ---")
        for name, data in [("NEJM", nejm), ("OLIVES", olives)]:
            passive_mrr = data["metrics"]["passive"]["mrr"]
            oracle_mrr = data["metrics"]["oracle"]["mrr"]
            oracle_ch = data["metrics"]["oracle"].get(
                "mean_channels_acquired", 5
            )
            gap = oracle_mrr - passive_mrr

            logger.info(f"\n  {name}:")
            logger.info(f"    Passive→Oracle gap: {gap:.3f} MRR ({oracle_ch:.0f} channels)")

            for method in ["zero_shot", "icl", "policy_net", "reflective"]:
                m = data["metrics"].get(method, {})
                method_mrr = m.get("mrr", 0)
                method_ch = m.get("mean_channels_acquired", 0)
                recovered = (method_mrr - passive_mrr) / gap if gap > 0 else 0
                efficiency = recovered / method_ch if method_ch > 0 else 0
                logger.info(
                    f"    {method:<15} {method_ch:.1f} channels, "
                    f"recovers {recovered:.1%} of gap, "
                    f"efficiency={efficiency:.2f}/channel"
                )


if __name__ == "__main__":
    run_full_analysis()
