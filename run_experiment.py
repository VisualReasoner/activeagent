"""
Main experiment runner for ActiveMedAgent.

Orchestrates:
  1. Dataset loading
  2. Running all conditions:
     - passive:  initial image only (K=0)
     - adaptive: agent decides how many channels to acquire (K=0..N)
     - oracle:   all information given upfront
     - fixed_order: predetermined channel order (ablation baseline)
  3. Running across prompt variants (A/B/C) for robustness
  4. Running across backends for backbone comparison
  5. Evaluation and figure generation
"""
import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path
from dataclasses import asdict

import numpy as np
from tqdm import tqdm

import config
from api_client import create_client
from agent import ActiveMedAgent, AgentResult
from datasets import load_dataset, DATASET_REGISTRY
from datasets.base import MedicalCase
from evaluation import (
    evaluate_single_case,
    aggregate_metrics,
    compute_acquisition_efficiency,
    compute_acquisition_precision,
    compute_prompt_agreement,
    compute_info_theoretic_metrics,
    CaseMetrics,
    DatasetMetrics,
)
from evaluation.analysis import ExperimentAnalyzer

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def run_condition(
    agent: ActiveMedAgent,
    cases: list[MedicalCase],
    condition: str,
    max_cases: int = None,
) -> list[AgentResult]:
    """
    Run a single experimental condition on all cases.

    Args:
        condition: One of "passive", "adaptive", "oracle", "fixed_order".
    """
    if max_cases:
        cases = cases[:max_cases]

    results = []
    budget_str = f"K=adaptive" if agent.budget is None else f"K={agent.budget}"
    desc = f"{condition} ({budget_str})"

    for case in tqdm(cases, desc=desc, ncols=80):
        try:
            if condition == "passive":
                result = agent.diagnose_passive(case)
            elif condition == "oracle":
                result = agent.diagnose_oracle(case)
            elif condition == "fixed_order":
                result = agent.diagnose_fixed_order(case)
            else:  # "adaptive"
                result = agent.diagnose(case)
            results.append(result)
        except Exception as e:
            logger.error(f"Failed on case {case.case_id}: {e}", exc_info=True)
            continue

    return results


def run_single_experiment(
    dataset_name: str,
    backend: str,
    prompt_variant: str,
    max_cases: int = None,
) -> dict:
    """
    Run a complete experiment on one dataset with one backend and prompt.

    Conditions:
      1. Passive — initial image only
      2. Adaptive — agent decides (no budget limit)
      3. Fixed-order — all channels in predetermined order
      4. Oracle — all information upfront
    """
    logger.info(
        f"=== Experiment: {dataset_name} | {backend} | "
        f"Prompt {prompt_variant} ==="
    )

    # ---- Load dataset ----
    client = create_client(backend)
    dataset = load_dataset(dataset_name)

    if dataset_name == "nejm":
        dataset.vlm_client = client

    cases = dataset.load()
    if max_cases:
        random.seed(config.SEED)
        cases = random.sample(cases, min(max_cases, len(cases)))

    logger.info(f"Running on {len(cases)} cases")

    all_results = {}
    all_metrics = {}

    # 1. Passive (K=0) — no acquisition
    agent = ActiveMedAgent(client, prompt_variant=prompt_variant, budget=0)
    passive_results = run_condition(agent, cases, "passive", max_cases)
    passive_case_metrics = [
        evaluate_single_case(r, c)
        for r, c in zip(passive_results, cases)
    ]
    passive_dm = aggregate_metrics(passive_case_metrics, dataset_name)
    all_results["passive"] = passive_results
    all_metrics["passive"] = passive_dm
    logger.info(
        f"Passive: Acc={passive_dm.top1_accuracy:.3f}, "
        f"MRR={passive_dm.mrr:.3f}"
    )

    # 2. Adaptive — agent decides how many channels to acquire
    agent = ActiveMedAgent(
        client, prompt_variant=prompt_variant, budget=None,
    )
    adaptive_results = run_condition(agent, cases, "adaptive", max_cases)
    adaptive_case_metrics = [
        evaluate_single_case(r, c)
        for r, c in zip(adaptive_results, cases)
    ]
    adaptive_dm = aggregate_metrics(adaptive_case_metrics, dataset_name)
    all_results["adaptive"] = adaptive_results
    all_metrics["adaptive"] = adaptive_dm

    # Compute how many channels the agent actually used
    channels_used = [len(r.acquired_channels) for r in adaptive_results]
    mean_channels = np.mean(channels_used) if channels_used else 0
    logger.info(
        f"Adaptive: Acc={adaptive_dm.top1_accuracy:.3f}, "
        f"MRR={adaptive_dm.mrr:.3f}, "
        f"mean_channels={mean_channels:.1f}, "
        f"early_commit={adaptive_dm.early_commit_rate:.2f}"
    )

    # 3. Fixed-order baseline — all channels in predetermined order
    agent = ActiveMedAgent(
        client, prompt_variant=prompt_variant, budget=None,
    )
    fixed_results = run_condition(agent, cases, "fixed_order", max_cases)
    fixed_case_metrics = [
        evaluate_single_case(r, c)
        for r, c in zip(fixed_results, cases)
    ]
    fixed_dm = aggregate_metrics(fixed_case_metrics, dataset_name)
    all_results["fixed_order"] = fixed_results
    all_metrics["fixed_order"] = fixed_dm
    logger.info(
        f"Fixed-Order: Acc={fixed_dm.top1_accuracy:.3f}, "
        f"MRR={fixed_dm.mrr:.3f}"
    )

    # 4. Oracle — all information upfront
    agent = ActiveMedAgent(
        client, prompt_variant=prompt_variant, budget=None,
    )
    oracle_results = run_condition(agent, cases, "oracle", max_cases)
    oracle_case_metrics = [
        evaluate_single_case(r, c)
        for r, c in zip(oracle_results, cases)
    ]
    oracle_dm = aggregate_metrics(oracle_case_metrics, dataset_name)
    all_results["oracle"] = oracle_results
    all_metrics["oracle"] = oracle_dm
    logger.info(
        f"Oracle: Acc={oracle_dm.top1_accuracy:.3f}, "
        f"MRR={oracle_dm.mrr:.3f}"
    )

    # 5. Acquisition precision (adaptive vs passive)
    acq_precision = compute_acquisition_precision(
        adaptive_results, passive_results, cases,
    )
    logger.info(f"Acquisition Precision: {acq_precision}")

    # 6. Acquisition efficiency (adaptive vs oracle)
    ae = compute_acquisition_efficiency(
        adaptive_dm.mrr, passive_dm.mrr, oracle_dm.mrr,
    )
    logger.info(f"Acquisition Efficiency: {ae:.3f}")

    # 7. Information-theoretic metrics
    info_metrics = compute_info_theoretic_metrics(adaptive_results)
    if info_metrics.get("n_cases_with_trajectory", 0) > 0:
        logger.info(
            f"Info-Theoretic: "
            f"mean_IG={info_metrics.get('mean_total_ig', 0):.3f} bits, "
            f"efficiency={info_metrics.get('mean_info_efficiency', 0):.3f}, "
            f"per_channel={info_metrics.get('per_channel_mean_ig', {})}"
        )

    # 8. Adaptive vs Oracle comparison
    adaptive_beats_oracle = adaptive_dm.top1_accuracy > oracle_dm.top1_accuracy
    logger.info(
        f"\n{'>>> ADAPTIVE BEATS ORACLE <<<' if adaptive_beats_oracle else '--- Oracle still ahead ---'}"
        f"\n  Adaptive: Acc={adaptive_dm.top1_accuracy:.3f} | "
        f"Oracle: Acc={oracle_dm.top1_accuracy:.3f} | "
        f"Delta: {adaptive_dm.top1_accuracy - oracle_dm.top1_accuracy:+.3f}"
        f"\n  Adaptive used {mean_channels:.1f} channels on average "
        f"(oracle used all {len(case.requestable_names) if cases else 0})"
    )

    return {
        "dataset": dataset_name,
        "backend": backend,
        "prompt_variant": prompt_variant,
        "n_cases": len(cases),
        "metrics": {k: asdict(v) for k, v in all_metrics.items()},
        "acquisition_precision": acq_precision,
        "acquisition_efficiency": ae,
        "information_theoretic": info_metrics,
        "adaptive_beats_oracle": adaptive_beats_oracle,
        "mean_channels_used": float(mean_channels),
        "channels_used_distribution": {
            str(k): int(v) for k, v in
            zip(*np.unique(channels_used, return_counts=True))
        } if channels_used else {},
    }


def run_full_experiment(args):
    """Run the full multi-dataset, multi-prompt, multi-backend experiment."""
    analyzer = ExperimentAnalyzer()

    datasets = (
        args.dataset if args.dataset != ["all"]
        else list(DATASET_REGISTRY.keys())
    )
    backends = args.backend
    variants = (
        args.prompt_variant if args.prompt_variant != ["all"]
        else ["A", "B", "C"]
    )

    all_experiment_results = {}

    for ds_name in datasets:
        for backend in backends:
            variant_results = {}
            for variant in variants:
                exp_key = f"{ds_name}_{backend}_{variant}"
                result = run_single_experiment(
                    dataset_name=ds_name,
                    backend=backend,
                    prompt_variant=variant,
                    max_cases=args.max_cases,
                )
                all_experiment_results[exp_key] = result
                variant_results[variant] = result
                analyzer.save_results(result, exp_key)

            if len(variants) > 1:
                logger.info(
                    f"Prompt sensitivity analysis for {ds_name}/{backend}"
                )

    # ---- Cross-dataset summary ----
    logger.info("\n\n========== FINAL SUMMARY ==========\n")
    for exp_key, result in all_experiment_results.items():
        print(f"\n--- {exp_key} ---")
        for condition, metrics in result["metrics"].items():
            print(
                f"  {condition}: "
                f"Acc={metrics['top1_accuracy']:.3f}, "
                f"MRR={metrics['mrr']:.3f}"
            )
        print(
            f"  Adaptive {'BEATS' if result['adaptive_beats_oracle'] else 'below'} "
            f"Oracle | mean_channels={result['mean_channels_used']:.1f}"
        )

    analyzer.save_results(all_experiment_results, "full_experiment_results")
    logger.info(f"\nAll results saved to {config.RESULTS_DIR}")


def main():
    parser = argparse.ArgumentParser(description="ActiveMedAgent Experiments")
    parser.add_argument(
        "--dataset", nargs="+", default=["all"],
        choices=["all", "midas", "nejm", "olives"],
        help="Dataset(s) to run on",
    )
    parser.add_argument(
        "--backend", nargs="+", default=["openai"],
        choices=["openai", "openai_mini", "anthropic", "together"],
        help="VLM backend(s) to use",
    )
    parser.add_argument(
        "--prompt_variant", nargs="+", default=["A"],
        choices=["all", "A", "B", "C"],
        help="Prompt variant(s) for robustness analysis",
    )
    parser.add_argument(
        "--max_cases", type=int, default=None,
        help="Limit number of cases per dataset (for debugging)",
    )
    parser.add_argument(
        "--context_mode", default=None,
        choices=["full", "condensed", "adaptive"],
        help="Override context management mode (default: auto-detect)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed",
    )

    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    config.SEED = args.seed

    if args.context_mode:
        config.CONTEXT_MODE = args.context_mode

    run_full_experiment(args)


if __name__ == "__main__":
    main()
