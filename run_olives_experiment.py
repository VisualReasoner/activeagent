"""
OLIVES experiment runner for ActiveMedAgent.

Usage:
    python run_olives_experiment.py --n_train 35 --n_test 20 --budget 2
"""
import argparse
import json
import logging
import random
import sys
from pathlib import Path
from dataclasses import asdict

import numpy as np
from tqdm import tqdm

import config
from api_client import create_client, BaseVLMClient
from agent import ActiveMedAgent, AgentResult
from datasets.olives import OLIVESDataset
from datasets.base import MedicalCase
from trajectory import TrajectoryCollector, Trajectory, TrajectoryStep
from policy import RewardWeightedICL, PolicyNetwork, SelfReflectivePolicy
from train import LearnedAgent
from evaluation import (
    evaluate_single_case,
    aggregate_metrics,
    compute_acquisition_efficiency,
    compute_regret_analysis,
    DatasetMetrics,
)
from evaluation.analysis import ExperimentAnalyzer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def run_condition(agent, cases, condition, desc=""):
    results = []
    for case in tqdm(cases, desc=desc or condition, ncols=80):
        try:
            if condition == "passive":
                results.append(agent.diagnose_passive(case))
            elif condition == "oracle":
                results.append(agent.diagnose_oracle(case))
            elif condition == "fixed_order":
                results.append(agent.diagnose_fixed_order(case))
            else:
                results.append(agent.diagnose(case))
        except Exception as e:
            logger.error(f"Failed {case.case_id}: {e}")
    return results


def run_experiment(args):
    save_dir = config.RESULTS_DIR / "olives_experiment"
    save_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load OLIVES ----
    ds = OLIVESDataset()
    all_cases = ds.load()
    logger.info(f"Loaded {len(all_cases)} OLIVES cases")

    # Shuffle and split
    rng = random.Random(args.seed)
    rng.shuffle(all_cases)
    n_train = min(args.n_train, len(all_cases) - args.n_test)
    n_test = min(args.n_test, len(all_cases) - n_train)
    train_cases = all_cases[:n_train]
    test_cases = all_cases[n_train:n_train + n_test]
    logger.info(f"Split: {len(train_cases)} train, {len(test_cases)} test")

    client = create_client(args.backend)
    logger.info(f"Model: {client.model}")

    all_metrics = {}
    all_results = {}

    # ---- Phase 1: Trajectories ----
    traj_path = save_dir / "trajectories_olives.json"

    if args.phase in (0, 1):
        logger.info("\n" + "=" * 60)
        logger.info("PHASE 1: Trajectory Collection (OLIVES)")
        logger.info("=" * 60)

        collector = TrajectoryCollector(
            client, prompt_variant="A", budget=args.budget
        )
        trajectories = collector.collect_dataset(
            train_cases, save_path=traj_path,
        )
    else:
        if traj_path.exists():
            with open(traj_path) as f:
                raw = json.load(f)
            trajectories = []
            for t in raw:
                steps = [TrajectoryStep(**s) for s in t.pop("steps")]
                trajectories.append(Trajectory(**t, steps=steps))
            logger.info(f"Loaded {len(trajectories)} trajectories")
        else:
            logger.error("No trajectories found")
            sys.exit(1)

    # ---- Phase 2: Train policies ----
    if args.phase in (0, 2):
        logger.info("\n" + "=" * 60)
        logger.info("PHASE 2: Policy Training (OLIVES)")
        logger.info("=" * 60)

        icl_policy = RewardWeightedICL(
            trajectories, n_examples=3, min_reward=0.01
        )

        all_channels = set()
        all_datasets = set()
        for traj in trajectories:
            all_datasets.add(traj.dataset)
            for step in traj.steps:
                all_channels.update(step.available_channels)
                if step.action != "COMMIT":
                    all_channels.add(step.action)

        policy_net = PolicyNetwork(
            sorted(all_channels), sorted(all_datasets), hidden_dim=32
        )
        policy_net.train(
            trajectories, lr=0.01, n_epochs=200, reward_temperature=2.0
        )
        policy_net.save(save_dir / "policy_net_olives.npz")

        reflective = SelfReflectivePolicy(client, "olives")
        reflective.generate_rules_from_failures(
            trajectories, n_failure_examples=10
        )
        reflective.save_rules(save_dir / "reflective_rules_olives.json")

        policies = {
            "icl": icl_policy,
            "policy_net": policy_net,
            "reflective": reflective,
        }
    else:
        # Rebuild from saved
        icl_policy = RewardWeightedICL(
            trajectories, n_examples=3, min_reward=0.01
        )
        all_channels = set()
        all_datasets = set()
        for traj in trajectories:
            all_datasets.add(traj.dataset)
            for step in traj.steps:
                all_channels.update(step.available_channels)
                if step.action != "COMMIT":
                    all_channels.add(step.action)
        policy_net = PolicyNetwork(
            sorted(all_channels), sorted(all_datasets), hidden_dim=32
        )
        if (save_dir / "policy_net_olives.npz").exists():
            policy_net.load(save_dir / "policy_net_olives.npz")
        reflective = SelfReflectivePolicy(client, "olives")
        if (save_dir / "reflective_rules_olives.json").exists():
            reflective.load_rules(save_dir / "reflective_rules_olives.json")
        policies = {
            "icl": icl_policy,
            "policy_net": policy_net,
            "reflective": reflective,
        }

    # ---- Phase 3: Evaluate ----
    if args.phase in (0, 3):
        logger.info("\n" + "=" * 60)
        logger.info("PHASE 3: Evaluation (OLIVES)")
        logger.info(f"  Test cases: {len(test_cases)}")
        logger.info("=" * 60)

        agent = ActiveMedAgent(client, budget=args.budget)

        for cond_name, method in [
            ("passive", "passive"), ("zero_shot", "active"),
            ("fixed_order", "fixed_order"), ("oracle", "oracle"),
        ]:
            logger.info(f"\n--- {cond_name} ---")
            results = run_condition(agent, test_cases, method, cond_name)
            n = min(len(results), len(test_cases))
            metrics = [
                evaluate_single_case(r, c)
                for r, c in zip(results[:n], test_cases[:n])
            ]
            dm = aggregate_metrics(metrics, "olives")
            all_results[cond_name] = results
            all_metrics[cond_name] = dm
            logger.info(f"  Acc={dm.top1_accuracy:.3f}, MRR={dm.mrr:.3f}")

        for policy_name in ["icl", "policy_net", "reflective"]:
            policy_obj = policies.get(policy_name)
            if policy_obj is None:
                continue
            logger.info(f"\n--- {policy_name} ---")
            learned = LearnedAgent(
                client, "A", args.budget,
                policy_type=policy_name,
                icl_policy=policies.get("icl"),
                policy_net=policies.get("policy_net"),
                reflective_policy=policies.get("reflective"),
            )
            results = run_condition(learned, test_cases, "active", policy_name)
            n = min(len(results), len(test_cases))
            metrics = [
                evaluate_single_case(r, c)
                for r, c in zip(results[:n], test_cases[:n])
            ]
            dm = aggregate_metrics(metrics, "olives")
            all_results[policy_name] = results
            all_metrics[policy_name] = dm
            logger.info(f"  Acc={dm.top1_accuracy:.3f}, MRR={dm.mrr:.3f}")

        # ---- Summary ----
        passive_mrr = all_metrics["passive"].mrr
        oracle_mrr = all_metrics["oracle"].mrr

        logger.info("\n" + "=" * 70)
        logger.info("RESULTS SUMMARY — OLIVES")
        logger.info("=" * 70)
        logger.info(
            f"{'Method':<20} {'Acc':>8} {'MRR':>8} {'AE':>8} {'Channels':>10}"
        )
        logger.info("-" * 60)

        for name in [
            "passive", "zero_shot", "fixed_order",
            "icl", "policy_net", "reflective", "oracle",
        ]:
            if name not in all_metrics:
                continue
            m = all_metrics[name]
            ae = compute_acquisition_efficiency(m.mrr, passive_mrr, oracle_mrr)
            logger.info(
                f"  {name:<20} {m.top1_accuracy:>7.3f} {m.mrr:>7.3f} "
                f"{ae:>7.3f} {m.mean_channels_acquired:>9.1f}"
            )
        logger.info("=" * 70)

        # Save
        save_data = {
            "config": {
                "backend": args.backend, "model": client.model,
                "budget": args.budget, "n_train": len(train_cases),
                "n_test": len(test_cases),
            },
            "metrics": {k: asdict(v) for k, v in all_metrics.items()},
        }
        with open(save_dir / "full_results_olives.json", "w") as f:
            json.dump(save_data, f, indent=2, default=str)
        logger.info(f"Saved to {save_dir / 'full_results_olives.json'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="openai")
    parser.add_argument("--n_train", type=int, default=35)
    parser.add_argument("--n_test", type=int, default=20)
    parser.add_argument("--budget", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--phase", type=int, default=0)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    config.SEED = args.seed
    run_experiment(args)


if __name__ == "__main__":
    main()
