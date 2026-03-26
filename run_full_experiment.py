"""
Full-scale experiment runner for ActiveMedAgent paper.

Runs the complete collect -> learn -> evaluate pipeline on NEJM,
producing all numbers and figures needed for the paper.

Usage:
    # Medium-scale validation (fast, ~30 min)
    python run_full_experiment.py --n_train 50 --n_test 20 --budget 3

    # Full-scale (slow, ~4 hours)
    python run_full_experiment.py --n_train 200 --n_test 100 --budget 3

    # Just evaluate from saved trajectories
    python run_full_experiment.py --phase 3 --n_test 50
"""
import argparse
import json
import logging
import random
import sys
import re
import time
from datetime import datetime
from pathlib import Path
from dataclasses import asdict

import numpy as np
from tqdm import tqdm

import config
from api_client import create_client, encode_image_to_base64, BaseVLMClient
from agent import ActiveMedAgent, AgentResult
from datasets.base import MedicalCase, ChannelData
from trajectory import TrajectoryCollector, Trajectory, TrajectoryStep
from policy import RewardWeightedICL, PolicyNetwork, SelfReflectivePolicy
from train import LearnedAgent
from evaluation import (
    evaluate_single_case,
    aggregate_metrics,
    compute_acquisition_efficiency,
    compute_acquisition_precision,
    compute_regret_analysis,
    CaseMetrics,
    DatasetMetrics,
)
from evaluation.analysis import ExperimentAnalyzer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ================================================================
# NEJM Case Loading (adapted from run_nejm_quick.py)
# ================================================================

def _parse_vignette(vignette: str) -> dict[str, str]:
    result = {
        "demographics": "", "chief_complaint": "",
        "medical_history": "", "exam_findings": "", "investigations": "",
    }
    sentences = re.split(r'(?<=[.!?])\s+', vignette)
    if not sentences:
        return result
    if re.search(r'\d{1,3}[-\s]year[-\s]old', sentences[0], re.IGNORECASE):
        result["demographics"] = sentences[0]
        sentences = sentences[1:]
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if re.search(
            r'(?:hemoglobin|WBC|platelet|creatinine|glucose|CT|MRI|biopsy|'
            r'mg/dL|mmol|laboratory|level|ratio|count)', sent, re.IGNORECASE
        ):
            result["investigations"] = (
                result["investigations"] + " " + sent
            ).strip()
        elif re.search(
            r'(?:examination|exam|palpat|auscult|vital|temperature|tender|'
            r'swollen|blood pressure|heart rate)', sent, re.IGNORECASE
        ):
            result["exam_findings"] = (
                result["exam_findings"] + " " + sent
            ).strip()
        elif re.search(
            r'(?:history|previous|medication|taking|diagnosed|smok|alcohol|'
            r'family|surgery)', sent, re.IGNORECASE
        ):
            result["medical_history"] = (
                result["medical_history"] + " " + sent
            ).strip()
        else:
            result["chief_complaint"] = (
                result["chief_complaint"] + " " + sent
            ).strip()
    for k in result:
        if not result[k]:
            result[k] = "Not mentioned."
    return result


def load_nejm_cases(
    data_path: Path, image_dir: Path, n: int = None, seed: int = 42
) -> list[MedicalCase]:
    """Load NEJM cases with clinical context and images."""
    with open(data_path, encoding="utf-8") as f:
        raw_data = json.load(f)

    # Filter to cases with clinical context
    cases_with_context = [
        e for e in raw_data if e.get("relevant_context") == "yes"
    ]
    logger.info(
        f"Found {len(cases_with_context)}/{len(raw_data)} "
        f"cases with clinical context"
    )

    # Filter to cases with images
    cases_with_images = []
    for entry in cases_with_context:
        dt = datetime.strptime(entry["date"], "%b-%d-%Y")
        img_path = image_dir / f"{dt.strftime('%Y%m%d')}.jpg"
        if img_path.exists():
            entry["_img_path"] = img_path
            cases_with_images.append(entry)

    logger.info(
        f"Found {len(cases_with_images)}/{len(cases_with_context)} "
        f"cases with images"
    )

    # Shuffle deterministically
    rng = random.Random(seed)
    rng.shuffle(cases_with_images)

    if n is not None:
        cases_with_images = cases_with_images[:n]

    cases = []
    for entry in cases_with_images:
        case = _build_nejm_case(entry)
        if case is not None:
            cases.append(case)

    return cases


def _build_nejm_case(entry: dict) -> MedicalCase | None:
    case_id = entry.get("date", "unknown")
    vignette = entry.get("question", "")
    img_path = entry.get("_img_path")
    if not vignette or not img_path:
        return None
    try:
        img_b64 = encode_image_to_base64(img_path)
    except Exception:
        return None

    parsed = _parse_vignette(vignette)

    initial_channels = {
        "image": ChannelData(
            name="image", channel_type="image",
            description="The primary diagnostic image", value=img_b64,
        ),
    }
    requestable = {}
    descs = {
        "demographics": "Patient age, sex, and ethnicity if mentioned",
        "chief_complaint": "The presenting symptom(s) and their duration",
        "medical_history": (
            "Past medical conditions, medications, family and social history"
        ),
        "exam_findings": "Physical examination results and observations",
        "investigations": (
            "Laboratory values, imaging results, and test outcomes"
        ),
    }
    for field in [
        "demographics", "chief_complaint", "medical_history",
        "exam_findings", "investigations",
    ]:
        requestable[field] = ChannelData(
            name=field, channel_type="text",
            description=descs[field],
            value=parsed.get(field, "Not mentioned."),
        )

    options = []
    for letter in "ABCDE":
        opt = entry.get(f"option_{letter}", "")
        if opt:
            options.append(f"{letter}. {opt}")
    correct_letter = entry.get("correct_answer", "")
    correct_text = entry.get(f"option_{correct_letter}", "")
    gt_label = f"{correct_letter}. {correct_text}" if correct_text else ""
    if not options or not gt_label:
        return None

    votes = {}
    for letter in "ABCDE":
        v = entry.get(f"option_{letter}_votes", "")
        if v:
            votes[letter] = float(str(v).replace("%", ""))

    return MedicalCase(
        case_id=f"nejm_{case_id}", dataset="nejm",
        initial_channels=initial_channels,
        requestable_channels=requestable,
        candidates=options, ground_truth=gt_label,
        ground_truth_rank=(
            options.index(gt_label) if gt_label in options else 0
        ),
        metadata={
            "date": case_id, "votes": votes, "full_vignette": vignette,
        },
    )


# ================================================================
# Experiment Runner
# ================================================================

def run_condition(
    agent: ActiveMedAgent,
    cases: list[MedicalCase],
    condition: str,
    desc: str = "",
) -> list[AgentResult]:
    """Run a single condition on all cases."""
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


def evaluate_condition(
    results: list[AgentResult],
    cases: list[MedicalCase],
    condition_name: str,
) -> DatasetMetrics:
    """Evaluate a condition's results."""
    n = min(len(results), len(cases))
    metrics = [
        evaluate_single_case(r, c)
        for r, c in zip(results[:n], cases[:n])
    ]
    return aggregate_metrics(metrics, "nejm")


def run_experiment(args):
    """Run the full experiment."""
    save_dir = config.RESULTS_DIR / "full_experiment"
    save_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load data ----
    data_path = Path(args.data_path)
    image_dir = data_path.parent / "images"
    if not data_path.exists() or not image_dir.exists():
        logger.error("Data not found")
        sys.exit(1)

    total_needed = args.n_train + args.n_test
    all_cases = load_nejm_cases(
        data_path, image_dir, n=total_needed, seed=args.seed
    )
    logger.info(f"Loaded {len(all_cases)} total cases")

    # Split
    train_cases = all_cases[:args.n_train]
    test_cases = all_cases[args.n_train:args.n_train + args.n_test]
    logger.info(f"Split: {len(train_cases)} train, {len(test_cases)} test")

    client = create_client(args.backend)
    logger.info(f"Model: {client.model}")

    all_results = {}
    all_metrics = {}

    # ================================================================
    # PHASE 1: Trajectory Collection
    # ================================================================
    traj_path = save_dir / "trajectories_nejm.json"

    if args.phase in (0, 1):
        logger.info("\n" + "=" * 60)
        logger.info("PHASE 1: Trajectory Collection")
        logger.info(f"  Training cases: {len(train_cases)}, Budget: {args.budget}")
        logger.info("=" * 60)

        collector = TrajectoryCollector(
            client, prompt_variant="A", budget=args.budget
        )
        trajectories = collector.collect_dataset(
            train_cases,
            save_path=traj_path,
        )
    else:
        # Load existing
        if traj_path.exists():
            with open(traj_path) as f:
                raw = json.load(f)
            trajectories = []
            for t in raw:
                steps = [TrajectoryStep(**s) for s in t.pop("steps")]
                trajectories.append(Trajectory(**t, steps=steps))
            logger.info(f"Loaded {len(trajectories)} trajectories")
        else:
            logger.error(f"No trajectories at {traj_path}. Run Phase 1 first.")
            sys.exit(1)

    # ================================================================
    # PHASE 2: Policy Training
    # ================================================================
    if args.phase in (0, 2):
        logger.info("\n" + "=" * 60)
        logger.info("PHASE 2: Policy Training")
        logger.info("=" * 60)

        # ---- ICL ----
        logger.info("\n--- RewardWeightedICL ---")
        icl_policy = RewardWeightedICL(
            trajectories, n_examples=3, min_reward=0.01
        )
        logger.info(
            f"  Good: {len(icl_policy.good_decisions)}, "
            f"Bad: {len(icl_policy.bad_decisions)}"
        )

        # ---- Policy Network ----
        logger.info("\n--- PolicyNetwork ---")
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
        policy_net.save(save_dir / "policy_net_nejm.npz")

        # ---- Self-Reflective ----
        logger.info("\n--- SelfReflectivePolicy ---")
        reflective = SelfReflectivePolicy(client, "nejm")
        rules = reflective.generate_rules_from_failures(
            trajectories, n_failure_examples=15
        )
        reflective.save_rules(save_dir / "reflective_rules_nejm.json")

        policies = {
            "icl": icl_policy,
            "policy_net": policy_net,
            "reflective": reflective,
        }

        # Save policy metadata
        with open(save_dir / "policy_metadata.json", "w") as f:
            json.dump({
                "icl_good": len(icl_policy.good_decisions),
                "icl_bad": len(icl_policy.bad_decisions),
                "policy_net_trained": policy_net.trained,
                "reflective_rules": rules,
                "n_training_trajectories": len(trajectories),
            }, f, indent=2, default=str)
    else:
        policies = {}

    # ================================================================
    # PHASE 3: Evaluation
    # ================================================================
    if args.phase in (0, 3):
        logger.info("\n" + "=" * 60)
        logger.info("PHASE 3: Evaluation")
        logger.info(f"  Test cases: {len(test_cases)}")
        logger.info("=" * 60)

        # Load policies if running Phase 3 standalone
        if not policies:
            logger.info("Loading saved policies...")
            if (save_dir / "reflective_rules_nejm.json").exists():
                reflective = SelfReflectivePolicy(client, "nejm")
                reflective.load_rules(
                    save_dir / "reflective_rules_nejm.json"
                )
            else:
                reflective = None

            # Rebuild ICL from trajectories
            icl_policy = RewardWeightedICL(
                trajectories, n_examples=3, min_reward=0.01
            )

            # Rebuild policy net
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
            if (save_dir / "policy_net_nejm.npz").exists():
                policy_net.load(save_dir / "policy_net_nejm.npz")

            policies = {
                "icl": icl_policy,
                "policy_net": policy_net,
                "reflective": reflective,
            }

        # ---- Baselines ----
        agent = ActiveMedAgent(client, budget=args.budget)

        # Passive
        logger.info("\n--- Passive ---")
        passive_results = run_condition(
            ActiveMedAgent(client, budget=0),
            test_cases, "passive", "Passive",
        )
        passive_dm = evaluate_condition(passive_results, test_cases, "passive")
        all_results["passive"] = passive_results
        all_metrics["passive"] = passive_dm
        logger.info(f"  Acc={passive_dm.top1_accuracy:.3f}, MRR={passive_dm.mrr:.3f}")

        # Zero-shot active
        logger.info(f"\n--- Zero-Shot Active (K={args.budget}) ---")
        zs_results = run_condition(
            agent, test_cases, "active", f"ZeroShot K={args.budget}",
        )
        zs_dm = evaluate_condition(zs_results, test_cases, "zero_shot")
        all_results["zero_shot"] = zs_results
        all_metrics["zero_shot"] = zs_dm
        logger.info(f"  Acc={zs_dm.top1_accuracy:.3f}, MRR={zs_dm.mrr:.3f}")

        # Fixed order
        logger.info("\n--- Fixed Order ---")
        fo_results = run_condition(
            agent, test_cases, "fixed_order", "FixedOrder",
        )
        fo_dm = evaluate_condition(fo_results, test_cases, "fixed_order")
        all_results["fixed_order"] = fo_results
        all_metrics["fixed_order"] = fo_dm
        logger.info(f"  Acc={fo_dm.top1_accuracy:.3f}, MRR={fo_dm.mrr:.3f}")

        # Oracle
        logger.info("\n--- Oracle ---")
        oracle_results = run_condition(
            agent, test_cases, "oracle", "Oracle",
        )
        oracle_dm = evaluate_condition(oracle_results, test_cases, "oracle")
        all_results["oracle"] = oracle_results
        all_metrics["oracle"] = oracle_dm
        logger.info(f"  Acc={oracle_dm.top1_accuracy:.3f}, MRR={oracle_dm.mrr:.3f}")

        # ---- Learned Policies ----
        for policy_name in ["icl", "policy_net", "reflective"]:
            policy_obj = policies.get(policy_name)
            if policy_obj is None:
                logger.warning(f"Skipping {policy_name} — not available")
                continue

            logger.info(f"\n--- Learned: {policy_name} ---")
            learned_agent = LearnedAgent(
                client, "A", args.budget,
                policy_type=policy_name,
                icl_policy=policies.get("icl"),
                policy_net=policies.get("policy_net"),
                reflective_policy=policies.get("reflective"),
            )
            pol_results = run_condition(
                learned_agent, test_cases, "active", policy_name,
            )
            pol_dm = evaluate_condition(pol_results, test_cases, policy_name)
            all_results[policy_name] = pol_results
            all_metrics[policy_name] = pol_dm
            logger.info(
                f"  Acc={pol_dm.top1_accuracy:.3f}, MRR={pol_dm.mrr:.3f}"
            )

        # ---- Regret Analysis ----
        min_len = min(len(zs_results), len(oracle_results), len(test_cases))
        regret = compute_regret_analysis(
            zs_results[:min_len], oracle_results[:min_len],
            test_cases[:min_len],
        )

        # ---- Summary ----
        logger.info("\n" + "=" * 70)
        logger.info("RESULTS SUMMARY — NEJM")
        logger.info("=" * 70)
        logger.info(
            f"{'Method':<20} {'Acc':>8} {'MRR':>8} {'AE':>8} {'Channels':>10}"
        )
        logger.info("-" * 60)

        passive_mrr = all_metrics["passive"].mrr
        oracle_mrr = all_metrics["oracle"].mrr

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

        # ---- Save all results ----
        serializable = {}
        for name, dm in all_metrics.items():
            serializable[name] = asdict(dm)

        save_data = {
            "config": {
                "backend": args.backend,
                "model": client.model,
                "budget": args.budget,
                "n_train": len(train_cases),
                "n_test": len(test_cases),
                "seed": args.seed,
            },
            "metrics": serializable,
            "regret": {
                k: v for k, v in regret.items() if k != "per_case_regret"
            },
        }
        with open(save_dir / "full_results_nejm.json", "w") as f:
            json.dump(save_data, f, indent=2, default=str)
        logger.info(f"\nResults saved to {save_dir / 'full_results_nejm.json'}")

        # ---- Generate figures ----
        try:
            analyzer = ExperimentAnalyzer()
            analyzer.plot_regret_analysis(regret, "NEJM", "fig_regret_nejm")
            analyzer.print_regret_summary(regret)
        except Exception as e:
            logger.warning(f"Figure generation failed: {e}")

        return all_metrics, all_results


def main():
    parser = argparse.ArgumentParser(
        description="ActiveMedAgent Full Experiment"
    )
    parser.add_argument("--backend", default="openai")
    parser.add_argument("--n_train", type=int, default=50)
    parser.add_argument("--n_test", type=int, default=20)
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--phase", type=int, default=0,
        help="0=all, 1=collect, 2=train, 3=evaluate",
    )
    parser.add_argument(
        "--data_path",
        default="data/nejm/image_challenge_dataset_20231223.json",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    config.SEED = args.seed

    run_experiment(args)


if __name__ == "__main__":
    main()
