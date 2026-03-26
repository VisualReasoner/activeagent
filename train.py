"""
Full Training Pipeline for ActiveMedAgent.

Phase 1: Trajectory Collection
  - Run zero-shot agent on training split
  - Record (state, action, reward) per step
  - This uses the VLM API for both acquisition decisions AND intermediate evaluation

Phase 2: Policy Training
  - Approach A: RewardWeightedICL — index good decisions for few-shot retrieval
  - Approach B: PolicyNetwork — train MLP on CPU from trajectory features
  - Approach C: SelfReflectivePolicy — VLM self-critiques failures → generates rules

Phase 3: Evaluation
  - Run each learned policy on held-out test split
  - Compare against zero-shot, fixed-order, and oracle baselines
  - Generate all paper figures

Usage:
    # Full pipeline
    python train.py --dataset all --backend openai --budget 3

    # Just collect trajectories (Phase 1)
    python train.py --dataset nejm --phase 1

    # Train from existing trajectories (Phase 2)
    python train.py --dataset nejm --phase 2 --trajectory_path results/trajectories_nejm.json

    # Evaluate learned policies (Phase 3)
    python train.py --dataset nejm --phase 3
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
from datasets import load_dataset, DATASET_REGISTRY
from datasets.base import MedicalCase
from trajectory import TrajectoryCollector, Trajectory
from policy import RewardWeightedICL, PolicyNetwork, SelfReflectivePolicy
from prompts import get_prompt_variant
from evaluation import (
    evaluate_single_case,
    aggregate_metrics,
    compute_acquisition_efficiency,
)
from evaluation.analysis import ExperimentAnalyzer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ================================================================
# Data Splitting
# ================================================================

def train_test_split(
    cases: list[MedicalCase],
    train_ratio: float = 0.7,
    seed: int = 42,
) -> tuple[list[MedicalCase], list[MedicalCase]]:
    """Split cases into train/test with deterministic seed."""
    rng = random.Random(seed)
    shuffled = list(cases)
    rng.shuffle(shuffled)
    split_idx = int(len(shuffled) * train_ratio)
    return shuffled[:split_idx], shuffled[split_idx:]


# ================================================================
# Phase 1: Trajectory Collection
# ================================================================

def phase1_collect(
    client: BaseVLMClient,
    cases: list[MedicalCase],
    prompt_variant: str,
    budget: int,
    save_dir: Path,
    dataset_name: str,
    max_cases: int = None,
) -> list[Trajectory]:
    """Collect trajectories from zero-shot agent."""
    logger.info(f"\n{'='*60}")
    logger.info(f"PHASE 1: Trajectory Collection ({dataset_name})")
    logger.info(f"  Cases: {len(cases)}, Budget: {budget}")
    logger.info(f"{'='*60}")

    if max_cases:
        cases = cases[:max_cases]

    collector = TrajectoryCollector(client, prompt_variant, budget)
    save_path = save_dir / f"trajectories_{dataset_name}.json"
    trajectories = collector.collect_dataset(cases, save_path=save_path)

    return trajectories


# ================================================================
# Phase 2: Policy Training
# ================================================================

def phase2_train(
    client: BaseVLMClient,
    trajectories: list[Trajectory],
    dataset_name: str,
    save_dir: Path,
) -> dict:
    """
    Train all three policy types from collected trajectories.

    Returns dict of trained policy objects.
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"PHASE 2: Policy Training ({dataset_name})")
    logger.info(f"  Trajectories: {len(trajectories)}")
    logger.info(f"{'='*60}")

    policies = {}

    # ---- Approach A: Reward-Weighted ICL ----
    logger.info("\n--- Training RewardWeightedICL ---")
    icl_policy = RewardWeightedICL(trajectories, n_examples=3, min_reward=0.01)
    policies["icl"] = icl_policy
    logger.info(
        f"  Indexed {len(icl_policy.good_decisions)} good, "
        f"{len(icl_policy.bad_decisions)} bad decisions"
    )

    # ---- Approach B: Policy Network ----
    logger.info("\n--- Training PolicyNetwork ---")
    all_channels = set()
    all_datasets = set()
    for traj in trajectories:
        all_datasets.add(traj.dataset)
        for step in traj.steps:
            all_channels.update(step.available_channels)
            if step.action != "COMMIT":
                all_channels.add(step.action)

    policy_net = PolicyNetwork(
        all_channels=sorted(all_channels),
        all_datasets=sorted(all_datasets),
        hidden_dim=32,
    )
    policy_net.train(
        trajectories,
        lr=0.01,
        n_epochs=100,
        reward_temperature=2.0,
    )
    policy_net.save(save_dir / f"policy_net_{dataset_name}.npz")
    policies["policy_net"] = policy_net

    # ---- Approach C: Self-Reflective Policy ----
    logger.info("\n--- Training SelfReflectivePolicy ---")
    reflective = SelfReflectivePolicy(client, dataset_name)
    rules = reflective.generate_rules_from_failures(trajectories, n_failure_examples=10)
    reflective.save_rules(save_dir / f"reflective_rules_{dataset_name}.json")
    policies["reflective"] = reflective

    return policies


# ================================================================
# Phase 3: Evaluation with Learned Policies
# ================================================================

class LearnedAgent(ActiveMedAgent):
    """
    Agent that uses a learned acquisition policy instead of zero-shot VLM decisions.

    All three approaches integrate with the tool-use architecture:
      - "icl": Injects few-shot examples into the system prompt, then runs
        the standard tool-use agent. The VLM sees examples of good past
        acquisitions before making its own decision via tool calls.
      - "policy_net": The MLP selects which channel to acquire; the VLM
        still produces the final diagnosis via tool call.
      - "reflective": Injects self-generated rules into the system prompt,
        then runs the standard tool-use agent.
    """

    def __init__(
        self,
        client: BaseVLMClient,
        prompt_variant: str,
        budget: int,
        policy_type: str,
        icl_policy: RewardWeightedICL = None,
        policy_net: PolicyNetwork = None,
        reflective_policy: SelfReflectivePolicy = None,
    ):
        super().__init__(client, prompt_variant, budget)
        self.policy_type = policy_type
        self.icl_policy = icl_policy
        self.policy_net_model = policy_net
        self.reflective_policy = reflective_policy
        # Store the original system prompt for modification
        from agent import SYSTEM_PROMPT_FULL, SYSTEM_PROMPT_CONDENSED
        self._original_system_full = SYSTEM_PROMPT_FULL
        self._original_system_condensed = SYSTEM_PROMPT_CONDENSED

    def diagnose(self, case: MedicalCase) -> AgentResult:
        """Run diagnosis with the learned policy."""
        if self.policy_type == "reflective":
            return self._diagnose_with_reflective(case)
        elif self.policy_type == "icl":
            return self._diagnose_with_icl(case)
        elif self.policy_type == "policy_net":
            return self._diagnose_with_policy_net(case)
        else:
            return super().diagnose(case)

    def _diagnose_with_reflective(self, case: MedicalCase) -> AgentResult:
        """
        Diagnose using self-reflective enhanced system prompt.

        Injects learned acquisition rules into the system prompt, then
        runs the standard tool-use agent. The VLM sees rules like
        "IF uncertain about X THEN request Y" before making decisions.
        """
        import agent as agent_module

        # Temporarily patch the system prompts with learned rules
        original_full = agent_module.SYSTEM_PROMPT_FULL
        original_condensed = agent_module.SYSTEM_PROMPT_CONDENSED

        enhanced_full = self.reflective_policy.get_enhanced_system_prompt(
            original_full
        )
        enhanced_condensed = self.reflective_policy.get_enhanced_system_prompt(
            original_condensed
        )

        agent_module.SYSTEM_PROMPT_FULL = enhanced_full
        agent_module.SYSTEM_PROMPT_CONDENSED = enhanced_condensed
        try:
            result = super().diagnose(case)
        finally:
            agent_module.SYSTEM_PROMPT_FULL = original_full
            agent_module.SYSTEM_PROMPT_CONDENSED = original_condensed
        return result

    def _diagnose_with_icl(self, case: MedicalCase) -> AgentResult:
        """
        Diagnose using reward-weighted in-context examples.

        Injects successful acquisition examples into the system prompt,
        then runs the standard tool-use agent. The VLM sees concrete
        examples of "when uncertain about X, requesting Y helped" before
        making its own tool calls.
        """
        import agent as agent_module

        # Build ICL examples text
        examples = self.icl_policy.get_few_shot_examples(case, [])

        if examples:
            icl_injection = (
                "\n\nACQUISITION EXAMPLES FROM SIMILAR PAST CASES:\n"
                + examples
            )
        else:
            icl_injection = ""

        # Temporarily patch system prompts
        original_full = agent_module.SYSTEM_PROMPT_FULL
        original_condensed = agent_module.SYSTEM_PROMPT_CONDENSED

        agent_module.SYSTEM_PROMPT_FULL = original_full + icl_injection
        agent_module.SYSTEM_PROMPT_CONDENSED = (
            original_condensed + icl_injection
        )
        try:
            result = super().diagnose(case)
        finally:
            agent_module.SYSTEM_PROMPT_FULL = original_full
            agent_module.SYSTEM_PROMPT_CONDENSED = original_condensed
        return result

    def _diagnose_with_policy_net(self, case: MedicalCase) -> AgentResult:
        """
        Diagnose using the MLP policy for channel selection.

        The MLP decides which channels to acquire based on learned features.
        The VLM still produces the final diagnosis via tool call with all
        acquired information.
        """
        result = AgentResult(
            case_id=case.case_id,
            dataset=case.dataset,
            prompt_variant=self.prompt_variant,
            backend=self.client.model,
            budget=self.budget if self.budget is not None else len(case.requestable_names),
        )

        acquired = []

        for step_idx in range(result.budget):
            available = [
                n for n in case.requestable_names if n not in acquired
            ]
            if not available:
                break

            # Get current differential from VLM
            current_ranking, resp = self.get_diagnosis_at_state(
                case, acquired
            )
            result.total_latency_ms += resp.latency_ms
            result.total_input_tokens += resp.input_tokens
            result.total_output_tokens += resp.output_tokens

            # Use policy network to select channel
            action = self.policy_net_model.get_action(
                case, acquired, current_ranking, step_idx
            )

            if action == "COMMIT" or action not in available:
                result.committed_early = True
                result.final_ranking = current_ranking
                break

            acquired.append(action)
            result.acquired_channels.append(action)

        # Final diagnosis with all acquired info
        if not result.committed_early or not result.final_ranking:
            final_ranking, resp = self.get_diagnosis_at_state(
                case, acquired
            )
            result.final_ranking = final_ranking
            result.total_latency_ms += resp.latency_ms
            result.total_input_tokens += resp.input_tokens
            result.total_output_tokens += resp.output_tokens

        result.acquired_channels = acquired
        return result


def phase3_evaluate(
    client: BaseVLMClient,
    test_cases: list[MedicalCase],
    policies: dict,
    prompt_variant: str,
    budget: int,
    dataset_name: str,
    max_cases: int = None,
) -> dict:
    """Evaluate all policies on the test split."""
    logger.info(f"\n{'='*60}")
    logger.info(f"PHASE 3: Evaluation ({dataset_name})")
    logger.info(f"  Test cases: {len(test_cases)}, Budget: {budget}")
    logger.info(f"{'='*60}")

    if max_cases:
        test_cases = test_cases[:max_cases]

    all_results = {}

    # Baselines
    for condition_name, method in [
        ("zero_shot", "active"),
        ("passive", "passive"),
        ("oracle", "oracle"),
        ("fixed_order", "fixed_order"),
    ]:
        logger.info(f"\n  Running {condition_name}...")
        agent = ActiveMedAgent(client, prompt_variant, budget)
        results = []
        for case in tqdm(test_cases, desc=condition_name, ncols=80):
            try:
                if method == "passive":
                    r = agent.diagnose_passive(case)
                elif method == "oracle":
                    r = agent.diagnose_oracle(case)
                elif method == "fixed_order":
                    r = agent.diagnose_fixed_order(case)
                else:
                    r = agent.diagnose(case)
                results.append(r)
            except Exception as e:
                logger.error(f"Failed on {case.case_id}: {e}")

        metrics = [evaluate_single_case(r, c) for r, c in zip(results, test_cases[:len(results)])]
        dm = aggregate_metrics(metrics, dataset_name)
        all_results[condition_name] = {"results": results, "metrics": dm}
        logger.info(f"  {condition_name}: Acc={dm.top1_accuracy:.3f}, MRR={dm.mrr:.3f}")

    # Learned policies
    for policy_name, policy_obj in policies.items():
        logger.info(f"\n  Running learned policy: {policy_name}...")
        agent = LearnedAgent(
            client, prompt_variant, budget,
            policy_type=policy_name,
            icl_policy=policies.get("icl"),
            policy_net=policies.get("policy_net"),
            reflective_policy=policies.get("reflective"),
        )
        results = []
        for case in tqdm(test_cases, desc=policy_name, ncols=80):
            try:
                r = agent.diagnose(case)
                results.append(r)
            except Exception as e:
                logger.error(f"Failed on {case.case_id}: {e}")

        metrics = [evaluate_single_case(r, c) for r, c in zip(results, test_cases[:len(results)])]
        dm = aggregate_metrics(metrics, dataset_name)
        all_results[policy_name] = {"results": results, "metrics": dm}
        logger.info(f"  {policy_name}: Acc={dm.top1_accuracy:.3f}, MRR={dm.mrr:.3f}")

    # ---- Summary ----
    logger.info(f"\n{'='*60}")
    logger.info(f"RESULTS SUMMARY ({dataset_name})")
    logger.info(f"{'='*60}")
    logger.info(f"{'Method':<20} {'Top-1 Acc':>10} {'MRR':>10} {'AE':>10}")
    logger.info("-" * 55)

    passive_mrr = all_results["passive"]["metrics"].mrr
    oracle_mrr = all_results["oracle"]["metrics"].mrr

    for name in ["passive", "zero_shot", "fixed_order", "icl", "policy_net", "reflective", "oracle"]:
        if name not in all_results:
            continue
        m = all_results[name]["metrics"]
        ae = compute_acquisition_efficiency(m.mrr, passive_mrr, oracle_mrr)
        logger.info(f"{name:<20} {m.top1_accuracy:>10.3f} {m.mrr:>10.3f} {ae:>10.3f}")

    return all_results


# ================================================================
# Main Pipeline
# ================================================================

def run_pipeline(args):
    """Run the full train → learn → evaluate pipeline."""
    save_dir = config.RESULTS_DIR / "training"
    save_dir.mkdir(parents=True, exist_ok=True)

    datasets_to_run = (
        list(DATASET_REGISTRY.keys()) if args.dataset == ["all"]
        else args.dataset
    )

    client = create_client(args.backend)

    for ds_name in datasets_to_run:
        logger.info(f"\n\n{'#'*70}")
        logger.info(f"# DATASET: {ds_name}")
        logger.info(f"{'#'*70}")

        # Load dataset
        dataset = load_dataset(ds_name)
        if ds_name == "nejm":
            dataset.vlm_client = client
        cases = dataset.load()

        if args.max_cases:
            cases = cases[:args.max_cases]

        # Split
        train_cases, test_cases = train_test_split(cases, train_ratio=0.7, seed=config.SEED)
        logger.info(f"Split: {len(train_cases)} train, {len(test_cases)} test")

        # Phase 1: Collect trajectories on training set
        if args.phase in (0, 1):
            trajectories = phase1_collect(
                client, train_cases, args.prompt_variant, args.budget,
                save_dir, ds_name, max_cases=args.max_train,
            )
        else:
            # Load existing trajectories
            traj_path = save_dir / f"trajectories_{ds_name}.json"
            if traj_path.exists():
                with open(traj_path) as f:
                    raw = json.load(f)
                trajectories = []
                for t in raw:
                    steps = [TrajectoryStep(**s) for s in t.pop("steps")]
                    trajectories.append(Trajectory(**t, steps=steps))
                logger.info(f"Loaded {len(trajectories)} trajectories from {traj_path}")
            else:
                logger.error(f"No trajectories found at {traj_path}. Run Phase 1 first.")
                continue

        # Phase 2: Train policies
        if args.phase in (0, 2):
            policies = phase2_train(client, trajectories, ds_name, save_dir)
        else:
            policies = {}

        # Phase 3: Evaluate
        if args.phase in (0, 3):
            results = phase3_evaluate(
                client, test_cases, policies, args.prompt_variant,
                args.budget, ds_name, max_cases=args.max_test,
            )

            # Save results
            serializable = {}
            for name, data in results.items():
                serializable[name] = {
                    "metrics": asdict(data["metrics"]),
                    "n_results": len(data["results"]),
                }
            analyzer = ExperimentAnalyzer()
            analyzer.save_results(serializable, f"training_results_{ds_name}")


def main():
    parser = argparse.ArgumentParser(description="ActiveMedAgent Training Pipeline")
    parser.add_argument(
        "--dataset", nargs="+", default=["all"],
        choices=["all", "midas", "nejm", "olives"],
    )
    parser.add_argument("--backend", default="openai", choices=["openai", "anthropic", "together"])
    parser.add_argument("--prompt_variant", default="A", choices=["A", "B", "C"])
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument(
        "--phase", type=int, default=0,
        help="0=all phases, 1=collect only, 2=train only, 3=evaluate only",
    )
    parser.add_argument("--max_cases", type=int, default=None, help="Total cases to use")
    parser.add_argument("--max_train", type=int, default=None, help="Max training cases for Phase 1")
    parser.add_argument("--max_test", type=int, default=None, help="Max test cases for Phase 3")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    config.SEED = args.seed

    run_pipeline(args)


if __name__ == "__main__":
    main()
