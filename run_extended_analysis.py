"""
Extended analysis: larger test set + prompt robustness.

1. Re-uses existing 70 trajectories for policy training
2. Runs Phase 3 on 50 test cases (larger than previous 30)
3. Runs prompt variants B and C on the test set (zero-shot only)
4. Computes prompt agreement metrics
"""
import argparse
import json
import logging
import random
import sys
import re
from datetime import datetime
from pathlib import Path
from dataclasses import asdict

import numpy as np
from tqdm import tqdm

import config
from api_client import create_client, encode_image_to_base64
from agent import ActiveMedAgent, AgentResult
from datasets.base import MedicalCase, ChannelData
from trajectory import Trajectory, TrajectoryStep
from policy import RewardWeightedICL, PolicyNetwork, SelfReflectivePolicy
from train import LearnedAgent
from evaluation import (
    evaluate_single_case,
    aggregate_metrics,
    compute_acquisition_efficiency,
    compute_acquisition_precision,
    compute_prompt_agreement,
    compute_regret_analysis,
    CaseMetrics,
    DatasetMetrics,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---- NEJM case loading (same as run_full_experiment.py) ----

def _parse_vignette(vignette):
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
        if re.search(r'(?:hemoglobin|WBC|platelet|creatinine|glucose|CT|MRI|biopsy|mg/dL|mmol|laboratory|level)', sent, re.IGNORECASE):
            result["investigations"] = (result["investigations"] + " " + sent).strip()
        elif re.search(r'(?:examination|exam|palpat|auscult|vital|temperature|tender|swollen|blood pressure)', sent, re.IGNORECASE):
            result["exam_findings"] = (result["exam_findings"] + " " + sent).strip()
        elif re.search(r'(?:history|previous|medication|taking|diagnosed|smok|alcohol|family|surgery)', sent, re.IGNORECASE):
            result["medical_history"] = (result["medical_history"] + " " + sent).strip()
        else:
            result["chief_complaint"] = (result["chief_complaint"] + " " + sent).strip()
    for k in result:
        if not result[k]:
            result[k] = "Not mentioned."
    return result


def load_nejm_cases(data_path, image_dir, n=None, seed=42):
    with open(data_path, encoding="utf-8") as f:
        raw_data = json.load(f)
    cases_ctx = [e for e in raw_data if e.get("relevant_context") == "yes"]
    for entry in cases_ctx:
        dt = datetime.strptime(entry["date"], "%b-%d-%Y")
        entry["_img_path"] = image_dir / f"{dt.strftime('%Y%m%d')}.jpg"
    cases_img = [e for e in cases_ctx if e["_img_path"].exists()]
    rng = random.Random(seed)
    rng.shuffle(cases_img)
    if n:
        cases_img = cases_img[:n]
    return [c for c in (_build_case(e) for e in cases_img) if c is not None]


def _build_case(entry):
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
    initial = {"image": ChannelData(name="image", channel_type="image",
                                     description="The primary diagnostic image", value=img_b64)}
    descs = {
        "demographics": "Patient age, sex, and ethnicity if mentioned",
        "chief_complaint": "The presenting symptom(s) and their duration",
        "medical_history": "Past medical conditions, medications, family and social history",
        "exam_findings": "Physical examination results and observations",
        "investigations": "Laboratory values, imaging results, and test outcomes",
    }
    requestable = {}
    for field in ["demographics", "chief_complaint", "medical_history", "exam_findings", "investigations"]:
        requestable[field] = ChannelData(name=field, channel_type="text",
                                          description=descs[field], value=parsed.get(field, "Not mentioned."))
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
        initial_channels=initial, requestable_channels=requestable,
        candidates=options, ground_truth=gt_label,
        ground_truth_rank=options.index(gt_label) if gt_label in options else 0,
        metadata={"date": case_id, "votes": votes, "full_vignette": vignette},
    )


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="openai")
    parser.add_argument("--n_total", type=int, default=120,
                        help="Total cases to load (70 train + 50 test)")
    parser.add_argument("--n_train", type=int, default=70)
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_path", default="data/nejm/image_challenge_dataset_20231223.json")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    save_dir = config.RESULTS_DIR / "extended_analysis"
    save_dir.mkdir(parents=True, exist_ok=True)

    data_path = Path(args.data_path)
    image_dir = data_path.parent / "images"
    all_cases = load_nejm_cases(data_path, image_dir, n=args.n_total, seed=args.seed)
    logger.info(f"Loaded {len(all_cases)} cases")

    train_cases = all_cases[:args.n_train]
    test_cases = all_cases[args.n_train:]
    logger.info(f"Split: {len(train_cases)} train, {len(test_cases)} test")

    client = create_client(args.backend)

    # ---- Load existing trajectories ----
    traj_path = config.RESULTS_DIR / "full_experiment" / "trajectories_nejm.json"
    if traj_path.exists():
        with open(traj_path) as f:
            raw = json.load(f)
        trajectories = []
        for t in raw:
            steps = [TrajectoryStep(**s) for s in t.pop("steps")]
            trajectories.append(Trajectory(**t, steps=steps))
        logger.info(f"Loaded {len(trajectories)} existing trajectories")
    else:
        logger.error("No trajectories found. Run run_full_experiment.py first.")
        sys.exit(1)

    # ---- Train policies ----
    icl_policy = RewardWeightedICL(trajectories, n_examples=3, min_reward=0.01)

    all_channels = set()
    all_datasets = set()
    for traj in trajectories:
        all_datasets.add(traj.dataset)
        for step in traj.steps:
            all_channels.update(step.available_channels)
            if step.action != "COMMIT":
                all_channels.add(step.action)

    policy_net = PolicyNetwork(sorted(all_channels), sorted(all_datasets), hidden_dim=32)
    policy_net.train(trajectories, lr=0.01, n_epochs=200, reward_temperature=2.0)

    reflective = SelfReflectivePolicy(client, "nejm")
    ref_path = config.RESULTS_DIR / "full_experiment" / "reflective_rules_nejm.json"
    if ref_path.exists():
        reflective.load_rules(ref_path)
    else:
        reflective.generate_rules_from_failures(trajectories, n_failure_examples=15)

    policies = {"icl": icl_policy, "policy_net": policy_net, "reflective": reflective}

    # ================================================================
    # Part 1: Larger test set evaluation (all 7 conditions)
    # ================================================================
    logger.info(f"\n{'='*70}")
    logger.info(f"PART 1: LARGER TEST SET ({len(test_cases)} cases)")
    logger.info(f"{'='*70}")

    all_metrics = {}
    all_results = {}

    agent = ActiveMedAgent(client, budget=args.budget)

    for cond_name, method in [
        ("passive", "passive"), ("zero_shot", "active"),
        ("fixed_order", "fixed_order"), ("oracle", "oracle"),
    ]:
        logger.info(f"\n--- {cond_name} ---")
        results = run_condition(agent, test_cases, method, cond_name)
        n = min(len(results), len(test_cases))
        metrics = [evaluate_single_case(r, c) for r, c in zip(results[:n], test_cases[:n])]
        dm = aggregate_metrics(metrics, "nejm")
        all_results[cond_name] = results
        all_metrics[cond_name] = dm
        logger.info(f"  Acc={dm.top1_accuracy:.3f}, MRR={dm.mrr:.3f}")

    for policy_name in ["icl", "policy_net", "reflective"]:
        logger.info(f"\n--- {policy_name} ---")
        learned = LearnedAgent(
            client, "A", args.budget, policy_type=policy_name,
            icl_policy=policies.get("icl"), policy_net=policies.get("policy_net"),
            reflective_policy=policies.get("reflective"),
        )
        results = run_condition(learned, test_cases, "active", policy_name)
        n = min(len(results), len(test_cases))
        metrics = [evaluate_single_case(r, c) for r, c in zip(results[:n], test_cases[:n])]
        dm = aggregate_metrics(metrics, "nejm")
        all_results[policy_name] = results
        all_metrics[policy_name] = dm
        logger.info(f"  Acc={dm.top1_accuracy:.3f}, MRR={dm.mrr:.3f}")

    # ================================================================
    # Part 2: Prompt Robustness (variants B and C on zero-shot)
    # ================================================================
    logger.info(f"\n{'='*70}")
    logger.info("PART 2: PROMPT ROBUSTNESS")
    logger.info(f"{'='*70}")

    prompt_results = {"A": all_results["zero_shot"]}

    for variant in ["B", "C"]:
        logger.info(f"\n--- Prompt Variant {variant} (zero-shot) ---")
        agent_v = ActiveMedAgent(client, prompt_variant=variant, budget=args.budget)
        results = run_condition(agent_v, test_cases, "active", f"Variant-{variant}")
        n = min(len(results), len(test_cases))
        metrics = [evaluate_single_case(r, c) for r, c in zip(results[:n], test_cases[:n])]
        dm = aggregate_metrics(metrics, "nejm")
        prompt_results[variant] = results
        all_metrics[f"variant_{variant}"] = dm
        logger.info(f"  Acc={dm.top1_accuracy:.3f}, MRR={dm.mrr:.3f}")

    # Prompt agreement
    agreement = compute_prompt_agreement(prompt_results)
    logger.info(f"\nPrompt Agreement:")
    logger.info(f"  Top-1 Agreement: {agreement['top1_agreement']:.3f}")
    logger.info(f"  Acquisition Agreement: {agreement['acquisition_agreement']:.3f}")
    logger.info(f"  Cases compared: {agreement['n_cases_compared']}")

    # ================================================================
    # Summary
    # ================================================================
    passive_mrr = all_metrics["passive"].mrr
    oracle_mrr = all_metrics["oracle"].mrr

    logger.info(f"\n{'='*70}")
    logger.info(f"RESULTS SUMMARY (n={len(test_cases)} test cases)")
    logger.info(f"{'='*70}")
    logger.info(f"{'Method':<20} {'Acc':>8} {'Acc CI':>20} {'MRR':>8} {'MRR CI':>20} {'AE':>8}")
    logger.info("-" * 90)

    for name in ["passive", "zero_shot", "fixed_order", "icl", "policy_net", "reflective", "oracle",
                  "variant_B", "variant_C"]:
        if name not in all_metrics:
            continue
        m = all_metrics[name]
        ae = compute_acquisition_efficiency(m.mrr, passive_mrr, oracle_mrr)
        acc_ci = m.top1_accuracy_ci
        mrr_ci = m.mrr_ci
        logger.info(
            f"  {name:<20} {m.top1_accuracy:>7.3f} "
            f"({acc_ci[0]:.3f},{acc_ci[1]:.3f})   "
            f"{m.mrr:>7.3f} ({mrr_ci[0]:.3f},{mrr_ci[1]:.3f})   "
            f"{ae:>7.3f}"
        )

    logger.info(f"\nPrompt Robustness:")
    logger.info(f"  Variant A: Acc={all_metrics.get('zero_shot', all_metrics.get('passive')).top1_accuracy:.3f}")
    if "variant_B" in all_metrics:
        logger.info(f"  Variant B: Acc={all_metrics['variant_B'].top1_accuracy:.3f}")
    if "variant_C" in all_metrics:
        logger.info(f"  Variant C: Acc={all_metrics['variant_C'].top1_accuracy:.3f}")
    logger.info(f"  Agreement: {agreement}")

    logger.info(f"{'='*70}")

    # Save
    save_data = {
        "config": {
            "backend": args.backend, "model": client.model,
            "budget": args.budget, "n_train": len(train_cases),
            "n_test": len(test_cases),
        },
        "metrics": {k: asdict(v) for k, v in all_metrics.items()},
        "prompt_agreement": agreement,
    }
    with open(save_dir / "extended_results_nejm.json", "w") as f:
        json.dump(save_data, f, indent=2, default=str)
    logger.info(f"Saved to {save_dir / 'extended_results_nejm.json'}")


if __name__ == "__main__":
    main()
