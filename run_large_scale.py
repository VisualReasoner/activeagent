"""
Large-scale evaluation with reasoning traces.

Runs on 200+ NEJM test cases with full reasoning capture.
Uses existing trajectories for policy training, focuses budget on evaluation.

Usage:
    python run_large_scale.py --n_test 200 --budget 3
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
    compute_regret_analysis,
    DatasetMetrics,
)
from statistical_tests import wilson_ci, paired_bootstrap_test

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---- NEJM loading (same as other scripts) ----

def _parse_vignette(vignette):
    result = {"demographics": "", "chief_complaint": "", "medical_history": "",
              "exam_findings": "", "investigations": ""}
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


def load_nejm_cases(data_path, image_dir, seed=42):
    with open(data_path, encoding="utf-8") as f:
        raw_data = json.load(f)
    cases_ctx = [e for e in raw_data if e.get("relevant_context") == "yes"]
    for entry in cases_ctx:
        dt = datetime.strptime(entry["date"], "%b-%d-%Y")
        entry["_img_path"] = image_dir / f"{dt.strftime('%Y%m%d')}.jpg"
    cases_img = [e for e in cases_ctx if e["_img_path"].exists()]
    rng = random.Random(seed)
    rng.shuffle(cases_img)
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
    requestable = {field: ChannelData(name=field, channel_type="text",
                                       description=descs[field], value=parsed.get(field, "Not mentioned."))
                   for field in descs}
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


def extract_reasoning_traces(results: list[AgentResult], cases: list[MedicalCase]) -> list[dict]:
    """Extract detailed reasoning traces for each case."""
    traces = []
    for result, case in zip(results, cases):
        cm = evaluate_single_case(result, case)
        trace = {
            "case_id": result.case_id,
            "ground_truth": case.ground_truth,
            "correct": cm.top1_correct,
            "top1_prediction": result.final_ranking[0]["name"] if result.final_ranking else "N/A",
            "rr": cm.reciprocal_rank,
            "n_channels": len(result.acquired_channels),
            "channels": result.acquired_channels,
            "committed_early": result.committed_early,
            "steps": [],
        }
        for step in result.steps:
            trace["steps"].append({
                "step": step.step,
                "action": step.requested_channel or "COMMIT",
                "reasoning": step.reasoning[:500] if step.reasoning else "",
                "entropy": step.entropy,
                "information_gain": step.information_gain,
                "differential_top3": [
                    {"name": d["name"][:50], "conf": d["confidence"]}
                    for d in (step.differential or [])[:3]
                ],
            })
        traces.append(trace)
    return traces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="openai")
    parser.add_argument("--n_test", type=int, default=200)
    parser.add_argument("--n_train", type=int, default=70)
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_path", default="data/nejm/image_challenge_dataset_20231223.json")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    save_dir = config.RESULTS_DIR / "large_scale"
    save_dir.mkdir(parents=True, exist_ok=True)

    data_path = Path(args.data_path)
    image_dir = data_path.parent / "images"

    # Load all available cases
    all_cases = load_nejm_cases(data_path, image_dir, seed=args.seed)
    logger.info(f"Total available: {len(all_cases)} cases")

    train_cases = all_cases[:args.n_train]
    test_cases = all_cases[args.n_train:args.n_train + args.n_test]
    logger.info(f"Using {len(train_cases)} train, {len(test_cases)} test")

    client = create_client(args.backend)

    # ---- Load policies ----
    traj_path = config.RESULTS_DIR / "full_experiment" / "trajectories_nejm.json"
    if not traj_path.exists():
        logger.error("No trajectories. Run run_full_experiment.py first.")
        sys.exit(1)

    with open(traj_path) as f:
        raw = json.load(f)
    trajectories = []
    for t in raw:
        steps = [TrajectoryStep(**s) for s in t.pop("steps")]
        trajectories.append(Trajectory(**t, steps=steps))
    logger.info(f"Loaded {len(trajectories)} trajectories for policy training")

    icl = RewardWeightedICL(trajectories, n_examples=3, min_reward=0.01)
    all_ch = set()
    all_ds = set()
    for t in trajectories:
        all_ds.add(t.dataset)
        for s in t.steps:
            all_ch.update(s.available_channels)
            if s.action != "COMMIT":
                all_ch.add(s.action)
    pnet = PolicyNetwork(sorted(all_ch), sorted(all_ds), hidden_dim=32)
    pnet.train(trajectories, lr=0.01, n_epochs=200, reward_temperature=2.0)

    reflective = SelfReflectivePolicy(client, "nejm")
    ref_path = config.RESULTS_DIR / "full_experiment" / "reflective_rules_nejm.json"
    if ref_path.exists():
        reflective.load_rules(ref_path)
    else:
        reflective.generate_rules_from_failures(trajectories)

    # ---- Run key conditions ----
    conditions = {
        "passive": lambda: ActiveMedAgent(client, budget=0),
        "zero_shot": lambda: ActiveMedAgent(client, budget=args.budget),
        "policy_net": lambda: LearnedAgent(
            client, "A", args.budget, "policy_net",
            icl_policy=icl, policy_net=pnet, reflective_policy=reflective,
        ),
        "oracle": lambda: ActiveMedAgent(client, budget=args.budget),
    }

    all_results = {}
    all_metrics = {}
    all_traces = {}

    for cond_name, make_agent in conditions.items():
        logger.info(f"\n{'='*50}")
        logger.info(f"Running: {cond_name} ({len(test_cases)} cases)")
        logger.info(f"{'='*50}")

        agent = make_agent()
        results = []
        for case in tqdm(test_cases, desc=cond_name, ncols=80):
            try:
                if cond_name == "passive":
                    results.append(agent.diagnose_passive(case))
                elif cond_name == "oracle":
                    results.append(agent.diagnose_oracle(case))
                else:
                    results.append(agent.diagnose(case))
            except Exception as e:
                logger.error(f"Failed {case.case_id}: {e}")

        n = min(len(results), len(test_cases))
        metrics = [evaluate_single_case(r, c) for r, c in zip(results[:n], test_cases[:n])]
        dm = aggregate_metrics(metrics, "nejm")

        all_results[cond_name] = results
        all_metrics[cond_name] = dm

        # Extract reasoning traces for active conditions
        if cond_name in ("zero_shot", "policy_net"):
            all_traces[cond_name] = extract_reasoning_traces(results[:n], test_cases[:n])

        logger.info(f"  Acc={dm.top1_accuracy:.3f} ({wilson_ci(int(round(dm.top1_accuracy * n)), n)})")
        logger.info(f"  MRR={dm.mrr:.3f} CI=({dm.mrr_ci[0]:.3f}, {dm.mrr_ci[1]:.3f})")

    # ---- Statistical tests ----
    logger.info(f"\n{'='*70}")
    logger.info("STATISTICAL SIGNIFICANCE")
    logger.info(f"{'='*70}")

    # Active vs Passive
    n = min(len(all_results["zero_shot"]), len(all_results["passive"]))
    zs_correct = np.array([
        int(evaluate_single_case(r, c).top1_correct)
        for r, c in zip(all_results["zero_shot"][:n], test_cases[:n])
    ])
    passive_correct = np.array([
        int(evaluate_single_case(r, c).top1_correct)
        for r, c in zip(all_results["passive"][:n], test_cases[:n])
    ])
    zs_rr = np.array([
        evaluate_single_case(r, c).reciprocal_rank
        for r, c in zip(all_results["zero_shot"][:n], test_cases[:n])
    ])
    passive_rr = np.array([
        evaluate_single_case(r, c).reciprocal_rank
        for r, c in zip(all_results["passive"][:n], test_cases[:n])
    ])

    from statistical_tests import mcnemar_test
    mcn = mcnemar_test(zs_correct, passive_correct)
    boot = paired_bootstrap_test(zs_rr, passive_rr)
    logger.info(f"\nZero-Shot vs Passive:")
    logger.info(f"  McNemar: p={mcn['p_value']:.4f} ({mcn['interpretation']})")
    logger.info(f"  Bootstrap MRR diff: {boot['observed_diff']:+.3f} CI={boot['ci_95']}, p={boot['p_value']:.4f}")

    # PolicyNet vs Zero-Shot
    if "policy_net" in all_results:
        n2 = min(len(all_results["policy_net"]), len(all_results["zero_shot"]))
        pn_correct = np.array([
            int(evaluate_single_case(r, c).top1_correct)
            for r, c in zip(all_results["policy_net"][:n2], test_cases[:n2])
        ])
        pn_rr = np.array([
            evaluate_single_case(r, c).reciprocal_rank
            for r, c in zip(all_results["policy_net"][:n2], test_cases[:n2])
        ])

        mcn2 = mcnemar_test(pn_correct, zs_correct[:n2])
        boot2 = paired_bootstrap_test(pn_rr, zs_rr[:n2])
        logger.info(f"\nPolicyNet vs Zero-Shot:")
        logger.info(f"  McNemar: p={mcn2['p_value']:.4f} ({mcn2['interpretation']})")
        logger.info(f"  Bootstrap MRR diff: {boot2['observed_diff']:+.3f} CI={boot2['ci_95']}, p={boot2['p_value']:.4f}")

    # ---- Summary ----
    passive_mrr = all_metrics["passive"].mrr
    oracle_mrr = all_metrics["oracle"].mrr

    logger.info(f"\n{'='*70}")
    logger.info(f"FINAL RESULTS (n={len(test_cases)})")
    logger.info(f"{'='*70}")
    logger.info(f"{'Method':<15} {'Acc':>8} {'95% CI':>20} {'MRR':>8} {'95% CI':>20} {'AE':>8}")
    logger.info("-" * 85)

    for name in ["passive", "zero_shot", "policy_net", "oracle"]:
        if name not in all_metrics:
            continue
        m = all_metrics[name]
        ae = compute_acquisition_efficiency(m.mrr, passive_mrr, oracle_mrr)
        n_c = int(round(m.top1_accuracy * m.n_cases))
        acc_ci = wilson_ci(n_c, m.n_cases)
        logger.info(
            f"  {name:<15} {m.top1_accuracy:>7.3f} ({acc_ci[0]:.3f}-{acc_ci[1]:.3f})      "
            f"{m.mrr:>7.3f} ({m.mrr_ci[0]:.3f}-{m.mrr_ci[1]:.3f})      "
            f"{ae:>7.3f}"
        )
    logger.info(f"{'='*70}")

    # ---- Save ----
    save_data = {
        "config": {
            "backend": args.backend, "model": client.model,
            "budget": args.budget, "n_train": len(train_cases),
            "n_test": len(test_cases),
        },
        "metrics": {k: asdict(v) for k, v in all_metrics.items()},
    }
    with open(save_dir / "large_scale_results.json", "w") as f:
        json.dump(save_data, f, indent=2, default=str)

    # Save reasoning traces
    with open(save_dir / "reasoning_traces.json", "w") as f:
        json.dump(all_traces, f, indent=2, default=str)

    logger.info(f"Saved to {save_dir}")

    # Print sample reasoning traces
    logger.info(f"\n{'='*70}")
    logger.info("SAMPLE REASONING TRACES (first 5 cases)")
    logger.info(f"{'='*70}")
    if "zero_shot" in all_traces:
        for trace in all_traces["zero_shot"][:5]:
            mark = "CORRECT" if trace["correct"] else "WRONG"
            logger.info(f"\n[{trace['case_id']}] GT: {trace['ground_truth'][:60]}")
            logger.info(f"  Prediction: {trace['top1_prediction'][:60]}  ** {mark} **")
            for step in trace["steps"]:
                logger.info(f"  Step {step['step']}: {step['action']}")
                logger.info(f"    Reasoning: {step['reasoning'][:200]}")
                if step["differential_top3"]:
                    diff_str = ", ".join(
                        f"{d['name'][:25]}({d['conf']:.2f})"
                        for d in step["differential_top3"]
                    )
                    logger.info(f"    Differential: {diff_str}")
                logger.info(f"    H={step['entropy']:.2f} bits, IG={step['information_gain']:.2f}")


if __name__ == "__main__":
    main()
