"""
Quick NEJM evaluation with the tool-use ActiveMedAgent.

Usage:
    python run_nejm_quick.py --n 20 --budget 2
    python run_nejm_quick.py --n 30 --budget 3 --backend openai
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
from evaluation import (
    evaluate_single_case,
    aggregate_metrics,
    compute_acquisition_efficiency,
    compute_regret_analysis,
    CaseMetrics,
)
from evaluation.analysis import ExperimentAnalyzer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ============================================================
# NEJM Case Builder
# ============================================================

def load_nejm_cases(data_path: Path, image_dir: Path, n: int = 20, seed: int = 42) -> list[MedicalCase]:
    with open(data_path, encoding="utf-8") as f:
        raw_data = json.load(f)

    cases_with_context = [e for e in raw_data if e.get("relevant_context") == "yes"]
    logger.info(f"Found {len(cases_with_context)}/{len(raw_data)} cases with clinical context")

    cases_with_images = []
    for entry in cases_with_context:
        dt = datetime.strptime(entry["date"], "%b-%d-%Y")
        img_path = image_dir / f"{dt.strftime('%Y%m%d')}.jpg"
        if img_path.exists():
            entry["_img_path"] = img_path
            cases_with_images.append(entry)

    logger.info(f"Found {len(cases_with_images)}/{len(cases_with_context)} cases with images")

    rng = random.Random(seed)
    sample = rng.sample(cases_with_images, min(n, len(cases_with_images)))
    cases = [c for c in (_build_case(e) for e in sample) if c is not None]
    return cases


def _parse_vignette(vignette: str) -> dict[str, str]:
    result = {"demographics": "", "chief_complaint": "", "medical_history": "", "exam_findings": "", "investigations": ""}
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
        if re.search(r'(?:hemoglobin|WBC|platelet|creatinine|glucose|CT|MRI|biopsy|mg/dL|mmol|laboratory)', sent, re.IGNORECASE):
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


def _build_case(entry: dict) -> MedicalCase | None:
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
        "image": ChannelData(name="image", channel_type="image",
                             description="The primary diagnostic image", value=img_b64),
    }
    requestable = {}
    descs = {
        "demographics": "Patient age, sex, and ethnicity if mentioned",
        "chief_complaint": "The presenting symptom(s) and their duration",
        "medical_history": "Past medical conditions, medications, family and social history",
        "exam_findings": "Physical examination results and observations",
        "investigations": "Laboratory values, imaging results, and test outcomes",
    }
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
        initial_channels=initial_channels, requestable_channels=requestable,
        candidates=options, ground_truth=gt_label,
        ground_truth_rank=options.index(gt_label) if gt_label in options else 0,
        metadata={"date": case_id, "votes": votes, "full_vignette": vignette},
    )


# ============================================================
# Runner
# ============================================================

def run_quick_eval(args):
    logger.info("=" * 60)
    logger.info("  ActiveMedAgent — NEJM Evaluation (tool-use)")
    logger.info("=" * 60)
    logger.info(f"  Backend: {args.backend}  |  Budget: K={args.budget}  |  Cases: {args.n}")
    logger.info("=" * 60)

    data_path = Path(args.data_path)
    image_dir = data_path.parent / "images"
    if not data_path.exists() or not image_dir.exists():
        logger.error("Data or images not found"); sys.exit(1)

    cases = load_nejm_cases(data_path, image_dir, n=args.n, seed=args.seed)
    logger.info(f"Loaded {len(cases)} cases")
    if not cases:
        sys.exit(1)

    client = create_client(args.backend)
    logger.info(f"Model: {client.model}")

    # ---- PASSIVE ----
    logger.info("\n--- PASSIVE (image only) ---")
    agent = ActiveMedAgent(client, budget=0)
    passive_results = []
    for case in tqdm(cases, desc="Passive", ncols=80):
        try:
            passive_results.append(agent.diagnose_passive(case))
        except Exception as e:
            logger.error(f"Failed {case.case_id}: {e}")
    passive_dm = aggregate_metrics([evaluate_single_case(r, c) for r, c in zip(passive_results, cases)], "nejm")
    logger.info(f"  Acc={passive_dm.top1_accuracy:.3f}, MRR={passive_dm.mrr:.3f}")

    # ---- ACTIVE ----
    logger.info(f"\n--- ACTIVE (K={args.budget}) ---")
    agent = ActiveMedAgent(client, budget=args.budget)
    active_results = []
    for case in tqdm(cases, desc=f"Active K={args.budget}", ncols=80):
        try:
            active_results.append(agent.diagnose(case))
        except Exception as e:
            logger.error(f"Failed {case.case_id}: {e}")
    active_dm = aggregate_metrics([evaluate_single_case(r, c) for r, c in zip(active_results, cases[:len(active_results)])], "nejm")
    logger.info(f"  Acc={active_dm.top1_accuracy:.3f}, MRR={active_dm.mrr:.3f}")

    # ---- Print reasoning traces ----
    logger.info("\n" + "=" * 70)
    logger.info("  ACTIVE AGENT REASONING TRACES")
    logger.info("=" * 70)
    for r, case in zip(active_results, cases):
        cm = evaluate_single_case(r, case)
        mark = "CORRECT" if cm.top1_correct else "WRONG"
        logger.info(f"\n  [{r.case_id}] GT: {case.ground_truth}")
        for step in r.steps:
            ch = step.requested_channel or "COMMIT"
            logger.info(f"    Step {step.step}: {ch}  (H={step.entropy:.2f} bits, IG={step.information_gain:.2f})")
            if step.reasoning:
                logger.info(f"      {step.reasoning[:150]}")
            if step.differential:
                top3 = step.differential[:3]
                logger.info(f"      Diff: {', '.join(f'{d['name'][:30]}({d['confidence']:.2f})' for d in top3)}")
        top1 = r.final_ranking[0]['name'] if r.final_ranking else "N/A"
        logger.info(f"    Final: {top1}  |  Acquired: {r.acquired_channels}  |  ** {mark} **")
    logger.info("=" * 70)

    # ---- ORACLE ----
    logger.info("\n--- ORACLE (all channels) ---")
    agent = ActiveMedAgent(client, budget=99)
    oracle_results = []
    for case in tqdm(cases, desc="Oracle", ncols=80):
        try:
            oracle_results.append(agent.diagnose_oracle(case))
        except Exception as e:
            logger.error(f"Failed {case.case_id}: {e}")
    oracle_dm = aggregate_metrics([evaluate_single_case(r, c) for r, c in zip(oracle_results, cases[:len(oracle_results)])], "nejm")
    logger.info(f"  Acc={oracle_dm.top1_accuracy:.3f}, MRR={oracle_dm.mrr:.3f}")

    # ---- Metrics ----
    ae = compute_acquisition_efficiency(active_dm.mrr, passive_dm.mrr, oracle_dm.mrr)
    min_len = min(len(active_results), len(oracle_results), len(cases))
    regret = compute_regret_analysis(active_results[:min_len], oracle_results[:min_len], cases[:min_len])

    # Cost
    active_tokens = sum(r.total_input_tokens + r.total_output_tokens for r in active_results)
    oracle_tokens = sum(r.total_input_tokens + r.total_output_tokens for r in oracle_results)
    passive_tokens = sum(r.total_input_tokens + r.total_output_tokens for r in passive_results)

    cases_active_ge_oracle = sum(
        1 for ar, orr, c in zip(active_results[:min_len], oracle_results[:min_len], cases[:min_len])
        if evaluate_single_case(ar, c).reciprocal_rank >= evaluate_single_case(orr, c).reciprocal_rank
        and evaluate_single_case(ar, c).reciprocal_rank > 0
    )
    cases_active_gt_oracle = sum(
        1 for ar, orr, c in zip(active_results[:min_len], oracle_results[:min_len], cases[:min_len])
        if evaluate_single_case(ar, c).reciprocal_rank > evaluate_single_case(orr, c).reciprocal_rank
    )

    # Info-theoretic
    trajectories = [r.belief_trajectory for r in active_results if r.belief_trajectory and r.belief_trajectory.states]
    mean_ig = np.mean([t.total_information_gain for t in trajectories]) if trajectories else 0
    mean_eff = np.mean([t.information_efficiency for t in trajectories]) if trajectories else 0

    # ---- Summary ----
    analyzer = ExperimentAnalyzer()
    analyzer.print_regret_summary(regret)

    logger.info("\n" + "=" * 70)
    logger.info("  FINAL SUMMARY")
    logger.info("=" * 70)
    logger.info(f"  Model: {client.model}  |  Cases: {len(cases)}")
    logger.info(f"  {'Condition':<15} {'Acc':>6} {'MRR':>6} {'Tokens':>10}")
    logger.info(f"  {'-'*40}")
    logger.info(f"  {'Passive':<15} {passive_dm.top1_accuracy:>6.3f} {passive_dm.mrr:>6.3f} {passive_tokens:>10,}")
    logger.info(f"  {'Active K='+str(args.budget):<15} {active_dm.top1_accuracy:>6.3f} {active_dm.mrr:>6.3f} {active_tokens:>10,}")
    logger.info(f"  {'Oracle':<15} {oracle_dm.top1_accuracy:>6.3f} {oracle_dm.mrr:>6.3f} {oracle_tokens:>10,}")
    logger.info(f"")
    logger.info(f"  Acquisition Efficiency:     {ae:.3f}")
    logger.info(f"  Active matches/beats Oracle: {cases_active_ge_oracle}/{min_len} ({cases_active_ge_oracle/max(min_len,1):.0%})")
    logger.info(f"  Active BEATS Oracle:         {cases_active_gt_oracle}/{min_len}")
    logger.info(f"  Mean info gain:              {mean_ig:.3f} bits")
    logger.info(f"  Mean info efficiency:        {mean_eff:.3f}")
    logger.info(f"  Mean channels acquired:      {active_dm.mean_channels_acquired:.1f}")

    acc_gap = oracle_dm.top1_accuracy - active_dm.top1_accuracy
    if acc_gap <= 0:
        logger.info(f"  ** ACTIVE >= ORACLE on accuracy! **")
    elif acc_gap <= 0.05:
        logger.info(f"  ** Active within 5% of Oracle **")
    else:
        logger.info(f"  Accuracy gap: {acc_gap:.1%}")
    logger.info("=" * 70)

    # Save
    save_data = {
        "config": {"backend": args.backend, "model": client.model, "budget": args.budget, "n_cases": len(cases)},
        "metrics": {
            "passive": asdict(passive_dm), "active": asdict(active_dm), "oracle": asdict(oracle_dm),
            "acquisition_efficiency": ae,
        },
        "regret": {k: v for k, v in regret.items() if k != "per_case_regret"},
        "info_theoretic": {"mean_ig": mean_ig, "mean_efficiency": mean_eff},
    }
    with open(config.RESULTS_DIR / "nejm_quick_eval.json", "w") as f:
        json.dump(save_data, f, indent=2, default=str)

    try:
        analyzer.plot_regret_analysis(regret, dataset_name="NEJM")
    except Exception as e:
        logger.warning(f"Figure failed: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="openai_mini", choices=["openai", "openai_mini", "anthropic", "together"])
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--budget", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_path", default="data/nejm/image_challenge_dataset_20231223.json")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    config.SEED = args.seed
    run_quick_eval(args)


if __name__ == "__main__":
    main()
