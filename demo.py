"""
Demo / Dry-run script for ActiveMedAgent.

Creates synthetic medical cases (no real data needed) and runs the full
agent pipeline end-to-end. Use this to:
  1. Verify your API keys work
  2. Understand the pipeline before plugging in real datasets
  3. Debug prompt/parsing issues

Usage:
    python demo.py --backend openai
    python demo.py --backend anthropic --prompt_variant B
"""
import argparse
import json
import logging
import sys
import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from api_client import create_client, encode_pil_image_to_base64
from agent import ActiveMedAgent, AgentResult
from datasets.base import MedicalCase, ChannelData
from evaluation import (
    evaluate_single_case,
    aggregate_metrics,
    compute_acquisition_efficiency,
    CaseMetrics,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ============================================================
# Synthetic Case Generators
# ============================================================

def _make_dummy_image(width=224, height=224, color=(180, 60, 60), label="DEMO") -> str:
    """Create a dummy colored image with a label, return as base64."""
    img = Image.new("RGB", (width, height), color)
    # Add some noise to make it non-trivial
    arr = np.array(img)
    noise = np.random.randint(-20, 20, arr.shape, dtype=np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    return encode_pil_image_to_base64(img)


def make_synthetic_midas_case() -> MedicalCase:
    """Create a synthetic dermatology case mimicking MIDAS structure."""
    return MedicalCase(
        case_id="demo_midas_001",
        dataset="midas",
        initial_channels={
            "clinical_30cm": ChannelData(
                name="clinical_30cm",
                channel_type="image",
                description="Clinical photograph at 30cm distance",
                value=_make_dummy_image(224, 224, (180, 120, 100), "ClinicalPhoto30cm"),
            ),
        },
        requestable_channels={
            "clinical_15cm": ChannelData(
                name="clinical_15cm",
                channel_type="image",
                description="Clinical photograph at 15cm distance (closer view)",
                value=_make_dummy_image(224, 224, (170, 110, 90), "ClinicalPhoto15cm"),
            ),
            "dermoscopy": ChannelData(
                name="dermoscopy",
                channel_type="image",
                description="Dermoscopic image showing subsurface skin structures",
                value=_make_dummy_image(224, 224, (100, 80, 60), "Dermoscopy"),
            ),
            "patient_demographics": ChannelData(
                name="patient_demographics",
                channel_type="text",
                description="Patient age, sex, and Fitzpatrick skin type",
                value="Age: 62; Sex: Female; Fitzpatrick skin type: III",
            ),
            "lesion_metadata": ChannelData(
                name="lesion_metadata",
                channel_type="text",
                description="Anatomic location, lesion length and width",
                value="Anatomic location: Left forearm; Lesion length: 8mm; Lesion width: 6mm",
            ),
        },
        candidates=[
            "Melanoma in situ",
            "Dysplastic nevus",
            "Basal cell carcinoma",
            "Seborrheic keratosis",
            "Solar lentigo",
        ],
        ground_truth="Dysplastic nevus",
        ground_truth_rank=1,
        metadata={"lesion_id": "demo_001"},
    )


def make_synthetic_nejm_case() -> MedicalCase:
    """Create a synthetic multi-specialty case mimicking NEJM Image Challenge."""
    return MedicalCase(
        case_id="demo_nejm_20240101",
        dataset="nejm",
        initial_channels={
            "image": ChannelData(
                name="image",
                channel_type="image",
                description="The primary diagnostic image",
                value=_make_dummy_image(300, 300, (200, 200, 210), "ChestXray"),
            ),
        },
        requestable_channels={
            "demographics": ChannelData(
                name="demographics",
                channel_type="text",
                description="Patient age, sex, and ethnicity if mentioned",
                value="A 58-year-old man",
            ),
            "chief_complaint": ChannelData(
                name="chief_complaint",
                channel_type="text",
                description="The presenting symptom(s) and their duration",
                value="Presented with progressive dyspnea and dry cough over the past 3 months.",
            ),
            "medical_history": ChannelData(
                name="medical_history",
                channel_type="text",
                description="Past medical conditions, medications, family and social history",
                value="30-pack-year smoking history. No prior lung disease. Takes lisinopril for hypertension.",
            ),
            "exam_findings": ChannelData(
                name="exam_findings",
                channel_type="text",
                description="Physical examination results and observations",
                value="Bibasilar crackles on auscultation. No clubbing. Oxygen saturation 92% on room air.",
            ),
            "investigations": ChannelData(
                name="investigations",
                channel_type="text",
                description="Laboratory values, prior imaging results, and test outcomes",
                value="PFTs show restrictive pattern with reduced DLCO. CT chest shows bilateral ground-glass opacities with honeycombing in the lower lobes.",
            ),
        },
        candidates=[
            "A. Idiopathic pulmonary fibrosis",
            "B. Hypersensitivity pneumonitis",
            "C. Sarcoidosis",
            "D. Lung adenocarcinoma",
            "E. ACE-inhibitor induced cough with incidental CT findings",
        ],
        ground_truth="A. Idiopathic pulmonary fibrosis",
        ground_truth_rank=0,
        metadata={
            "votes": {"A": 0.45, "B": 0.25, "C": 0.15, "D": 0.10, "E": 0.05},
            "full_vignette": (
                "A 58-year-old man presented with progressive dyspnea and dry cough "
                "over the past 3 months. He has a 30-pack-year smoking history and takes "
                "lisinopril for hypertension. On examination, bibasilar crackles were noted. "
                "Oxygen saturation was 92%. PFTs showed a restrictive pattern with reduced DLCO."
            ),
        },
    )


def make_synthetic_olives_case() -> MedicalCase:
    """Create a synthetic ophthalmology case mimicking OLIVES structure."""
    biomarker_vec = {
        "fluid_irf": True,
        "fluid_srf": False,
        "drt_me": True,
        "shrm": False,
        "full_thickness": False,
        "preretinal_tissue": False,
        "vitreous_debris": False,
        "dril": True,
        "ez_disruption": True,
        "ez_absent": False,
        "hard_exudates": True,
        "hemorrhage": True,
        "microaneurysms": True,
        "cotton_wool_spots": False,
        "rpe_changes": False,
        "other": False,
    }

    from datasets.olives import biomarker_vector_to_profile_string  # noqa: E402
    correct_profile = biomarker_vector_to_profile_string(biomarker_vec)

    return MedicalCase(
        case_id="demo_olives_P01_OD",
        dataset="olives",
        initial_channels={
            "fundus": ChannelData(
                name="fundus",
                channel_type="image",
                description="Near-infrared fundus photograph of the retina",
                value=_make_dummy_image(256, 256, (80, 40, 30), "FundusPhoto"),
            ),
        },
        requestable_channels={
            "oct_scan": ChannelData(
                name="oct_scan",
                channel_type="image",
                description="Optical Coherence Tomography B-scan showing retinal cross-section",
                value=_make_dummy_image(512, 128, (60, 60, 60), "OCT_Bscan"),
            ),
            "clinical_measurements": ChannelData(
                name="clinical_measurements",
                channel_type="text",
                description="Best Corrected Visual Acuity (BCVA) and Central Subfield Thickness (CST)",
                value="BCVA: 20/60 (logMAR 0.48); CST: 385 μm",
            ),
            "biomarker_hints": ChannelData(
                name="biomarker_hints",
                channel_type="text",
                description="Expert-graded presence of fundus-visible retinal biomarkers",
                value="Hard Exudates: Present; Hemorrhage: Present; Microaneurysms: Present; Cotton Wool Spots: Not detected",
            ),
            "treatment_history": ChannelData(
                name="treatment_history",
                channel_type="text",
                description="Number of prior injections, weeks in treatment, disease type",
                value="Disease: DME; Prior injections: 4; Weeks in treatment: 32",
            ),
        },
        candidates=[
            correct_profile,
            "Present biomarkers: Dril, Drt Me, Ez Disruption, Fluid Irf, Fluid Srf, Hard Exudates, Hemorrhage, Microaneurysms",
            "Present biomarkers: Hard Exudates, Hemorrhage, Microaneurysms",
            "Present biomarkers: Dril, Ez Disruption, Fluid Irf, Shrm",
            "No biomarkers detected",
        ],
        ground_truth=correct_profile,
        ground_truth_rank=0,
        metadata={
            "eye_id": "P01_OD",
            "disease": "DME",
            "biomarker_vector": biomarker_vec,
            "biomarker_tier_labels": {
                "fundus_visible": ["hard_exudates", "hemorrhage", "microaneurysms"],
                "oct_dependent": ["fluid_irf", "dril", "ez_disruption", "drt_me"],
            },
        },
    )


# ============================================================
# Demo Runner
# ============================================================

def run_demo(backend: str, prompt_variant: str, budget: int):
    """Run the full pipeline on synthetic cases."""

    logger.info("=" * 70)
    logger.info("  ActiveMedAgent — Demo / Dry Run")
    logger.info("=" * 70)
    logger.info(f"  Backend: {backend}")
    logger.info(f"  Prompt variant: {prompt_variant}")
    logger.info(f"  Budget: K={budget}")
    logger.info("=" * 70)

    # ---- Create client ----
    logger.info("\n[1/6] Creating API client...")
    client = create_client(backend)
    logger.info(f"  Model: {client.model}")

    # ---- Create synthetic cases ----
    logger.info("\n[2/6] Generating synthetic cases...")
    cases = [
        make_synthetic_midas_case(),
        make_synthetic_nejm_case(),
        make_synthetic_olives_case(),
    ]
    for c in cases:
        logger.info(f"  {c.case_id}: {len(c.initial_channels)} initial, "
                     f"{len(c.requestable_channels)} requestable channels, "
                     f"{len(c.candidates)} candidates")

    # ---- Run each case through all conditions ----
    agent = ActiveMedAgent(client, prompt_variant=prompt_variant, budget=budget)

    for case in cases:
        logger.info(f"\n{'='*60}")
        logger.info(f"CASE: {case.case_id} ({case.dataset})")
        logger.info(f"Ground truth: {case.ground_truth}")
        logger.info(f"Candidates: {case.candidates}")
        logger.info(f"{'='*60}")

        # --- Passive ---
        logger.info("\n--- PASSIVE (K=0) ---")
        passive = agent.diagnose_passive(case)
        passive_metrics = evaluate_single_case(passive, case)
        logger.info(f"  Top-1: {passive.final_ranking[0]['name'] if passive.final_ranking else 'N/A'}")
        logger.info(f"  Correct: {passive_metrics.top1_correct}")
        logger.info(f"  RR: {passive_metrics.reciprocal_rank:.3f}")
        logger.info(f"  Latency: {passive.total_latency_ms:.0f}ms")

        # --- Active ---
        logger.info(f"\n--- ACTIVE (K={budget}) ---")
        active = agent.diagnose(case)
        active_metrics = evaluate_single_case(active, case)

        for step in active.steps:
            if step.committed:
                logger.info(f"  Step {step.step}: COMMITTED (early)")
            else:
                logger.info(f"  Step {step.step}: Requested '{step.requested_channel}'")
            if step.reasoning:
                logger.info(f"    Uncertainty: {step.reasoning[:120]}...")

        logger.info(f"  Acquired: {active.acquired_channels}")
        logger.info(f"  Top-1: {active.final_ranking[0]['name'] if active.final_ranking else 'N/A'}")
        logger.info(f"  Correct: {active_metrics.top1_correct}")
        logger.info(f"  RR: {active_metrics.reciprocal_rank:.3f}")
        logger.info(f"  Latency: {active.total_latency_ms:.0f}ms")
        logger.info(f"  Tokens: {active.total_input_tokens} in, {active.total_output_tokens} out")

        # --- Oracle ---
        logger.info("\n--- ORACLE (all channels) ---")
        oracle = agent.diagnose_oracle(case)
        oracle_metrics = evaluate_single_case(oracle, case)
        logger.info(f"  Top-1: {oracle.final_ranking[0]['name'] if oracle.final_ranking else 'N/A'}")
        logger.info(f"  Correct: {oracle_metrics.top1_correct}")
        logger.info(f"  RR: {oracle_metrics.reciprocal_rank:.3f}")

        # --- Acquisition Efficiency ---
        ae = compute_acquisition_efficiency(
            active_metrics.reciprocal_rank,
            passive_metrics.reciprocal_rank,
            oracle_metrics.reciprocal_rank,
        )
        logger.info(f"\n  >> Acquisition Efficiency: {ae:.3f}")
        logger.info(f"     (0.0 = no better than passive, 1.0 = matches oracle)")

    # ---- Summary ----
    logger.info(f"\n{'='*70}")
    logger.info("  DEMO COMPLETE")
    logger.info(f"{'='*70}")
    logger.info("  The pipeline works! Next steps:")
    logger.info("    1. Download real datasets (MIDAS, NEJM, OLIVES)")
    logger.info("    2. Update DATA_ROOT in config.py or .env")
    logger.info("    3. Pre-parse NEJM vignettes:")
    logger.info("       python scripts/parse_nejm_vignettes.py --backend openai")
    logger.info("    4. Prepare OLIVES biomarker profiles:")
    logger.info("       python scripts/prepare_olives_profiles.py")
    logger.info("    5. Run full experiments:")
    logger.info("       python run_experiment.py --dataset all --backend openai --prompt_variant all --budget 3")
    logger.info(f"{'='*70}")


def main():
    parser = argparse.ArgumentParser(description="ActiveMedAgent Demo")
    parser.add_argument(
        "--backend", default="openai",
        choices=["openai", "anthropic", "together"],
        help="Which VLM API to use",
    )
    parser.add_argument(
        "--prompt_variant", default="A",
        choices=["A", "B", "C"],
        help="Prompt variant to test",
    )
    parser.add_argument(
        "--budget", type=int, default=2,
        help="Acquisition budget K for demo",
    )
    args = parser.parse_args()
    run_demo(args.backend, args.prompt_variant, args.budget)


if __name__ == "__main__":
    main()
