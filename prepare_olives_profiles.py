"""
Generate biomarker profile MCQ candidates for OLIVES dataset.

This script:
  1. Loads OLIVES biomarker annotations
  2. Computes per-eye biomarker vectors
  3. Generates distractor profiles at varying Hamming distances
  4. Reports biomarker prevalence and tier statistics
  5. Saves candidates to olives_candidates.json

Usage:
    python scripts/prepare_olives_profiles.py --data_dir data/olives
"""
import argparse
import json
import logging
import random
import sys
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from datasets.olives import (
    OLIVESDataset,
    OLIVES_BIOMARKERS,
    biomarker_vector_to_profile_string,
    compute_profile_distance,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def analyze_biomarker_prevalence(profiles: dict[str, dict[str, bool]]) -> dict:
    """Compute per-biomarker prevalence and tier statistics."""
    n = len(profiles)
    prevalence = {}
    for biomarker in OLIVES_BIOMARKERS:
        count = sum(1 for v in profiles.values() if v.get(biomarker, False))
        prevalence[biomarker] = {
            "count": count,
            "rate": count / n if n > 0 else 0,
        }

    # Tier statistics
    tier_stats = {}
    for tier_name, biomarkers in config.OLIVES_BIOMARKER_TIERS.items():
        tier_present = []
        for eye_id, vec in profiles.items():
            n_present = sum(1 for b in biomarkers if vec.get(b, False))
            tier_present.append(n_present)
        tier_stats[tier_name] = {
            "mean_present": float(np.mean(tier_present)),
            "std_present": float(np.std(tier_present)),
            "any_present_rate": float(np.mean([x > 0 for x in tier_present])),
        }

    return {"prevalence": prevalence, "tier_stats": tier_stats}


def generate_distractor_profiles(
    correct_vec: dict[str, bool],
    all_profiles: dict[str, dict[str, bool]],
    eye_id: str,
    n_distractors: int = 4,
) -> list[dict]:
    """
    Generate N distractor profiles spanning easy → hard difficulty.

    Strategy:
      - 1 hard distractor (Hamming distance 1-2 from correct)
      - 1 medium distractor (Hamming distance 3-5)
      - 1 easy distractor (Hamming distance 6+)
      - Additional from random sampling
    """
    scored = []
    for eid, vec in all_profiles.items():
        if eid == eye_id:
            continue
        dist = compute_profile_distance(correct_vec, vec)
        profile_str = biomarker_vector_to_profile_string(vec)
        correct_str = biomarker_vector_to_profile_string(correct_vec)
        if profile_str != correct_str:
            scored.append({"distance": dist, "profile": profile_str, "vector": vec, "eye_id": eid})

    # Sort by distance
    scored.sort(key=lambda x: x["distance"])

    selected = []
    used = set()

    # Hard distractor (closest)
    for s in scored:
        if s["profile"] not in used and s["distance"] <= 3:
            selected.append(s)
            used.add(s["profile"])
            break

    # Medium distractor
    for s in scored:
        if s["profile"] not in used and 3 < s["distance"] <= 6:
            selected.append(s)
            used.add(s["profile"])
            break

    # Easy distractor (farthest)
    for s in reversed(scored):
        if s["profile"] not in used and s["distance"] > 6:
            selected.append(s)
            used.add(s["profile"])
            break

    # Fill remaining randomly
    remaining = [s for s in scored if s["profile"] not in used]
    random.shuffle(remaining)
    for s in remaining:
        if len(selected) >= n_distractors:
            break
        selected.append(s)

    return selected[:n_distractors]


def main():
    parser = argparse.ArgumentParser(description="Prepare OLIVES biomarker profile candidates")
    parser.add_argument("--data_dir", default=None, help="OLIVES data directory")
    parser.add_argument("--n_candidates", type=int, default=5, help="Total candidates per case")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir) if args.data_dir else config.DATASET_PATHS["olives"]

    # Load dataset to get biomarker vectors
    dataset = OLIVESDataset(data_dir=data_dir, n_candidates=args.n_candidates)
    biomarker_data = dataset._load_biomarker_csv()

    if not biomarker_data:
        logger.error("No biomarker data found")
        return

    # Group by eye and extract profiles
    eye_groups = dataset._group_by_eye(biomarker_data)
    profiles = {}
    for eye_id, records in eye_groups.items():
        latest = sorted(records, key=lambda r: r.get("visit", r.get("Visit", 0)))[-1]
        profiles[eye_id] = dataset._extract_biomarker_vector(latest)

    logger.info(f"Extracted profiles for {len(profiles)} eyes")

    # ---- Analyze prevalence ----
    stats = analyze_biomarker_prevalence(profiles)

    logger.info("\n" + "=" * 60)
    logger.info("BIOMARKER PREVALENCE")
    logger.info("=" * 60)
    for biomarker, info in sorted(stats["prevalence"].items(), key=lambda x: -x[1]["rate"]):
        bar = "█" * int(info["rate"] * 40)
        logger.info(f"  {biomarker:<25} {info['count']:>3}/{len(profiles)}  ({info['rate']:.2%})  {bar}")

    logger.info("\nTIER STATISTICS:")
    for tier, info in stats["tier_stats"].items():
        logger.info(
            f"  {tier:<20} mean_present={info['mean_present']:.1f} ± {info['std_present']:.1f}, "
            f"any_present={info['any_present_rate']:.2%}"
        )

    # ---- Generate candidates ----
    logger.info(f"\n{'='*60}")
    logger.info(f"GENERATING MCQ CANDIDATES (n={args.n_candidates} per case)")
    logger.info(f"{'='*60}")

    candidates_all = {}
    distance_stats = []

    for eye_id, correct_vec in profiles.items():
        correct_str = biomarker_vector_to_profile_string(correct_vec)
        distractors = generate_distractor_profiles(
            correct_vec, profiles, eye_id, n_distractors=args.n_candidates - 1
        )

        candidate_list = [{"profile": correct_str, "is_correct": True, "distance": 0}]
        for d in distractors:
            candidate_list.append({
                "profile": d["profile"],
                "is_correct": False,
                "distance": d["distance"],
            })
            distance_stats.append(d["distance"])

        random.shuffle(candidate_list)
        candidates_all[eye_id] = candidate_list

    # Report distractor distance distribution
    if distance_stats:
        logger.info(f"\nDistractor Hamming distances from correct profile:")
        logger.info(f"  Mean: {np.mean(distance_stats):.1f}")
        logger.info(f"  Std:  {np.std(distance_stats):.1f}")
        logger.info(f"  Min:  {np.min(distance_stats)}")
        logger.info(f"  Max:  {np.max(distance_stats)}")
        # Distribution
        for d in range(1, max(distance_stats) + 1):
            count = distance_stats.count(d)
            if count > 0:
                bar = "█" * count
                logger.info(f"  dist={d}: {count:>3}  {bar}")

    # ---- Save ----
    output_path = data_dir / "olives_candidates.json"
    with open(output_path, "w") as f:
        json.dump(candidates_all, f, indent=2)
    logger.info(f"\nSaved candidates for {len(candidates_all)} eyes to {output_path}")

    # Save statistics
    stats_path = data_dir / "olives_biomarker_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2, default=str)
    logger.info(f"Saved biomarker statistics to {stats_path}")


if __name__ == "__main__":
    main()
