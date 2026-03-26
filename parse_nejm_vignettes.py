"""
Pre-parse NEJM Image Challenge vignettes into structured fields.

This script:
  1. Loads all NEJM vignettes
  2. Parses each into 6 structured fields using an LLM
  3. Validates on a random subset with rule-based cross-check
  4. Reports per-field coverage statistics
  5. Caches results to parsed_vignettes.json

Usage:
    python scripts/parse_nejm_vignettes.py --backend openai --data_dir data/nejm
"""
import argparse
import json
import logging
import random
import re
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from api_client import create_client
from datasets.nejm import NEJMDataset, VIGNETTE_FIELDS, VIGNETTE_PARSE_PROMPT

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def validate_parsing(parsed: dict, vignette: str) -> dict:
    """
    Validate a parsed vignette against the original text.

    Returns dict of per-field validation metrics:
      - coverage: fraction of original text covered by extracted fields
      - leakage: whether key info appears in multiple fields
      - empty_rate: fraction of fields that are "Not mentioned."
    """
    original_words = set(vignette.lower().split())
    extracted_words = set()
    field_word_sets = {}

    for field in VIGNETTE_FIELDS:
        text = parsed.get(field, "Not mentioned.")
        if text.strip().lower() == "not mentioned.":
            field_word_sets[field] = set()
            continue
        words = set(text.lower().split())
        field_word_sets[field] = words
        extracted_words |= words

    # Coverage: what fraction of original vignette words are in extracted fields
    coverage = len(original_words & extracted_words) / max(len(original_words), 1)

    # Leakage: pairwise overlap between fields (normalized)
    leakage_pairs = []
    fields = VIGNETTE_FIELDS
    for i in range(len(fields)):
        for j in range(i + 1, len(fields)):
            if field_word_sets[fields[i]] and field_word_sets[fields[j]]:
                overlap = len(field_word_sets[fields[i]] & field_word_sets[fields[j]])
                union = len(field_word_sets[fields[i]] | field_word_sets[fields[j]])
                if union > 0:
                    leakage_pairs.append(overlap / union)

    avg_leakage = sum(leakage_pairs) / max(len(leakage_pairs), 1)

    # Empty rate
    n_empty = sum(
        1 for f in VIGNETTE_FIELDS
        if parsed.get(f, "Not mentioned.").strip().lower() == "not mentioned."
    )
    empty_rate = n_empty / len(VIGNETTE_FIELDS)

    return {
        "coverage": coverage,
        "avg_leakage": avg_leakage,
        "empty_rate": empty_rate,
        "empty_fields": [
            f for f in VIGNETTE_FIELDS
            if parsed.get(f, "").strip().lower() in ("not mentioned.", "")
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Parse NEJM vignettes into structured fields")
    parser.add_argument("--backend", default="openai", choices=["openai", "anthropic", "together"])
    parser.add_argument("--data_dir", default=None, help="NEJM data directory")
    parser.add_argument("--validate_n", type=int, default=60, help="Number of cases to validate")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    data_dir = Path(args.data_dir) if args.data_dir else config.DATASET_PATHS["nejm"]

    # Create API client
    client = create_client(args.backend)

    # Load dataset (without pre-parsed cache)
    dataset = NEJMDataset(data_dir=data_dir, vlm_client=client, use_cached_parse=False)
    raw_data = dataset._load_raw_data()

    if not raw_data:
        logger.error("No NEJM data found. Check your data directory.")
        return

    logger.info(f"Loaded {len(raw_data)} NEJM cases")

    # ---- Parse all vignettes ----
    parsed_all = {}
    for i, entry in enumerate(raw_data):
        case_id = entry.get("date", entry.get("id", f"case_{i}"))
        vignette = entry.get("prompt", entry.get("vignette", ""))
        if not vignette:
            continue

        logger.info(f"[{i + 1}/{len(raw_data)}] Parsing {case_id}...")
        parsed = dataset._parse_vignette_with_llm(vignette)
        parsed_all[case_id] = parsed

    # ---- Save cache ----
    cache_path = data_dir / "parsed_vignettes.json"
    with open(cache_path, "w") as f:
        json.dump(parsed_all, f, indent=2)
    logger.info(f"Saved {len(parsed_all)} parsed vignettes to {cache_path}")

    # ---- Validate subset ----
    logger.info(f"\n{'='*60}")
    logger.info(f"VALIDATION on {args.validate_n} random cases")
    logger.info(f"{'='*60}")

    # Build case_id → vignette map
    vignette_map = {}
    for entry in raw_data:
        cid = entry.get("date", entry.get("id", ""))
        vignette_map[cid] = entry.get("prompt", entry.get("vignette", ""))

    validate_ids = random.sample(
        list(parsed_all.keys()),
        min(args.validate_n, len(parsed_all)),
    )

    coverages = []
    leakages = []
    empty_rates = []
    field_empty_counts = Counter()

    for cid in validate_ids:
        vignette = vignette_map.get(cid, "")
        if not vignette:
            continue
        val = validate_parsing(parsed_all[cid], vignette)
        coverages.append(val["coverage"])
        leakages.append(val["avg_leakage"])
        empty_rates.append(val["empty_rate"])
        for f in val["empty_fields"]:
            field_empty_counts[f] += 1

    logger.info(f"\nValidation Results (n={len(coverages)}):")
    logger.info(f"  Coverage (text words captured): {sum(coverages)/len(coverages):.3f}")
    logger.info(f"  Avg inter-field leakage (Jaccard): {sum(leakages)/len(leakages):.3f}")
    logger.info(f"  Mean field empty rate: {sum(empty_rates)/len(empty_rates):.3f}")
    logger.info(f"\n  Per-field empty rate:")
    for field in VIGNETTE_FIELDS:
        rate = field_empty_counts.get(field, 0) / len(coverages)
        logger.info(f"    {field}: {rate:.3f} ({field_empty_counts.get(field, 0)}/{len(coverages)} empty)")


if __name__ == "__main__":
    main()
