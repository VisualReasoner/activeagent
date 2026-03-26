"""
Dataset Download Guide for ActiveMedAgent.

This script provides instructions and (where possible) automated
download for the three required datasets.

Usage:
    python scripts/download_data.py --check         # Check what's already downloaded
    python scripts/download_data.py --download nejm  # Download NEJM (GitHub, fully auto)
"""
import argparse
import os
import sys
import json
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


DATASET_INFO = {
    "nejm": {
        "name": "NEJM Image Challenge",
        "size": "~100MB (images + metadata)",
        "access": "Open (GitHub)",
        "url": "https://github.com/cx0/nejm-image-challenge",
        "auto_download": True,
        "instructions": """
  NEJM Image Challenge — Fully automated download via git clone.

  The dataset contains ~947 diagnostic image cases with:
    - Clinical images
    - Clinical vignettes (text)
    - 5-way MCQ options
    - Physician vote distributions
    - Correct answers

  After download, run the vignette parser:
    python scripts/parse_nejm_vignettes.py --backend openai
""",
    },
    "midas": {
        "name": "MRA-MIDAS (Multimodal Image Dataset for AI-based Skin Cancer)",
        "size": "~2GB",
        "access": "Open (Stanford AIMI, requires free registration)",
        "url": "https://aimi.stanford.edu/datasets/mra-midas-Multimodal-Image-Dataset-for-AI-based-Skin-Cancer",
        "auto_download": False,
        "instructions": """
  MRA-MIDAS — Manual download required.

  Steps:
    1. Visit: https://aimi.stanford.edu/datasets/mra-midas
    2. Create a free Stanford AIMI account
    3. Accept the Data Use Agreement
    4. Download and extract to: {data_dir}/midas/

  Expected structure:
    midas/
    ├── images/
    │   ├── clinical_30cm/    (or similar naming)
    │   ├── clinical_15cm/
    │   └── dermoscopy/
    └── metadata.csv          (lesion_id, diagnosis, age, sex, etc.)

  The loader will auto-detect various directory structures.
""",
    },
    "olives": {
        "name": "OLIVES (Ophthalmic Labels for Investigating Visual Eye Semantics)",
        "size": "~15GB (full), ~2GB (biomarker subset)",
        "access": "Open (Zenodo + HuggingFace)",
        "url": "https://doi.org/10.5281/zenodo.7105232",
        "huggingface": "https://huggingface.co/datasets/gOLIVES/OLIVES_Dataset",
        "auto_download": False,
        "instructions": """
  OLIVES — Manual download (Zenodo) or HuggingFace.

  Option A (Zenodo):
    1. Visit: https://doi.org/10.5281/zenodo.7105232
    2. Download the dataset archive
    3. Extract to: {data_dir}/olives/

  Option B (HuggingFace — recommended):
    pip install datasets
    python -c "
    from datasets import load_dataset
    ds = load_dataset('gOLIVES/OLIVES_Dataset')
    ds.save_to_disk('{data_dir}/olives')
    "

  Expected structure:
    olives/
    ├── Prime/                    (DR patient images)
    ├── TREX_DME/                 (DME patient images)
    ├── Biomarker_Clinical_Data_Images.csv
    └── Clinical_Data_Images.xlsx

  After download, prepare biomarker profiles:
    python scripts/prepare_olives_profiles.py
""",
    },
}


def check_datasets():
    """Check which datasets are already downloaded."""
    print("\n" + "=" * 60)
    print("  Dataset Status Check")
    print("=" * 60)

    data_root = config.DATA_ROOT
    print(f"\n  DATA_ROOT: {data_root}")
    print(f"  Exists: {data_root.exists()}\n")

    for ds_name, info in DATASET_INFO.items():
        ds_path = config.DATASET_PATHS.get(ds_name, data_root / ds_name)
        exists = ds_path.exists()
        status = "✓ Found" if exists else "✗ Missing"

        print(f"  [{status}] {info['name']}")
        print(f"          Path: {ds_path}")

        if exists:
            # Count files
            n_files = sum(1 for _ in ds_path.rglob("*") if _.is_file())
            total_size = sum(f.stat().st_size for f in ds_path.rglob("*") if f.is_file())
            size_mb = total_size / (1024 * 1024)
            print(f"          Files: {n_files}, Size: {size_mb:.1f} MB")

            # Check for key files
            if ds_name == "nejm":
                has_data = any(ds_path.glob("*.json"))
                has_images = (ds_path / "images").exists()
                print(f"          Data JSON: {'✓' if has_data else '✗'}")
                print(f"          Images dir: {'✓' if has_images else '✗'}")
                parsed = ds_path / "parsed_vignettes.json"
                print(f"          Parsed vignettes: {'✓' if parsed.exists() else '✗ (run parse_nejm_vignettes.py)'}")

            elif ds_name == "midas":
                has_csv = any(ds_path.glob("*.csv"))
                has_images = any(ds_path.rglob("*.jpg")) or any(ds_path.rglob("*.png"))
                print(f"          Metadata CSV: {'✓' if has_csv else '✗'}")
                print(f"          Images: {'✓' if has_images else '✗'}")

            elif ds_name == "olives":
                has_csv = any(ds_path.glob("*Biomarker*.csv")) or any(ds_path.glob("*biomarker*.csv"))
                has_prime = (ds_path / "Prime").exists()
                has_trex = (ds_path / "TREX_DME").exists()
                print(f"          Biomarker CSV: {'✓' if has_csv else '✗'}")
                print(f"          Prime (DR): {'✓' if has_prime else '✗'}")
                print(f"          TREX_DME: {'✓' if has_trex else '✗'}")
                candidates = ds_path / "olives_candidates.json"
                print(f"          MCQ candidates: {'✓' if candidates.exists() else '✗ (run prepare_olives_profiles.py)'}")
        else:
            print(f"          URL: {info['url']}")
        print()


def download_nejm(data_dir: Path):
    """Download NEJM Image Challenge from GitHub."""
    nejm_dir = data_dir / "nejm"

    if nejm_dir.exists():
        print(f"  NEJM directory already exists at {nejm_dir}")
        print("  To re-download, delete it first.")
        return

    print("  Cloning NEJM Image Challenge repository...")
    try:
        subprocess.run(
            ["git", "clone", "https://github.com/cx0/nejm-image-challenge.git", str(nejm_dir)],
            check=True,
        )
        print(f"  ✓ Downloaded to {nejm_dir}")
        print("\n  Next step: parse vignettes with:")
        print(f"    python scripts/parse_nejm_vignettes.py --backend openai --data_dir {nejm_dir}")
    except subprocess.CalledProcessError as e:
        print(f"  ✗ Git clone failed: {e}")
        print("  You can manually clone from: https://github.com/cx0/nejm-image-challenge")
    except FileNotFoundError:
        print("  ✗ git not found. Please install git or download manually.")
        print("  URL: https://github.com/cx0/nejm-image-challenge")


def show_instructions(dataset_name: str):
    """Show download instructions for a dataset."""
    info = DATASET_INFO.get(dataset_name)
    if not info:
        print(f"Unknown dataset: {dataset_name}")
        return

    data_dir = config.DATA_ROOT
    instructions = info["instructions"].format(data_dir=data_dir)

    print(f"\n{'='*60}")
    print(f"  {info['name']}")
    print(f"  Size: {info['size']}")
    print(f"  Access: {info['access']}")
    print(f"{'='*60}")
    print(instructions)


def main():
    parser = argparse.ArgumentParser(description="Dataset Download Helper")
    parser.add_argument("--check", action="store_true", help="Check dataset status")
    parser.add_argument(
        "--download", choices=["nejm", "midas", "olives", "all"],
        help="Download/show instructions for a dataset",
    )
    parser.add_argument("--info", choices=["nejm", "midas", "olives"], help="Show download instructions")

    args = parser.parse_args()

    if args.check:
        check_datasets()
    elif args.download:
        config.DATA_ROOT.mkdir(parents=True, exist_ok=True)
        if args.download in ("nejm", "all"):
            download_nejm(config.DATA_ROOT)
        if args.download in ("midas", "all"):
            show_instructions("midas")
        if args.download in ("olives", "all"):
            show_instructions("olives")
    elif args.info:
        show_instructions(args.info)
    else:
        # Default: show status + all instructions
        check_datasets()
        print("\nTo download NEJM (automated):")
        print("  python scripts/download_data.py --download nejm")
        print("\nFor MIDAS and OLIVES download instructions:")
        print("  python scripts/download_data.py --info midas")
        print("  python scripts/download_data.py --info olives")


if __name__ == "__main__":
    main()
