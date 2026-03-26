"""
MIDAS (MRA-MIDAS) Dataset Loader.

Expects the Stanford AIMI MIDAS dataset structure:
  midas/
  ├── images/
  │   ├── clinical_30cm/
  │   ├── clinical_15cm/
  │   └── dermoscopy/
  └── metadata.csv  (lesion_id, patient_id, diagnosis, age, sex,
                      fitzpatrick, location, length_mm, width_mm,
                      physician_impression_1..5, confidence)

Each case becomes a 5-channel acquisition problem:
  - Initial: clinical_30cm image
  - Requestable: clinical_15cm, dermoscopy, patient_demographics, lesion_metadata
"""
import csv
import hashlib
import json
import logging
import random
from pathlib import Path
from collections import Counter

from .base import DatasetBase, MedicalCase, ChannelData
from api_client import encode_image_to_base64
import config

logger = logging.getLogger(__name__)


# MIDAS diagnosis taxonomy — grouped for candidate generation
MIDAS_DIAGNOSIS_GROUPS = {
    "malignant_melanocytic": [
        "melanoma_invasive",
        "melanoma_in_situ",
    ],
    "benign_melanocytic": [
        "melanocytic_nevus",
        "dysplastic_nevus",
        "blue_nevus",
        "spitz_nevus",
    ],
    "malignant_nonmelanocytic": [
        "basal_cell_carcinoma",
        "squamous_cell_carcinoma",
        "squamous_cell_carcinoma_in_situ",
    ],
    "benign_nonmelanocytic": [
        "seborrheic_keratosis",
        "dermatofibroma",
        "angioma",
        "solar_lentigo",
    ],
    "inflammatory": [
        "eczema",
        "psoriasis",
        "lichen_planus",
    ],
}

# Flattened list of all possible diagnoses
ALL_DIAGNOSES = []
for group in MIDAS_DIAGNOSIS_GROUPS.values():
    ALL_DIAGNOSES.extend(group)


def _case_rng(case_id: str) -> random.Random:
    """Create a deterministic RNG seeded by case ID for reproducible candidate generation."""
    seed = int(hashlib.sha256(case_id.encode()).hexdigest()[:8], 16)
    return random.Random(seed)


class MIDASDataset(DatasetBase):
    """Loader for MRA-MIDAS dermatology dataset."""

    def __init__(self, data_dir: str | Path = None, split: str = "test", n_candidates: int = 5):
        super().__init__(data_dir or config.DATASET_PATHS["midas"], split)
        self.n_candidates = n_candidates

    def get_name(self) -> str:
        return "midas"

    def load(self) -> list[MedicalCase]:
        """
        Load MIDAS cases.

        Adapts to actual file structure. Expects at minimum:
          - A CSV/JSON metadata file with diagnosis labels and patient info
          - Image directories organized by modality
        """
        logger.info(f"Loading MIDAS dataset from {self.data_dir}")

        # ---- Discover metadata file ----
        metadata_path = self._find_metadata_file()
        if metadata_path is None:
            logger.error(f"No metadata file found in {self.data_dir}. "
                         f"Expected metadata.csv or metadata.json")
            return []

        records = self._load_metadata(metadata_path)
        logger.info(f"Found {len(records)} records in metadata")

        # ---- Build diagnosis distribution for candidate sampling ----
        all_dx = [r.get("diagnosis", "unknown") for r in records]
        dx_counter = Counter(all_dx)

        # ---- Convert each record to MedicalCase ----
        self.cases = []
        for record in records:
            case = self._build_case(record, dx_counter)
            if case is not None:
                self.cases.append(case)

        logger.info(f"Loaded {len(self.cases)} MIDAS cases")
        return self.cases

    def _find_metadata_file(self) -> Path | None:
        """Find the metadata CSV or JSON file."""
        for name in ["metadata.csv", "labels.csv", "midas_metadata.csv",
                      "metadata.json", "labels.json"]:
            p = self.data_dir / name
            if p.exists():
                return p
        # Try any CSV in the root
        csvs = list(self.data_dir.glob("*.csv"))
        if csvs:
            return csvs[0]
        return None

    def _load_metadata(self, path: Path) -> list[dict]:
        """Load metadata from CSV or JSON."""
        if path.suffix == ".json":
            with open(path) as f:
                return json.load(f)
        else:
            with open(path, newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                return list(reader)

    def _find_image(self, lesion_id: str, modality: str) -> Path | None:
        """Try to locate an image file for a given lesion and modality."""
        # Try various directory structures
        search_dirs = [
            self.data_dir / "images" / modality,
            self.data_dir / modality,
            self.data_dir / "images",
        ]
        for d in search_dirs:
            if not d.exists():
                continue
            # Try common naming patterns
            for ext in [".jpg", ".jpeg", ".png", ".tif", ".bmp"]:
                for pattern in [f"{lesion_id}{ext}", f"{lesion_id}_{modality}{ext}",
                                f"{modality}_{lesion_id}{ext}"]:
                    p = d / pattern
                    if p.exists():
                        return p
            # Glob fallback
            matches = list(d.glob(f"*{lesion_id}*"))
            if matches:
                return matches[0]
        return None

    def _build_case(self, record: dict, dx_counter: Counter) -> MedicalCase | None:
        """Convert a metadata record into a MedicalCase."""
        lesion_id = record.get("lesion_id", record.get("id", "unknown"))
        diagnosis = record.get("diagnosis", "unknown")

        # ---- Initial channel: clinical 30cm ----
        img_30cm_path = self._find_image(lesion_id, "clinical_30cm")
        if img_30cm_path is None:
            # Try alternative names
            img_30cm_path = self._find_image(lesion_id, "clinical")
        if img_30cm_path is None:
            logger.debug(f"Skipping {lesion_id}: no clinical image found")
            return None

        try:
            img_30cm_b64 = encode_image_to_base64(img_30cm_path)
        except Exception as e:
            logger.debug(f"Skipping {lesion_id}: failed to encode image: {e}")
            return None

        initial_channels = {
            "clinical_30cm": ChannelData(
                name="clinical_30cm",
                channel_type="image",
                description="Clinical photograph at 30cm distance",
                value=img_30cm_b64,
                image_path=img_30cm_path,
            ),
        }

        # ---- Requestable channels ----
        requestable = {}

        # Clinical 15cm
        img_15cm_path = self._find_image(lesion_id, "clinical_15cm")
        if img_15cm_path:
            try:
                requestable["clinical_15cm"] = ChannelData(
                    name="clinical_15cm",
                    channel_type="image",
                    description="Clinical photograph at 15cm distance (closer view)",
                    value=encode_image_to_base64(img_15cm_path),
                    image_path=img_15cm_path,
                )
            except Exception:
                pass

        # Dermoscopy
        derm_path = self._find_image(lesion_id, "dermoscopy")
        if derm_path is None:
            derm_path = self._find_image(lesion_id, "dermoscopic")
        if derm_path:
            try:
                requestable["dermoscopy"] = ChannelData(
                    name="dermoscopy",
                    channel_type="image",
                    description="Dermoscopic image showing subsurface skin structures",
                    value=encode_image_to_base64(derm_path),
                    image_path=derm_path,
                )
            except Exception:
                pass

        # Patient demographics
        age = record.get("age", "")
        sex = record.get("sex", "")
        fitz = record.get("fitzpatrick", record.get("skin_type", ""))
        if any([age, sex, fitz]):
            demo_parts = []
            if age:
                demo_parts.append(f"Age: {age}")
            if sex:
                demo_parts.append(f"Sex: {sex}")
            if fitz:
                demo_parts.append(f"Fitzpatrick skin type: {fitz}")
            requestable["patient_demographics"] = ChannelData(
                name="patient_demographics",
                channel_type="text",
                description="Patient age, sex, and Fitzpatrick skin type",
                value="; ".join(demo_parts),
            )

        # Lesion metadata
        location = record.get("location", record.get("anatomic_location", ""))
        length = record.get("length_mm", record.get("length", ""))
        width = record.get("width_mm", record.get("width", ""))
        if any([location, length, width]):
            meta_parts = []
            if location:
                meta_parts.append(f"Anatomic location: {location}")
            if length:
                meta_parts.append(f"Lesion length: {length}mm")
            if width:
                meta_parts.append(f"Lesion width: {width}mm")
            requestable["lesion_metadata"] = ChannelData(
                name="lesion_metadata",
                channel_type="text",
                description="Anatomic location, lesion length and width",
                value="; ".join(meta_parts),
            )

        # ---- Build candidate list (correct + distractors) ----
        case_id = f"midas_{lesion_id}"
        candidates = self._generate_candidates(diagnosis, dx_counter, case_id)

        if diagnosis not in candidates:
            logger.warning(f"Ground truth '{diagnosis}' not in candidate list for {case_id}, forcing inclusion")
            candidates[0] = diagnosis
            rng = _case_rng(case_id)
            rng.shuffle(candidates)

        return MedicalCase(
            case_id=case_id,
            dataset="midas",
            initial_channels=initial_channels,
            requestable_channels=requestable,
            candidates=candidates,
            ground_truth=diagnosis,
            ground_truth_rank=candidates.index(diagnosis),
            metadata={
                "lesion_id": lesion_id,
                "patient_id": record.get("patient_id", ""),
                "original_record": {k: v for k, v in record.items()
                                     if k not in ("image", "img")},
            },
        )

    def _generate_candidates(self, correct_dx: str, dx_counter: Counter, case_id: str) -> list[str]:
        """
        Generate N candidate diagnoses: 1 correct + (N-1) distractors.

        Uses a per-case deterministic RNG for reproducibility across conditions.
        Distractors are sampled to be clinically plausible:
          - At least one from the same diagnostic group
          - Others from different groups, weighted by dataset frequency
        """
        n = self.n_candidates
        rng = _case_rng(case_id)

        # Find which group the correct dx belongs to
        correct_group = None
        for group_name, members in MIDAS_DIAGNOSIS_GROUPS.items():
            if correct_dx in members:
                correct_group = group_name
                break

        distractors = set()

        # Add one same-group distractor if possible
        if correct_group:
            same_group = [d for d in MIDAS_DIAGNOSIS_GROUPS[correct_group] if d != correct_dx]
            if same_group:
                distractors.add(rng.choice(same_group))

        # Fill rest from other groups, weighted by frequency
        other_dx = [d for d in ALL_DIAGNOSES if d != correct_dx and d not in distractors]
        weights = [dx_counter.get(d, 1) for d in other_dx]
        total_w = sum(weights)
        weights = [w / total_w for w in weights]

        while len(distractors) < n - 1 and other_dx:
            pick = rng.choices(other_dx, weights=weights, k=1)[0]
            distractors.add(pick)
            idx = other_dx.index(pick)
            other_dx.pop(idx)
            weights.pop(idx)
            if weights:
                total_w = sum(weights)
                weights = [w / total_w for w in weights]

        candidates = [correct_dx] + list(distractors)
        rng.shuffle(candidates)
        return candidates[:n]
