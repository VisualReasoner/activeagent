"""
Configuration for ActiveMedAgent experiments.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# API Configuration
# ============================================================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY", "")

# Model identifiers per backend
MODELS = {
    "openai": "gpt-4o-2024-11-20",
    "openai_mini": "gpt-4o-mini",
    "anthropic": "claude-sonnet-4-20250514",
    "together": "Qwen/Qwen2.5-VL-72B-Instruct",
}

# Rate limiting (requests per minute)
RATE_LIMITS = {
    "openai": 30,
    "openai_mini": 60,
    "anthropic": 30,
    "together": 20,
}

# Max tokens for generation — tool calls produce structured JSON with
# probability distributions, evidence chains, and expected impact analysis,
# which requires more tokens than free-text responses.
MAX_TOKENS = 4096

# Temperature — low for reproducibility
TEMPERATURE = 0.1

# ============================================================
# Dataset Paths (update these to your local paths)
# ============================================================
DATA_ROOT = Path(os.getenv("DATA_ROOT", "./data"))

DATASET_PATHS = {
    "midas": DATA_ROOT / "midas",
    "nejm": DATA_ROOT / "nejm",
    "olives": DATA_ROOT / "OLIVES",
}

# ============================================================
# Experiment Configuration
# ============================================================

# Prompt variants for robustness analysis (see prompts.py)
PROMPT_VARIANTS = ["A", "B", "C"]

# Default backends to run
DEFAULT_BACKENDS = ["openai"]

# Context management mode for the acquisition loop.
#   "full"      — keep entire multi-turn conversation history (best for capable models)
#   "condensed" — each turn gets a fresh single-turn call with a compressed state
#                 summary (best for weaker/smaller models that lose track in long context)
#   "adaptive"  — auto-select based on model: "full" for GPT-4o/Claude/Qwen-72B,
#                 "condensed" for GPT-4o-mini and other small models
CONTEXT_MODE = "adaptive"

# Models that should use condensed context (too weak for long multi-turn)
CONDENSED_MODELS = {
    "gpt-4o-mini",
}

# Early commit threshold — agent may commit if top diagnosis probability exceeds
# this AND the gap to #2 exceeds COMMIT_GAP_THRESHOLD
COMMIT_CONFIDENCE_THRESHOLD = 0.85
COMMIT_GAP_THRESHOLD = 0.30

# Number of bootstrap resamples for confidence intervals
N_BOOTSTRAP = 1000

# Random seed
SEED = 42

# ============================================================
# Dataset-Specific Channel Definitions
# ============================================================

MIDAS_CHANNELS = {
    "clinical_30cm": {
        "description": "Clinical photograph taken at 30cm distance",
        "type": "image",
        "always_given": True,
    },
    "clinical_15cm": {
        "description": "Clinical photograph taken at 15cm distance (closer view)",
        "type": "image",
        "always_given": False,
    },
    "dermoscopy": {
        "description": "Dermoscopic image showing subsurface skin structures",
        "type": "image",
        "always_given": False,
    },
    "patient_demographics": {
        "description": "Patient age, sex, and Fitzpatrick skin type",
        "type": "text",
        "always_given": False,
    },
    "lesion_metadata": {
        "description": "Anatomic location, lesion length and width",
        "type": "text",
        "always_given": False,
    },
}

NEJM_CHANNELS = {
    "image": {
        "description": "The primary diagnostic image",
        "type": "image",
        "always_given": True,
    },
    "demographics": {
        "description": "Patient age, sex, and ethnicity if mentioned",
        "type": "text",
        "always_given": False,
    },
    "chief_complaint": {
        "description": "The presenting symptom(s) and their duration",
        "type": "text",
        "always_given": False,
    },
    "medical_history": {
        "description": "Past medical conditions, medications, family and social history",
        "type": "text",
        "always_given": False,
    },
    "exam_findings": {
        "description": "Physical examination results and observations",
        "type": "text",
        "always_given": False,
    },
    "investigations": {
        "description": "Laboratory values, prior imaging results, and test outcomes",
        "type": "text",
        "always_given": False,
    },
}

OLIVES_CHANNELS = {
    "fundus": {
        "description": "Near-infrared fundus photograph of the retina",
        "type": "image",
        "always_given": True,
    },
    "oct_scan": {
        "description": "Optical Coherence Tomography B-scan showing retinal cross-section",
        "type": "image",
        "always_given": False,
    },
    "clinical_measurements": {
        "description": "Best Corrected Visual Acuity (BCVA) and Central Subfield Thickness (CST)",
        "type": "text",
        "always_given": False,
    },
    "biomarker_hints": {
        "description": "Expert-graded presence of retinal biomarkers (partial list)",
        "type": "text",
        "always_given": False,
    },
    "treatment_history": {
        "description": "Number of prior injections, weeks in treatment, treatment type",
        "type": "text",
        "always_given": False,
    },
}

CHANNEL_CONFIGS = {
    "midas": MIDAS_CHANNELS,
    "nejm": NEJM_CHANNELS,
    "olives": OLIVES_CHANNELS,
}

# ============================================================
# OLIVES Biomarker Tier Definitions
# ============================================================

OLIVES_BIOMARKER_TIERS = {
    "fundus_visible": [
        "hard_exudates",
        "hemorrhage",
        "microaneurysms",
        "cotton_wool_spots",
    ],
    "oct_dependent": [
        "fluid_irf",       # Intraretinal fluid
        "fluid_srf",       # Subretinal fluid
        "dril",            # Disorganization of retinal inner layers
        "ez_disruption",   # Ellipsoid zone disruption
        "ez_absent",
        "drt_me",          # Diffuse retinal thickening / macular edema
        "shrm",            # Subretinal hyperreflective material
        "full_thickness",  # Full thickness involvement
        "preretinal_tissue",
        "vitreous_debris",
    ],
    "clinical_dependent": [
        "drt_me",  # Also correlates with CST
    ],
}

# ============================================================
# Results / Logging
# ============================================================
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "./results"))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
