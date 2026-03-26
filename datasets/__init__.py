from .base import MedicalCase, DatasetBase
from .midas import MIDASDataset
from .nejm import NEJMDataset
from .olives import OLIVESDataset

DATASET_REGISTRY = {
    "midas": MIDASDataset,
    "nejm": NEJMDataset,
    "olives": OLIVESDataset,
}


def load_dataset(name: str, **kwargs) -> DatasetBase:
    """Load a dataset by name."""
    if name not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset: {name}. Choose from {list(DATASET_REGISTRY.keys())}")
    return DATASET_REGISTRY[name](**kwargs)
