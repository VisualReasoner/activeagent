"""
Abstract base class for medical datasets in the ActiveMedAgent framework.

Every dataset must expose cases in a unified format:
  - An initial observation (always-given channels)
  - A set of requestable channels (additional info the agent can acquire)
  - A candidate list (diagnoses to rank)
  - Ground truth (correct ranking)
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ChannelData:
    """A single information channel's content."""
    name: str
    channel_type: str           # "image" or "text"
    description: str            # Human-readable description of this channel
    value: Any = None           # Text content (str) or base64-encoded image (str)
    image_path: Path | None = None  # Original image path if applicable


@dataclass
class MedicalCase:
    """
    A single diagnostic case in the unified format.

    The agent starts with `initial_channels` and can request from
    `requestable_channels`. It must produce a ranked list over `candidates`.
    """
    case_id: str
    dataset: str                                    # "midas", "nejm", "olives"
    initial_channels: dict[str, ChannelData] = field(default_factory=dict)
    requestable_channels: dict[str, ChannelData] = field(default_factory=dict)
    candidates: list[str] = field(default_factory=list)
    ground_truth: str = ""                          # Correct diagnosis label
    ground_truth_rank: int = 0                      # Index in candidates (0-indexed)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def all_channel_names(self) -> list[str]:
        return list(self.initial_channels.keys()) + list(self.requestable_channels.keys())

    @property
    def requestable_names(self) -> list[str]:
        return list(self.requestable_channels.keys())

    def get_channel(self, name: str) -> ChannelData | None:
        """Retrieve a channel by name from either initial or requestable."""
        if name in self.initial_channels:
            return self.initial_channels[name]
        if name in self.requestable_channels:
            return self.requestable_channels[name]
        return None

    def get_initial_images(self) -> list[str]:
        """Get base64-encoded images from initial channels."""
        images = []
        for ch in self.initial_channels.values():
            if ch.channel_type == "image" and ch.value is not None:
                images.append(ch.value)
        return images

    def get_all_images_up_to(self, acquired: list[str]) -> list[str]:
        """Get all images from initial + acquired channels."""
        images = self.get_initial_images()
        for name in acquired:
            ch = self.get_channel(name)
            if ch and ch.channel_type == "image" and ch.value is not None:
                if isinstance(ch.value, list):
                    images.extend(ch.value)
                else:
                    images.append(ch.value)
        return images

    def get_text_context(self, acquired: list[str]) -> dict[str, dict]:
        """Get all text info from initial + acquired channels."""
        context = {}
        for name, ch in self.initial_channels.items():
            if ch.channel_type == "text" and ch.value:
                context[name] = {"type": "text", "value": ch.value}
            elif ch.channel_type == "image":
                context[name] = {"type": "image", "value": "(image provided)"}
        for name in acquired:
            ch = self.get_channel(name)
            if ch:
                if ch.channel_type == "text" and ch.value:
                    context[name] = {"type": "text", "value": ch.value}
                elif ch.channel_type == "image":
                    context[name] = {"type": "image", "value": "(image provided)"}
        return context


class DatasetBase(ABC):
    """Abstract base class for dataset loaders."""

    def __init__(self, data_dir: str | Path, split: str = "test"):
        self.data_dir = Path(data_dir)
        self.split = split
        self.cases: list[MedicalCase] = []

    @abstractmethod
    def load(self) -> list[MedicalCase]:
        """Load and return all cases in unified format."""
        pass

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, idx: int) -> MedicalCase:
        return self.cases[idx]

    def __iter__(self):
        return iter(self.cases)

    @abstractmethod
    def get_name(self) -> str:
        """Return dataset identifier string."""
        pass
