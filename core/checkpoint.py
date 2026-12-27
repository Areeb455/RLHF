"""Safe checkpoint loading: tensors plus GPTConfig only, never arbitrary pickled code."""

from pathlib import Path
from typing import Any

import torch


def load_checkpoint_safely(path: str | Path, map_location: Any = "cpu") -> dict[str, Any]:
    """Load a checkpoint with the restricted unpickler (requires torch >= 2.5)."""
    from training.m1_transformer.config import GPTConfig

    with torch.serialization.safe_globals([GPTConfig]):
        return torch.load(path, map_location=map_location, weights_only=True)
