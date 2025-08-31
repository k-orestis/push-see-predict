from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple, Optional
import numpy as np
import torch

class Agent(ABC):
    """Interface between runner and policy."""

    @abstractmethod
    def reset_episode(self) -> None:
        """Called by the runner at the start of each episode."""
        ...

    @abstractmethod
    def act(self,
            color_heightmap: np.ndarray,
            depth_heightmap: np.ndarray,
            aux: Dict[str, Any]) -> Tuple[int, int, int]:
        """
        Return (rot_idx, y, x) in heightmap coordinates [0..H-1, 0..W-1].
        'aux' may include feasibility masks, camera params, etc.
        """
        ...

    def learn(self,
              transition: Optional[Dict[str, Any]]) -> None:
        """
        Optional: ingest a transition for learning. For CollectorAgent this is no-op.
        transition can include: state, action, reward, next_state, done, info.
        """
        ...
