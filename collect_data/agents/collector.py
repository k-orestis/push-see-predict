import numpy as np
import random
from typing import Any, Dict, Tuple
from .base import Agent
import utils

class CollectorAgent(Agent):
    def __init__(self, use_random: bool):
        self.use_random = use_random

    def reset_episode(self) -> None:
        pass

    def act(self, color_heightmap, depth_heightmap, aux) -> Tuple[int, int, int]:
        if self.use_random:
            # (rot, y, x)
            return random.randint(0, 15), random.randint(0, 223), random.randint(0, 223)
        else:
            # Heuristic returns (rot, y, x) or (y, x, rot) — ensure ordering matches runner
            rot, y, x = utils.push_heuristic(depth_heightmap)
            return rot, y, x

    def learn(self, transition):
        # No learning in collection mode
        return
    
    def memory_push(self, transition):
        # No learning in collection mode
        return
