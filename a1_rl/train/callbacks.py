from __future__ import annotations
from typing import Dict, Any, List
import numpy as np

from stable_baselines3.common.callbacks import BaseCallback


class TensorboardInfoCallback(BaseCallback):
    """
    Logs env info dict scalars to TensorBoard.
    Works with VecEnv: collects info from each env and logs mean values.
    """

    def __init__(self, log_every: int = 1000, verbose: int = 0):
        super().__init__(verbose)
        self.log_every = log_every

    def _on_step(self) -> bool:
        if self.n_calls % self.log_every != 0:
            return True

        infos: List[Dict[str, Any]] = self.locals.get("infos", [])
        if not infos:
            return True

        # gather numeric scalars
        keys = set()
        for inf in infos:
            keys |= set(inf.keys())

        for k in sorted(keys):
            vals = []
            for inf in infos:
                v = inf.get(k, None)
                if isinstance(v, (int, float, np.floating, np.integer)):
                    vals.append(float(v))
            if vals:
                self.logger.record(f"env/{k}", float(np.mean(vals)))

        return True
