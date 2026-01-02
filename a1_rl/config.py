from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict
import yaml


@dataclass
class Cfg:
    raw: Dict[str, Any]

    @staticmethod
    def load(path: str) -> "Cfg":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return Cfg(raw)

    def __getitem__(self, k: str) -> Any:
        return self.raw[k]
