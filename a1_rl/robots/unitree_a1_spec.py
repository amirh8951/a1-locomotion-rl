from __future__ import annotations
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class UnitreeA1Spec:
    # Joint order (matches your URDF)
    joint_names: List[str] = (
        "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
        "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
        "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
        "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    )

    # Foot links
    foot_link_names: List[str] = ("FR_foot", "FL_foot", "RR_foot", "RL_foot")

    # A reasonable default stand pose for A1 (within typical limits)
    # hip=0, thigh=+0.8, calf=-1.6 for each leg
    q_init: List[float] = (
        0.0, 0.8, -1.6,
        0.0, 0.8, -1.6,
        0.0, 0.8, -1.6,
        0.0, 0.8, -1.6,
    )
