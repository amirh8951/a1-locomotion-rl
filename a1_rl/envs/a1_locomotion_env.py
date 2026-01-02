from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Any, Tuple, Optional, List

import numpy as np
import gymnasium as gym
import pybullet as p
import pybullet_data

from a1_rl.robots.unitree_a1_spec import UnitreeA1Spec
from a1_rl.terrain.heightfield import HeightFieldGenerator


@dataclass
class CurriculumState:
    kc: float
    kc_noise: float


class A1LocomotionEnv(gym.Env):
    """
    Solo12-paper-faithful PyBullet locomotion env ported to Unitree A1 (with fixes + curriculum logs).

    Fixes applied:
      1) Command sampling: forward-only (Vx>0, Vy=0, Wz=0) so robot learns to go forward.
      2) Termination: terminate on ANY non-foot contact with ground + optional height/roll/pitch checks.
      3) RNG: do NOT reseed on every reset unless a seed is provided.

    Extra (new):
      4) Curriculum logging: exposes kc/kc_noise (before/after updates) in info dict so TB shows env/kc, env/kc_noise.
      5) Optional curriculum_mode:
         - "episode" (default): increment kc/kc_noise at episode end (your current behavior)
         - "step": schedule kc/kc_noise by total env steps (avoids fast ramp when episodes get short)
            You can enable by cfg: curriculum_mode: "step"
            and optionally set: kc_steps_to_1, kc_noise_steps_to_1
    """

    metadata = {"render_modes": ["human"], "render_fps": 100}

    def __init__(self, cfg: Dict[str, Any], seed: int = 0, gui: bool = False):
        super().__init__()
        self.cfg = cfg
        self.seed_value = int(seed)
        self.gui = bool(gui)

        self.spec = UnitreeA1Spec()

        # timing
        self.sim_dt = float(cfg["sim_dt"])
        self.ctrl_dt = float(cfg["ctrl_dt"])
        self.substeps = max(1, int(round(self.ctrl_dt / self.sim_dt)))

        # episode length
        self.episode_seconds = float(cfg["episode_seconds"])
        self.max_steps = max(1, int(round(self.episode_seconds / self.ctrl_dt)))

        # PD + torque clamp
        self.kp0 = float(cfg["kp"])
        self.kd0 = float(cfg["kd"])
        self.torque_limit = float(cfg["torque_limit"])
        self.alpha = float(cfg["alpha"])  # optional LPF (0..1), 0=no filter

        # action
        self.action_scale = float(cfg["action_scale"])  # λq
        self.action_clip = float(cfg["action_clip"])

        # observation/history
        self.hist_len = int(cfg["num_history_stack_internal"])
        self.exposed = int(cfg["num_history_exposed"])
        self.hist_stride = int(cfg["history_stride"])

        # randomization
        self.obs_noise = bool(cfg["obs_noise"])
        self.dyn_random = bool(cfg["dyn_random"])

        # termination
        self.terminate_on_body_contact = bool(cfg.get("terminate_on_body_contact", True))
        self.terminate_min_z = float(cfg.get("terminate_min_z", 0.17))
        self.terminate_max_roll_pitch = float(cfg.get("terminate_max_roll_pitch", 0.9))

        # terrain flags
        self.flat_terrain = bool(cfg.get("flat_terrain", True))
        hf_cfg = cfg.get("heightfield", {})
        self.hf_enabled = bool(hf_cfg.get("enabled", False))
        self.hf_prob = float(hf_cfg.get("prob_on_reset", 0.8))
        self.hf_require_kc1 = bool(hf_cfg.get("require_kc_noise_1", True))

        # foot parameters
        self.max_foot_height = float(cfg["max_foot_height"])
        self.foot_z_offset = float(cfg["foot_z_offset"])

        # energy constants
        en = cfg["energy"]
        self.coulomb_tau = float(en["coulomb_tau"])  # τu
        self.viscous_b = float(en["viscous_b"])      # b
        self.K_motor = float(en["K_motor"])          # K (in PJ = K^-1(...))

        # reward weights
        rw = cfg["reward"]
        self.c_vel = float(rw["c_vel"])
        self.c_clear = float(rw["c_clear"])
        self.c_slip = float(rw["c_slip"])
        self.c_orn = float(rw["c_orn"])
        self.c_vz = float(rw["c_vz"])
        self.c_q = float(rw["c_q"])
        self.c_E = float(rw["c_E"])
        self.c_a1 = float(rw["c_a1"])
        self.c_a2 = float(rw["c_a2"])

        # curriculum
        self.use_curriculum = bool(cfg["use_curriculum"])
        self.kc_init0 = float(cfg["kc_init"])
        self.kc_noise_init0 = float(cfg["kc_noise_init"])
        self.kc = float(cfg["kc_init"])
        self.kc_noise = float(cfg["kc_noise_init"])
        self.kc_inc = float(cfg["reward_curriculum_increment"])
        self.kc_noise_inc = float(cfg["noise_curriculum_increment"])

        # curriculum mode (NEW; default keeps your behavior)
        self.curriculum_mode = str(cfg.get("curriculum_mode", "episode")).lower().strip()
        if self.curriculum_mode not in ("episode", "step"):
            self.curriculum_mode = "episode"

        # if curriculum_mode == "step", schedule kc/kc_noise by total steps (per-env)
        # defaults derived from episode-based increments assuming full episodes
        # you can override with cfg keys to tune:
        #   kc_steps_to_1: 2_000_000   (per env)
        #   kc_noise_steps_to_1: 3_000_000 (per env)
        default_kc_steps_to_1 = max(1.0, (1.0 / max(self.kc_inc, 1e-12)) * float(self.max_steps))
        default_kc_noise_steps_to_1 = max(1.0, (1.0 / max(self.kc_noise_inc, 1e-12)) * float(self.max_steps))
        self.kc_steps_to_1 = float(cfg.get("kc_steps_to_1", default_kc_steps_to_1))
        self.kc_noise_steps_to_1 = float(cfg.get("kc_noise_steps_to_1", default_kc_noise_steps_to_1))

        # forward command range
        self.cmd_vx_min = float(cfg.get("cmd_vx_min", 0.3))
        self.cmd_vx_max = float(cfg.get("cmd_vx_max", 1.0))
        self.use_cmd_curriculum = bool(cfg.get("use_cmd_curriculum", False))

        # dims
        self.nJ = 12
        self.obs_dim = 132
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self.nJ,), dtype=np.float32
        )

        # reset helpers
        self.base_z_reset = float(cfg.get("base_z_reset", 0.35))
        self.reset_settle_steps = int(cfg.get("reset_settle_steps", 500))

        # Bullet client
        self.cid = p.connect(p.GUI if self.gui else p.DIRECT)
        p.resetSimulation(physicsClientId=self.cid)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.cid)
        p.setGravity(0, 0, -9.81, physicsClientId=self.cid)
        p.setTimeStep(self.sim_dt, physicsClientId=self.cid)
        p.setPhysicsEngineParameter(
            fixedTimeStep=self.sim_dt,
            numSolverIterations=80,
            enableConeFriction=1,
            physicsClientId=self.cid,
        )

        # bodies
        self.ground_id: Optional[int] = None
        self.robot_id: Optional[int] = None

        # RNG (created once; do not recreate every reset unless seed is provided)
        self.rng = np.random.default_rng(self.seed_value)

        # runtime
        self.step_count = 0  # episode step index
        self.total_env_steps = 0  # total steps for this env instance (NEW)
        self.episode_idx = 0  # number of finished episodes (NEW)

        self.vel_cmd = np.zeros(3, dtype=np.float64)

        # action history
        self.last_action = np.zeros(self.nJ, dtype=np.float64)
        self.lastlast_action = np.zeros(self.nJ, dtype=np.float64)

        # target history
        self.last_q_target = np.zeros(self.nJ, dtype=np.float64)
        self.lastlast_q_target = np.zeros(self.nJ, dtype=np.float64)

        # history buffers
        self.joint_vel_hist = np.zeros(self.hist_len * self.nJ, dtype=np.float64)
        self.joint_err_hist = np.zeros(self.hist_len * self.nJ, dtype=np.float64)

        # PD filtering
        self.filtered_tau = np.zeros(self.nJ, dtype=np.float64)
        self.old_qd = np.zeros(self.nJ, dtype=np.float64)

        # episode logging
        self.total_reward = 0.0
        self.base_pos0 = np.zeros(3, dtype=np.float64)

        # ids
        self.joint_ids: List[int] = []
        self.foot_link_ids: List[int] = []

        # heightfield generator (optional)
        if self.hf_enabled:
            self.hf_gen = HeightFieldGenerator(
                samples=int(hf_cfg.get("samples", 500)),
                map_dim=float(hf_cfg.get("map_dim", 50.0)),
                max_height=float(hf_cfg.get("max_height", 0.05)),
                seed=self.seed_value,
            )
        else:
            self.hf_gen = None

        self._load_world()

    # -----------------------
    # World / loading
    # -----------------------
    def _load_world(self):
        self._set_ground(flat=True)

        urdf_path = self.cfg["urdf_path"]
        if not os.path.exists(urdf_path):
            raise FileNotFoundError(f"URDF not found: {urdf_path}")

        self.robot_id = p.loadURDF(
            urdf_path,
            basePosition=[0, 0, self.base_z_reset],
            baseOrientation=[0, 0, 0, 1],
            useFixedBase=False,
            flags=p.URDF_USE_INERTIA_FROM_FILE,
            physicsClientId=self.cid,
        )

        # disable default motors
        for j in range(p.getNumJoints(self.robot_id, physicsClientId=self.cid)):
            p.setJointMotorControl2(
                self.robot_id, j, p.VELOCITY_CONTROL, force=0, physicsClientId=self.cid
            )

        # map joint names -> ids (spec order)
        name_to_id = {}
        for j in range(p.getNumJoints(self.robot_id, physicsClientId=self.cid)):
            info = p.getJointInfo(self.robot_id, j, physicsClientId=self.cid)
            name_to_id[info[1].decode("utf-8")] = j
        self.joint_ids = [name_to_id[n] for n in self.spec.joint_names]

        # foot link ids
        link_name_to_id = {}
        for j in range(p.getNumJoints(self.robot_id, physicsClientId=self.cid)):
            info = p.getJointInfo(self.robot_id, j, physicsClientId=self.cid)
            link_name_to_id[info[12].decode("utf-8")] = j
        self.foot_link_ids = [link_name_to_id[n] for n in self.spec.foot_link_names]

        q_init = np.array(self.spec.q_init, dtype=np.float64)
        self.last_q_target[:] = q_init
        self.lastlast_q_target[:] = q_init

    def _set_ground(self, flat: bool):
        if self.ground_id is not None:
            try:
                p.removeBody(self.ground_id, physicsClientId=self.cid)
            except Exception:
                pass
            self.ground_id = None

        if flat or (not self.hf_enabled):
            self.ground_id = p.loadURDF("plane.urdf", physicsClientId=self.cid)
        else:
            assert self.hf_gen is not None
            self.ground_id = self.hf_gen.create_bullet_heightfield()

    # -----------------------
    # Command
    # -----------------------
    def _sample_command(self):
        # forward-only: always positive Vx
        Vx = self.rng.uniform(self.cmd_vx_min, self.cmd_vx_max)
        Vy = 0.0
        Wz = 0.0

        scale = 1.0
        if self.use_cmd_curriculum:
            scale = float(np.clip(self.kc_noise, 0.0, 1.0))

        self.vel_cmd[:] = [scale * Vx, scale * Vy, scale * Wz]

    # -----------------------
    # Curriculum update (NEW helper)
    # -----------------------
    def _update_curriculum_stepwise_if_enabled(self):
        if (not self.use_curriculum) or (self.curriculum_mode != "step"):
            return
        # schedule by total_env_steps (per-env)
        self.kc = float(np.clip(self.kc_init0 + (self.total_env_steps / max(self.kc_steps_to_1, 1.0)), 0.0, 1.0))
        self.kc_noise = float(np.clip(self.kc_noise_init0 + (self.total_env_steps / max(self.kc_noise_steps_to_1, 1.0)), 0.0, 1.0))

    # -----------------------
    # State helpers
    # -----------------------
    def _get_joint_state(self) -> Tuple[np.ndarray, np.ndarray]:
        q = np.zeros(self.nJ, dtype=np.float64)
        qd = np.zeros(self.nJ, dtype=np.float64)
        assert self.robot_id is not None
        for i, jid in enumerate(self.joint_ids):
            st = p.getJointState(self.robot_id, jid, physicsClientId=self.cid)
            q[i] = st[0]
            qd[i] = st[1]
        return q, qd

    def _get_base_state(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self.robot_id is not None
        pos, orn = p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.cid)
        lin, ang = p.getBaseVelocity(self.robot_id, physicsClientId=self.cid)
        return np.array(pos), np.array(orn), np.array(lin), np.array(ang)

    def _body_frame_vels(
        self, orn_xyzw: np.ndarray, lin_world: np.ndarray, ang_world: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        from a1_rl.utils.math import quat_to_rotmat_xyzw
        R = quat_to_rotmat_xyzw(orn_xyzw)
        v_body = R.T @ lin_world
        w_body = R.T @ ang_world
        return v_body, w_body

    def _theta_body_rpy(self, orn_xyzw: np.ndarray) -> np.ndarray:
        r, pch, y = p.getEulerFromQuaternion(orn_xyzw.tolist())
        return np.array([r, pch, y], dtype=np.float64)

    def _update_history(self, q: np.ndarray, qd: np.ndarray, q_target_prev: np.ndarray):
        self.joint_vel_hist[:-self.nJ] = self.joint_vel_hist[self.nJ:]
        self.joint_vel_hist[-self.nJ:] = qd

        self.joint_err_hist[:-self.nJ] = self.joint_err_hist[self.nJ:]
        self.joint_err_hist[-self.nJ:] = (q_target_prev - q)

    def _apply_obs_noise(
        self,
        theta_body: np.ndarray,
        v_body: np.ndarray,
        w_body: np.ndarray,
        q: np.ndarray,
        qd: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not self.obs_noise:
            return theta_body, v_body, w_body, q, qd

        s = float(np.clip(self.kc_noise, 0.0, 1.0))
        if s <= 0.0:
            return theta_body, v_body, w_body, q, qd

        theta_body = theta_body + s * self.rng.uniform(-0.05, 0.05, size=3)
        w_body = w_body + s * self.rng.uniform(-0.10, 0.10, size=3)
        v_body = v_body + s * self.rng.uniform(-0.10, 0.10, size=3)
        q = q + s * self.rng.uniform(-0.05, 0.05, size=self.nJ)
        qd = qd + s * self.rng.uniform(-0.50, 0.50, size=self.nJ)
        return theta_body, v_body, w_body, q, qd

    def _build_obs(
        self,
        theta_body: np.ndarray,
        v_body: np.ndarray,
        w_body: np.ndarray,
        q: np.ndarray,
        qd: np.ndarray,
    ) -> np.ndarray:
        blocks = []
        for k in range(self.exposed):
            idx = k * self.hist_stride
            s0 = idx * self.nJ
            blocks.append(self.joint_err_hist[s0:s0 + self.nJ])
            blocks.append(self.joint_vel_hist[s0:s0 + self.nJ])

        obs = np.concatenate(
            [
                theta_body,            # 3
                v_body,                # 3
                w_body,                # 3
                self.vel_cmd,          # 3
                q,                     # 12
                qd,                    # 12
                self.last_action,      # 12
                self.lastlast_action,  # 12
                *blocks                # 72
            ],
            axis=0,
        ).astype(np.float32)

        assert obs.shape[0] == self.obs_dim, f"obs dim mismatch {obs.shape[0]} != {self.obs_dim}"
        return obs

    # -----------------------
    # Contacts / termination
    # -----------------------
    def _contacts_with_ground(self):
        if self.robot_id is None or self.ground_id is None:
            return []
        return p.getContactPoints(
            bodyA=self.robot_id,
            bodyB=self.ground_id,
            physicsClientId=self.cid,
        )

    def _is_terminal_contact(self) -> bool:
        if not self.terminate_on_body_contact:
            return False

        # terminate if ANY non-foot link touches ground
        for c in self._contacts_with_ground():
            link = c[3]  # linkIndexA
            if link in self.foot_link_ids:
                continue
            return True

        # optional posture checks
        pos, orn, _, _ = self._get_base_state()
        roll, pitch, _ = p.getEulerFromQuaternion(orn.tolist())
        if pos[2] < self.terminate_min_z:
            return True
        if abs(roll) > self.terminate_max_roll_pitch or abs(pitch) > self.terminate_max_roll_pitch:
            return True

        return False

    def _feet_states(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        feet_z = np.zeros(4, dtype=np.float64)
        feet_vxy = np.zeros(4, dtype=np.float64)
        feet_contact = np.zeros(4, dtype=np.float64)

        assert self.robot_id is not None
        contacts = self._contacts_with_ground()
        contact_links = {c[3] for c in contacts}

        for i, lid in enumerate(self.foot_link_ids):
            if lid in contact_links:
                feet_contact[i] = 1.0

            st = p.getLinkState(self.robot_id, lid, computeLinkVelocity=1, physicsClientId=self.cid)
            pos = np.array(st[0])
            vel = np.array(st[6])
            feet_z[i] = pos[2]
            feet_vxy[i] = np.linalg.norm(vel[:2])

        return feet_z, feet_vxy, feet_contact

    # -----------------------
    # Curriculum (manual setter)
    # -----------------------
    def set_curriculum(self, kc: float, kc_noise: float):
        self.kc = float(np.clip(kc, 0.0, 1.0))
        self.kc_noise = float(np.clip(kc_noise, 0.0, 1.0))

    # -----------------------
    # Reset
    # -----------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)

        # IMPORTANT: only reseed RNG if seed is provided
        if seed is not None:
            self.seed_value = int(seed)
            self.rng = np.random.default_rng(self.seed_value)

        self.step_count = 0
        self.filtered_tau[:] = 0.0
        self.old_qd[:] = 0.0
        self.total_reward = 0.0

        # terrain selection
        if self.flat_terrain or (not self.hf_enabled):
            self._set_ground(flat=True)
        else:
            use_hf = True
            if self.hf_require_kc1 and (self.kc_noise < 1.0):
                use_hf = False
            if self.rng.random() > self.hf_prob:
                use_hf = False
            self._set_ground(flat=(not use_hf))

        assert self.robot_id is not None

        # reset base
        p.resetBasePositionAndOrientation(
            self.robot_id, [0, 0, self.base_z_reset], [0, 0, 0, 1], physicsClientId=self.cid
        )
        p.resetBaseVelocity(self.robot_id, [0, 0, 0], [0, 0, 0], physicsClientId=self.cid)

        # reset joints
        q_init = np.array(self.spec.q_init, dtype=np.float64)
        for i, jid in enumerate(self.joint_ids):
            p.resetJointState(self.robot_id, jid, q_init[i], 0.0, physicsClientId=self.cid)

        # settle with PD to avoid collapse
        q_des = q_init.copy()
        for _ in range(self.reset_settle_steps):
            q, qd = self._get_joint_state()
            tau = self.kp0 * (q_des - q) - self.kd0 * qd
            tau = np.clip(tau, -self.torque_limit, self.torque_limit)
            self.filtered_tau = self.alpha * self.filtered_tau + (1.0 - self.alpha) * tau

            p.setJointMotorControlArray(
                self.robot_id,
                self.joint_ids,
                controlMode=p.TORQUE_CONTROL,
                forces=self.filtered_tau.tolist(),
                physicsClientId=self.cid,
            )
            p.stepSimulation(physicsClientId=self.cid)

        # command
        self._sample_command()

        # init histories
        self.joint_vel_hist[:] = 0.0
        self.joint_err_hist[:] = 0.0
        self.last_action[:] = 0.0
        self.lastlast_action[:] = 0.0
        self.last_q_target[:] = q_init
        self.lastlast_q_target[:] = q_init

        # base pos reference (dx)
        pos, orn, lin, ang = self._get_base_state()
        self.base_pos0[:] = pos

        # initial state
        v_body, w_body = self._body_frame_vels(orn, lin, ang)
        theta_body = self._theta_body_rpy(orn)
        q, qd = self._get_joint_state()

        # noise
        theta_body, v_body, w_body, q, qd = self._apply_obs_noise(theta_body, v_body, w_body, q, qd)

        # history init: q_e = q_init - q
        self._update_history(q, qd, q_target_prev=q_init)

        obs = self._build_obs(theta_body, v_body, w_body, q, qd)

        info = {
            # curriculum logs (NEW)
            "kc": float(self.kc),
            "kc_noise": float(self.kc_noise),
            "kc_before_update": float(self.kc),
            "kc_after_update": float(self.kc),
            "kc_noise_before_update": float(self.kc_noise),
            "kc_noise_after_update": float(self.kc_noise),
            "curriculum_mode": 0.0 if self.curriculum_mode == "episode" else 1.0,
            "episode_idx": float(self.episode_idx),
            "episode_step": float(self.step_count),
            "total_env_steps": float(self.total_env_steps),

            # cmd logs
            "cmd_Vx": float(self.vel_cmd[0]),
            "cmd_Vy": float(self.vel_cmd[1]),
            "cmd_Wz": float(self.vel_cmd[2]),

            # misc
            "base_height": float(pos[2]),
            "dx": float(pos[0] - self.base_pos0[0]),
            "total_reward": float(self.total_reward),
        }
        return obs, info

    # -----------------------
    # Step
    # -----------------------
    def step(self, action: np.ndarray):
        self.step_count += 1
        self.total_env_steps += 1

        # (optional) step-wise curriculum schedule
        self._update_curriculum_stepwise_if_enabled()

        # action = Δq, clipped
        a = np.clip(action.astype(np.float64), -self.action_clip, self.action_clip)

        # target angles
        q_init = np.array(self.spec.q_init, dtype=np.float64)
        q_target = q_init + self.action_scale * a

        # dynamics noise on PD gains, scaled by kc_noise
        kp = self.kp0
        kd = self.kd0
        if self.dyn_random:
            s = float(np.clip(self.kc_noise, 0.0, 1.0))
            if s > 0.0:
                kp = kp + s * self.rng.uniform(-1.0, 3.0)
                kd = kd + s * self.rng.uniform(-0.1, 0.1)
                kd = max(0.0, kd)

        assert self.robot_id is not None

        power_sum_step = 0.0
        for _ in range(self.substeps):
            q, qd = self._get_joint_state()

            tau = kp * (q_target - q) - kd * qd
            tau = np.clip(tau, -self.torque_limit, self.torque_limit)

            self.filtered_tau = self.alpha * self.filtered_tau + (1.0 - self.alpha) * tau

            p.setJointMotorControlArray(
                self.robot_id,
                self.joint_ids,
                controlMode=p.TORQUE_CONTROL,
                forces=self.filtered_tau.tolist(),
                physicsClientId=self.cid,
            )

            # Power model
            tau_f = self.coulomb_tau * np.sign(qd) + self.viscous_b * qd
            Pf = tau_f * qd
            PJ = (1.0 / self.K_motor) * (self.filtered_tau + tau_f) ** 2
            power_inst = float(np.sum(Pf + PJ) / self.nJ)
            power_sum_step += power_inst

            p.stepSimulation(physicsClientId=self.cid)

        power_avg = power_sum_step / float(self.substeps)

        # next state
        pos, orn, lin, ang = self._get_base_state()
        v_body, w_body = self._body_frame_vels(orn, lin, ang)
        theta_body = self._theta_body_rpy(orn)
        q, qd = self._get_joint_state()

        # noisy obs components
        theta_body_n, v_body_n, w_body_n, q_n, qd_n = self._apply_obs_noise(
            theta_body.copy(), v_body.copy(), w_body.copy(), q.copy(), qd.copy()
        )

        # update action history
        self.lastlast_action = self.last_action.copy()
        self.last_action = a.copy()

        # update q_e history (store q_target(t) - q(t+1))
        self._update_history(q, qd, q_target_prev=q_target)

        # build obs
        obs = self._build_obs(theta_body_n, v_body_n, w_body_n, q_n, qd_n)

        # termination/truncation
        terminated = self._is_terminal_contact()
        truncated = (self.step_count >= self.max_steps)

        # -----------------------
        # Reward
        # -----------------------
        V_now = np.array([v_body[0], v_body[1], w_body[2]], dtype=np.float64)
        V_cmd = np.array([self.vel_cmd[0], self.vel_cmd[1], self.vel_cmd[2]], dtype=np.float64)
        vel_err2 = float(np.sum((V_cmd - V_now) ** 2))
        r_vel = float(self.c_vel * np.exp(-vel_err2))

        feet_z, feet_vxy, feet_contact = self._feet_states()

        r_slip = float((self.c_slip / 4.0) * np.sum(feet_contact * (feet_vxy ** 2)))

        pz_eff = feet_z - self.foot_z_offset
        r_clear = float((self.c_clear / 4.0) * np.sum(((pz_eff - self.max_foot_height) ** 2) * (feet_vxy ** 0.5)))

        roll = float(theta_body[0])
        pitch = float(theta_body[1])
        r_base = float(self.c_orn * (roll ** 2 + pitch ** 2) + self.c_vz * (v_body[2] ** 2))

        r_joint = float(self.c_q * np.sum((q - q_init) ** 2))

        as1 = float(np.sum((q_target - self.last_q_target) ** 2))
        as2 = float(np.sum((q_target - 2.0 * self.last_q_target + self.lastlast_q_target) ** 2))
        r_smooth = float(self.c_a1 * as1 + self.c_a2 * as2)

        r_E = float(self.c_E * power_avg)

        r_pen = float(r_slip + r_clear + r_base + r_joint + r_smooth + r_E)

        kc_before = float(np.clip(self.kc, 0.0, 1.0))
        kc_noise_before = float(np.clip(self.kc_noise, 0.0, 1.0))

        reward_total = float(r_vel - kc_before * r_pen)
        self.total_reward += reward_total

        linVelReward = float(np.exp(-np.sum((v_body[:2] - self.vel_cmd[:2]) ** 2)))
        angVelReward = float(np.exp(-((w_body[2] - self.vel_cmd[2]) ** 2)))
        dx = float(pos[0] - self.base_pos0[0])

        # update target history
        self.lastlast_q_target = self.last_q_target.copy()
        self.last_q_target = q_target.copy()
        self.old_qd = qd.copy()

        # curriculum update at episode end (episode-mode only)
        kc_after = kc_before
        kc_noise_after = kc_noise_before
        if self.use_curriculum and (terminated or truncated) and (self.curriculum_mode == "episode"):
            self.kc = min(1.0, self.kc + self.kc_inc)
            self.kc_noise = min(1.0, self.kc_noise + self.kc_noise_inc)
            kc_after = float(self.kc)
            kc_noise_after = float(self.kc_noise)

        # mark episode end
        if terminated or truncated:
            self.episode_idx += 1

        info = {
            # reward logs
            "reward_total": float(reward_total),
            "reward_pos": float(r_vel),
            "reward_neg": float(-r_pen),
            "linVelReward": float(linVelReward),
            "angVelReward": float(angVelReward),

            # penalties
            "footSlip": float(r_slip),
            "footClearance": float(r_clear),
            "bodyOrn": float(self.c_orn * (roll ** 2 + pitch ** 2)),
            "bodyVz": float(self.c_vz * (v_body[2] ** 2)),
            "energy": float(r_E),
            "torque": float(np.sum(self.filtered_tau ** 2)),
            "jointsPos": float(r_joint),
            "ActionSmoothness1": float(as1),
            "ActionSmoothness2": float(as2),

            # state / command
            "base_height": float(pos[2]),
            "cmd_Vx": float(self.vel_cmd[0]),
            "cmd_Vy": float(self.vel_cmd[1]),
            "cmd_Wz": float(self.vel_cmd[2]),
            "vbx": float(v_body[0]),
            "vby": float(v_body[1]),
            "wbz": float(w_body[2]),
            "dx": float(dx),

            # curriculum logs (NEW -> TB: env/kc, env/kc_noise, ...)
            "kc": float(self.kc),
            "kc_noise": float(self.kc_noise),
            "kc_before_update": float(kc_before),
            "kc_after_update": float(kc_after),
            "kc_noise_before_update": float(kc_noise_before),
            "kc_noise_after_update": float(kc_noise_after),
            "curriculum_mode": 0.0 if self.curriculum_mode == "episode" else 1.0,

            # episode/step logs (NEW)
            "episode_idx": float(self.episode_idx),
            "episode_step": float(self.step_count),
            "total_env_steps": float(self.total_env_steps),

            "terminated_contact": float(terminated),
        }

        return obs, float(reward_total), terminated, truncated, info

    def close(self):
        try:
            p.disconnect(physicsClientId=self.cid)
        except Exception:
            pass
