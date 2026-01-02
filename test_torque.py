import time
import yaml
import numpy as np
import pybullet as p

from a1_rl.envs.a1_locomotion_env import A1LocomotionEnv


TORQUE_MAX = 33.5  # Nm


def torque_step(env: A1LocomotionEnv, tau_cmd: np.ndarray, *, debug_contacts: bool = False):
    """
    Apply direct torques to the 12 actuated joints for one control step (ctrl_dt),
    internally doing env.substeps of sim_dt.

    Returns (obs, info) built using env's own observation builder.
    """
    tau = np.asarray(tau_cmd, dtype=np.float64).reshape(env.nJ)
    tau = np.clip(tau, -TORQUE_MAX, TORQUE_MAX)

    # store for debugging prints
    env.filtered_tau = tau.copy()

    # Step physics for ctrl_dt using the same substeps you configured
    for _ in range(env.substeps):
        p.setJointMotorControlArray(
            bodyUniqueId=env.robot_id,
            jointIndices=env.joint_ids,
            controlMode=p.TORQUE_CONTROL,
            forces=tau.tolist(),
            physicsClientId=env.cid,
        )
        p.stepSimulation(physicsClientId=env.cid)

    # Build obs using env internal methods (paper-style obs)
    pos, orn, lin, ang = env._get_base_state()
    v_body, w_body = env._body_frame_vels(orn, lin, ang)
    theta_body = env._theta_body_rpy(orn)
    q, qd = env._get_joint_state()

    # In torque mode, pretend last target == current q (so q_e = 0)
    q_target_prev = q.copy()
    env._update_history(q, qd, q_target_prev=q_target_prev)

    # Apply the same observation noise logic (optional but keeps things consistent)
    theta_body_n, v_body_n, w_body_n, q_n, qd_n = env._apply_obs_noise(
        theta_body.copy(), v_body.copy(), w_body.copy(), q.copy(), qd.copy()
    )

    obs = env._build_obs(theta_body_n, v_body_n, w_body_n, q_n, qd_n)

    info = {
        "base_height": float(pos[2]),
        "vbx": float(v_body[0]),
        "vby": float(v_body[1]),
        "wbz": float(w_body[2]),
        "tau_norm": float(np.linalg.norm(env.filtered_tau)),
    }

    # Optional debug: print any non-foot ground contacts (thigh/trunk etc.)
    if debug_contacts:
        contacts = env._contacts_with_ground()
        bad = []
        for c in contacts:
            link_idx = c[3]  # linkIndexA (robot link)
            if link_idx == -1:
                bad.append("BASE(-1)")
            elif link_idx not in env.foot_link_ids:
                jinfo = p.getJointInfo(env.robot_id, link_idx, physicsClientId=env.cid)
                # jointInfo[12] is linkName
                bad.append(jinfo[12].decode("utf-8"))
        if bad:
            print("non-foot ground contacts:", bad[:12])

    return obs, info


def print_feet_heights(env: A1LocomotionEnv, prefix: str = ""):
    """
    Quick sanity check: show foot heights and base height.
    If thighs are colliding with ground, you'll usually see feet_z ~ 0 but base_z too low,
    or feet_z not near 0 while base_z is low (folded pose).
    """
    pos, orn, lin, ang = env._get_base_state()
    base_z = float(pos[2])

    feet_z = []
    feet_xy = []
    for lid in env.foot_link_ids:
        st = p.getLinkState(env.robot_id, lid, computeForwardKinematics=True, physicsClientId=env.cid)
        wp = st[4]  # worldLinkFramePosition
        feet_xy.append((float(wp[0]), float(wp[1])))
        feet_z.append(float(wp[2]))

    print(f"{prefix} base_z={base_z:.3f}  feet_z={[round(z,3) for z in feet_z]}  feet_xy={[tuple(round(v,3) for v in xy) for xy in feet_xy]}")


def dump_nonfoot_contacts(env: A1LocomotionEnv, max_print: int = 12):
    """
    Print all current contacts with the ground, highlighting non-foot links.
    """
    contacts = env._contacts_with_ground()
    if not contacts:
        print("ground contacts: none")
        return

    bad = []
    good = 0
    for c in contacts:
        link_idx = c[3]
        if link_idx == -1:
            bad.append("BASE(-1)")
        elif link_idx in env.foot_link_ids:
            good += 1
        else:
            jinfo = p.getJointInfo(env.robot_id, link_idx, physicsClientId=env.cid)
            bad.append(jinfo[12].decode("utf-8"))

    print(f"ground contacts: foot_contacts={good}, nonfoot_contacts={len(bad)}")
    if bad:
        print("  non-foot links touching ground:", bad[:max_print])


def settle_with_pd(env: A1LocomotionEnv, seconds: float = 2.0, kp: float = 40.0, kd: float = 1.0):
    """
    Stabilize the robot at q_init using stronger PD (for reset/diagnostics).
    This is ONLY for debugging here; your training env can do it internally.
    """
    q_des = np.array(env.spec.q_init, dtype=np.float64)
    steps = int(seconds / env.ctrl_dt)

    for i in range(steps):
        q, qd = env._get_joint_state()
        tau = kp * (q_des - q) - kd * qd
        tau = np.clip(tau, -TORQUE_MAX, TORQUE_MAX)

        # Apply torque for one control step
        torque_step(env, tau, debug_contacts=(i % 50 == 0))

        if i % 50 == 0:
            pos, _, _, _ = env._get_base_state()
            print(f"[settle] step={i:4d} base_z={pos[2]:.3f} tau_norm={np.linalg.norm(tau):.2f}")

        # GUI visibility
        time.sleep(env.ctrl_dt)


def main():
    cfg_all = yaml.safe_load(open("configs/a1_walk.yaml", "r"))
    env_cfg = cfg_all["env"]
    env_cfg["urdf_path"] = cfg_all["urdf_path"]
    seed = cfg_all.get("seed", 0)

    env = A1LocomotionEnv(cfg=env_cfg, seed=seed, gui=True)

    JOINT_TYPE = {
        p.JOINT_REVOLUTE: "REVOLUTE",
        p.JOINT_PRISMATIC: "PRISMATIC",
        p.JOINT_SPHERICAL: "SPHERICAL",
        p.JOINT_PLANAR: "PLANAR",
        p.JOINT_FIXED: "FIXED",
        p.JOINT_POINT2POINT: "P2P",
        p.JOINT_GEAR: "GEAR",
    }

    def dump_joints(env):
        rid = env.robot_id
        cid = env.cid
        n = p.getNumJoints(rid, physicsClientId=cid)
        print("\n====== ALL JOINTS IN URDF ======")
        print("num_joints =", n)
        for j in range(n):
            jinfo = p.getJointInfo(rid, j, physicsClientId=cid)
            jname = jinfo[1].decode("utf-8")
            jtype = jinfo[2]
            jtype_s = JOINT_TYPE.get(jtype, str(jtype))
            lower = jinfo[8]
            upper = jinfo[9]
            axis = jinfo[13]
            link = jinfo[12].decode("utf-8")
            parent = jinfo[16]

            mark = "  <== IN env.joint_ids" if j in set(env.joint_ids) else ""
            print(
                f"[{j:02d}] {jname:25s} type={jtype_s:8s}  lim=({lower: .3f},{upper: .3f})  axis={axis}  link={link:25s} parent={parent}{mark}"
            )

        print("\n====== env.joint_ids (spec order) ======")
        for name, jid in zip(env.spec.joint_names, env.joint_ids):
            jinfo = p.getJointInfo(rid, jid, physicsClientId=cid)
            jtype_s = JOINT_TYPE.get(jinfo[2], str(jinfo[2]))
            lower, upper = jinfo[8], jinfo[9]
            print(f"{name:25s} -> id={jid:02d} type={jtype_s:8s} lim=({lower: .3f},{upper: .3f})")

    dump_joints(env)

    obs, info_reset = env.reset()
    print("\nRESET info:", info_reset)
    print_feet_heights(env, prefix="[after reset]")
    dump_nonfoot_contacts(env)

    # ---------------------------------------------------------
    # NEW DEBUG TEST: strong PD settle to hold q_init for 2 sec
    # ---------------------------------------------------------
    print("\n[DEBUG] Settling with strong PD (kp=40, kd=1) for 2 seconds...")
    settle_with_pd(env, seconds=2.0, kp=40.0, kd=1.0)
    print_feet_heights(env, prefix="[after settle]")
    dump_nonfoot_contacts(env)

    # ---------------------------
    # HARD TEST: drive one joint hard for 1 second
    # ---------------------------
    info0 = p.getJointInfo(env.robot_id, env.joint_ids[0], physicsClientId=env.cid)
    print("\njointMaxForce=", info0[10], "jointDamping=", info0[6], "jointFriction=", info0[7])

    jid0 = env.joint_ids[0]
    st = p.getJointState(env.robot_id, jid0, physicsClientId=env.cid)
    print("bullet_applied_tau0=", st[3], "reaction=", st[2])

    print("\n[HARD TEST] Drive joint0 with +33.5 Nm for 1 second")
    for t in range(100):
        tau = np.zeros(12, dtype=np.float32)
        tau[0] = TORQUE_MAX  # max torque on joint 0

        obs, info = torque_step(env, tau, debug_contacts=(t % 20 == 0))

        if t % 20 == 0:
            q, qd = env._get_joint_state()
            print(
                f"t={t:3d}  q0={q[0]: .3f}  qd0={qd[0]: .3f}  "
                f"tau_norm={info['tau_norm']:.3f}  z={info['base_height']:.3f}"
            )

        time.sleep(env.ctrl_dt)  # GUI visibility

    # ---------------------------
    # Phase A: 3 seconds zero torques
    # ---------------------------
    print("\n[Phase A] Zero torques for 3 seconds")
    for i in range(300):
        tau = np.zeros(12, dtype=np.float32)
        obs, info = torque_step(env, tau, debug_contacts=(i % 50 == 0))

        if i % 50 == 0:
            print(
                f"step={i:4d}  z={info['base_height']:.3f}  "
                f"vbx={info['vbx']:.3f} vby={info['vby']:.3f}  "
                f"tau_norm={info['tau_norm']:.3f}"
            )

        time.sleep(env.ctrl_dt)

    # ---------------------------
    # Phase B: 3 seconds random torques
    # ---------------------------
    print("\n[Phase B] Random torques in [-33.5, +33.5] for 3 seconds")
    rng = np.random.default_rng(0)
    for i in range(300):
        tau = rng.uniform(-TORQUE_MAX, TORQUE_MAX, size=(12,)).astype(np.float32)
        obs, info = torque_step(env, tau, debug_contacts=(i % 50 == 0))

        if i % 50 == 0:
            print(
                f"step={i:4d}  z={info['base_height']:.3f}  "
                f"vbx={info['vbx']:.3f} vby={info['vby']:.3f}  "
                f"tau_norm={info['tau_norm']:.3f}"
            )

        time.sleep(env.ctrl_dt)

    env.close()


if __name__ == "__main__":
    main()
