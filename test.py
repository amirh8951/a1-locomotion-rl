import time
import yaml
import numpy as np

from a1_rl.envs.a1_locomotion_env import A1LocomotionEnv

def main():
    cfg_all = yaml.safe_load(open("configs/a1_walk.yaml", "r"))
    env_cfg = cfg_all["env"]
    env_cfg["urdf_path"] = cfg_all["urdf_path"]
    seed = cfg_all.get("seed", 0)

    env = A1LocomotionEnv(cfg=env_cfg, seed=seed, gui=True)

    obs, info = env.reset()
    print("\nRESET info:", info)

    # 1) 3 ثانیه بدون اکشن (همون q_init)
    print("\n[Phase A] Hold near q_init (action zeros)")
    for i in range(300):  # 300*0.01 = 3s
        action = np.zeros(12, dtype=np.float32)
        obs, r, terminated, truncated, info = env.step(action)

        if i % 50 == 0:
            print(
                f"step={i:4d}  z={info['base_height']:.3f}  "
                f"vbx={info['vbx']:.3f} vby={info['vby']:.3f}  "
                f"term={terminated} trunc={truncated}  "
                f"footSlip={info['footSlip']:.3f} bodyOrn={info['bodyOrn']:.3f}"
            )

        if terminated or truncated:
            print("Episode ended early!", terminated, truncated, info)
            break

        time.sleep(0.01)  # فقط برای GUI که قابل دیدن باشه

    # 2) 3 ثانیه اکشن رندوم کوچک
    print("\n[Phase B] Small random actions")
    for i in range(300):
        action = 0.1 * np.random.uniform(-1, 1, size=(12,)).astype(np.float32)
        obs, r, terminated, truncated, info = env.step(action)

        if i % 50 == 0:
            print(
                f"step={i:4d}  z={info['base_height']:.3f}  "
                f"vbx={info['vbx']:.3f} vby={info['vby']:.3f}  "
                f"term={terminated} trunc={truncated}  "
                f"reward={r:.3f}"
            )

        if terminated or truncated:
            print("Episode ended early!", terminated, truncated, info)
            break

    env.close()

if __name__ == "__main__":
    main()
