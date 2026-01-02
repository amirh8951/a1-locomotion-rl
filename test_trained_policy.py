import yaml
import time
from stable_baselines3 import PPO
from a1_rl.envs.a1_locomotion_env import A1LocomotionEnv


def main():
    with open("configs/a1_walk.yaml", "r") as f:
        cfg_all = yaml.safe_load(f)

    env_cfg = cfg_all["env"]

    # ✅ inject top-level urdf_path into env config
    env_cfg["urdf_path"] = cfg_all["urdf_path"]

    seed = cfg_all.get("seed", 0)

    env = A1LocomotionEnv(cfg=env_cfg, seed=seed, gui=True)

    model = PPO.load(
        "runs/a1_walk_bullet/20251228_101003/ppo_a1_final.zip",
        env=env,
        device="cpu",
    )

    obs, info = env.reset()
    print("RESET info:", info)

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        time.sleep(0.01)

        if terminated or truncated:
            print("Episode finished:", terminated, truncated)
            obs, info = env.reset()


if __name__ == "__main__":
    main()
