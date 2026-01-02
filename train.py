from __future__ import annotations
import os
import time
import argparse
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.torch_layers import MlpExtractor
import torch as th
import torch.nn as nn

from a1_rl.config import Cfg
from a1_rl.envs.a1_locomotion_env import A1LocomotionEnv
from a1_rl.train.callbacks import TensorboardInfoCallback
from a1_rl.utils.log import make_logger


def make_env(cfg_env, seed: int, gui: bool = False):
    def _init():
        env = A1LocomotionEnv(cfg_env, seed=seed, gui=gui)
        return env
    return _init



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/a1_walk.yaml")
    args = parser.parse_args()

    cfg = Cfg.load(args.config).raw
    seed = int(cfg["seed"])
    set_random_seed(seed)

    exp_name = cfg.get("exp_name", "run")
    run_dir = os.path.join("runs", exp_name, time.strftime("%Y%m%d_%H%M%S"))
    tb_dir = os.path.join(run_dir, "tb")
    os.makedirs(tb_dir, exist_ok=True)

    logger = make_logger(run_dir)

    # build vector env
    num_envs = int(cfg["env"]["num_envs"])
    cfg_env = cfg["env"]
    cfg_env["urdf_path"] = cfg["urdf_path"]

    # 50 envs in parallel (SubprocVecEnv)
    env_fns = [make_env(cfg_env, seed=seed + i, gui=False) for i in range(num_envs)]
    vec_env = SubprocVecEnv(env_fns, start_method="fork")
    vec_env = VecMonitor(vec_env)

    # policy architecture
    net_pi = cfg["net"]["pi"]
    net_vf = cfg["net"]["vf"]
    policy_kwargs = dict(
        activation_fn=nn.LeakyReLU,
        net_arch=dict(pi=net_pi, vf=net_vf),
    )

    ppo_cfg = cfg["ppo"]
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=float(ppo_cfg["learning_rate"]),
        n_steps=int(ppo_cfg["n_steps"]),
        batch_size=int(ppo_cfg["batch_size"]),
        n_epochs=int(ppo_cfg["n_epochs"]),
        gamma=float(ppo_cfg["gamma"]),
        gae_lambda=float(ppo_cfg["gae_lambda"]),
        clip_range=float(ppo_cfg["clip_range"]),
        ent_coef=float(ppo_cfg["ent_coef"]),
        vf_coef=float(ppo_cfg["vf_coef"]),
        max_grad_norm=float(ppo_cfg["max_grad_norm"]),
        policy_kwargs=policy_kwargs,
        verbose=1,
        tensorboard_log=tb_dir,
        seed=seed,
    )

    callbacks = [TensorboardInfoCallback(log_every=2000)]
    total_timesteps = int(cfg["train"]["total_timesteps"])

    logger.info(f"Run dir: {run_dir}")
    logger.info(f"TensorBoard: tensorboard --logdir {tb_dir}")
    logger.info(f"Training with {num_envs} envs, total_timesteps={total_timesteps}")

    model.learn(total_timesteps=total_timesteps, callback=callbacks)

    # save final
    model_path = os.path.join(run_dir, "ppo_a1_final.zip")
    model.save(model_path)
    logger.info(f"Saved model: {model_path}")

    vec_env.close()


if __name__ == "__main__":
    main()
