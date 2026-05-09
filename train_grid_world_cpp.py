#
# python train_grid_world_cpp.py <train|train-gpu|test|run|curriculum|curriculum-gpu> dim obstacles max_steps total_timesteps
#
# Recommended curriculum pipeline (all on GPU with 8 vec envs):
#   stage 1  python train_grid_world_cpp.py train-gpu      5  3   200  500000
#   stage 2  python train_grid_world_cpp.py curriculum-gpu 10 12  500  1500000   # load stage 1 model
#   stage 3  python train_grid_world_cpp.py curriculum-gpu 20 48  1000 3000000   # load stage 2 model
#

import os
import sys
import time
from datetime import datetime, timedelta

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.logger import configure

from gymnasium_env.grid_world_cpp import GridWorldCPPEnv


def print_action(action: int) -> str:
    return {0: "right", 1: "up", 2: "left", 3: "down"}.get(action, "unknown")


# ---- PPO hyperparameters (shared by train-gpu and curriculum-gpu) ----
# n_envs * n_steps = 8192 samples per rollout; large enough for 16 episodes on 10x10
# (max 500 steps each) and 8 episodes on 20x20 (max 1000 steps each).
N_ENVS = int(os.environ.get("PPO_N_ENVS", 8))
N_STEPS = int(os.environ.get("PPO_N_STEPS", 1024))
BATCH_SIZE = int(os.environ.get("PPO_BATCH_SIZE", 256))
N_EPOCHS = int(os.environ.get("PPO_N_EPOCHS", 10))
LEARNING_RATE = float(os.environ.get("PPO_LR", 3e-4))
GAE_LAMBDA = float(os.environ.get("PPO_GAE_LAMBDA", 0.95))
ENT_COEF = float(os.environ.get("PPO_ENT_COEF", 0.01))
CLIP_RANGE = float(os.environ.get("PPO_CLIP_RANGE", 0.2))
VF_COEF = float(os.environ.get("PPO_VF_COEF", 0.5))
NET_ARCH = [256, 256]


def gamma_for_horizon(max_steps: int) -> float:
    # Pick gamma so the +20 terminal bonus still has nontrivial pull at episode start.
    # gamma^max_steps targets ~0.3+ contribution from terminal.
    if max_steps <= 250:
        return 0.99       # 0.99^200  ~= 0.134
    if max_steps <= 600:
        return 0.995      # 0.995^500 ~= 0.082, with milestones this is enough
    return 0.999          # 0.999^1000 ~= 0.368


def make_env_kwargs(dim: int, obstacles: int, max_steps: int) -> dict:
    return {
        "size": dim,
        "obs_quantity": obstacles,
        "max_steps": max_steps,
        "render_mode": "rgb_array",
    }


def make_vec(dim: int, obstacles: int, max_steps: int, n_envs: int):
    return make_vec_env(
        "gymnasium_env/GridWorldCPP-v0",
        n_envs=n_envs,
        vec_env_cls=SubprocVecEnv,
        vec_env_kwargs={"start_method": "fork"},
        env_kwargs=make_env_kwargs(dim, obstacles, max_steps),
    )


def policy_kwargs():
    return dict(net_arch=dict(pi=NET_ARCH, vf=NET_ARCH))


# ---- argument parsing ----
if len(sys.argv) < 2 or sys.argv[1] not in ("train", "train-gpu", "test", "run", "curriculum", "curriculum-gpu"):
    print("Usage: python train_grid_world_cpp.py <train|train-gpu|test|run|curriculum|curriculum-gpu> dim obstacles max_steps total_timesteps")
    sys.exit(1)
elif sys.argv[1] in ("train", "train-gpu", "curriculum", "curriculum-gpu"):
    if len(sys.argv) != 6:
        print("Usage for training: python train_grid_world_cpp.py train|train-gpu|curriculum|curriculum-gpu dim obstacles max_steps total_timesteps")
        sys.exit(1)
elif sys.argv[1] in ("test", "run"):
    if len(sys.argv) != 5:
        print("Usage for testing/running: python train_grid_world_cpp.py test|run dim obstacles max_steps")
        sys.exit(1)

mode = sys.argv[1]
DIM = int(sys.argv[2])
OBSTACLES = int(sys.argv[3])
MAX_STEPS = int(sys.argv[4])
TOTAL_TIMESTEPS = int(sys.argv[5]) if mode in ("train", "train-gpu", "curriculum", "curriculum-gpu") else None
GAMMA = gamma_for_horizon(MAX_STEPS)

try:
    gym.register(id="gymnasium_env/GridWorldCPP-v0", entry_point=GridWorldCPPEnv)
except Exception:
    pass


# ---- TRAIN (single CPU env, kept for backward compat) ----
if mode == "train":
    print(f"--- Starting CPP Training (CPU, single env, gamma={GAMMA}) ---")
    env = gym.make("gymnasium_env/GridWorldCPP-v0", **make_env_kwargs(DIM, OBSTACLES, MAX_STEPS))
    check_env(env)

    model = PPO(
        "MultiInputPolicy", env, verbose=1, device="cpu",
        gamma=GAMMA, gae_lambda=GAE_LAMBDA, learning_rate=LEARNING_RATE,
        n_steps=2048, batch_size=64, n_epochs=N_EPOCHS,
        ent_coef=ENT_COEF, clip_range=CLIP_RANGE, vf_coef=VF_COEF,
        policy_kwargs=policy_kwargs(),
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = f"log/ppo_cpp_{DIM}_{OBSTACLES}_{MAX_STEPS}_{ENT_COEF}_{timestamp}"
    model_path = f"data/ppo_cpp_{DIM}_{OBSTACLES}_{MAX_STEPS}_{ENT_COEF}_{timestamp}.zip"
    model.set_logger(configure(log_dir, ["stdout", "csv", "tensorboard"]))

    print(f"Starting learning with {TOTAL_TIMESTEPS} timesteps...")
    start_time = time.perf_counter()
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    elapsed = time.perf_counter() - start_time
    model.save(model_path)
    print(f"Model saved to {model_path}")
    print(f"Logs saved to {log_dir}")
    print(f"Training time: {timedelta(seconds=int(elapsed))} ({elapsed:.1f}s, {TOTAL_TIMESTEPS/elapsed:.0f} fps)")


# ---- TRAIN-GPU (vec env, GPU) ----
elif mode == "train-gpu":
    print(f"--- Starting CPP Training (GPU, n_envs={N_ENVS}, gamma={GAMMA}) ---")
    check_env(gym.make("gymnasium_env/GridWorldCPP-v0", **make_env_kwargs(DIM, OBSTACLES, MAX_STEPS)))
    env = make_vec(DIM, OBSTACLES, MAX_STEPS, N_ENVS)

    model = PPO(
        "MultiInputPolicy", env, verbose=1, device="cuda",
        gamma=GAMMA, gae_lambda=GAE_LAMBDA, learning_rate=LEARNING_RATE,
        n_steps=N_STEPS, batch_size=BATCH_SIZE, n_epochs=N_EPOCHS,
        ent_coef=ENT_COEF, clip_range=CLIP_RANGE, vf_coef=VF_COEF,
        policy_kwargs=policy_kwargs(),
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = f"log/ppo_cpp_{DIM}_{OBSTACLES}_{MAX_STEPS}_{ENT_COEF}_{timestamp}_gpu"
    model_path = f"data/ppo_cpp_{DIM}_{OBSTACLES}_{MAX_STEPS}_{ENT_COEF}_{timestamp}_gpu.zip"
    model.set_logger(configure(log_dir, ["stdout", "csv", "tensorboard"]))

    print(f"Starting learning with {TOTAL_TIMESTEPS} timesteps...")
    start_time = time.perf_counter()
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    elapsed = time.perf_counter() - start_time
    model.save(model_path)
    print(f"Model saved to {model_path}")
    print(f"Logs saved to {log_dir}")
    print(f"Training time: {timedelta(seconds=int(elapsed))} ({elapsed:.1f}s, {TOTAL_TIMESTEPS/elapsed:.0f} fps)")


# ---- CURRICULUM (single CPU env, kept for backward compat; bug fixed) ----
elif mode == "curriculum":
    print(f"--- Starting CPP Curriculum Learning (CPU, single env, gamma={GAMMA}) ---")
    model_name = input("Enter model filename (e.g., ppo_cpp_5_3_200_0.05_20260324_100000): ")
    model_path_in = f"data/{model_name}.zip"

    env = gym.make("gymnasium_env/GridWorldCPP-v0", **make_env_kwargs(DIM, OBSTACLES, MAX_STEPS))

    model = PPO.load(
        model_path_in, env=env, device="cpu",
        custom_objects={"gamma": GAMMA, "learning_rate": LEARNING_RATE, "ent_coef": ENT_COEF},
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = f"log/ppo_cpp_{DIM}_{OBSTACLES}_{MAX_STEPS}_{ENT_COEF}_{timestamp}_curriculum"
    model_path_out = f"data/ppo_cpp_{DIM}_{OBSTACLES}_{MAX_STEPS}_{ENT_COEF}_{timestamp}_curriculum.zip"
    model.set_logger(configure(log_dir, ["stdout", "csv", "tensorboard"]))

    print(f"Starting learning with {TOTAL_TIMESTEPS} timesteps...")
    start_time = time.perf_counter()
    model.learn(total_timesteps=TOTAL_TIMESTEPS, reset_num_timesteps=False)
    elapsed = time.perf_counter() - start_time
    model.save(model_path_out)
    print(f"Model saved to {model_path_out}")
    print(f"Logs saved to {log_dir}")
    print(f"Training time: {timedelta(seconds=int(elapsed))} ({elapsed:.1f}s, {TOTAL_TIMESTEPS/elapsed:.0f} fps)")


# ---- CURRICULUM-GPU (vec env, GPU; loads prior model, retrains at new size/horizon) ----
elif mode == "curriculum-gpu":
    print(f"--- Starting CPP Curriculum Learning (GPU, n_envs={N_ENVS}, gamma={GAMMA}) ---")
    model_name = input("Enter model filename (e.g., ppo_cpp_5_3_200_0.01_20260508_100000_gpu): ")
    model_path_in = f"data/{model_name}.zip"

    env = make_vec(DIM, OBSTACLES, MAX_STEPS, N_ENVS)

    # Override hyperparameters whose optimal value depends on the new horizon/size.
    # gamma must match the new max_steps; n_steps/batch_size must match the new vec env shape.
    model = PPO.load(
        model_path_in, env=env, device="cuda",
        custom_objects={
            "gamma": GAMMA,
            "n_steps": N_STEPS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "ent_coef": ENT_COEF,
            "clip_range": CLIP_RANGE,
        },
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = f"log/ppo_cpp_{DIM}_{OBSTACLES}_{MAX_STEPS}_{ENT_COEF}_{timestamp}_curriculum_gpu"
    model_path_out = f"data/ppo_cpp_{DIM}_{OBSTACLES}_{MAX_STEPS}_{ENT_COEF}_{timestamp}_curriculum_gpu.zip"
    model.set_logger(configure(log_dir, ["stdout", "csv", "tensorboard"]))

    print(f"Starting learning with {TOTAL_TIMESTEPS} timesteps...")
    start_time = time.perf_counter()
    model.learn(total_timesteps=TOTAL_TIMESTEPS, reset_num_timesteps=False)
    elapsed = time.perf_counter() - start_time
    model.save(model_path_out)
    print(f"Model saved to {model_path_out}")
    print(f"Logs saved to {log_dir}")
    print(f"Training time: {timedelta(seconds=int(elapsed))} ({elapsed:.1f}s, {TOTAL_TIMESTEPS/elapsed:.0f} fps)")


# ---- RUN: load and play one rendered episode ----
elif mode == "run":
    model_name = input("Enter model filename (e.g., ppo_cpp_5_3_200_0.01_20260508_100000_gpu): ")
    model_path = f"data/{model_name}.zip"
    print(f"--- Loading model from {model_path} for a run ---")

    model = PPO.load(model_path)
    env = gym.make("gymnasium_env/GridWorldCPP-v0", size=DIM, obs_quantity=OBSTACLES, max_steps=MAX_STEPS, render_mode="human")

    obs, info = env.reset()
    done = truncated = False
    steps = 0
    total_reward = 0
    while not done and not truncated:
        action, _ = model.predict(obs, deterministic=False)
        obs, reward, done, truncated, info = env.step(action.item())
        total_reward += reward
        steps += 1
        print(f"Step: {steps}, Action: {print_action(action.item())}, "
              f"Reward: {reward:.2f}, Coverage: {info['coverage']:.1%}, "
              f"Done: {done}, Truncated: {truncated}")
    print(f"--- Run Finished --- Total reward: {total_reward:.2f}, Coverage: {info['coverage']:.1%}")


# ---- TEST: 100-episode evaluation ----
elif mode == "test":
    import numpy as np

    model_name = input("Enter model filename (e.g., ppo_cpp_5_3_200_0.01_20260508_100000_gpu): ")
    model_path = f"data/{model_name}.zip"
    print(f"--- Loading model from {model_path} for testing ---")

    model = PPO.load(model_path)
    env = gym.make("gymnasium_env/GridWorldCPP-v0", size=DIM, obs_quantity=OBSTACLES, max_steps=MAX_STEPS, render_mode="rgb_array")

    num_episodes = 100
    full_coverage_count = 0
    total_coverages = []
    total_steps_list = []

    for i in range(num_episodes):
        obs, info = env.reset()
        done = truncated = False
        steps = 0
        while not done and not truncated:
            action, _ = model.predict(obs, deterministic=False)
            obs, reward, done, truncated, info = env.step(action.item())
            steps += 1

        total_coverages.append(info["coverage"])
        total_steps_list.append(steps)

        if done and not truncated:
            full_coverage_count += 1
            print(f"Episode {i+1}: Full coverage in {steps} steps.")
        else:
            print(f"Episode {i+1}: Coverage {info['coverage']:.1%} in {steps} steps.")

    full_coverage_rate = (full_coverage_count / num_episodes) * 100
    avg_coverage = np.mean(total_coverages) * 100
    standard_deviation = np.std(total_coverages) * 100
    avg_steps = np.mean(total_steps_list)
    standard_deviation_steps = np.std(total_steps_list)
    print(f"\n--- Test Finished ---")
    print(f"Full Coverage Rate: {full_coverage_rate:.2f}% ({full_coverage_count}/{num_episodes})")
    print(f"Average Coverage: {avg_coverage:.2f}% Standard Deviation: {standard_deviation:.2f}% "
          f"Min Coverage: {np.min(total_coverages)*100:.2f}% Max Coverage: {np.max(total_coverages)*100:.2f}%")
    print(f"Average Steps: {avg_steps:.1f} Standard Deviation: {standard_deviation_steps:.1f} "
          f"Min Steps: {np.min(total_steps_list)} Max Steps: {np.max(total_steps_list)}")
