#
# Curriculum learning automatizado por max_steps.
# Treina um PPO em estagios sucessivos, aumentando max_steps a cada estagio
# e reaproveitando os pesos do estagio anterior.
#
# python train_curriculum_max_steps.py dim obstacles timesteps_per_stage [stages]
#
# Exemplo:
#   python train_curriculum_max_steps.py 10 12 250000
#   -> treina 200 -> 400 -> 600 -> 800 com 250k timesteps cada
#

import gymnasium as gym
from gymnasium_env.grid_world_cpp import GridWorldCPPEnv
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.logger import configure
from datetime import datetime
import sys
import os

# --- CLI ---
if len(sys.argv) < 4:
    print("Usage: python train_curriculum_max_steps.py dim obstacles timesteps_per_stage [stage1,stage2,...]")
    print("Example: python train_curriculum_max_steps.py 10 12 250000")
    print("Example: python train_curriculum_max_steps.py 10 12 250000 200,400,600,800")
    sys.exit(1)

DIM = int(sys.argv[1])
OBSTACLES = int(sys.argv[2])
TIMESTEPS_PER_STAGE = int(sys.argv[3])
STAGES = [int(s) for s in sys.argv[4].split(",")] if len(sys.argv) >= 5 else [200, 400, 600, 800]
ENTROPY_COEF = 0.05

print("=" * 60)
print(f"Curriculum Learning - CPP")
print(f"  Grid: {DIM}x{DIM}, Obstacles: {OBSTACLES}")
print(f"  Stages (max_steps): {STAGES}")
print(f"  Timesteps per stage: {TIMESTEPS_PER_STAGE}")
print(f"  Total timesteps: {TIMESTEPS_PER_STAGE * len(STAGES)}")
print("=" * 60)

# --- Registra o env uma unica vez ---
try:
    gym.register(
        id="gymnasium_env/GridWorldCPP-v0",
        entry_point=GridWorldCPPEnv,
    )
except Exception:
    pass


def make_env(max_steps):
    return gym.make(
        "gymnasium_env/GridWorldCPP-v0",
        size=DIM,
        obs_quantity=OBSTACLES,
        max_steps=max_steps,
        render_mode="rgb_array",
    )


run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
os.makedirs("data", exist_ok=True)
os.makedirs("log", exist_ok=True)

prev_model_path = None

for stage_idx, max_steps in enumerate(STAGES):
    is_first_stage = (stage_idx == 0)
    print(f"\n{'#' * 60}")
    print(f"# Stage {stage_idx + 1}/{len(STAGES)} - max_steps = {max_steps}")
    print(f"{'#' * 60}")

    env = make_env(max_steps)
    if is_first_stage:
        check_env(env)

    tag = f"ppo_cpp_curriculum_{DIM}_{OBSTACLES}_{max_steps}_{ENTROPY_COEF}_{run_timestamp}_stage{stage_idx + 1}"
    log_dir = f"log/{tag}"
    model_path = f"data/{tag}.zip"

    if is_first_stage:
        print(f"-> Treinando do zero (estagio inicial)")
        model = PPO(
            "MultiInputPolicy",
            env,
            verbose=1,
            ent_coef=ENTROPY_COEF,
            device="cpu",
        )
        reset_timesteps = True
    else:
        print(f"-> Carregando pesos de: {prev_model_path}")
        model = PPO.load(prev_model_path, env=env, device="cpu")
        reset_timesteps = False

    new_logger = configure(log_dir, ["stdout", "csv", "tensorboard"])
    model.set_logger(new_logger)

    print(f"-> Treinando por {TIMESTEPS_PER_STAGE} timesteps...")
    model.learn(
        total_timesteps=TIMESTEPS_PER_STAGE,
        reset_num_timesteps=reset_timesteps,
    )

    model.save(model_path)
    print(f"-> Modelo salvo em: {model_path}")
    print(f"-> Logs salvos em: {log_dir}")

    prev_model_path = model_path
    env.close()

print("\n" + "=" * 60)
print(f"Curriculum learning finalizado!")
print(f"Modelo final: {prev_model_path}")
print("=" * 60)
