import argparse
from pathlib import Path
import torch

from stable_baselines3 import PPO, DQN
from stable_baselines3.common.monitor import Monitor

from blackjack.envs import ENVS


ALGORITHMS = {
    "ppo": PPO,
    "dqn": DQN
}

def train(
    env_name: str,
    algo_name: str,
    seed: int,
    timesteps: int,
    results_dir: Path = Path("results"),
):
    torch.set_num_threads(1)

    run_name = f"{env_name}_{algo_name}_s{seed}"

    monitor_dir = results_dir / "monitor"
    models_dir = results_dir / "models"
    tb_dir = results_dir / "tb"

    monitor_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    env = ENVS[env_name]()

    env = Monitor(
        env,
        filename = str(monitor_dir / f"{run_name}.monitor.csv")
    )

    env.reset(seed=seed)


    #Definir o algoritmo do agente que vai aprender blackjack
    algorithm = ALGORITHMS[algo_name]

    model = algorithm(
        "MlpPolicy",
        env,
        seed=seed,
        verbose=1,
        tensorboard_log=str(tb_dir),
        device="cpu"
    )