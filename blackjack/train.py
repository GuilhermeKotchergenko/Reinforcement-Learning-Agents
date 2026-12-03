import argparse
from pathlib import Path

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
    pass