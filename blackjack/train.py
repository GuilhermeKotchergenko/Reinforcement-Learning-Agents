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
) -> Path:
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

    model.learn(
        total_timesteps=timesteps,
        tb_log_name=run_name,
    )

    model_path = models_dir / f"{run_name}.zip"

    model.save(str(model_path))

    env.close()

    return model_path

def main():
    parser = argparse.ArgumentParser(
        description="Train a Blackjack agent"
    )
    parser.add_argument("--env", choices=ENVS.keys(), required=True)
    parser.add_argument("--algo", choices=ALGORITHMS.keys(), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=200000)

    args = parser.parse_args()

    train(
        env_name=args.env,
        algo_name=args.algo,
        seed=args.seed,
        timesteps=args.timesteps,
    )

if __name__ == "__main__":
    main()