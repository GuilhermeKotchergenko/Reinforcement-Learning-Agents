import argparse
from pathlib import Path
import torch

from stable_baselines3 import PPO, DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_util import make_vec_env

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
    n_envs: int = 1,
) -> Path:
    torch.set_num_threads(1)

    if n_envs < 1:
        raise ValueError("n_envs must be at least 1")
    if algo_name == "dqn" and n_envs > 1:
        raise ValueError("DQN only supports one environment in this project")
    if algo_name == "ppo" and 2048 % n_envs != 0:
        raise ValueError("n_envs must be a divisor of 2048")

    run_name = f"{env_name}_{algo_name}_s{seed}"

    monitor_dir = results_dir / "monitor"
    models_dir = results_dir / "models"
    tb_dir = results_dir / "tb"

    monitor_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    if n_envs == 1:
        env = ENVS[env_name]()

        env = Monitor(
            env,
            filename = str(monitor_dir / f"{run_name}.monitor.csv")
        )

        env.reset(seed=seed)

    else:
        env = make_vec_env(
            ENVS[env_name],
            n_envs=n_envs,
            seed=seed,
            monitor_dir=str(monitor_dir/run_name),
        )


    #Definir o algoritmo do agente que vai aprender blackjack
    algorithm = ALGORITHMS[algo_name]

    model_kwargs = {}

    if algo_name == "ppo":
        model_kwargs["n_steps"] = 2048 // n_envs

    model = algorithm(
        "MlpPolicy",
        env,
        seed=seed,
        verbose=1,
        tensorboard_log=str(tb_dir),
        device="cpu",
        **model_kwargs,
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
    parser.add_argument("--n-envs", type=int, default=1)

    args = parser.parse_args()

    train(
        env_name=args.env,
        algo_name=args.algo,
        seed=args.seed,
        timesteps=args.timesteps,
        n_envs=args.n_envs,
    )

if __name__ == "__main__":
    main()