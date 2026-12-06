import argparse
from idlelib.iomenu import encoding
from pathlib import Path
import torch
import csv
import gymnasium as gym
import numpy as np

from stable_baselines3 import PPO, DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback

from blackjack.envs import ENVS
from blackjack.evaluate import build_policy_table, play_episodes, calculate_metrics


ALGORITHMS = {
    "ppo": PPO,
    "dqn": DQN
}


class LearningCurveCallback(BaseCallback):
    """Avalia periodicamente o agente durante o treino."""

    def __init__(
            self,
            eval_env: gym.Env,
            curve_path: Path,
            eval_freq: int,
            eval_episodes: int,
            eval_seed: int = 10000,
    ):
        """Inicializa o callback de avaliação.

        Args:
            eval_env (gym.Env): Ambiente separado para avaliação.
            curve_path (Path): Caminho do CSV da curva.
            eval_freq (int): Intervalo de passos entre avaliações.
            eval_episodes (int): Número de episódios por avaliação.
            eval_seed (int): Seed utilizada nas avaliações.
        """

        super().__init__()

        self.eval_env = eval_env
        self.curve_path = curve_path
        self.eval_freq = eval_freq
        self.eval_episodes = eval_episodes
        self.eval_seed = eval_seed

        self.next_eval = eval_freq

    def _on_training_start(self) ->  None:
        """Inicializa o ficheiro CSV da curva de aprendizagem."""

        self.curve_path.parent.mkdir(parents=True, exist_ok=True)

        with self.curve_path.open("w", newline = "", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["timesteps", "mean_return"])

    def _on_step(self) -> bool:
        """Avalia o modelo quando é atingido o intervalo definido.

        Returns:
            bool: Indica se o treino deve continuar.
        """

        if self.num_timesteps < self.next_eval:
            return True

        policy_table, _ = build_policy_table(self.eval_env, self.model)

        def policy(obs: np.ndarray) -> int:
            return policy_table[obs.tobytes()]

        returns = play_episodes(
            self.eval_env,
            policy,
            episodes=self.eval_episodes,
            seed=self.eval_seed,
        )

        metrics = calculate_metrics(returns)

        with self.curve_path.open("a", newline = "", encoding="utf-8") as file:
            writer = csv.writer(file)

            writer.writerow([self.num_timesteps, metrics["mean_return"]])

        while self.next_eval <= self.num_timesteps:
            self.next_eval += self.eval_freq

        return True

def train(
    env_name: str,
    algo_name: str,
    seed: int,
    timesteps: int,
    results_dir: Path = Path("results"),
    n_envs: int = 1,
    eval_freq: int = 10000,
    eval_episodes: int = 10000,
) -> Path:
    """Treina um agente de Blackjack e guarda o modelo treinado.

        Args:
            env_name (str): Nome do ambiente registado em ENVS.
            algo_name (str): Algoritmo de aprendizagem (PPO ou DQN).
            seed (int): Seed utilizada para garantir a reprodutibilidade.
            timesteps (int): Número de passos solicitados para treino.
            results_dir (Path): Diretório onde são guardados os resultados.
            n_envs (int): Número de ambientes utilizados durante o treino.
            eval_freq (int): Intervalo de passos entre avaliações.
            eval_episodes (int): Número de episódios por avaliação.

        Returns:
            Path: Caminho para o ficheiro do modelo treinado.

        Raises:
            ValueError: Se o número de ambientes for inválido ou incompatível com o algoritmo escolhido.
        """

    # Limita o PyTorch a uma thread para reduzir a sobrecarga computacional e facilitar a execução de treinos em paralelo.
    torch.set_num_threads(1)

    if n_envs < 1:
        raise ValueError("n_envs must be at least 1")

    # Mantém um único ambiente no DQN para garantir que a frequência das atualizações da rede é comparável entre experiências.
    if algo_name == "dqn" and n_envs > 1:
        raise ValueError("DQN only supports one environment in this project")

    # Garante que os 2048 passos do PPO podem ser distribuídos igualmente pelos ambientes.
    if algo_name == "ppo" and 2048 % n_envs != 0:
        raise ValueError("n_envs must be a divisor of 2048")

    if eval_freq < 1:
        raise ValueError("eval_freq must be at least 1")

    if eval_episodes < 1:
        raise ValueError("eval_episodes must be at least 1")

    # Identifica cada experiência pelo ambiente, algoritmo e seed.
    run_name = f"{env_name}_{algo_name}_s{seed}"
    curve_path = results_dir / "curves" / f"{run_name}.csv"

    monitor_dir = results_dir / "monitor"
    models_dir = results_dir / "models"
    tb_dir = results_dir / "tb"

    monitor_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    if n_envs == 1:
        env = ENVS[env_name]()

        # Regista as recompensas, duração e número de passos de cada episódio num único ficheiro CSV.
        env = Monitor(
            env,
            filename = str(monitor_dir / f"{run_name}.monitor.csv")
        )

        env.reset(seed=seed)

    else:
        # Cria ambientes vetorizados com seeds individuais.
        # Cada ambiente possui o seu próprio ficheiro de monitorização dentro da pasta da experiência.
        env = make_vec_env(
            ENVS[env_name],
            n_envs=n_envs,
            seed=seed,
            monitor_dir=str(monitor_dir/run_name),
        )

    eval_env = None

    try:
        algorithm = ALGORITHMS[algo_name]

        # Argumentos adicionais específicos de cada algoritmo.
        model_kwargs = {}

        # Mantém um total de 2048 passos por iteração do PPO, independentemente do número de ambientes utilizados.
        if algo_name == "ppo":
            model_kwargs["n_steps"] = 2048 // n_envs

        # Utiliza os hiperparâmetros predefinidos do SB3.
        model = algorithm(
            "MlpPolicy",
            env,
            seed=seed,
            verbose=1,
            tensorboard_log=str(tb_dir),
            device="cpu",
            **model_kwargs,
        )

        # Utiliza um ambiente independente para não interferir com o treino
        eval_env = ENVS[env_name]()

        callback = LearningCurveCallback(
            eval_env=eval_env,
            curve_path=curve_path,
            eval_freq=eval_freq,
            eval_episodes=eval_episodes,
        )

        model.learn(
            total_timesteps=timesteps,
            tb_log_name=run_name,
            callback=callback,
        )

        model_path = models_dir / f"{run_name}.zip"

        model.save(str(model_path))

        return model_path

    finally:
        # Garante a libertação dos recursos mesmo quando ocorre um erro durante o treino.
        env.close()

        if eval_env is not None:
            eval_env.close()

def main():
    """Interpreta os argumentos do terminal e inicia o treino."""

    parser = argparse.ArgumentParser(
        description="Train a Blackjack agent"
    )
    parser.add_argument("--env", choices=ENVS.keys(), required=True)
    parser.add_argument("--algo", choices=ALGORITHMS.keys(), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=200000)
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument("--eval-freq", type=int, default=10000)
    parser.add_argument("--eval-episodes", type=int, default=10000)

    args = parser.parse_args()

    train(
        env_name=args.env,
        algo_name=args.algo,
        seed=args.seed,
        timesteps=args.timesteps,
        n_envs=args.n_envs,
        eval_freq=args.eval_freq,
        eval_episodes=args.eval_episodes,
    )

if __name__ == "__main__":
    main()