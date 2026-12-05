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
    # Limita o PyTorch a uma thread para reduzir a sobrecarga computacional e facilitar a execução de treinos em paralelo.
    torch.set_num_threads(1)

    """Treina um agente de Blackjack e guarda o modelo treinado.
    
    Args:
        env_name: Nome do ambiente registado em ENVS.
        algo_name: Algoritmo de aprendizagem (PPO ou DQN).
        seed: Seed utilizada para garantir a reprodutibilidade.
        timesteps: Número de passos solicitados para treino.
        results_dir: Diretório onde são guardados os resultados.
        n_envs: Número de ambientes utilizados durante o treino.
        
    Returns:
        Caminho para o ficheiro do modelo treinado.
        
    Raises:
        ValueError: Se o número de ambientes for inválido ou incompatível com o algoritmo escolhido.
    """

    if n_envs < 1:
        raise ValueError("n_envs must be at least 1")

    # Mantém um único ambiente no DQN para garantir que a frequência das atualizações da rede é comparável entre experiências.
    if algo_name == "dqn" and n_envs > 1:
        raise ValueError("DQN only supports one environment in this project")

    # Garante que os 2048 passos do PPO podem ser distribuídos igualmente pelos ambientes.
    if algo_name == "ppo" and 2048 % n_envs != 0:
        raise ValueError("n_envs must be a divisor of 2048")

    # Identifica cada experiência pelo ambiente, algoritmo e seed.
    run_name = f"{env_name}_{algo_name}_s{seed}"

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

        model.learn(
            total_timesteps=timesteps,
            tb_log_name=run_name,
        )

        model_path = models_dir / f"{run_name}.zip"

        model.save(str(model_path))

        return model_path

    finally:
        # Garante a libertação dos recursos mesmo quando ocorre um erro durante o treino.
        env.close()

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