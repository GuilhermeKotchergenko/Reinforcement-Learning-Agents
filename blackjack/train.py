"""Treinar um agente de Blackjack com PPO, A2C ou DQN e gravar o modelo e a curva de aprendizagem.

Uso:
    .venv/bin/python -m blackjack.train --env original --algo ppo --seed 0 --timesteps 200000
    .venv/bin/python -m blackjack.train --env original --algo dqn --hp gamma=1.0 --tag g1
"""

import argparse
from pathlib import Path
import torch
import csv
import gymnasium as gym
import numpy as np

from stable_baselines3 import A2C, PPO, DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback

from blackjack.envs import ENVS
from blackjack.evaluate import build_policy_table, play_episodes, calculate_metrics, make_run_name


ALGORITHMS = {
    "ppo": PPO,
    "dqn": DQN,
    "a2c": A2C,
}


def parse_hp_value(text: str) -> int | float | bool | str:
    """Converter o valor de `--hp chave=valor` no tipo certo, para o passar ao construtor do SB3.

    "10000" -> int, "1e-3" e "1.0" -> float, "true"/"false" (sem distinguir maiúsculas) -> bool;
    o resto fica texto.

    Args:
        text (str): Valor depois do "=". Unidade: sem unidade. Intervalo: qualquer string.

    Returns:
        int | float | bool | str: O valor convertido; o próprio `text` se não for bool nem número.
    """

    lowered = text.lower()
    if lowered in ("true", "false"):
        return lowered == "true"

    for convert in (int, float):
        try:
            return convert(text)
        except ValueError:
            pass

    return text


def parse_hp(items: list[str] | None) -> dict[str, int | float | bool | str]:
    """Converter a lista de `--hp chave=valor` num dicionário para o construtor do algoritmo.

    Args:
        items (list[str] | None): Itens `chave=valor` (espaços à volta da chave e do valor são
            ignorados). Unidade: sem unidade. Intervalo: None ou qualquer lista de strings.

    Returns:
        dict[str, int | float | bool | str]: {chave: valor convertido por `parse_hp_value`};
            vazio se `items` for None ou vazio.

    Raises:
        ValueError: Se um item não tiver "=", tiver a chave ou o valor vazios, ou repetir uma chave.
    """

    hyperparams = {}

    for item in items or []:
        key, sep, value = item.partition("=")
        key, value = key.strip(), value.strip()

        if not sep or not key or not value:
            raise ValueError(f"Invalid --hp {item!r}: expected key=value")

        if key in hyperparams:
            raise ValueError(f"Repeated --hp key {key!r}")

        hyperparams[key] = parse_hp_value(value)

    return hyperparams


class LearningCurveCallback(BaseCallback):
    """Callback do SB3 que avalia o agente a intervalos fixos e grava a curva de aprendizagem.

    Em cada avaliação joga `eval_episodes` mãos com a política determinística do modelo e acrescenta
    ao CSV uma linha `timesteps,mean_return`.

    Attributes:
        eval_env (gym.Env): Ambiente separado, só para avaliar. Não deve ser alterado depois da
            criação.
        curve_path (Path): Caminho do CSV da curva. Não deve ser alterado depois da criação.
        eval_freq (int): Passos de treino entre avaliações. Não deve ser alterado depois da criação.
        eval_episodes (int): Mãos jogadas em cada avaliação. Não deve ser alterado depois da
            criação.
        eval_seed (int): Seed das mãos de cada avaliação (as mesmas mãos em todos os pontos).
            Não deve ser alterado depois da criação.
        next_eval (int): Passo de treino a partir do qual se faz a próxima avaliação.
            Atualizado por `_on_step`.
    """

    def __init__(
            self,
            eval_env: gym.Env,
            curve_path: Path,
            eval_freq: int,
            eval_episodes: int,
            eval_seed: int = 10000,
    ):
        """Criar o callback de avaliação; a primeira avaliação é ao passo `eval_freq`.

        Args:
            eval_env (gym.Env): Ambiente separado para avaliação, com a mesma observação do
                ambiente de treino. Unidade: sem unidade. Intervalo: um ambiente de `ENVS`.
            curve_path (Path): Caminho do CSV da curva (a pasta é criada no início do treino).
                Unidade: sem unidade. Intervalo: qualquer caminho gravável.
            eval_freq (int): Intervalo entre avaliações. Unidade: passos de treino.
                Intervalo: inteiro ≥ 1.
            eval_episodes (int): Mãos jogadas por avaliação. Unidade: mãos. Intervalo: inteiro ≥ 1.
            eval_seed (int): Seed das mãos de cada avaliação. Unidade: sem unidade.
                Intervalo: inteiro ≥ 0.
        """

        super().__init__()

        self.eval_env = eval_env
        self.curve_path = curve_path
        self.eval_freq = eval_freq
        self.eval_episodes = eval_episodes
        self.eval_seed = eval_seed

        self.next_eval = eval_freq

    def _on_training_start(self) -> None:
        """Criar (ou reescrever) o CSV da curva, só com o cabeçalho, no início do treino.

        Cria também a pasta do ficheiro, se faltar.
        """

        self.curve_path.parent.mkdir(parents=True, exist_ok=True)

        with self.curve_path.open("w", newline = "", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["timesteps", "mean_return"])

    def _on_step(self) -> bool:
        """Avaliar o modelo e acrescentar um ponto à curva quando se chega a `next_eval`.

        Chamado pelo SB3 depois de cada passo (vetorizado) do ambiente. Se `num_timesteps` já
        chegou a `next_eval`, joga `eval_episodes` mãos com a política determinística, acrescenta
        `timesteps,mean_return` ao CSV e passa `next_eval` para o primeiro múltiplo de
        `eval_freq` acima de `num_timesteps`.

        Returns:
            bool: Sempre True (o treino nunca é parado aqui).
        """

        if self.num_timesteps < self.next_eval:
            return True

        policy_table, _ = build_policy_table(self.eval_env, self.model)

        def policy(obs: np.ndarray) -> int:
            """Devolver a ação determinística do modelo para `obs`, lida da tabela de política.

            Args:
                obs (np.ndarray): Observação achatada do ambiente de avaliação. Unidade: sem
                    unidade. Intervalo: uma das observações enumeradas na tabela.

            Returns:
                int: Ação escolhida pelo modelo, uma ação válida do ambiente.

            Raises:
                KeyError: Se `obs` não estiver na tabela de política.
            """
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
    hyperparams: dict | None = None,
    tag: str | None = None,
    eval_seed: int = 10000,
) -> Path:
    """Treinar um agente de Blackjack e gravar o modelo, a curva, o monitor e o TensorBoard.

    Grava em `results_dir`: `models/<run_name>.zip`, `curves/<run_name>.csv`,
    `monitor/<run_name>.monitor.csv` (ou `monitor/<run_name>/` com vários ambientes) e
    `tb/<run_name>_*`. O PyTorch fica limitado a uma thread, para correr vários treinos em paralelo.

    Args:
        env_name (str): Ambiente de treino. Unidade: sem unidade. Intervalo: qualquer chave de
            `ENVS`.
        algo_name (str): Algoritmo. Unidade: sem unidade. Intervalo: "ppo", "a2c" ou "dqn"
            (chaves de `ALGORITHMS`).
        seed (int): Seed do modelo e do ambiente de treino, para a reprodutibilidade.
            Unidade: sem unidade. Intervalo: inteiro ≥ 0.
        timesteps (int): Passos de treino pedidos ao `learn` (o PPO acaba a iteração de 2048
            passos, por isso pode passar). Unidade: passos de treino. Intervalo: inteiro ≥ 1.
        results_dir (Path): Pasta raiz dos resultados (as subpastas são criadas). Unidade: sem
            unidade. Intervalo: qualquer caminho gravável.
        n_envs (int): Ambientes de treino em paralelo (vetorizados). Unidade: ambientes.
            Intervalo: 1 no DQN e no A2C; divisor de 2048 no PPO.
        eval_freq (int): Intervalo entre pontos da curva. Unidade: passos de treino.
            Intervalo: inteiro ≥ 1.
        eval_episodes (int): Mãos jogadas em cada ponto da curva. Unidade: mãos.
            Intervalo: inteiro ≥ 1.
        hyperparams (dict | None): Hiperparâmetros passados ao construtor do algoritmo
            (Tarefa G); os que faltam ficam nos valores por omissão do SB3 (no PPO,
            `n_steps` = 2048 // `n_envs`, a não ser que venha aqui). Unidade: sem unidade.
            Intervalo: nomes aceites pelo construtor do algoritmo, ou None.
        tag (str | None): Acrescentada ao nome de todos os ficheiros de saída, para não
            reescrever a execução por omissão. Unidade: sem unidade. Intervalo: None ou letras,
            dígitos, "." e "-".
        eval_seed (int): Seed das mãos jogadas em cada ponto da curva de aprendizagem.
            Unidade: sem unidade. Intervalo: inteiro ≥ 0.

    Returns:
        Path: Caminho do modelo gravado, `results_dir/models/<run_name>.zip`.

    Raises:
        ValueError: Se `n_envs` < 1, `n_envs` > 1 com DQN ou A2C, `n_envs` não dividir 2048 com
            PPO, `eval_freq` < 1, `eval_episodes` < 1, ou `tag` tiver caracteres fora de letras,
            dígitos, "." e "-".
        KeyError: Se `env_name` não for uma chave de `ENVS` ou `algo_name` não for uma chave de
            `ALGORITHMS`.
        TypeError: Se `hyperparams` tiver um nome que o construtor do algoritmo não aceite.
    """

    # Limita o PyTorch a uma thread para reduzir a sobrecarga computacional e facilitar a execução de treinos em paralelo.
    torch.set_num_threads(1)

    if n_envs < 1:
        raise ValueError("n_envs must be at least 1")

    # Mantém um único ambiente no DQN para garantir que a frequência das atualizações da rede é comparável entre experiências.
    # No A2C também: com 1 ambiente, os três algoritmos veem o mesmo número de mãos por passo.
    if algo_name in ("dqn", "a2c") and n_envs > 1:
        raise ValueError(f"{algo_name.upper()} only supports one environment in this project")

    # Garante que os 2048 passos do PPO podem ser distribuídos igualmente pelos ambientes.
    if algo_name == "ppo" and 2048 % n_envs != 0:
        raise ValueError("n_envs must be a divisor of 2048")

    if eval_freq < 1:
        raise ValueError("eval_freq must be at least 1")

    if eval_episodes < 1:
        raise ValueError("eval_episodes must be at least 1")

    # Identifica cada experiência pelo ambiente, algoritmo e seed.
    run_name = make_run_name(env_name, algo_name, seed, tag)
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

        # Hiperparâmetros pedidos com --hp (Tarefa G); um nome inválido dá erro no construtor do SB3.
        model_kwargs.update(hyperparams or {})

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
            eval_seed=eval_seed,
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

def main() -> None:
    """Ler os argumentos da linha de comandos e treinar um agente com eles.

    Raises:
        SystemExit: Se os argumentos forem inválidos para o argparse, ou se um `--hp` ou a
            `--tag` forem inválidos.
    """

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
    parser.add_argument(
        "--hp",
        action="append",
        metavar="KEY=VALUE",
        help="hiperparâmetro do algoritmo (repetível), ex.: --hp gamma=1.0 --hp learning_rate=1e-3",
    )
    parser.add_argument("--tag", default=None, help="acrescentada ao nome de todos os ficheiros de saída")

    args = parser.parse_args()

    try:
        hyperparams = parse_hp(args.hp)
        make_run_name(args.env, args.algo, args.seed, args.tag)
    except ValueError as error:
        parser.error(str(error))

    train(
        env_name=args.env,
        algo_name=args.algo,
        seed=args.seed,
        timesteps=args.timesteps,
        n_envs=args.n_envs,
        eval_freq=args.eval_freq,
        eval_episodes=args.eval_episodes,
        hyperparams=hyperparams,
        tag=args.tag,
    )

if __name__ == "__main__":
    main()