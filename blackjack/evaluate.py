from collections.abc import Callable
from itertools import product
from pathlib import Path

from gymnasium.spaces.utils import flatten
from gymnasium.wrappers import FlattenObservation
from stable_baselines3.common.base_class import BaseAlgorithm
from blackjack.basic_strategy import basic_strategy_action
from blackjack.challenges import CHALLENGES
from blackjack.envs import ENVS
from blackjack.optimal_policy import OPTIMAL, solve

import gymnasium as gym
import numpy as np
import torch
import csv
import argparse
import re


TAG_PATTERN = re.compile(r"[A-Za-z0-9.\-]+")


def make_run_name(
        env_name: str,
        algo_name: str,
        seed: int,
        tag: str | None = None,
) -> str:
    """Nome de uma execução, usado em todos os ficheiros de resultados.

    Sem tag: `<env>_<algo>_s<seed>`. Com tag: `<env>_<algo>_s<seed>_<tag>`, para que
    execuções com outros hiperparâmetros não sobrescrevam a execução padrão.

    Raises:
        ValueError: Se a tag tiver caracteres fora de letras, dígitos, "." e "-".
    """

    run_name = f"{env_name}_{algo_name}_s{seed}"

    if tag is None:
        return run_name

    # Sem "_" nem "/": o "_" separa os campos do nome e o "/" criaria pastas.
    if not TAG_PATTERN.fullmatch(tag):
        raise ValueError(f"Invalid tag {tag!r}: use only letters, digits, '.' and '-'")

    return f"{run_name}_{tag}"


def play_episodes(
        env: gym.Env,
        policy: Callable[[np.ndarray], int],
        episodes: int,
        seed: int,
) -> list[float]:
    """Simula episódios de avaliação utilizando uma política.

    Args:
        env (gym.Env): Ambiente utilizado na avaliação.
        policy (Callable): Função que recebe uma observação e devolve a ação a realizar.
        episodes (int): Número de episódios a simular.
        seed (int): Seed utilizada na avaliação.

    Returns:
        list[float]: Retorno real de cada episódio.
    """

    returns=[]

    for episode in range(episodes):
        # Inicializa a sequência aleatória apenas no primeiro episódio
        obs, _ = env.reset(
            seed=seed if episode == 0 else None
        )

        terminated = False
        truncated = False

        total_reward = 0.0
        game_reward = 0.0
        has_game_reward = False

        while not terminated and not truncated:
            action = policy(obs)

            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += reward

            # Acumula o resultado real do jogo, sem as eventuais penalizações introduzidas no treino.
            if "game_reward" in info:
                game_reward += info["game_reward"]
                has_game_reward = True

        # No ambiente original, a recompensa corresponde diretamente ao resultado real do jogo.
        if has_game_reward:
            returns.append(game_reward)
        else:
            returns.append(total_reward)

    return returns


def calculate_metrics(
        returns: list[float],
) -> dict[str, float]:
    """Calcula as métricas de desempenho de uma avaliação.

    Args:
        returns (list[float]): Retorno real de cada episódio

    Returns:
        dict[str, float]: Dicionário com o retorno médio, desvio-padrão e taxas de vitórias, empates e derrotas.

    Raises:
        ValueError: Se a lista de retornos estiver vazia.
    """

    if not returns:
        raise ValueError("The return list cannot be empty.")

    rewards = np.array(returns, dtype=float)

    return {
        "mean_return": float(np.mean(rewards)),
        "std_return": float(np.std(rewards)),
        "win_rate": float(np.mean(rewards > 0)),
        "draw_rate": float(np.mean(rewards == 0)),
        "loss_rate": float(np.mean(rewards < 0)),
    }


def enumerate_observations(
        env: gym.Env,
) -> tuple[list[tuple[int, ...]], np.ndarray]:
    """Enumera e transforma todas as observações do ambiente.

    Args:
        env (gym.Env): Ambiente com FlattenObservation.

    Returns:
        tuple: Lista de estados originais e array com as respetivas observações achatadas.
    """

    if not isinstance(env, FlattenObservation):
        raise ValueError("Expected a FlattenObservation wrapper")

    original_space =env.env.observation_space

    ranges = [
        range(int(space.start), int(space.start + space.n)) for space in original_space
    ]

    states = list(product(*ranges))

    # Transforma os estados no formato utilizado pelos modelos do SB3.
    observations = np.stack([
        flatten(original_space, state) for state in states
    ])

    return states, observations


def build_policy_table(
        env: gym.Env,
        model: BaseAlgorithm,
) -> tuple[dict[bytes, int], list[tuple[int, ...]]]:
    """Constrói a tabela de políticas determinística do modelo.

    Args:
        env (gym.Env): Ambiente utilizado na avaliação.
        model (BaseAlgorithm): Modelo responsável por escolher as ações.

    Returns:
        tuple: Dicionário que associa observações a ações e lista de estados com as respetivas ações.
    """

    states, observations = enumerate_observations(env)

    actions, _ = model.predict(observations, deterministic=True)

    # Associa cada observação à ação determinística do modelo
    policy_table = {
        obs.tobytes(): int(action) for obs, action in zip(observations, actions)
    }

    # Mantém os estados originais para exportação em CSV

    rows = [
        (*state, int(action)) for state, action in zip(states, actions)
    ]

    return policy_table, rows


def build_basic_policy(
        env: gym.Env,
) -> Callable[[np.ndarray], int]:
    """Constrói a política da estratégia básica.

    Serve para qualquer ambiente com a observação original (soma, carta do dealer, ás usável)
    e só as ações parar e pedir carta (ex.: original, hit_penalty, dealer_h17).

    Args:
        env (gym.Env): Ambiente de Blackjack com FlattenObservation.

    Returns:
        Callable[[np.ndarray], int]: Função que recebe uma observação achatada e devolve a ação correspondente.

    Raises:
        ValueError: Se a observação ou as ações do ambiente forem diferentes das do original.
    """

    if not isinstance(env, FlattenObservation):
        raise ValueError("Expected a FlattenObservation wrapper")

    n_fields = len(env.env.observation_space)
    n_actions = getattr(env.action_space, "n", None)

    # A estratégia básica só decide entre parar e pedir carta, com a observação de 3 campos.
    if n_fields != 3 or n_actions != 2:
        raise ValueError(
            "Basic strategy requires the original observation (3 fields) and actions 0/1; "
            f"this environment has {n_fields} observation fields and {n_actions} actions."
        )

    states, observations = enumerate_observations(env)

    policy_table = {}

    for state, obs in zip(states, observations):
        player_sum, dealer_card, usable_ace = state

        action = basic_strategy_action(player_sum, dealer_card, usable_ace)

        policy_table[obs.tobytes()] = action

    def policy(obs: np.ndarray) -> int:
        return policy_table[obs.tobytes()]

    return policy


def build_optimal_policy(
        env: gym.Env,
        env_name: str,
) -> Callable[[np.ndarray], int]:
    """Constrói a política ótima (programação dinâmica, baralho infinito) de `OPTIMAL[env_name]`.

    Raises:
        ValueError: Se o ambiente não tiver solução exata em `OPTIMAL` (ex.: baralho finito).
    """

    if env_name not in OPTIMAL:
        raise ValueError(
            f"Optimal policy is only defined for {', '.join(OPTIMAL)}; got {env_name!r}."
        )

    optimal, _ = solve(**OPTIMAL[env_name])
    states, observations = enumerate_observations(env)

    # Sem o campo can_double (observação de 3 campos), vale a decisão depois da primeira carta;
    # sem double down as duas só diferem no valor do natural, que para sempre.
    # Estados inalcançáveis (soma < 4 ou > 21) ficam em "parar".
    policy_table = {
        obs.tobytes(): optimal.get(state if len(state) == 4 else (*state, 0), 0)
        for state, obs in zip(states, observations)
    }

    def policy(obs: np.ndarray) -> int:
        return policy_table[obs.tobytes()]

    return policy


def make_play_env(
        env: gym.Env,
        challenge: str | None,
        p: float | None,
) -> gym.Env:
    """Ambiente onde as mãos são jogadas: o próprio `env` ou o desafio, sem retreinar.

    Raises:
        ValueError: Se o desafio tiver outra observação ou outras ações que `env`.
    """

    if challenge is None:
        return env

    play_env = CHALLENGES[challenge](p)

    # O desafio usa o jogo original; a política tem de ter sido feita para a mesma observação e ações.
    if play_env.observation_space != env.observation_space or play_env.action_space != env.action_space:
        play_env.close()
        raise ValueError(
            f"Challenge {challenge!r} needs the original observation and actions 0/1; "
            "this environment is different."
        )

    return play_env


def evaluate_model(
        env_name: str,
        algo_name: str,
        seed: int,
        episodes: int,
        results_dir: Path = Path("results"),
        eval_seed: int = 10000,
        stochastic: bool = False,
        tag: str | None = None,
        challenge: str | None = None,
        p: float | None = None,
) -> tuple[dict[str, float], list[tuple[int, ...]]]:
    """Avalia um modelo previamente treinado.

    Args:
        env_name (str): Nome do ambiente de Blackjack.
        algo_name (str): Algoritmo utilizado no treino.
        seed (int): Seed utilizada no treino do modelo.
        episodes (int): Número de episódios de avaliação.
        results_dir (Path): Diretório dos resultados.
        eval_seed (int): Seed utilizada durante a avaliação.
        stochastic (bool): Indica se a avaliação utiliza uma política estocástica em vez de determinística.
        tag (str | None): Tag do treino (ver make_run_name); também entra nos ficheiros da avaliação.
        challenge (str | None): Desafio de `CHALLENGES` onde o modelo joga, sem retreinar.
        p (float | None): Intensidade do desafio, entre 0 e 1.

    Returns:
        tuple: Métricas de avaliação e linhas da tabela de políticas.
    """

    from blackjack.train import ALGORITHMS

    torch.set_num_threads(1)

    run_name = make_run_name(env_name, algo_name, seed, tag)

    model_path = results_dir / "models" / f"{run_name}.zip"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    algorithm = ALGORITHMS[algo_name]

    model = algorithm.load(str(model_path), device="cpu")

    env = ENVS[env_name]()
    play_env = env

    try:
        play_env = make_play_env(env, challenge, p)

        policy_table, rows = build_policy_table(env, model)

        if stochastic:
            # Controla também a aleatoriedade da escolha das ações
            model.set_random_seed(eval_seed)

            def policy(obs: np.ndarray) -> int:
                action, _ = model.predict(obs, deterministic=False)
                return int(action.item())

        else:
            # Consulta as ações determinísticas calculadas previamente.
            def policy(obs: np.ndarray) -> int:
                return policy_table[obs.tobytes()]

        returns = play_episodes(
            play_env,
            policy,
            episodes=episodes,
            seed=eval_seed,
        )

        metrics = calculate_metrics(returns)

        save_evaluation_results(
            env_name=env_name,
            algo_name=algo_name,
            seed=seed,
            episodes=episodes,
            metrics=metrics,
            results_dir=results_dir,
            eval_seed=eval_seed,
            stochastic=stochastic,
            tag=tag,
            challenge=challenge,
            p=p,
        )

        save_policy_table(
            env_name=env_name,
            algo_name=algo_name,
            seed=seed,
            rows=rows,
            results_dir=results_dir,
            tag=tag,
        )

        return metrics, rows

    finally:
        env.close()
        if play_env is not env:
            play_env.close()


def evaluate_basic(
        env_name: str,
        episodes: int,
        results_dir: Path = Path("results"),
        eval_seed: int = 10000,
        challenge: str | None = None,
        p: float | None = None,
        policy_name: str = "basic",
) -> dict[str, float]:
    """Avalia uma política fixa: a estratégia básica ou a ótima (`policy_name="optimal"`).

    Args:
        env_name (str): Nome do ambiente.
        episodes (int): Número de episódios de avaliação.
        results_dir (Path): Diretório dos resultados.
        eval_seed (int): Seed utilizada na avaliação.
        challenge (str | None): Desafio de `CHALLENGES` onde a estratégia joga.
        p (float | None): Intensidade do desafio, entre 0 e 1.
        policy_name (str): "basic" ou "optimal"; também é o `algo` no CSV.

    Returns:
        dict[str, float]: Métricas da avaliação.

    Raises:
        ValueError: Se a política não servir para o ambiente (ex.: basic no double_down,
            optimal no finite_deck).
    """

    torch.set_num_threads(1)

    env = ENVS[env_name]()
    play_env = env

    try:
        if policy_name == "optimal":
            policy = build_optimal_policy(env, env_name)
        else:
            policy = build_basic_policy(env)
        play_env = make_play_env(env, challenge, p)

        returns = play_episodes(
            play_env,
            policy,
            episodes=episodes,
            seed=eval_seed,
        )

        metrics = calculate_metrics(returns)

        save_evaluation_results(
            env_name=env_name,
            algo_name=policy_name,
            seed=None,
            episodes=episodes,
            metrics=metrics,
            results_dir=results_dir,
            eval_seed=eval_seed,
            challenge=challenge,
            p=p,
        )

        return metrics

    finally:
        env.close()
        if play_env is not env:
            play_env.close()


def save_evaluation_results(
        env_name: str,
        algo_name: str,
        seed: int | None,
        episodes: int,
        metrics: dict[str, float],
        results_dir: Path = Path("results"),
        eval_seed: int = 10000,
        stochastic: bool = False,
        tag: str | None = None,
        challenge: str | None = None,
        p: float | None = None,
) -> Path:
    """Guarda os resultados de uma avaliação num ficheiro CSV.

    Args:
        env_name (str): Nome do ambiente.
        algo_name (str): Algoritmo ou estratégia utilizada.
        seed (int | None): Seed de treino, quando aplicável.
        episodes (int): Número de episódios avaliados.
        metrics (dict[str, float]): Métricas da avaliação.
        results_dir (Path): Diretório dos resultados.
        eval_seed (int): Seed de avaliação, guardada para se saber que mãos foram jogadas.
        stochastic (bool): Acrescenta o sufixo reservado "__stochastic" ao nome do CSV se for True.
        tag (str | None): Tag do treino, no nome do ficheiro e na coluna `tag` (vazia sem tag).
        challenge (str | None): Desafio, no nome do ficheiro (`_<challenge>_p<p>`) e na coluna `challenge`.
        p (float | None): Intensidade do desafio, na coluna `p` (vazia sem desafio).

    Returns:
        Path: Caminho do ficheiro CSV criado.
    """

    eval_dir = results_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    if algo_name in ("basic", "optimal"):
        run_name = f"{env_name}_{algo_name}"
    else:
        run_name = make_run_name(env_name, algo_name, seed, tag)

    # A tag não tem "_", então o sufixo do desafio nunca coincide com uma tag.
    if challenge is not None:
        run_name = f"{run_name}_{challenge}_p{p:g}"

    if stochastic:
        file_path = eval_dir / f"{run_name}__stochastic.csv"
    else:
        file_path = eval_dir / f"{run_name}.csv"

    row = {
        'env': env_name,
        'algo': algo_name,
        'seed': seed,
        'episodes': episodes,
        'eval_seed': eval_seed,
        'tag': tag or "",
        'challenge': challenge or "",
        'p': "" if challenge is None else p,
        **metrics,
    }

    with file_path.open('w', newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=row.keys())

        writer.writeheader()
        writer.writerow(row)

    return file_path


def save_policy_table(
        env_name: str,
        algo_name: str,
        seed: int,
        rows: list[tuple[int, ...]],
        results_dir: Path = Path("results"),
        tag: str | None = None,
) -> Path:
    """Guarda a tabela de políticas num ficheiro CSV.

    Args:
        env_name (str): Nome do ambiente.
        algo_name (str): Algoritmo utilizado no treino.
        seed (int): Seed utilizada no treino.
        rows (list[tuple[int, ...]]): Estados e respetivas ações.
        results_dir (Path): Diretório dos resultados.
        tag (str | None): Tag do treino, acrescentada ao nome do ficheiro.

    Returns:
        Path: Caminho do ficheiro CSV criado.
    """

    policies_dir = results_dir / "policies"
    policies_dir.mkdir(parents=True, exist_ok=True)

    run_name = make_run_name(env_name, algo_name, seed, tag)

    file_path = policies_dir / f"{run_name}.csv"

    columns = ["player_sum", "dealer_card", "usable_ace"]

    extra_columns = {
        "double_down": ["can_double"],
        "card_counting": ["true_count_index"],
        "casino": ["can_double", "true_count", "phase", "suspicion"],
        "casino_hidden": ["can_double", "true_count", "phase"],
        "casino_unwatched": ["can_double", "true_count", "phase", "suspicion"],
    }

    columns.extend(extra_columns.get(env_name, []))

    # Determina o número de campos do estado, excluindo a ação.
    n_fields = len(rows[0]) - 1

    columns = columns[:n_fields]

    # Permite exportar ambientes com campos adicionais desconhecidos
    while len(columns) < n_fields:
        columns.append(f"field_{len(columns) + 1}")

    columns.append("action")

    with file_path.open('w', newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow(columns)
        writer.writerows(rows)

        return file_path


def main() -> None:
    """Processa os argumentos e executa a avaliação."""

    parser = argparse.ArgumentParser(description="Evaluate a Blackjack policy.")

    parser.add_argument("--env", choices=ENVS.keys(), required=True)

    group = parser.add_mutually_exclusive_group(required=True)

    group.add_argument("--algo", choices=["ppo", "dqn", "a2c"])
    group.add_argument("--policy", choices=["basic", "optimal"])

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=100000)
    parser.add_argument("--eval-seed", type=int, default=10000)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--tag", default=None, help="tag do treino a avaliar (ver train.py --tag)")
    parser.add_argument("--challenge", choices=CHALLENGES.keys(), default=None,
                        help="joga no desafio, sem retreinar (ver challenges.py)")
    parser.add_argument("--p", type=float, default=None, help="intensidade do desafio, entre 0 e 1")

    args = parser.parse_args()

    if args.episodes <= 0:
        parser.error("--episodes must be greater than 0")

    if (args.challenge is None) != (args.p is None):
        parser.error("--challenge and --p must be used together")

    if args.p is not None and not 0 <= args.p <= 1:
        parser.error("--p must be between 0 and 1")

    if args.policy is not None:
        if args.stochastic:
            parser.error(f"Policy {args.policy!r} does not support --stochastic.")

        if args.tag is not None:
            parser.error(f"Policy {args.policy!r} does not support --tag.")

        try:
            metrics = evaluate_basic(
                env_name=args.env,
                episodes=args.episodes,
                eval_seed=args.eval_seed,
                challenge=args.challenge,
                p=args.p,
                policy_name=args.policy,
            )
        except ValueError as error:
            parser.error(str(error))

    else:
        try:
            metrics, _ = evaluate_model(
                env_name=args.env,
                algo_name=args.algo,
                seed=args.seed,
                episodes=args.episodes,
                eval_seed=args.eval_seed,
                stochastic=args.stochastic,
                tag=args.tag,
                challenge=args.challenge,
                p=args.p,
            )
        except ValueError as error:
            parser.error(str(error))

    print(metrics)



if __name__ == "__main__":
    main()