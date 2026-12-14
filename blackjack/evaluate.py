"""Avalia políticas de Blackjack (modelos SB3 treinados, estratégia básica ou ótima) e grava CSV.

Uso:
    .venv/bin/python -m blackjack.evaluate --env original --algo ppo --seed 0 [--stochastic]
    .venv/bin/python -m blackjack.evaluate --env original --policy basic [--episodes 100000]
    .venv/bin/python -m blackjack.evaluate --env original --algo dqn --challenge push_loses --p 0.5
"""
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
    """Devolver o nome de uma execução, usado em todos os ficheiros de resultados.

    Sem tag: `<env>_<algo>_s<seed>`. Com tag: `<env>_<algo>_s<seed>_<tag>`, para que
    execuções com outros hiperparâmetros não sobrescrevam a execução por omissão.

    Args:
        env_name (str): Nome do ambiente. Sem unidade. Intervalo: qualquer string
            (normalmente uma chave de ENVS).
        algo_name (str): Nome do algoritmo. Sem unidade. Intervalo: qualquer string
            (normalmente "ppo", "dqn" ou "a2c").
        seed (int): Seed do treino. Sem unidade. Intervalo: qualquer inteiro.
        tag (str | None): Etiqueta opcional da execução. Sem unidade. Intervalo: None ou
            string não vazia só com letras, dígitos, "." e "-".

    Returns:
        str: Nome da execução, sem extensão.

    Raises:
        ValueError: Se `tag` não for None e estiver vazia ou tiver caracteres fora de
            letras, dígitos, "." e "-".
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
    """Jogar episódios com uma política e devolver o retorno real de cada um, para avaliação.

    A seed só é passada ao `reset` do primeiro episódio; os seguintes continuam a mesma
    sequência aleatória. Se o ambiente puser `info["game_reward"]` num passo, o retorno do
    episódio é a soma desses valores (sem penalizações de treino); senão, é a soma das
    recompensas.

    Args:
        env (gym.Env): Ambiente onde os episódios são jogados. Sem unidade.
            Intervalo: qualquer ambiente Gymnasium compatível com `policy`.
        policy (Callable[[np.ndarray], int]): Função que recebe uma observação e devolve a
            ação a realizar. Sem unidade. Intervalo: ações válidas de `env.action_space`.
        episodes (int): Número de episódios a jogar. Unidade: episódios (uma mão na maioria
            dos ambientes, uma sessão no casino). Intervalo: inteiro ≥ 0 (0 devolve lista vazia).
        seed (int): Seed do primeiro `reset`. Sem unidade. Intervalo: inteiro ≥ 0.

    Returns:
        list[float]: Retorno real de cada episódio, com `episodes` elementos. Unidade:
            unidades de aposta. Intervalo: depende do ambiente (no original, -1, 0 ou 1).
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
    """Calcular as métricas de desempenho de uma avaliação a partir dos retornos dos episódios.

    Args:
        returns (list[float]): Retorno real de cada episódio. Unidade: unidades de aposta.
            Intervalo: lista não vazia de reais.

    Returns:
        dict[str, float]: `mean_return` e `std_return` (média e desvio-padrão populacional,
            em unidades de aposta) e `win_rate`, `draw_rate` e `loss_rate` (fração de
            retornos > 0, = 0 e < 0, entre 0 e 1).

    Raises:
        ValueError: Se `returns` estiver vazia.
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
    """Enumerar todos os estados possíveis do ambiente e as respetivas observações achatadas.

    Percorre o produto cartesiano de todos os valores de cada campo, incluindo estados
    inalcançáveis (ex.: soma 0 ou 31), para se poder tabelar a política em todos eles.

    Args:
        env (gym.Env): Ambiente embrulhado diretamente em `FlattenObservation`, cujo espaço
            interno é um Tuple de Discrete. Sem unidade. Intervalo: qualquer ambiente de ENVS.

    Returns:
        tuple[list[tuple[int, ...]], np.ndarray]: Lista de estados no formato original e
            array com uma observação achatada (one-hot) por estado, na mesma ordem.

    Raises:
        ValueError: Se `env` não for um `FlattenObservation`.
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
    """Construir a tabela da política determinística do modelo para todos os estados do ambiente.

    Args:
        env (gym.Env): Ambiente com `FlattenObservation` para o qual o modelo foi treinado.
            Sem unidade. Intervalo: qualquer ambiente de ENVS.
        model (BaseAlgorithm): Modelo SB3 que escolhe as ações (`predict` determinístico).
            Sem unidade. Intervalo: modelo treinado com a mesma observação que `env`.

    Returns:
        tuple[dict[bytes, int], list[tuple[int, ...]]]: Dicionário que associa os bytes de
            cada observação achatada à ação, e linhas `(*estado, ação)` para exportar em CSV.

    Raises:
        ValueError: Se `env` não for um `FlattenObservation`.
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
    """Construir a política da estratégia básica como função de observação achatada para ação.

    Serve para qualquer ambiente com a observação original (soma, carta do dealer, ás usável)
    e só as ações parar e pedir carta (ex.: original, hit_penalty, dealer_h17, finite_deck).

    Args:
        env (gym.Env): Ambiente de Blackjack com `FlattenObservation`. Sem unidade.
            Intervalo: ambiente com observação de 3 campos e 2 ações.

    Returns:
        Callable[[np.ndarray], int]: Função que recebe uma observação achatada e devolve a
            ação da estratégia básica (0 = parar, 1 = pedir carta).

    Raises:
        ValueError: Se `env` não for um `FlattenObservation`, ou se a observação não tiver
            3 campos ou o espaço de ações não tiver 2 ações.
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
        """Devolver a ação da estratégia básica para a observação, a partir da tabela.

        Args:
            obs (np.ndarray): Observação achatada (one-hot) do ambiente. Sem unidade.
                Intervalo: uma das observações enumeradas, com o mesmo dtype.

        Returns:
            int: Ação a realizar.

        Raises:
            KeyError: Se `obs` não for uma das observações da tabela.
        """
        return policy_table[obs.tobytes()]

    return policy


def build_optimal_policy(
        env: gym.Env,
        env_name: str,
) -> Callable[[np.ndarray], int]:
    """Construir a política ótima de `OPTIMAL[env_name]` (programação dinâmica, baralho infinito).

    Estados inalcançáveis ficam em "parar" (0). Com observação de 3 campos usa-se a decisão
    sem a opção de dobrar (`can_double = 0`).

    Args:
        env (gym.Env): Ambiente com `FlattenObservation` onde a política vai jogar. Sem
            unidade. Intervalo: o ambiente de ENVS correspondente a `env_name`.
        env_name (str): Nome do ambiente, que escolhe as regras resolvidas. Sem unidade.
            Intervalo: uma chave de `OPTIMAL` ("original", "hit_penalty", "dealer_h17",
            "double_down").

    Returns:
        Callable[[np.ndarray], int]: Função que recebe uma observação achatada e devolve a
            ação ótima (0 = parar, 1 = pedir carta, 2 = dobrar).

    Raises:
        ValueError: Se `env_name` não for uma chave de `OPTIMAL` (ex.: finite_deck) ou se
            `env` não for um `FlattenObservation`.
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
        """Devolver a ação da política ótima para a observação, a partir da tabela.

        Args:
            obs (np.ndarray): Observação achatada (one-hot) do ambiente. Sem unidade.
                Intervalo: uma das observações enumeradas, com o mesmo dtype.

        Returns:
            int: Ação a realizar.

        Raises:
            KeyError: Se `obs` não for uma das observações da tabela.
        """
        return policy_table[obs.tobytes()]

    return policy


def make_play_env(
        env: gym.Env,
        challenge: str | None,
        p: float | None,
) -> gym.Env:
    """Devolver o ambiente onde as mãos são jogadas: o próprio `env` ou o desafio, sem retreinar.

    Args:
        env (gym.Env): Ambiente de treino da política. Sem unidade. Intervalo: qualquer
            ambiente de ENVS.
        challenge (str | None): Desafio onde jogar; None joga no próprio `env`. Sem unidade.
            Intervalo: None ou uma chave de CHALLENGES.
        p (float | None): Intensidade do desafio; ignorado sem desafio. Unidade: probabilidade.
            Intervalo: entre 0 e 1 (obrigatório quando há desafio).

    Returns:
        gym.Env: `env` se `challenge` for None; senão, um novo ambiente de desafio com
            `FlattenObservation`, que quem chama deve fechar.

    Raises:
        KeyError: Se `challenge` não for None nem uma chave de CHALLENGES.
        ValueError: Se `p` estiver fora de [0, 1], ou se o desafio tiver outra observação ou
            outras ações que `env`.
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
    """Avaliar um modelo já treinado e gravar as métricas e a tabela da política em CSV.

    Carrega `results_dir/models/<run>.zip`, joga `episodes` episódios e grava
    `results_dir/eval/<run>….csv` e `results_dir/policies/<run>.csv`. A tabela da política
    é sempre a determinística no ambiente de treino. Fixa o torch a 1 thread.

    Args:
        env_name (str): Ambiente onde o modelo foi treinado. Sem unidade.
            Intervalo: uma chave de ENVS.
        algo_name (str): Algoritmo do treino. Sem unidade. Intervalo: "ppo", "dqn" ou "a2c".
        seed (int): Seed do treino, só usada no nome da execução. Sem unidade.
            Intervalo: qualquer inteiro.
        episodes (int): Número de episódios de avaliação. Unidade: episódios.
            Intervalo: inteiro ≥ 1.
        results_dir (Path): Pasta dos resultados. Sem unidade. Intervalo: qualquer caminho.
        eval_seed (int): Seed da avaliação (cartas e, se `stochastic`, escolha das ações).
            Sem unidade. Intervalo: inteiro ≥ 0.
        stochastic (bool): Se True, amostra as ações da política do modelo em vez de usar a
            ação determinística. Sem unidade. Intervalo: True/False.
        tag (str | None): Tag do treino (ver `make_run_name`); também entra nos ficheiros da
            avaliação. Sem unidade. Intervalo: None ou tag válida.
        challenge (str | None): Desafio onde o modelo joga, sem retreinar. Sem unidade.
            Intervalo: None ou uma chave de CHALLENGES.
        p (float | None): Intensidade do desafio. Unidade: probabilidade. Intervalo: entre
            0 e 1, obrigatório com `challenge`; ignorado sem desafio.

    Returns:
        tuple[dict[str, float], list[tuple[int, ...]]]: Métricas da avaliação (ver
            `calculate_metrics`) e linhas `(*estado, ação)` da tabela da política.

    Raises:
        FileNotFoundError: Se o ficheiro do modelo não existir.
        KeyError: Se `algo_name`, `env_name` ou `challenge` não forem chaves de
            ALGORITHMS, ENVS ou CHALLENGES.
        ValueError: Se `tag` for inválida, `episodes` ≤ 0, `p` fora de [0, 1] ou o desafio
            for incompatível com o ambiente.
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
                """Amostrar uma ação da política estocástica do modelo para a observação.

                Args:
                    obs (np.ndarray): Observação achatada (one-hot) do ambiente. Sem unidade.
                        Intervalo: observação válida de `env`.

                Returns:
                    int: Ação amostrada.
                """
                action, _ = model.predict(obs, deterministic=False)
                return int(action.item())

        else:
            # Consulta as ações determinísticas calculadas previamente.
            def policy(obs: np.ndarray) -> int:
                """Devolver a ação determinística do modelo, já calculada na tabela da política.

                Args:
                    obs (np.ndarray): Observação achatada (one-hot) do ambiente. Sem unidade.
                        Intervalo: uma das observações enumeradas, com o mesmo dtype.

                Returns:
                    int: Ação a realizar.

                Raises:
                    KeyError: Se `obs` não for uma das observações da tabela.
                """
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
    """Avaliar uma política fixa (estratégia básica ou ótima) e gravar as métricas em CSV.

    Grava `results_dir/eval/<env>_<policy_name>….csv`. Fixa o torch a 1 thread.

    Args:
        env_name (str): Ambiente onde a política joga. Sem unidade. Intervalo: uma chave
            de ENVS.
        episodes (int): Número de episódios de avaliação. Unidade: episódios.
            Intervalo: inteiro ≥ 1.
        results_dir (Path): Pasta dos resultados. Sem unidade. Intervalo: qualquer caminho.
        eval_seed (int): Seed da avaliação. Sem unidade. Intervalo: inteiro ≥ 0.
        challenge (str | None): Desafio onde a política joga. Sem unidade. Intervalo: None
            ou uma chave de CHALLENGES.
        p (float | None): Intensidade do desafio. Unidade: probabilidade. Intervalo: entre
            0 e 1, obrigatório com `challenge`; ignorado sem desafio.
        policy_name (str): "optimal" usa a política ótima; qualquer outro valor usa a
            estratégia básica. Também é o `algo` no CSV. Sem unidade.
            Intervalo: "basic" ou "optimal".

    Returns:
        dict[str, float]: Métricas da avaliação (ver `calculate_metrics`).

    Raises:
        KeyError: Se `env_name` não for chave de ENVS ou `challenge` não for chave de
            CHALLENGES.
        ValueError: Se a política não servir para o ambiente (ex.: basic no double_down,
            optimal no finite_deck), `episodes` ≤ 0, `p` fora de [0, 1] ou o desafio for
            incompatível com o ambiente.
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
    """Gravar os resultados de uma avaliação num CSV de uma linha em `results_dir/eval`.

    Cria a pasta se for preciso e sobrescreve o ficheiro se já existir. Para "basic" e
    "optimal" o nome é `<env>_<algo>`; para os outros, o de `make_run_name`.

    Args:
        env_name (str): Nome do ambiente. Sem unidade. Intervalo: qualquer string
            (normalmente uma chave de ENVS).
        algo_name (str): Algoritmo ou estratégia avaliada. Sem unidade. Intervalo: "ppo",
            "dqn", "a2c", "basic" ou "optimal".
        seed (int | None): Seed do treino; None nas estratégias fixas (coluna vazia).
            Sem unidade. Intervalo: None ou qualquer inteiro.
        episodes (int): Número de episódios avaliados. Unidade: episódios.
            Intervalo: inteiro ≥ 1.
        metrics (dict[str, float]): Métricas da avaliação, uma coluna por chave (ver
            `calculate_metrics`). Unidade: a de cada métrica. Intervalo: qualquer dicionário.
        results_dir (Path): Pasta dos resultados. Sem unidade. Intervalo: qualquer caminho.
        eval_seed (int): Seed da avaliação, gravada para se saber que mãos foram jogadas.
            Sem unidade. Intervalo: qualquer inteiro.
        stochastic (bool): Se True, acrescenta o sufixo reservado "__stochastic" ao nome do
            CSV. Sem unidade. Intervalo: True/False.
        tag (str | None): Tag do treino, no nome do ficheiro (exceto em "basic"/"optimal") e
            na coluna `tag` (vazia sem tag). Sem unidade. Intervalo: None ou tag válida.
        challenge (str | None): Desafio, no nome do ficheiro (`_<challenge>_p<p>`) e na
            coluna `challenge`. Sem unidade. Intervalo: None ou uma chave de CHALLENGES.
        p (float | None): Intensidade do desafio, na coluna `p` (vazia sem desafio).
            Unidade: probabilidade. Intervalo: entre 0 e 1, obrigatório com `challenge`.

    Returns:
        Path: Caminho do ficheiro CSV gravado.

    Raises:
        ValueError: Se `tag` for inválida e `algo_name` não for "basic" nem "optimal".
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
    """Gravar a tabela da política em `results_dir/policies/<run>.csv`, uma linha por estado.

    Cria a pasta se for preciso e sobrescreve o ficheiro se já existir. As colunas são as do
    estado de `env_name` (campos desconhecidos ficam `field_<n>`) seguidas de `action`.

    Args:
        env_name (str): Nome do ambiente, que escolhe os nomes das colunas. Sem unidade.
            Intervalo: qualquer string (normalmente uma chave de ENVS).
        algo_name (str): Algoritmo do treino. Sem unidade. Intervalo: qualquer string
            (normalmente "ppo", "dqn" ou "a2c").
        seed (int): Seed do treino. Sem unidade. Intervalo: qualquer inteiro.
        rows (list[tuple[int, ...]]): Linhas `(*estado, ação)`, todas com o mesmo número
            de campos. Sem unidade. Intervalo: lista não vazia.
        results_dir (Path): Pasta dos resultados. Sem unidade. Intervalo: qualquer caminho.
        tag (str | None): Tag do treino, acrescentada ao nome do ficheiro. Sem unidade.
            Intervalo: None ou tag válida (ver `make_run_name`).

    Returns:
        Path: Caminho do ficheiro CSV gravado.

    Raises:
        ValueError: Se `tag` for inválida.
        IndexError: Se `rows` estiver vazia.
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
    """Ler os argumentos da linha de comandos, correr a avaliação pedida e mostrar as métricas.

    Com `--policy` avalia a estratégia básica ou ótima; com `--algo`, um modelo treinado.
    As métricas são escritas no ecrã.

    Raises:
        SystemExit: Se os argumentos forem inválidos (ex.: `--episodes` ≤ 0, `--challenge`
            sem `--p`, `--p` fora de [0, 1], `--stochastic` ou `--tag` com `--policy`) ou se
            a avaliação lançar ValueError.
        FileNotFoundError: Se o modelo pedido com `--algo` não existir.
    """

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