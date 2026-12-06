from collections.abc import Callable
from itertools import product

from fontTools.ttLib.tables import TupleVariation
from gymnasium.spaces.utils import flatten
from gymnasium.wrappers import FlattenObservation
from stable_baselines3.common.base_class import BaseAlgorithm
from blackjack.basic_strategy import basic_strategy_action

import gymnasium as gym
import numpy as np
from stable_baselines3.common.policies import BaseModel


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
    """Constrói a política da estratégia básica para o Blackjack original.

    Args:
        env (gym.Env): Ambiente original de Blackjack.

    Returns:
        Callable[[np.ndarray], int]: Função que recebe uma observação achatada e devolve a ação correspondente.
    """

    states, observations = enumerate_observations(env)

    policy_table = {}

    for state, obs in zip(states, observations):
        player_sum, dealer_card, usable_ace = state

        action = basic_strategy_action(player_sum, dealer_card, usable_ace)

        policy_table[obs.tobytes()] = action

    def policy(obs: np.ndarray) -> int:
        return policy_table[obs.tobytes()]

    return policy