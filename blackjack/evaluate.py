from collections.abc import Callable

import gymnasium as gym
import numpy as np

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